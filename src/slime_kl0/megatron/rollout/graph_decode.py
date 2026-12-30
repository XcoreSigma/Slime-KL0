# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Piecewise CUDA-Graphed Decode Engine for Shared Megatron KL0 (GLM-5.3-Flash).

Captures all static-shape segments of the 128-row decode forward into CUDA graphs:
  - Body graphs: embedding, mHC pre/post, RMSNorms, KDA projections + conv1d + finish,
    Dense MLPs, DSA projections + output projection, final_layernorm, and output_layer.
  - Per-offset KDA core graphs (keyed by ``(layer_idx, old=L%64, has_state)``): direct
    ``l2norm_fwd`` + ``chunk_kda_fwd`` with permanently cached ``cu_seqlens``/``cu_seqlens_cpu``/``chunk_indices``.
  - Keeps only dynamic DSA index selection + batched TileLang SparseMLA and
    EP4 MoE All-to-All eager between graph replays.

During capture, FLA's bounded (size=4) ``@tensor_cache`` is temporarily disabled and
permanent ``chunk_indices`` are passed explicitly to ``ShortConvolution`` and ``chunk_kda_fwd``
so no graph can ever dereference an evicted cache tensor.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from torch.nn import functional as F

from slime_kl0.megatron.determinism.tiled import get_raw_forward
from slime_kl0.megatron.integrations import glm5
from slime_kl0.megatron.kernels.fast_dsa import select_indices_from_scores, triton_indexer_scores
from slime_kl0.megatron.rollout.cache import dsa_cache
from slime_kl0.megatron.rollout.cache.batched_cache_v2 import BatchedDualRolloutV2, _uniform_cu, _uniform_cu_cpu
from slime_kl0.megatron.rollout.cache.kda_cache import BLOCK, finish as kda_finish


@lru_cache(maxsize=None)
def _cached_chunk_indices(device, batch_size: int, seg_len: int) -> torch.Tensor:
    from fla.ops.utils import prepare_chunk_indices

    cu_cpu = _uniform_cu_cpu(batch_size, seg_len)
    cu_gpu = _uniform_cu(device, batch_size, seg_len)
    return prepare_chunk_indices(cu_gpu, BLOCK, cu_seqlens_cpu=cu_cpu)


def _capture_graph(fn, pool, stream):
    """Warmup on ``stream`` and capture ``fn`` into a CUDA graph on the same stream.

    Disables FLA's bounded (size=4) ``@tensor_cache`` during warmup/capture so no
    captured graph can bake a dangling pointer to an evictable FLA cache tensor
    (e.g., ``prepare_chunk_offsets`` or ``prepare_chunk_indices``).
    """
    import fla.utils as fla_utils

    prev_disable = getattr(fla_utils, "FLA_DISABLE_TENSOR_CACHE", False)
    fla_utils.FLA_DISABLE_TENSOR_CACHE = True
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=stream):
            fn()
        torch.cuda.synchronize()
        return g
    finally:
        fla_utils.FLA_DISABLE_TENSOR_CACHE = prev_disable


class _PinnedRing:
    """Bounded pinned-CPU staging ring with per-slot CUDA events for race-free async H2D copies."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, depth: int = 16):
        self.bufs = [torch.zeros(shape, dtype=dtype, pin_memory=True) for _ in range(depth)]
        self.events = [torch.cuda.Event() for _ in range(depth)]
        self.used = [False] * depth
        self.cursor = 0

    def acquire(self) -> tuple[int, torch.Tensor]:
        idx = self.cursor
        self.cursor = (idx + 1) % len(self.bufs)
        if self.used[idx]:
            self.events[idx].synchronize()
        return idx, self.bufs[idx]

    def mark_copied(self, idx: int):
        self.events[idx].record()
        self.used[idx] = True


class PiecewiseGraphDecoder:
    """Persistent piecewise CUDA-graph runner bound to fixed-address rollout cache buffers."""

    def __init__(
        self,
        model,
        batch_size: int,
        tile: int = 128,
        max_seq_len: int = 4096,
        *,
        mask_dummy: bool | None = None,
    ):
        g5n_attn = glm5.get_glm5_attention_module()

        self.model = model
        self.gpt = glm5.unwrap_gpt_model(model)
        self.batch_size = batch_size
        self.tile = tile
        self.max_seq_len = max_seq_len
        self.dev = next(self.gpt.parameters()).device
        self.dtype = next(self.gpt.parameters()).dtype
        self.body_pool = torch.cuda.graph_pool_handle()
        self.kda_pool = torch.cuda.graph_pool_handle()
        self._cap_stream = torch.cuda.Stream(device=self.dev)

        self.cache = BatchedDualRolloutV2(
            model, batch_size=batch_size, tile=tile, max_seq_len=max_seq_len, mask_dummy=mask_dummy
        )
        self.layers = list(self.gpt.decoder.layers)
        assert len(self.layers) == 4
        kda_map = {c.layer: c for c in self.cache.kda_layers}
        dsa_map = {c.layer: c for c in self.cache.dsa_layers}
        self.layer_caches = [kda_map.get(L.self_attention) or dsa_map.get(L.self_attention) for L in self.layers]
        self.is_kda = [isinstance(L.self_attention, g5n_attn.KimiDeltaAttention) for L in self.layers]
        self.is_dense_mlp = [type(L.mlp).__name__ == "MLP" for L in self.layers]

        H_model = self.gpt.config.hidden_size
        hc_mult = self.layers[0].hf_config.hc_mult
        V = self.gpt.output_layer.weight.shape[0]
        self.dec_tokens = torch.zeros((1, tile), dtype=torch.long, device=self.dev)
        self.logits_buf = torch.zeros((1, tile, V), dtype=self.dtype, device=self.dev)
        self.h_streams = torch.zeros((tile, 1, hc_mult * H_model), dtype=self.dtype, device=self.dev)
        self.post_a = [torch.zeros((tile, 1, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.res_a = [torch.zeros((tile, 1, hc_mult, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.post_f = [torch.zeros((tile, 1, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.res_f = [torch.zeros((tile, 1, hc_mult, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.moe_in = torch.zeros((tile, 1, H_model), dtype=self.dtype, device=self.dev)
        self.moe_out = torch.zeros((tile, 1, H_model), dtype=self.dtype, device=self.dev)

        self.kda_x = {}
        self.kda_new = {}
        self.kda_core_out = {}
        for i, L in enumerate(self.layers):
            if self.is_kda[i]:
                sa = L.self_attention
                H, Dh = sa.heads, sa.head_dim
                self.kda_x[i] = torch.zeros((1, tile, H_model), dtype=self.dtype, device=self.dev)
                self.kda_new[i] = (
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H), dtype=self.dtype, device=self.dev),
                )
                self.kda_core_out[i] = torch.zeros((1, batch_size, H, Dh), dtype=self.dtype, device=self.dev)

        self.dsa_bufs = {}
        for i, L in enumerate(self.layers):
            if not self.is_kda[i]:
                sa = L.self_attention
                idx = sa.indexer
                self.dsa_bufs[i] = dict(
                    q_new=torch.zeros((batch_size, 1, sa.heads, sa.kv_rank + 64), dtype=self.dtype, device=self.dev),
                    kv_new=torch.zeros((batch_size, sa.kv_rank + 64), dtype=self.dtype, device=self.dev),
                    iq_new=torch.zeros((batch_size, 1, idx.heads, idx.dim), dtype=self.dtype, device=self.dev),
                    ik_new=torch.zeros((batch_size, idx.dim), dtype=self.dtype, device=self.dev),
                    w_new=torch.zeros((batch_size, 1, idx.heads), dtype=torch.float32, device=self.dev),
                    g_new=torch.zeros((batch_size, idx.index_kpool_compress_gate.shape[0]), dtype=self.dtype, device=self.dev),
                    wv=torch.zeros((sa.heads, sa.v_dim, sa.kv_rank), dtype=self.dtype, device=self.dev),
                )

        self._body_captured = False
        self._body_graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self._kda_graphs: dict[tuple[int, int, bool], torch.cuda.CUDAGraph] = {}
        self._kda_hetero_graphs: dict[tuple[int, int, bool], torch.cuda.CUDAGraph] = {}
        self._kda_zero_out = {
            i: torch.zeros((batch_size, L.self_attention.heads, L.self_attention.head_dim), dtype=self.dtype, device=self.dev)
            for i, L in enumerate(self.layers)
            if self.is_kda[i]
        }
        self._slot_arange = torch.arange(batch_size, dtype=torch.long, device=self.dev)
        self._hetero_old_idx = torch.zeros((batch_size,), dtype=torch.long, device=self.dev)
        self._hetero_active_mask = torch.zeros((batch_size, 1, 1), dtype=torch.bool, device=self.dev)
        self._hetero_commit_mask = torch.zeros((batch_size, 1, 1, 1), dtype=torch.bool, device=self.dev)
        self._hetero_old_ring = _PinnedRing((batch_size,), torch.long)
        self._hetero_act_ring = _PinnedRing((batch_size,), torch.bool)
        self._hetero_com_ring = _PinnedRing((batch_size,), torch.bool)
        self._dsa_idx_gpu = torch.zeros((batch_size,), dtype=torch.long, device=self.dev)
        self._dsa_L_gpu = torch.zeros((batch_size,), dtype=torch.long, device=self.dev)
        self._dsa_idx_ring = _PinnedRing((batch_size,), torch.long)
        self._dsa_L_ring = _PinnedRing((batch_size,), torch.long)
        self._dsa_pos_ring = _PinnedRing((batch_size,), torch.long)

    def prepare_rollout(self):
        """Reset logical counters while keeping fixed-address GPU cache buffers intact."""
        for c in self.cache.kda_layers:
            if c._alloc_done and c.batch_size == self.batch_size:
                c.lengths = [0] * self.batch_size
                c.uniform_len = None
                c.active_slots = None
                c.has_state = [False] * self.batch_size
                c.mode = "off"
                c.slot_idx = 0
                c.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)
            else:
                c.reset(self.batch_size)
        for c in self.cache.dsa_layers:
            if c._alloc_done and c.batch_size == self.batch_size and c.max_seq_len >= self.max_seq_len:
                c.lengths = [0] * self.batch_size
                c.uniform_len = None
                c.active_slots = None
                c.mode = "off"
                c.slot_idx = 0
                c._attn_out.zero_()
                c.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)
            else:
                c.reset(self.batch_size, self.max_seq_len)

    def _run_mhc_pre(self, L, kind: str, h_in: torch.Tensor, post_buf: torch.Tensor, res_buf: torch.Tensor):
        g5n = glm5.get_glm5_layer_module()
        cfg = L.hf_config
        x, post, res = g5n.mhc_pre(
            h_in,
            getattr(L, f"hc_{kind}_fn"),
            getattr(L, f"hc_{kind}_scale"),
            getattr(L, f"hc_{kind}_base"),
            cfg.hc_mult,
            cfg.rms_norm_eps,
            cfg.hc_eps,
            cfg.hc_sinkhorn_iters,
        )
        post_buf.copy_(post)
        res_buf.copy_(res)
        return x

    def _kda_pre_ops(self, i: int, x: torch.Tensor):
        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        shape = (layer.heads, layer.head_dim)
        x_1th = x.transpose(0, 1)
        self.kda_x[i].copy_(x_1th)
        cu_conv = _uniform_cu(self.dev, B, 4)
        cu_conv_cpu = _uniform_cu_cpu(B, 4)
        ci_conv = _cached_chunk_indices(self.dev, B, 4)
        q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
        targets = (q_new, k_new, v_new)
        for idx_n, name in enumerate(("q", "k", "v")):
            raw_b = getattr(layer, name + "_proj")(x_1th)[0, :B]
            conv = getattr(layer, name + "_conv1d")
            hi = c.hist_in[name]
            hp = c.hist_prev[name]
            hi[:, :3].copy_(hp)
            hi[:, 3].copy_(raw_b)
            hp.copy_(hi[:, 1:])
            y_flat, _ = conv(
                hi.view(1, B * 4, -1),
                cu_seqlens=cu_conv,
                cu_seqlens_cpu=cu_conv_cpu,
                chunk_indices=ci_conv,
            )
            targets[idx_n].copy_(y_flat.view(B, 4, -1)[:, 3].unflatten(-1, shape))
        g_new.copy_(layer.f_b_proj(layer.f_a_proj(x_1th))[0, :B].unflatten(-1, shape))
        b_new.copy_(layer.b_proj(x_1th).sigmoid()[0, :B])

    def _kda_post_and_dense_mlp(self, i: int):
        g5n = glm5.get_glm5_layer_module()
        L = self.layers[i]
        c = self.layer_caches[i]
        B = self.batch_size
        out = kda_finish(c.layer, self.kda_x[i], self.kda_core_out[i])
        if B < self.tile:
            out = F.pad(out, (0, 0, 0, 0, 0, self.tile - B))
        h = g5n.mhc_post(out, self.h_streams, self.post_a[i], self.res_a[i])
        x_f = self._run_mhc_pre(L, "ffn", h, self.post_f[i], self.res_f[i])
        x_f = L.pre_mlp_layernorm(x_f)
        out_f, bias_f = L.mlp(x_f)
        if bias_f is not None:
            out_f = out_f + bias_f
        h = g5n.mhc_post(out_f, h, self.post_f[i], self.res_f[i])
        self.h_streams.copy_(h)

    def _dsa_pre_ops(self, i: int, x: torch.Tensor):
        c = self.layer_caches[i]
        B = self.batch_size
        p_all, wv = dsa_cache.project(c.layer, x.squeeze(1), score_rows=None)
        db = self.dsa_bufs[i]
        db["q_new"].copy_(F.pad(p_all["q"][:B], (0, 64)).unsqueeze(1))
        db["kv_new"].copy_(F.pad(p_all["kv"][:B, None], (0, 64))[:, 0])
        db["iq_new"].copy_(p_all["iq"][:B, None])
        db["ik_new"].copy_(p_all["ik"][:B])
        db["w_new"].copy_(p_all["weights"][:B, None])
        db["g_new"].copy_(p_all["gates"][:B])
        db["wv"].copy_(wv)

    def _capture_body_graphs(self):
        g5n = glm5.get_glm5_layer_module()

        if self._body_captured:
            return
        hist_bak = {
            i: {n: self.layer_caches[i].hist_prev[n].clone() for n in ("q", "k", "v")}
            for i in range(len(self.layers))
            if self.is_kda[i]
        }

        def seg_0():
            L0 = self.layers[0]
            h0 = self.gpt.embedding(input_ids=self.dec_tokens, position_ids=None)
            hc = L0.hf_config.hc_mult
            h_exp = h0.unsqueeze(-2).expand(*h0.shape[:-1], hc, h0.shape[-1]).flatten(-2).contiguous()
            self.h_streams.copy_(h_exp)
            x = self._run_mhc_pre(L0, "attn", self.h_streams, self.post_a[0], self.res_a[0])
            x = L0.input_layernorm(x)
            self._kda_pre_ops(0, x)

        self._body_graphs["seg_0"] = _capture_graph(seg_0, self.body_pool, self._cap_stream)

        for i in (1, 2):
            def seg_mid(_prev=i - 1, _cur=i):
                self._kda_post_and_dense_mlp(_prev)
                Lc = self.layers[_cur]
                x = self._run_mhc_pre(Lc, "attn", self.h_streams, self.post_a[_cur], self.res_a[_cur])
                x = Lc.input_layernorm(x)
                self._kda_pre_ops(_cur, x)

            self._body_graphs[f"seg_{i}"] = _capture_graph(seg_mid, self.body_pool, self._cap_stream)

        def seg_3():
            self._kda_post_and_dense_mlp(2)
            L3 = self.layers[3]
            x = self._run_mhc_pre(L3, "attn", self.h_streams, self.post_a[3], self.res_a[3])
            x = L3.input_layernorm(x)
            self._dsa_pre_ops(3, x)

        self._body_graphs["seg_3"] = _capture_graph(seg_3, self.body_pool, self._cap_stream)

        def seg_4():
            L3 = self.layers[3]
            c3 = self.layer_caches[3]
            db = self.dsa_bufs[3]
            B = self.batch_size
            value = torch.bmm(c3._attn_out.transpose(0, 1), db["wv"].transpose(1, 2)).transpose(0, 1)
            out_b = c3.layer.o_proj(value.flatten(1))[:B]
            out = out_b if B == self.tile else F.pad(out_b, (0, 0, 0, self.tile - B))
            h = g5n.mhc_post(out.unsqueeze(1), self.h_streams, self.post_a[3], self.res_a[3])
            self.h_streams.copy_(h)
            x_f = self._run_mhc_pre(L3, "ffn", self.h_streams, self.post_f[3], self.res_f[3])
            self.moe_in.copy_(L3.pre_mlp_layernorm(x_f))

        self._body_graphs["seg_4"] = _capture_graph(seg_4, self.body_pool, self._cap_stream)

        def seg_5():
            L3 = self.layers[3]
            h = g5n.mhc_post(self.moe_out, self.h_streams, self.post_f[3], self.res_f[3])
            h = h.unflatten(-1, (L3.hf_config.hc_mult, -1)).float().mean(-2).to(h.dtype)
            h = self.gpt.decoder.final_layernorm(h)
            out_fn = get_raw_forward(self.gpt.output_layer)
            logits, _ = out_fn(h)
            self.logits_buf.copy_(logits.transpose(0, 1))

        self._body_graphs["seg_5"] = _capture_graph(seg_5, self.body_pool, self._cap_stream)

        for i, d in hist_bak.items():
            for n, t in d.items():
                self.layer_caches[i].hist_prev[n].copy_(t)

        self._body_captured = True

    def _run_kda_core_graphed(self, i: int):
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.chunk import chunk_kda_fwd

        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim
        old = (c.uniform_len if c.uniform_len is not None else c.lengths[0]) % BLOCK
        seg_len = old + 1
        commit = seg_len == BLOCK
        has_state = c.has_state[0]
        key = (i, old, has_state)

        g = self._kda_graphs.get(key)
        if g is None:
            q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
            cu_gpu = _uniform_cu(self.dev, B, seg_len)
            cu_cpu = _uniform_cu_cpu(B, seg_len)
            ci = _cached_chunk_indices(self.dev, B, seg_len)
            scale = Dh ** -0.5

            def kda_step():
                c.pend_q[:, old].copy_(q_new)
                c.pend_k[:, old].copy_(k_new)
                c.pend_v[:, old].copy_(v_new)
                c.pend_g[:, old].copy_(g_new)
                c.pend_b[:, old].copy_(b_new)
                if commit:
                    q_cat = c.pend_q.view(1, B * BLOCK, H, Dh)
                    k_cat = c.pend_k.view(1, B * BLOCK, H, Dh)
                    v_cat = c.pend_v.view(1, B * BLOCK, H, Dh)
                    g_cat = c.pend_g.view(1, B * BLOCK, H, Dh)
                    b_cat = c.pend_b.view(1, B * BLOCK, H)
                else:
                    q_cat = c.pend_q[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    k_cat = c.pend_k[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    v_cat = c.pend_v[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    g_cat = c.pend_g[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    b_cat = c.pend_b[:, :seg_len].contiguous().view(1, B * seg_len, H)
                qn, _ = l2norm_fwd(q_cat)
                kn, _ = l2norm_fwd(k_cat)
                y_cat, final_st, *_ = chunk_kda_fwd(
                    q=qn, k=kn, v=v_cat, g=g_cat, beta=b_cat,
                    scale=scale,
                    initial_state=c.state if has_state else None,
                    output_final_state=commit,
                    cu_seqlens=cu_gpu,
                    cu_seqlens_cpu=cu_cpu,
                    chunk_indices=ci,
                    chunk_size=BLOCK,
                    safe_gate=False,
                    lower_bound=layer.lower_bound,
                    use_gate_in_kernel=True,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                )
                self.kda_core_out[i][0].copy_(y_cat.view(B, seg_len, H, Dh)[:, -1])
                if commit:
                    c.state.copy_(final_st)

            st_bak = c.state.clone() if commit else None
            g = _capture_graph(kda_step, self.kda_pool, self._cap_stream)
            if st_bak is not None:
                c.state.copy_(st_bak)
            self._kda_graphs[key] = g

        g.replay()
        if commit:
            for b in range(B):
                c.has_state[b] = True
        if c.uniform_len is not None:
            c.uniform_len += 1
            c.lengths = [c.uniform_len] * B
        else:
            for b in range(B):
                c.lengths[b] += 1
        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += B

    def _run_kda_core_hetero_graphed(
        self,
        i: int,
        active_slots: list[int],
        seg_bucket: int,
        any_commit: bool,
    ):
        """Bucketed causal graphed KDA core for heterogeneous lengths (all active slots have state).

        Keyed by ``(layer_idx, seg_bucket in {16,32,48,64}, any_commit)`` so non-commit steps
        skip ``output_final_state`` and ``c.state`` masked copies, and shorter pending chunks
        avoid unnecessary full-64 token work while preserving bit-exact causal output.
        """
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.chunk import chunk_kda_fwd

        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim

        key = (i, seg_bucket, any_commit)
        g = self._kda_hetero_graphs.get(key)
        if g is None:
            q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
            cu_gpu = _uniform_cu(self.dev, B, seg_bucket)
            cu_cpu = _uniform_cu_cpu(B, seg_bucket)
            ci = _cached_chunk_indices(self.dev, B, seg_bucket)
            scale = Dh ** -0.5
            zero_out = self._kda_zero_out[i]

            def hetero_kda_step():
                c.pend_q[self._slot_arange, self._hetero_old_idx] = q_new
                c.pend_k[self._slot_arange, self._hetero_old_idx] = k_new
                c.pend_v[self._slot_arange, self._hetero_old_idx] = v_new
                c.pend_g[self._slot_arange, self._hetero_old_idx] = g_new
                c.pend_b[self._slot_arange, self._hetero_old_idx] = b_new
                if seg_bucket == BLOCK:
                    q_cat = c.pend_q.view(1, B * BLOCK, H, Dh)
                    k_cat = c.pend_k.view(1, B * BLOCK, H, Dh)
                    v_cat = c.pend_v.view(1, B * BLOCK, H, Dh)
                    g_cat = c.pend_g.view(1, B * BLOCK, H, Dh)
                    b_cat = c.pend_b.view(1, B * BLOCK, H)
                else:
                    q_cat = c.pend_q[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H, Dh)
                    k_cat = c.pend_k[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H, Dh)
                    v_cat = c.pend_v[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H, Dh)
                    g_cat = c.pend_g[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H, Dh)
                    b_cat = c.pend_b[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H)
                qn, _ = l2norm_fwd(q_cat)
                kn, _ = l2norm_fwd(k_cat)
                y_cat, final_st, *_ = chunk_kda_fwd(
                    q=qn,
                    k=kn,
                    v=v_cat,
                    g=g_cat,
                    beta=b_cat,
                    scale=scale,
                    initial_state=c.state,
                    output_final_state=any_commit,
                    cu_seqlens=cu_gpu,
                    cu_seqlens_cpu=cu_cpu,
                    chunk_indices=ci,
                    chunk_size=BLOCK,
                    safe_gate=False,
                    lower_bound=layer.lower_bound,
                    use_gate_in_kernel=True,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                )
                out_raw = y_cat.view(B, seg_bucket, H, Dh)[self._slot_arange, self._hetero_old_idx]
                self.kda_core_out[i][0].copy_(
                    torch.where(self._hetero_active_mask, out_raw, zero_out)
                )
                if any_commit:
                    c.state.copy_(torch.where(self._hetero_commit_mask, final_st, c.state))

            st_bak = c.state.clone() if any_commit else None
            pq_bak = c.pend_q.clone()
            pk_bak = c.pend_k.clone()
            pv_bak = c.pend_v.clone()
            pg_bak = c.pend_g.clone()
            pb_bak = c.pend_b.clone()
            g = _capture_graph(hetero_kda_step, self.kda_pool, self._cap_stream)
            if st_bak is not None:
                c.state.copy_(st_bak)
            c.pend_q.copy_(pq_bak)
            c.pend_k.copy_(pk_bak)
            c.pend_v.copy_(pv_bak)
            c.pend_g.copy_(pg_bak)
            c.pend_b.copy_(pb_bak)
            self._kda_hetero_graphs[key] = g

        g.replay()
        for b in active_slots:
            if (c.lengths[b] % BLOCK) + 1 == BLOCK:
                c.has_state[b] = True
            c.lengths[b] += 1
        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += len(active_slots)

    def _run_kda_core_hetero_eager(self, i: int, active_slots: list[int]):
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.chunk import chunk_kda_fwd
        from fla.ops.utils import prepare_chunk_indices

        c = self.layer_caches[i]
        layer = c.layer
        H, Dh = layer.heads, layer.head_dim
        if len(active_slots) < self.batch_size:
            self.kda_core_out[i].zero_()
        if not active_slots:
            c.stats["decode_steps"] += 1
            return

        q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
        act_idx = torch.tensor(active_slots, dtype=torch.long, device=self.dev)
        act_old = torch.tensor([c.lengths[b] % BLOCK for b in active_slots], dtype=torch.long, device=self.dev)
        c.pend_q[act_idx, act_old] = q_new[act_idx]
        c.pend_k[act_idx, act_old] = k_new[act_idx]
        c.pend_v[act_idx, act_old] = v_new[act_idx]
        c.pend_g[act_idx, act_old] = g_new[act_idx]
        c.pend_b[act_idx, act_old] = b_new[act_idx]

        groups: dict[tuple[bool, bool], list[int]] = {}
        for b in active_slots:
            old = c.lengths[b] % BLOCK
            key = (old + 1 == BLOCK, bool(c.has_state[b]))
            groups.setdefault(key, []).append(b)

        scale = Dh ** -0.5
        for (commit, grp_has_state), ids in groups.items():
            lens = [(c.lengths[b] % BLOCK) + 1 for b in ids]
            q_cat = torch.cat([c.pend_q[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            k_cat = torch.cat([c.pend_k[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            v_cat = torch.cat([c.pend_v[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            g_cat = torch.cat([c.pend_g[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            b_cat = torch.cat([c.pend_b[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            cu_list = [0]
            for l in lens:
                cu_list.append(cu_list[-1] + l)
            cu_cpu = torch.tensor(cu_list, dtype=torch.int32, device="cpu")
            cu_gpu = cu_cpu.to(self.dev)
            ci = prepare_chunk_indices(cu_gpu, BLOCK, cu_seqlens_cpu=cu_cpu)
            init_st = c.state[ids].contiguous() if grp_has_state else None
            qn, _ = l2norm_fwd(q_cat)
            kn, _ = l2norm_fwd(k_cat)
            y_cat, final_st, *_ = chunk_kda_fwd(
                q=qn,
                k=kn,
                v=v_cat,
                g=g_cat,
                beta=b_cat,
                scale=scale,
                initial_state=init_st,
                output_final_state=commit,
                cu_seqlens=cu_gpu,
                cu_seqlens_cpu=cu_cpu,
                chunk_indices=ci,
                chunk_size=BLOCK,
                safe_gate=False,
                lower_bound=layer.lower_bound,
                use_gate_in_kernel=True,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
            )
            last_idx = torch.tensor([cu_list[k + 1] - 1 for k in range(len(ids))], dtype=torch.long, device=self.dev)
            id_t = torch.tensor(ids, dtype=torch.long, device=self.dev)
            self.kda_core_out[i][0, id_t] = y_cat[0, last_idx]
            if commit:
                c.state[id_t] = final_st
                for b in ids:
                    c.has_state[b] = True
            for b in ids:
                c.lengths[b] += 1

        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += len(active_slots)

    def _prepare_hetero_kda_meta(self, active_slots: list[int]) -> tuple[int, bool]:
        """Populate shared GPU index/mask buffers via race-free pinned non-blocking H2D copies."""
        c0 = self.layer_caches[0]
        B = self.batch_size
        active_set = set(active_slots)
        old_i, old_cpu = self._hetero_old_ring.acquire()
        act_i, act_cpu = self._hetero_act_ring.acquire()
        com_i, com_cpu = self._hetero_com_ring.acquire()
        max_old = 0
        any_commit = False
        for b in range(B):
            if b in active_set:
                old_b = c0.lengths[b] % BLOCK
                old_cpu[b] = old_b
                act_cpu[b] = True
                is_com = (old_b + 1) == BLOCK
                com_cpu[b] = is_com
                if old_b > max_old:
                    max_old = old_b
                if is_com:
                    any_commit = True
            else:
                old_cpu[b] = 0
                act_cpu[b] = False
                com_cpu[b] = False
        seg_bucket = BLOCK if any_commit else min(BLOCK, ((max_old // 16) + 1) * 16)
        self._hetero_old_idx.copy_(old_cpu, non_blocking=True)
        self._hetero_old_ring.mark_copied(old_i)
        self._hetero_active_mask.view(B).copy_(act_cpu, non_blocking=True)
        self._hetero_act_ring.mark_copied(act_i)
        if any_commit:
            self._hetero_commit_mask.view(B).copy_(com_cpu, non_blocking=True)
            self._hetero_com_ring.mark_copied(com_i)
        return seg_bucket, any_commit

    def _run_kda_core(
        self,
        i: int,
        active_slots: list[int] | None,
        *,
        kda_mode: str = "eager",
        seg_bucket: int = BLOCK,
        any_commit: bool = False,
    ):
        c = self.layer_caches[i]
        if kda_mode == "uniform_mod":
            self._run_kda_core_graphed(i)
            return
        slots = list(range(self.batch_size)) if active_slots is None else active_slots
        if not slots:
            self.kda_core_out[i].zero_()
            c.stats["decode_steps"] += 1
            return
        if kda_mode == "hetero_graphed":
            self._run_kda_core_hetero_graphed(i, slots, seg_bucket, any_commit)
        else:
            self._run_kda_core_hetero_eager(i, slots)

    def _run_dsa_attend_eager(self, i: int, active_slots: list[int] | None = None):
        c = self.layer_caches[i]
        db = self.dsa_bufs[i]
        idx = c.layer.indexer
        pool_size = idx.pool_size
        topk = idx.topk
        B = self.batch_size
        L = c.uniform_len
        if L is not None and (active_slots is None or len(active_slots) == B):
            end = L + 1
            assert end <= c.max_seq_len, f"end={end} > max_seq_len={c.max_seq_len}"

            c.kv_buf[:, L, 0].copy_(db["kv_new"])
            c.ik_buf[:, L].copy_(db["ik_new"])
            c.gates_buf[:, L].copy_(db["g_new"])

            count = end // pool_size
            if end % pool_size == 0:
                g_idx = count - 1
                span = slice(g_idx * pool_size, end)
                keys = c.ik_buf[:, span]
                gates = c.gates_buf[:, span].float()
                w_p = (gates + idx.index_kpool_compress_ape.float()).softmax(1)
                c.pool_buf[:, g_idx].copy_((keys.float() * w_p).sum(1).to(keys.dtype))

            if count:
                scores = triton_indexer_scores(db["iq_new"], c.pool_buf, db["w_new"], count)[:, 0]
            else:
                scores = torch.empty((B, 0), dtype=torch.float32, device=self.dev)
            c.pos_buf.fill_(end)
            ix = select_indices_from_scores(scores, c.pos_buf, pool_size, topk)
            ob, _ = c._mla_kernel(db["q_new"], c.kv_buf, ix.unsqueeze(1).contiguous())
            c._attn_out[:B].copy_(ob[:, 0])
            c.uniform_len = end
            c.lengths = [end] * B
            c.stats["decode_steps"] += 1
            c.stats["decode_tokens"] += B
            return

        slots = list(range(B)) if active_slots is None else active_slots
        if not slots:
            c._attn_out.zero_()
            c.stats["decode_steps"] += 1
            return

        n_act = len(slots)
        max_end = max(c.lengths[b] for b in slots) + 1
        assert max_end <= c.max_seq_len, f"max_end={max_end} > max_seq_len={c.max_seq_len}"
        idx_i, idx_cpu = self._dsa_idx_ring.acquire()
        len_i, len_cpu = self._dsa_L_ring.acquire()
        for k, b in enumerate(slots):
            idx_cpu[k] = b
            len_cpu[k] = c.lengths[b]
        if n_act < B:
            self._dsa_idx_gpu[:n_act].copy_(idx_cpu[:n_act], non_blocking=True)
            self._dsa_idx_ring.mark_copied(idx_i)
            act_idx = self._dsa_idx_gpu[:n_act]
        else:
            act_idx = self._slot_arange
        self._dsa_L_gpu[:n_act].copy_(len_cpu[:n_act], non_blocking=True)
        self._dsa_L_ring.mark_copied(len_i)
        act_L = self._dsa_L_gpu[:n_act]
        c.kv_buf[act_idx, act_L, 0] = db["kv_new"][act_idx]
        c.ik_buf[act_idx, act_L] = db["ik_new"][act_idx]
        c.gates_buf[act_idx, act_L] = db["g_new"][act_idx]

        ape_f = idx.index_kpool_compress_ape.float()
        pool_updates = []
        for b in slots:
            end = c.lengths[b] + 1
            c.lengths[b] = end
            if end % pool_size == 0:
                pool_updates.append((b, end))
        for b, end in pool_updates:
            g_idx = end // pool_size - 1
            span = slice(g_idx * pool_size, end)
            keys = c.ik_buf[b, span]
            gates = c.gates_buf[b, span].float()
            w_p = (gates + ape_f).softmax(0)
            c.pool_buf[b, g_idx].copy_((keys.float() * w_p).sum(0).to(keys.dtype))

        active_set = set(slots)
        pos_i, pos_cpu = self._dsa_pos_ring.acquire()
        for b in range(B):
            pos_cpu[b] = c.lengths[b] if b in active_set else 1
        c.pos_buf.copy_(pos_cpu, non_blocking=True)
        self._dsa_pos_ring.mark_copied(pos_i)
        max_count = max_end // pool_size
        if max_count:
            scores = triton_indexer_scores(db["iq_new"], c.pool_buf, db["w_new"], max_count)[:, 0]
        else:
            scores = torch.empty((B, 0), dtype=torch.float32, device=self.dev)
        ix = select_indices_from_scores(scores, c.pos_buf, pool_size, topk)
        ob, _ = c._mla_kernel(db["q_new"], c.kv_buf, ix.unsqueeze(1).contiguous())
        if len(slots) < B:
            c._attn_out.zero_()
            c._attn_out[act_idx] = ob[act_idx, 0]
        else:
            c._attn_out[:B].copy_(ob[:, 0])
        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += len(slots)

    def _ensure_cache_buffers_for_capture(self):
        for c in self.cache.kda_layers:
            if not c._alloc_done:
                c._ensure_buffers(self.dev, self.dtype)
        for c in self.cache.dsa_layers:
            if not c._alloc_done:
                sa = c.layer
                idx = sa.indexer
                c._ensure_buffers(
                    self.dev,
                    self.dtype,
                    sa.kv_rank + 64,
                    idx.dim,
                    idx.index_kpool_compress_gate.shape[0],
                    self.max_seq_len,
                )

    def step(self, cur_toks: torch.Tensor, active_slots: list[int] | None = None) -> torch.Tensor:
        """Execute one full 4-layer graphed decode step for ``cur_toks: [B]`` -> ``logits [1, tile, V]``.

        Supports both uniform-length batches (using per-offset KDA CUDA graphs) and
        heterogeneous / partially-active continuous-batching slots (reusing all 6
        static body CUDA graphs with varlen active-slot KDA and DSA).
        """
        if not self._body_captured:
            self._ensure_cache_buffers_for_capture()
            self._capture_body_graphs()

        c0 = self.layer_caches[0]
        B = self.batch_size
        slots = list(range(B)) if active_slots is None else active_slots
        kda_mode = "eager"
        seg_bucket = BLOCK
        any_commit = False
        if len(slots) == B:
            old0 = c0.lengths[0] % BLOCK
            hs0 = c0.has_state[0]
            if all((c0.lengths[b] % BLOCK) == old0 and c0.has_state[b] == hs0 for b in range(B)):
                kda_mode = "uniform_mod"
        if kda_mode == "eager" and slots and all(c0.has_state[b] for b in slots):
            seg_bucket, any_commit = self._prepare_hetero_kda_meta(slots)
            kda_mode = "hetero_graphed"

        self.dec_tokens[0, : self.batch_size].copy_(cur_toks)
        self._body_graphs["seg_0"].replay()
        self._run_kda_core(0, active_slots, kda_mode=kda_mode, seg_bucket=seg_bucket, any_commit=any_commit)
        self._body_graphs["seg_1"].replay()
        self._run_kda_core(1, active_slots, kda_mode=kda_mode, seg_bucket=seg_bucket, any_commit=any_commit)
        self._body_graphs["seg_2"].replay()
        self._run_kda_core(2, active_slots, kda_mode=kda_mode, seg_bucket=seg_bucket, any_commit=any_commit)
        self._body_graphs["seg_3"].replay()
        self._run_dsa_attend_eager(3, active_slots)
        self._body_graphs["seg_4"].replay()

        out_m, bias_m = self.layers[3].mlp(self.moe_in)
        if bias_m is not None:
            out_m = out_m + bias_m
        self.moe_out.copy_(out_m)

        self._body_graphs["seg_5"].replay()
        return self.logits_buf

    def rollout_context(self):
        return _GraphRolloutContext(self)


class _GraphRolloutContext:
    """Context manager that attaches prefill/MoE hooks while preserving fixed-address graph buffers."""

    def __init__(self, decoder: PiecewiseGraphDecoder):
        self.decoder = decoder
        self.cache = decoder.cache

    def __enter__(self):
        assert not self.decoder.model.training
        self.cache._active_slots = None
        self.cache._active_slots_gpu = None
        self.decoder.prepare_rollout()
        for c in self.cache.kda_layers:
            c.layer.forward = c.forward
        for c in self.cache.dsa_layers:
            c.layer.forward = c.forward
        self.cache._install_moe_mask_hooks()
        return self.cache

    def __exit__(self, *exc):
        self.cache._in_decode = False
        self.cache._active_slots = None
        self.cache._active_slots_gpu = None
        for c in self.cache.kda_layers:
            c.layer.forward = c.original
            c.mode = "off"
        for c in self.cache.dsa_layers:
            c.layer.forward = c.original
            c.mode = "off"
        for td, orig_dp, orig_cp in self.cache._orig_routes:
            td.dispatch_preprocess = orig_dp
            td.combine_postprocess = orig_cp
        self.cache._orig_routes.clear()


_GRAPH_DECODER_CACHE: dict[tuple[int, int, int, int, bool | None], PiecewiseGraphDecoder] = {}


def clear_graph_decoder_cache(model=None) -> int:
    """Evict cached ``PiecewiseGraphDecoder`` instances for ``model`` (or all models when ``None``)."""
    if model is None:
        count = len(_GRAPH_DECODER_CACHE)
        _GRAPH_DECODER_CACHE.clear()
        return count
    target_id = id(model)
    stale_keys = [k for k, dec in _GRAPH_DECODER_CACHE.items() if k[0] == target_id or dec.model is model]
    for k in stale_keys:
        del _GRAPH_DECODER_CACHE[k]
    return len(stale_keys)


def get_graph_decoder(
    model,
    batch_size: int,
    tile: int = 128,
    max_seq_len: int = 4096,
    *,
    mask_dummy: bool | None = None,
) -> PiecewiseGraphDecoder:
    cap = max(4096, (max_seq_len + 1023) // 1024 * 1024)
    key = (id(model), batch_size, tile, cap, mask_dummy)
    dec = _GRAPH_DECODER_CACHE.get(key)
    if dec is None:
        dec = PiecewiseGraphDecoder(
            model, batch_size=batch_size, tile=tile, max_seq_len=cap, mask_dummy=mask_dummy
        )
        _GRAPH_DECODER_CACHE[key] = dec
    return dec
