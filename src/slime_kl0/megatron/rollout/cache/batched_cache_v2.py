# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Batched Dual Cache V2 (KDA + DSA) for Shared Megatron KL0.

Key optimizations over ``batched_cache.py`` (v1), preserving strict 100% KL0 bit-exactness:
1. BatchedDsaLayerV2:
   - Pre-allocated contiguous ``[B, max_len, 1, 576]`` KV buffer, ``[B, max_len, D]`` ik/gates,
     and ``[B, max_pools, D]`` pool buffer (zero per-step reallocations or per-slot Python loops).
   - Single-launch Triton indexer score kernel (``fast_dsa.triton_indexer_scores``) + batched
     stable top-k selection.
   - Single-launch batched TileLang ``sparse_mla_fwd`` across all B slots (including heterogeneous
     lengths and partial active-slot subsets for continuous batching).
2. BatchedKdaLayerV2:
   - Pre-allocated ``[B, 4, D]`` conv buffers, ``[B, BLOCK, H, Dh]`` pending buffers, and
     ``[B, H, Dh, Dh]`` recurrent state tensor (zero per-slot clones/cats/Python loops).
   - Supports dynamic per-slot prefill/refill, ``clear_slot``, and 4-way ``(commit, has_state)``
     grouped heterogeneous decode over arbitrary ``active_slots``.
3. Optional MoE decode dummy-row masking (``MOE_MASK_DUMMY=1``):
   - Runs exact 128-row router gating, then dispatches only active rows (contiguous ``[:B]`` or
     arbitrary ``active_slots``) through EP4 All-to-All and scatters back after
     ``combine_postprocess`` so inactive/dummy rows are never communicated.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import torch
from torch.nn import functional as F

from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.integrations import glm5
from slime_kl0.megatron.kernels.fast_dsa import select_indices_from_scores, triton_indexer_scores
from slime_kl0.megatron.rollout.cache import dsa_cache
from slime_kl0.megatron.rollout.cache.kda_cache import BLOCK, core as kda_core, finish as kda_finish


@lru_cache(maxsize=None)
def _uniform_cu(device, batch_size: int, step: int) -> torch.Tensor:
    return torch.arange(0, (batch_size + 1) * step, step, dtype=torch.int32, device=device)


@lru_cache(maxsize=None)
def _uniform_cu_cpu(batch_size: int, step: int) -> torch.Tensor:
    return torch.arange(0, (batch_size + 1) * step, step, dtype=torch.int32, device="cpu")


class BatchedKdaLayerV2:
    def __init__(self, layer, tile: int = 128):
        self.layer = layer
        self.tile = tile
        self.original = layer.forward
        self.mode = "off"
        self.slot_idx = 0
        self.batch_size = 0
        self.lengths: list[int] = []
        self.uniform_len: int | None = None
        self.active_slots: list[int] | None = None
        self._alloc_done = False
        self.hist_in: dict[str, torch.Tensor] = {}
        self.hist_prev: dict[str, torch.Tensor] = {}
        self.pend_q: torch.Tensor | None = None
        self.pend_k: torch.Tensor | None = None
        self.pend_v: torch.Tensor | None = None
        self.pend_g: torch.Tensor | None = None
        self.pend_b: torch.Tensor | None = None
        self.state: torch.Tensor | None = None
        self.has_state: list[bool] = []
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def reset(self, batch_size: int):
        self.batch_size = batch_size
        self.lengths = [0] * batch_size
        self.uniform_len = None
        self.active_slots = None
        self.mode = "off"
        self.slot_idx = 0
        self._alloc_done = False
        self.hist_in.clear()
        self.hist_prev.clear()
        self.pend_q = self.pend_k = self.pend_v = self.pend_g = self.pend_b = None
        self.state = None
        self.has_state = [False] * batch_size
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def clear_slot(self, b: int):
        """Release logical state for slot ``b`` while preserving fixed-address GPU buffers."""
        self.lengths[b] = 0
        self.has_state[b] = False
        self.uniform_len = None
        if self._alloc_done:
            for name in ("q", "k", "v"):
                self.hist_prev[name][b].zero_()
            self.pend_q[b].zero_()
            self.pend_k[b].zero_()
            self.pend_v[b].zero_()
            self.pend_g[b].zero_()
            self.pend_b[b].zero_()
            self.state[b].zero_()

    def _ensure_buffers(self, dev, dtype):
        if self._alloc_done:
            return
        B = self.batch_size
        H = self.layer.heads
        Dh = self.layer.head_dim
        for name in ("q", "k", "v"):
            conv = getattr(self.layer, name + "_conv1d")
            w = conv.kernel_size[0]
            d_proj = getattr(self.layer, name + "_proj").out_features
            self.hist_in[name] = torch.zeros((B, w, d_proj), dtype=dtype, device=dev)
            self.hist_prev[name] = torch.zeros((B, w - 1, d_proj), dtype=dtype, device=dev)
        self.pend_q = torch.zeros((B, BLOCK, H, Dh), dtype=dtype, device=dev)
        self.pend_k = torch.zeros((B, BLOCK, H, Dh), dtype=dtype, device=dev)
        self.pend_v = torch.zeros((B, BLOCK, H, Dh), dtype=dtype, device=dev)
        self.pend_g = torch.zeros((B, BLOCK, H, Dh), dtype=dtype, device=dev)
        self.pend_b = torch.zeros((B, BLOCK, H), dtype=dtype, device=dev)
        self.state = torch.zeros((B, H, Dh, Dh), dtype=torch.float32, device=dev)
        self._alloc_done = True

    def _prefill_slot(self, b: int, x_1lh: torch.Tensor, live: int):
        layer = self.layer
        dev, dtype = x_1lh.device, x_1lh.dtype
        self._ensure_buffers(dev, dtype)
        shape = (layer.heads, layer.head_dim)
        qkv = []
        cu = _uniform_cu(dev, 1, live)
        for name in ("q", "k", "v"):
            raw = getattr(layer, name + "_proj")(x_1lh)[:, :live]
            conv = getattr(layer, name + "_conv1d")
            width = conv.kernel_size[0] - 1
            if live >= width:
                self.hist_prev[name][b].copy_(raw[0, -width:])
            else:
                self.hist_prev[name][b].zero_()
                if live > 0:
                    self.hist_prev[name][b, -live:].copy_(raw[0, :live])
            y, _ = conv(raw, cu_seqlens=cu)
            qkv.append(y[:, -live:].unflatten(-1, shape))
        gate = layer.f_b_proj(layer.f_a_proj(x_1lh))[:, :live].unflatten(-1, shape)
        beta = layer.b_proj(x_1lh).sigmoid()[:, :live]
        fields = (*qkv, gate, beta)

        complete = live // BLOCK * BLOCK
        ys = []
        st_b = None
        if complete:
            first = tuple(a[:, :complete].contiguous() for a in fields)
            y, st_b = kda_core(layer, first, None, commit=True)
            self.state[b].copy_(st_b[0])
            self.has_state[b] = True
            ys.append(y)
        else:
            # Always clear stale state flag when a short (<BLOCK) prompt refills a reused slot.
            self.has_state[b] = False
        rem = live - complete
        if rem > 0:
            self.pend_q[b, :rem].copy_(qkv[0][0, complete:])
            self.pend_k[b, :rem].copy_(qkv[1][0, complete:])
            self.pend_v[b, :rem].copy_(qkv[2][0, complete:])
            self.pend_g[b, :rem].copy_(gate[0, complete:])
            self.pend_b[b, :rem].copy_(beta[0, complete:])
            if rem < BLOCK:
                self.pend_q[b, rem:].zero_()
                self.pend_k[b, rem:].zero_()
                self.pend_v[b, rem:].zero_()
                self.pend_g[b, rem:].zero_()
                self.pend_b[b, rem:].zero_()
            pend_tup = tuple(a[:, complete:].contiguous() for a in fields)
            y, _ = kda_core(layer, pend_tup, st_b, commit=False)
            ys.append(y)
        else:
            self.pend_q[b].zero_()
            self.pend_k[b].zero_()
            self.pend_v[b].zero_()
            self.pend_g[b].zero_()
            self.pend_b[b].zero_()
        self.lengths[b] = live
        self.uniform_len = None
        self.stats["prefill"] += live
        out = ys[0] if len(ys) == 1 else torch.cat(ys, dim=1)
        return kda_finish(layer, x_1lh, out)

    def _enter_decode(self, active_slots: Sequence[int] | None = None):
        self.active_slots = list(active_slots) if active_slots is not None else None
        full_active = self.active_slots is None or len(self.active_slots) == self.batch_size
        if (
            full_active
            and self.lengths
            and all(l == self.lengths[0] for l in self.lengths)
            and all(hs == self.has_state[0] for hs in self.has_state)
        ):
            self.uniform_len = self.lengths[0]
        else:
            self.uniform_len = None

    def _decode_batch_uniform(self, x_1th: torch.Tensor):
        attention = glm5.get_glm5_attention_module()
        layer = self.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim
        shape = (H, Dh)
        dev = x_1th.device
        L = self.uniform_len
        assert L is not None

        cu_conv = _uniform_cu(dev, B, 4)
        qkv_new = []
        for name in ("q", "k", "v"):
            raw_b = getattr(layer, name + "_proj")(x_1th)[0, :B]
            conv = getattr(layer, name + "_conv1d")
            hi = self.hist_in[name]
            hp = self.hist_prev[name]
            hi[:, :3].copy_(hp)
            hi[:, 3].copy_(raw_b)
            hp.copy_(hi[:, 1:])
            y_flat, _ = conv(hi.view(1, B * 4, -1), cu_seqlens=cu_conv)
            qkv_new.append(y_flat.view(B, 4, -1)[:, 3].unflatten(-1, shape))

        gate_b = layer.f_b_proj(layer.f_a_proj(x_1th))[0, :B].unflatten(-1, shape)
        beta_b = layer.b_proj(x_1th).sigmoid()[0, :B]

        old = L % BLOCK
        seg_len = old + 1
        commit = seg_len == BLOCK

        self.pend_q[:, old].copy_(qkv_new[0])
        self.pend_k[:, old].copy_(qkv_new[1])
        self.pend_v[:, old].copy_(qkv_new[2])
        self.pend_g[:, old].copy_(gate_b)
        self.pend_b[:, old].copy_(beta_b)

        if commit:
            q_cat = self.pend_q.view(1, B * BLOCK, H, Dh)
            k_cat = self.pend_k.view(1, B * BLOCK, H, Dh)
            v_cat = self.pend_v.view(1, B * BLOCK, H, Dh)
            g_cat = self.pend_g.view(1, B * BLOCK, H, Dh)
            b_cat = self.pend_b.view(1, B * BLOCK, H)
        else:
            q_cat = self.pend_q[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
            k_cat = self.pend_k[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
            v_cat = self.pend_v[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
            g_cat = self.pend_g[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
            b_cat = self.pend_b[:, :seg_len].contiguous().view(1, B * seg_len, H)

        init_st = self.state if self.has_state[0] else None
        y_cat, final_st = attention.chunk_kda(
            q_cat, k_cat, v_cat,
            g=g_cat, beta=b_cat,
            A_log=layer.A_log, dt_bias=layer.dt_bias, lower_bound=layer.lower_bound,
            use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True, safe_gate=True,
            chunk_size=BLOCK,
            cu_seqlens=_uniform_cu(dev, B, seg_len),
            cu_seqlens_cpu=_uniform_cu_cpu(B, seg_len),
            initial_state=init_st, output_final_state=commit,
        )
        out_b = y_cat.view(B, seg_len, H, Dh)[:, -1]
        if commit:
            self.state.copy_(final_st)
            for b in range(B):
                self.has_state[b] = True
        self.uniform_len = L + 1
        self.lengths = [L + 1] * B
        self.stats["decode_steps"] += 1
        self.stats["decode_tokens"] += B
        return kda_finish(layer, x_1th, out_b.unsqueeze(0))

    def _decode_batch_hetero(self, x_1th: torch.Tensor):
        attention = glm5.get_glm5_attention_module()
        layer = self.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim
        shape = (H, Dh)
        dev = x_1th.device
        slots = list(range(B)) if self.active_slots is None else self.active_slots

        if not slots:
            self.stats["decode_steps"] += 1
            return torch.zeros((B, 1, x_1th.shape[-1]), dtype=x_1th.dtype, device=dev)

        cu_conv = _uniform_cu(dev, B, 4)
        qkv_new = []
        for name in ("q", "k", "v"):
            raw_b = getattr(layer, name + "_proj")(x_1th)[0, :B]
            conv = getattr(layer, name + "_conv1d")
            hi = self.hist_in[name]
            hp = self.hist_prev[name]
            hi[:, :3].copy_(hp)
            hi[:, 3].copy_(raw_b)
            hp.copy_(hi[:, 1:])
            y_flat, _ = conv(hi.view(1, B * 4, -1), cu_seqlens=cu_conv)
            qkv_new.append(y_flat.view(B, 4, -1)[:, 3].unflatten(-1, shape))

        gate_b = layer.f_b_proj(layer.f_a_proj(x_1th))[0, :B].unflatten(-1, shape)
        beta_b = layer.b_proj(x_1th).sigmoid()[0, :B]

        act_idx = torch.tensor(slots, dtype=torch.long, device=dev)
        act_old = torch.tensor([self.lengths[b] % BLOCK for b in slots], dtype=torch.long, device=dev)
        self.pend_q[act_idx, act_old] = qkv_new[0][act_idx]
        self.pend_k[act_idx, act_old] = qkv_new[1][act_idx]
        self.pend_v[act_idx, act_old] = qkv_new[2][act_idx]
        self.pend_g[act_idx, act_old] = gate_b[act_idx]
        self.pend_b[act_idx, act_old] = beta_b[act_idx]

        # Partition active slots into up to 4 groups by (commit, has_state) so short (<BLOCK)
        # and long (>=BLOCK) sequences can coexist safely inside the same batch.
        groups: dict[tuple[bool, bool], list[int]] = {}
        for b in slots:
            old = self.lengths[b] % BLOCK
            key = (old + 1 == BLOCK, bool(self.has_state[b]))
            groups.setdefault(key, []).append(b)

        out_b = torch.zeros((B, H, Dh), dtype=qkv_new[0].dtype, device=dev)

        for (commit, grp_has_state), ids in groups.items():
            lens = [(self.lengths[b] % BLOCK) + 1 for b in ids]
            q_cat = torch.cat([self.pend_q[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            k_cat = torch.cat([self.pend_k[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            v_cat = torch.cat([self.pend_v[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            g_cat = torch.cat([self.pend_g[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            b_cat = torch.cat([self.pend_b[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            cu_list = [0]
            for l in lens:
                cu_list.append(cu_list[-1] + l)
            cu_cpu = torch.tensor(cu_list, dtype=torch.int32, device="cpu")
            cu_g = cu_cpu.to(dev)
            init_st = self.state[ids].contiguous() if grp_has_state else None
            y_cat, final_st = attention.chunk_kda(
                q_cat, k_cat, v_cat, g=g_cat, beta=b_cat,
                A_log=layer.A_log, dt_bias=layer.dt_bias, lower_bound=layer.lower_bound,
                use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True, safe_gate=True,
                chunk_size=BLOCK, cu_seqlens=cu_g, cu_seqlens_cpu=cu_cpu,
                initial_state=init_st, output_final_state=commit,
            )
            last_idx = torch.tensor([cu_list[k + 1] - 1 for k in range(len(ids))], dtype=torch.long, device=dev)
            id_t = torch.tensor(ids, dtype=torch.long, device=dev)
            out_b[id_t] = y_cat[0, last_idx]
            if commit:
                self.state[id_t] = final_st
                for b in ids:
                    self.has_state[b] = True
            for b in ids:
                self.lengths[b] += 1

        self.stats["decode_steps"] += 1
        self.stats["decode_tokens"] += len(slots)
        return kda_finish(layer, x_1th, out_b.unsqueeze(0))

    def forward(self, hidden_states, packed_seq_params=None, **kw):
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states
        if self.mode == "prefill":
            end = int(packed_seq_params.cu_seqlens_q[1])
            out = self._prefill_slot(self.slot_idx, x.transpose(0, 1), end)
            return F.pad(out, (0, 0, 0, 0, 0, len(x) - end)), None
        elif self.mode == "decode":
            assert len(x) == self.tile
            if self.uniform_len is not None:
                out = self._decode_batch_uniform(x.transpose(0, 1))
            else:
                out = self._decode_batch_hetero(x.transpose(0, 1))
            if self.batch_size == self.tile:
                return out, None
            return F.pad(out, (0, 0, 0, 0, 0, self.tile - self.batch_size)), None
        return self.original(hidden_states, packed_seq_params=packed_seq_params, **kw)


class BatchedDsaLayerV2:
    def __init__(self, layer, tile: int = 128, max_seq_len: int = 4096):
        self.layer = layer
        self.tile = tile
        self.max_seq_len = max_seq_len
        self.original = layer.forward
        self.mode = "off"
        self.slot_idx = 0
        self.batch_size = 0
        self.lengths: list[int] = []
        self.uniform_len: int | None = None
        self.active_slots: list[int] | None = None
        self._alloc_done = False
        self.kv_buf: torch.Tensor | None = None
        self.ik_buf: torch.Tensor | None = None
        self.gates_buf: torch.Tensor | None = None
        self.pool_buf: torch.Tensor | None = None
        self.pos_buf: torch.Tensor | None = None
        self._attn_out: torch.Tensor | None = None
        self._mla_kernel = None
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def reset(self, batch_size: int, max_seq_len: int | None = None):
        if max_seq_len is not None:
            self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.lengths = [0] * batch_size
        self.uniform_len = None
        self.active_slots = None
        self.mode = "off"
        self.slot_idx = 0
        self._alloc_done = False
        self.kv_buf = self.ik_buf = self.gates_buf = self.pool_buf = None
        self.pos_buf = self._attn_out = None
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def clear_slot(self, b: int):
        """Release logical state for slot ``b`` while preserving fixed-address GPU buffers."""
        self.lengths[b] = 0
        self.uniform_len = None

    def _ensure_buffers(self, dev, dtype, kv_dim: int, ik_dim: int, gate_dim: int, cap: int):
        from slime_plugins.models.glm5.ops.tilelang_sparse_mla_fwd import sparse_mla_fwd

        idx = self.layer.indexer
        pool_size = idx.pool_size
        max_len = max(self.max_seq_len, cap)
        max_len = (max_len + self.tile - 1) // self.tile * self.tile
        max_pools = max_len // pool_size
        if not self._alloc_done:
            B = self.batch_size
            self.max_seq_len = max_len
            self.kv_buf = torch.empty((B, max_len, 1, kv_dim), dtype=dtype, device=dev)
            self.kv_buf[:, :1].zero_()
            self.ik_buf = torch.empty((B, max_len, ik_dim), dtype=dtype, device=dev)
            self.gates_buf = torch.empty((B, max_len, gate_dim), dtype=dtype, device=dev)
            self.pool_buf = torch.zeros((B, max_pools, ik_dim), dtype=dtype, device=dev)
            self.pos_buf = torch.ones((B,), dtype=torch.long, device=dev)
            self._attn_out = torch.zeros(
                (self.tile, self.layer.heads, self.layer.kv_rank), dtype=dtype, device=dev
            )
            width = (idx.topk + pool_size - 1 + 63) // 64 * 64
            scale = self.layer.qk_dim ** -0.5
            self._mla_kernel = sparse_mla_fwd(
                self.layer.heads, self.layer.kv_rank, 64, width, 1, scale, True
            )
            self._alloc_done = True
        elif max_len > self.max_seq_len:
            old_len = self.max_seq_len
            old_pools = old_len // pool_size
            B = self.batch_size
            self.max_seq_len = max_len
            for attr, shape in (
                ("kv_buf", (B, max_len, 1, kv_dim)),
                ("ik_buf", (B, max_len, ik_dim)),
                ("gates_buf", (B, max_len, gate_dim)),
            ):
                old_t = getattr(self, attr)
                new_t = old_t.new_empty(shape)
                new_t[:, :old_len].copy_(old_t)
                setattr(self, attr, new_t)
            new_p = self.pool_buf.new_zeros((B, max_pools, ik_dim))
            new_p[:, :old_pools].copy_(self.pool_buf)
            self.pool_buf = new_p

    def _enter_decode(self, active_slots: Sequence[int] | None = None):
        self.active_slots = list(active_slots) if active_slots is not None else None
        full_active = self.active_slots is None or len(self.active_slots) == self.batch_size
        if full_active and self.lengths and all(l == self.lengths[0] for l in self.lengths):
            self.uniform_len = self.lengths[0]
        else:
            self.uniform_len = None

    def forward(self, hidden_states, packed_seq_params=None, **kw):
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states.squeeze(1)
        idx = self.layer.indexer
        pool_size = idx.pool_size
        topk = idx.topk
        ape_f = idx.index_kpool_compress_ape.float()

        if self.mode == "prefill":
            b = self.slot_idx
            cu = packed_seq_params.cu_seqlens_q
            end = int(cu[1])
            p, wv = dsa_cache.project(self.layer, x)
            p["kv"] = F.pad(p["kv"][:, None], (0, 64))
            out, _ = dsa_cache.attend(self.layer, p, wv, cu, 0, len(x), len(x))

            cap = max(self.max_seq_len, end + self.tile) if self._alloc_done else max(len(x), end + 1536)
            self._ensure_buffers(
                x.device, p["kv"].dtype, p["kv"].shape[-1], p["ik"].shape[-1], p["gates"].shape[-1], cap
            )
            self.kv_buf[b, :end].copy_(p["kv"][:end])
            self.ik_buf[b, :end].copy_(p["ik"][:end])
            self.gates_buf[b, :end].copy_(p["gates"][:end])
            count = end // pool_size
            if count:
                keys = p["ik"][: count * pool_size].view(count, pool_size, -1)
                gates = p["gates"][: count * pool_size].float().view(count, pool_size, -1)
                w_p = (gates + ape_f).softmax(1)
                self.pool_buf[b, :count].copy_((keys.float() * w_p).sum(1).to(keys.dtype))
            self.lengths[b] = end
            self.uniform_len = None
            self.stats["prefill"] += end
            return out.unsqueeze(1), None

        elif self.mode == "decode":
            B = self.batch_size
            assert len(x) == self.tile and B <= self.tile
            slots = list(range(B)) if self.active_slots is None else self.active_slots
            if not slots:
                if self._attn_out is not None:
                    self._attn_out.zero_()
                self.stats["decode_steps"] += 1
                return torch.zeros((self.tile, 1, x.shape[-1]), dtype=x.dtype, device=x.device), None

            p_all, wv = dsa_cache.project(self.layer, x, score_rows=None)
            kv_new = F.pad(p_all["kv"][:B, None], (0, 64))
            q_new = F.pad(p_all["q"][:B], (0, 64)).unsqueeze(1).contiguous()

            if self.uniform_len is not None and len(slots) == B:
                L = self.uniform_len
                end = L + 1
                if end > self.max_seq_len:
                    self._ensure_buffers(
                        x.device, kv_new.dtype, kv_new.shape[-1],
                        p_all["ik"].shape[-1], p_all["gates"].shape[-1], end + 1024
                    )
                self.kv_buf[:, L, 0].copy_(kv_new[:, 0])
                self.ik_buf[:, L].copy_(p_all["ik"][:B])
                self.gates_buf[:, L].copy_(p_all["gates"][:B])

                count = end // pool_size
                if end % pool_size == 0:
                    g_idx = count - 1
                    span = slice(g_idx * pool_size, end)
                    keys = self.ik_buf[:, span]
                    gates = self.gates_buf[:, span].float()
                    w_p = (gates + ape_f).softmax(1)
                    self.pool_buf[:, g_idx].copy_((keys.float() * w_p).sum(1).to(keys.dtype))

                if count:
                    scores = triton_indexer_scores(
                        p_all["iq"][:B, None], self.pool_buf, p_all["weights"][:B, None], count
                    )[:, 0]
                else:
                    scores = torch.empty((B, 0), dtype=torch.float32, device=x.device)
                self.pos_buf.fill_(end)
                ix = select_indices_from_scores(scores, self.pos_buf, pool_size, topk)
                ob, _ = self._mla_kernel(q_new, self.kv_buf, ix.unsqueeze(1).contiguous())
                self._attn_out[:B].copy_(ob[:, 0])
                self.uniform_len = end
                self.lengths = [end] * B
            else:
                max_end = max(self.lengths[b] for b in slots) + 1
                if max_end > self.max_seq_len:
                    self._ensure_buffers(
                        x.device, kv_new.dtype, kv_new.shape[-1],
                        p_all["ik"].shape[-1], p_all["gates"].shape[-1], max_end + 1024
                    )
                act_idx = torch.tensor(slots, dtype=torch.long, device=x.device)
                act_L = torch.tensor([self.lengths[b] for b in slots], dtype=torch.long, device=x.device)
                self.kv_buf[act_idx, act_L, 0] = kv_new[act_idx, 0]
                self.ik_buf[act_idx, act_L] = p_all["ik"][act_idx]
                self.gates_buf[act_idx, act_L] = p_all["gates"][act_idx]

                pool_updates = []
                for b in slots:
                    end = self.lengths[b] + 1
                    self.lengths[b] = end
                    if end % pool_size == 0:
                        pool_updates.append((b, end))
                for b, end in pool_updates:
                    g_idx = end // pool_size - 1
                    span = slice(g_idx * pool_size, end)
                    keys = self.ik_buf[b, span]
                    gates = self.gates_buf[b, span].float()
                    w_p = (gates + ape_f).softmax(0)
                    self.pool_buf[b, g_idx].copy_((keys.float() * w_p).sum(0).to(keys.dtype))

                active_set = set(slots)
                pos_list = [self.lengths[b] if b in active_set else 1 for b in range(B)]
                self.pos_buf.copy_(torch.tensor(pos_list, dtype=torch.long, device=x.device))
                max_count = max_end // pool_size
                if max_count:
                    scores = triton_indexer_scores(
                        p_all["iq"][:B, None], self.pool_buf, p_all["weights"][:B, None], max_count
                    )[:, 0]
                else:
                    scores = torch.empty((B, 0), dtype=torch.float32, device=x.device)
                ix = select_indices_from_scores(scores, self.pos_buf, pool_size, topk)
                ob, _ = self._mla_kernel(q_new, self.kv_buf, ix.unsqueeze(1).contiguous())
                if len(slots) < B:
                    self._attn_out.zero_()
                    self._attn_out[act_idx] = ob[act_idx, 0]
                else:
                    self._attn_out[:B].copy_(ob[:, 0])

            value = torch.bmm(self._attn_out.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1)
            out_b = self.layer.o_proj(value.flatten(1))[:B]
            out = out_b if B == self.tile else F.pad(out_b, (0, 0, 0, self.tile - B))
            self.stats["decode_steps"] += 1
            self.stats["decode_tokens"] += len(slots)
            return out.unsqueeze(1), None

        return self.original(hidden_states, packed_seq_params=packed_seq_params, **kw)


class BatchedDualRolloutV2:
    """Context manager coordinating zero-alloc KDA + batched DSA + optional MoE dummy masking."""

    def __init__(self, model, batch_size: int, tile: int = 128, max_seq_len: int = 4096, *, mask_dummy: bool | None = None):
        assert 1 <= batch_size <= tile
        self.model = model
        self.batch_size = batch_size
        self.tile = tile
        self.max_seq_len = max_seq_len
        self.kda_layers = [BatchedKdaLayerV2(mod, tile=tile) for _, mod in glm5.iter_kda_layers(model)]
        self.dsa_layers = [
            BatchedDsaLayerV2(mod, tile=tile, max_seq_len=max_seq_len)
            for _, mod in glm5.iter_dsa_layers(model)
        ]
        self.moe_layers = [
            mod for name, mod in model.named_modules()
            if name.endswith(".mlp") and hasattr(mod, "route") and hasattr(mod, "token_dispatcher")
        ]
        self._orig_routes = []
        self._mask_dummy = parse_bool_env("MOE_MASK_DUMMY", False) if mask_dummy is None else mask_dummy
        self._in_decode = False
        self._active_slots: list[int] | None = None
        self._active_slots_gpu: torch.Tensor | None = None
        assert len(self.kda_layers) >= 1 and len(self.dsa_layers) >= 1

    def set_idle(self):
        """Bypass cache mutation during EP4 lockstep dummy forwards when a rank has no prefill work."""
        self._in_decode = False
        for c in self.kda_layers:
            c.mode = "idle"
        for c in self.dsa_layers:
            c.mode = "idle"

    def clear_slot(self, slot_idx: int):
        """Clear logical cache state for ``slot_idx`` across all KDA and DSA layers."""
        for c in self.kda_layers:
            c.clear_slot(slot_idx)
        for c in self.dsa_layers:
            c.clear_slot(slot_idx)

    def set_prefill(self, slot_idx: int):
        self._in_decode = False
        for c in self.kda_layers:
            c.mode = "prefill"
            c.slot_idx = slot_idx
        for c in self.dsa_layers:
            c.mode = "prefill"
            c.slot_idx = slot_idx

    def set_decode(self, active_slots: Sequence[int] | None = None):
        self._in_decode = True
        norm_slots = list(active_slots) if active_slots is not None else None
        if norm_slots != self._active_slots:
            self._active_slots = norm_slots
            self._active_slots_gpu = None
        for c in self.kda_layers:
            c.mode = "decode"
            c._enter_decode(norm_slots)
        for c in self.dsa_layers:
            c.mode = "decode"
            c._enter_decode(norm_slots)

    def _get_active_idx_gpu(self, device) -> torch.Tensor:
        slots = self._active_slots
        if self._active_slots_gpu is None or self._active_slots_gpu.device != device:
            idx_list = slots if slots else [0]
            self._active_slots_gpu = torch.tensor(idx_list, dtype=torch.long, device=device)
        return self._active_slots_gpu

    def _install_moe_mask_hooks(self):
        if not self._mask_dummy:
            return
        B = self.batch_size
        tile = self.tile
        for ml in self.moe_layers:
            td = ml.token_dispatcher
            orig_dp = td.dispatch_preprocess
            orig_cp = td.combine_postprocess
            self._orig_routes.append((td, orig_dp, orig_cp))

            def _sliced_dp(hidden_states, routing_map, probs, _orig=orig_dp, _self=self, _B=B):
                if not _self._in_decode:
                    return _orig(hidden_states, routing_map, probs)
                slots = _self._active_slots
                if slots is None:
                    if routing_map.shape[0] > _B:
                        return _orig(hidden_states[:_B], routing_map[:_B], probs[:_B])
                    return _orig(hidden_states, routing_map, probs)
                if len(slots) == routing_map.shape[0]:
                    return _orig(hidden_states, routing_map, probs)
                idx = _self._get_active_idx_gpu(hidden_states.device)
                return _orig(
                    hidden_states.index_select(0, idx),
                    routing_map.index_select(0, idx),
                    probs.index_select(0, idx),
                )

            def _padded_cp(hidden_states, _orig=orig_cp, _self=self, _B=B, _tile=tile):
                out = _orig(hidden_states)
                if not _self._in_decode:
                    return out
                slots = _self._active_slots
                if slots is None:
                    if out.shape[0] == _B and _B < _tile:
                        return F.pad(out, (0, 0, 0, 0, 0, _tile - _B))
                    return out
                if len(slots) == _tile:
                    return out
                full = out.new_zeros((_tile, *out.shape[1:]))
                if slots:
                    idx = _self._get_active_idx_gpu(out.device)
                    full.index_copy_(0, idx, out)
                return full

            td.dispatch_preprocess = _sliced_dp
            td.combine_postprocess = _padded_cp

    def __enter__(self):
        assert not self.model.training
        self._active_slots = None
        self._active_slots_gpu = None
        for c in self.kda_layers:
            c.reset(self.batch_size)
            c.layer.forward = c.forward
        for c in self.dsa_layers:
            c.reset(self.batch_size, self.max_seq_len)
            c.layer.forward = c.forward
        self._install_moe_mask_hooks()
        return self

    def __exit__(self, *exc):
        self._in_decode = False
        self._active_slots = None
        self._active_slots_gpu = None
        for c in self.kda_layers:
            c.layer.forward = c.original
            c.reset(0)
        for c in self.dsa_layers:
            c.layer.forward = c.original
            c.reset(0)
        for td, orig_dp, orig_cp in self._orig_routes:
            td.dispatch_preprocess = orig_dp
            td.combine_postprocess = orig_cp
        self._orig_routes.clear()
