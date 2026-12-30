# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Batched dual cache (KDA + DSA) for concurrent multi-sequence decode on Shared Megatron KL0.

Packs up to ``tile`` (128) concurrent sequences into a single 128-row decode tile so
all dense/MoE/attention/output_layer GEMMs and EP all-to-all communications are
amortized across ``B`` live sequences per rank.
"""
from __future__ import annotations

from functools import lru_cache

import torch
from torch.nn import functional as F

from slime_kl0.megatron.integrations import glm5
from slime_kl0.megatron.rollout.cache import dsa_cache
from slime_kl0.megatron.rollout.cache.dsa_pools import select as dsa_select
from slime_kl0.megatron.rollout.cache.kda_cache import BLOCK, core as kda_core, finish as kda_finish


@lru_cache(maxsize=64)
def _uniform_cu(device, batch_size: int, step: int):
    return torch.arange(0, (batch_size + 1) * step, step, dtype=torch.int32, device=device)


class _KdaSlot:
    __slots__ = ("length", "history", "pending", "state")

    def __init__(self):
        self.length = 0
        self.history: dict[str, torch.Tensor] = {}
        self.pending = None
        self.state = None


class BatchedKdaLayer:
    def __init__(self, layer, tile: int = 128):
        self.layer = layer
        self.tile = tile
        self.original = layer.forward
        self.mode = "off"  # "prefill" | "decode" | "off"
        self.slot_idx = 0
        self.slots: list[_KdaSlot] = []
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def reset(self, batch_size: int):
        self.slots = [_KdaSlot() for _ in range(batch_size)]
        self.mode = "off"
        self.slot_idx = 0
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def _prefill_slot(self, slot: _KdaSlot, x_1lh: torch.Tensor, live: int):
        layer = self.layer
        shape = (layer.heads, layer.head_dim)
        qkv = []
        cu = torch.tensor([0, live], dtype=torch.int32, device=x_1lh.device)
        for name in ("q", "k", "v"):
            raw = getattr(layer, name + "_proj")(x_1lh)[:, :live]
            conv = getattr(layer, name + "_conv1d")
            width = conv.kernel_size[0] - 1
            slot.history[name] = raw[:, -width:].clone()
            y, _ = conv(raw, cu_seqlens=cu)
            qkv.append(y[:, -live:].unflatten(-1, shape))
        gate = layer.f_b_proj(layer.f_a_proj(x_1lh))[:, :live].unflatten(-1, shape)
        beta = layer.b_proj(x_1lh).sigmoid()[:, :live]
        fields = (*qkv, gate, beta)

        complete = live // BLOCK * BLOCK
        ys = []
        if complete:
            first = tuple(a[:, :complete].contiguous() for a in fields)
            y, slot.state = kda_core(layer, first, None, commit=True)
            ys.append(y)
        slot.pending = None
        if complete < live:
            slot.pending = tuple(a[:, complete:].clone() for a in fields)
            y, _ = kda_core(layer, slot.pending, slot.state, commit=False)
            ys.append(y)
        slot.length = live
        self.stats["prefill"] += live
        out = ys[0] if len(ys) == 1 else torch.cat(ys, dim=1)
        return kda_finish(layer, x_1lh, out)

    def _decode_batch(self, x_1th: torch.Tensor):
        attention = glm5.get_glm5_attention_module()
        layer = self.layer
        B = len(self.slots)
        shape = (layer.heads, layer.head_dim)
        dev = x_1th.device

        # Shared projections over the single [1, tile, H] tensor!
        qkv_new = []
        for name in ("q", "k", "v"):
            raw_b = getattr(layer, name + "_proj")(x_1th)[0, :B]  # [B, D]
            conv = getattr(layer, name + "_conv1d")
            width = conv.kernel_size[0] - 1  # 3
            hist = torch.cat([s.history[name] for s in self.slots], dim=0)  # [B, 3, D]
            cat = torch.cat([hist, raw_b.unsqueeze(1)], dim=1)  # [B, 4, D]
            for b, s in enumerate(self.slots):
                s.history[name] = cat[b : b + 1, -width:].clone()
            # Run conv1d across all B sequences in one packed kernel launch!
            flat = cat.reshape(1, B * (width + 1), -1).contiguous()
            cu_conv = _uniform_cu(dev, B, width + 1)
            y_flat, _ = conv(flat, cu_seqlens=cu_conv)
            # Take the last row of each (width+1)-row segment -> [B, D]
            y_last = y_flat.view(B, width + 1, -1)[:, -1]
            qkv_new.append(y_last.unflatten(-1, shape))  # [B, H, Dh]

        gate_b = layer.f_b_proj(layer.f_a_proj(x_1th))[0, :B].unflatten(-1, shape)  # [B, H, Dh]
        beta_b = layer.b_proj(x_1th).sigmoid()[0, :B]  # [B, H]

        # Build per-sequence pending + new token segments and group by commit vs non-commit.
        commit_ids = []
        pend_ids = []
        for b, s in enumerate(self.slots):
            if (s.length % BLOCK) + 1 == BLOCK:
                commit_ids.append(b)
            else:
                pend_ids.append(b)

        out_b = torch.empty((B, layer.heads, layer.head_dim), dtype=qkv_new[0].dtype, device=dev)

        def _run_group(ids: list[int], commit: bool):
            if not ids:
                return
            qs, ks, vs, gs, bs = [], [], [], [], []
            lens = []
            has_state = self.slots[ids[0]].state is not None
            states = []
            for b in ids:
                s = self.slots[b]
                old = s.length % BLOCK
                new_f = (
                    qkv_new[0][b : b + 1].unsqueeze(0),
                    qkv_new[1][b : b + 1].unsqueeze(0),
                    qkv_new[2][b : b + 1].unsqueeze(0),
                    gate_b[b : b + 1].unsqueeze(0),
                    beta_b[b : b + 1].unsqueeze(0),
                )
                if old:
                    seg = tuple(torch.cat([a, c], dim=1) for a, c in zip(s.pending, new_f, strict=True))
                else:
                    seg = new_f
                if not commit:
                    s.pending = tuple(t.clone() for t in seg)
                else:
                    s.pending = None
                qs.append(seg[0])
                ks.append(seg[1])
                vs.append(seg[2])
                gs.append(seg[3])
                bs.append(seg[4])
                lens.append(old + 1)
                if s.state is not None:
                    states.append(s.state)
                elif has_state:
                    raise RuntimeError("Mixed state/None across slots")

            q_cat = torch.cat(qs, dim=1).contiguous()
            k_cat = torch.cat(ks, dim=1).contiguous()
            v_cat = torch.cat(vs, dim=1).contiguous()
            g_cat = torch.cat(gs, dim=1).contiguous()
            b_cat = torch.cat(bs, dim=1).contiguous()
            cu_list = [0]
            for l in lens:
                cu_list.append(cu_list[-1] + l)
            cu_g = torch.tensor(cu_list, dtype=torch.int32, device=dev)
            init_st = torch.cat(states, dim=0) if states else None

            y_cat, final_st = attention.chunk_kda(
                q_cat,
                k_cat,
                v_cat,
                g=g_cat,
                beta=b_cat,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                lower_bound=layer.lower_bound,
                use_gate_in_kernel=True,
                use_qk_l2norm_in_kernel=True,
                safe_gate=True,
                chunk_size=BLOCK,
                cu_seqlens=cu_g,
                initial_state=init_st,
                output_final_state=commit,
            )
            for idx, b in enumerate(ids):
                end_pos = cu_list[idx + 1]
                out_b[b] = y_cat[0, end_pos - 1]
                self.slots[b].length += 1
                if commit:
                    self.slots[b].state = final_st[idx : idx + 1].clone()

        _run_group(commit_ids, commit=True)
        _run_group(pend_ids, commit=False)

        self.stats["decode_steps"] += 1
        self.stats["decode_tokens"] += B
        return kda_finish(layer, x_1th, out_b.unsqueeze(0))  # [B, 1, H]

    def forward(self, hidden_states, packed_seq_params=None, **kw):
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states
        if self.mode == "prefill":
            end = int(packed_seq_params.cu_seqlens_q[1])
            out = self._prefill_slot(self.slots[self.slot_idx], x.transpose(0, 1), end)
            return F.pad(out, (0, 0, 0, 0, 0, len(x) - end)), None
        elif self.mode == "decode":
            assert len(x) == self.tile
            out = self._decode_batch(x.transpose(0, 1))
            return F.pad(out, (0, 0, 0, 0, 0, len(x) - len(self.slots))), None
        return self.original(hidden_states, packed_seq_params=packed_seq_params, **kw)


class _DsaSlot:
    def __init__(self, layer):
        self.layer = layer
        self.length = 0
        self.data: dict[str, torch.Tensor] = {}
        self.record: dict = {}

    def append(self, key: str, rows: torch.Tensor, end: int, capacity: int) -> torch.Tensor:
        if key not in self.data or self.data[key].shape[0] < capacity:
            new_cap = max(capacity, self.data[key].shape[0] * 2 if key in self.data else capacity)
            buf = rows.new_empty((new_cap, *rows.shape[1:]))
            if self.length:
                buf[: self.length].copy_(self.data[key][: self.length])
            self.data[key] = buf
        self.data[key][self.length : end].copy_(rows)
        return self.data[key][:end]


class BatchedDsaLayer:
    def __init__(self, layer, tile: int = 128):
        self.layer = layer
        self.tile = tile
        self.original = layer.forward
        self.mode = "off"
        self.slot_idx = 0
        self.slots: list[_DsaSlot] = []
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def reset(self, batch_size: int):
        self.slots = [_DsaSlot(self.layer) for _ in range(batch_size)]
        self.mode = "off"
        self.slot_idx = 0
        self.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)

    def forward(self, hidden_states, packed_seq_params=None, **kw):
        attention = glm5.get_glm5_attention_module()
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states.squeeze(1)
        if self.mode == "prefill":
            slot = self.slots[self.slot_idx]
            cu = packed_seq_params.cu_seqlens_q
            end = int(cu[1])
            p, wv = dsa_cache.project(self.layer, x)
            p["kv"] = F.pad(p["kv"][:, None], (0, 64))
            out, _ = dsa_cache.attend(self.layer, p, wv, cu, 0, len(x), len(x))
            cap = max(len(x), end + 1024)
            for key in ("kv", "ik", "gates"):
                slot.append(key, p[key][:end], end, cap)
            slot.length = end
            self.stats["prefill"] += end
            return out.unsqueeze(1), None

        elif self.mode == "decode":
            B = len(self.slots)
            assert len(x) == self.tile and B <= self.tile
            p_all, wv = dsa_cache.project(self.layer, x, score_rows=None)
            kv_all = F.pad(p_all["kv"][:B, None], (0, 64))
            q_all = F.pad(p_all["q"][:B], (0, 64))
            scale = self.layer.qk_dim ** -0.5

            attn_out = torch.zeros(
                (self.tile, self.layer.heads, self.layer.kv_rank),
                dtype=p_all["q"].dtype,
                device=x.device,
            )
            for b, slot in enumerate(self.slots):
                end = slot.length + 1
                capacity = (end + self.tile - 1) // self.tile * self.tile
                pb = dict(
                    iq=p_all["iq"][b : b + 1],
                    weights=p_all["weights"][b : b + 1],
                    kv=slot.append("kv", kv_all[b : b + 1], end, capacity),
                    ik=slot.append("ik", p_all["ik"][b : b + 1], end, capacity),
                    gates=slot.append("gates", p_all["gates"][b : b + 1], end, capacity),
                )
                ix = dsa_select(slot, pb, end, capacity)
                ob, _ = attention.SparseMLA.apply(q_all[b : b + 1], pb["kv"], ix, scale)
                attn_out[b] = ob[0]
                slot.length = end

            value = torch.bmm(attn_out.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1)
            out_b = self.layer.o_proj(value.flatten(1))[:B]
            out = F.pad(out_b, (0, 0, 0, self.tile - B))
            self.stats["decode_steps"] += 1
            self.stats["decode_tokens"] += B
            return out.unsqueeze(1), None

        return self.original(hidden_states, packed_seq_params=packed_seq_params, **kw)


class BatchedDualRollout:
    """Context manager coordinating batched KDA + DSA decode caches across all layers."""

    def __init__(self, model, batch_size: int, tile: int = 128):
        assert 1 <= batch_size <= tile
        self.model = model
        self.batch_size = batch_size
        self.tile = tile
        self.kda_layers = [BatchedKdaLayer(mod, tile=tile) for _, mod in glm5.iter_kda_layers(model)]
        self.dsa_layers = [BatchedDsaLayer(mod, tile=tile) for _, mod in glm5.iter_dsa_layers(model)]
        assert len(self.kda_layers) >= 1 and len(self.dsa_layers) >= 1

    def set_prefill(self, slot_idx: int):
        for c in self.kda_layers:
            c.mode = "prefill"
            c.slot_idx = slot_idx
        for c in self.dsa_layers:
            c.mode = "prefill"
            c.slot_idx = slot_idx

    def set_decode(self):
        for c in self.kda_layers:
            c.mode = "decode"
        for c in self.dsa_layers:
            c.mode = "decode"

    def __enter__(self):
        assert not self.model.training
        for c in self.kda_layers:
            c.reset(self.batch_size)
            c.layer.forward = c.forward
        for c in self.dsa_layers:
            c.reset(self.batch_size)
            c.layer.forward = c.forward
        return self

    def __exit__(self, *exc):
        for c in self.kda_layers:
            c.layer.forward = c.original
            c.slots.clear()
        for c in self.dsa_layers:
            c.layer.forward = c.original
            c.slots.clear()
