# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Single-sequence DSA KV cache for the TP1/CP1 GLM-5.3-Flash sampler.

Only the newly generated token goes through SparseMLA during decode. Padded rows
never enter the KV cache. Scoped to one eval rollout without altering the trainer.
"""
from __future__ import annotations

import os

import torch
from torch.nn import functional as F

from slime_kl0.megatron.audit.kl0 import bits_diff
from slime_kl0.megatron.determinism import indexer_tiles
from slime_kl0.megatron.integrations import glm5


def pooled_indexer_topk(*args, **kwargs):
    """Dynamically delegate to the currently active GLM-5 ``pooled_indexer_topk``."""
    return glm5.get_pooled_indexer_topk()(*args, **kwargs)


def project(layer, x, *, kv_rows=None, score_rows=None):
    """x is a prefill or one real row with optional zero rows for GEMM alignment."""
    idx = layer.indexer
    latent = layer.q_a_layernorm(layer.q_a_proj(x))
    q = layer.q_b_proj(latent).view(-1, layer.heads, layer.qk_dim)
    # Only the new token contains data. Align kernel shapes with full prefill.
    kv_input = x if kv_rows is None else x[:kv_rows]
    kv = layer.kv_a_layernorm(layer.kv_a_proj_with_mqa(kv_input))
    wk, wv = layer.kv_b_proj.weight.view(
        layer.heads, layer.qk_dim + layer.v_dim, layer.kv_rank
    ).split((layer.qk_dim, layer.v_dim), dim=1)
    q = torch.bmm(q.transpose(0, 1), wk).transpose(0, 1)
    iq = idx.wq_b(latent).view(-1, idx.heads, idx.dim)
    ik = idx.k_norm(idx.wk(kv_input))
    active_tile = indexer_tiles.get_active_tile()
    if active_tile is not None:
        weights = indexer_tiles.tiled_fp32_linear(x, idx.weights_proj.weight, tile=active_tile) * (
            idx.heads * idx.dim
        ) ** -0.5
        gates = indexer_tiles.tiled_bf16_linear(kv_input, idx.index_kpool_compress_gate, tile=active_tile)
    else:
        sx = x if score_rows is None else F.pad(x[:1], (0, 0, 0, score_rows - 1))
        weights = F.linear(sx.float(), idx.weights_proj.weight.float()) * (idx.heads * idx.dim) ** -0.5
        gates = F.linear(kv_input, idx.index_kpool_compress_gate)
    return dict(q=q, kv=kv, iq=iq, ik=ik, weights=weights, gates=gates), wv


def attend(layer, p, wv, boundaries, start, live, pad_to, indices=None):
    attention = glm5.get_glm5_attention_module()
    idx = layer.indexer
    if indices is None:
        indices = pooled_indexer_topk(
            p["iq"][:live],
            p["ik"],
            p["weights"][:live],
            p["gates"],
            idx.index_kpool_compress_ape,
            boundaries,
            idx.topk,
            idx.pool_size,
            query_start=start,
        )
    out, _ = attention.SparseMLA.apply(
        F.pad(p["q"][:live], (0, 64)), p["kv"], indices, layer.qk_dim ** -0.5
    )
    if pad_to > live:
        out = F.pad(out, (0, 0, 0, 0, 0, pad_to - live))
    value = torch.bmm(out.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1)
    return layer.o_proj(value.flatten(1))[:live], indices


class LayerCache:
    def __init__(self, layer, tile, diagnose):
        self.layer, self.tile, self.diagnose = layer, tile, diagnose
        self.kv_rows = int(os.environ.get("KV_ROWS", tile))
        assert 1 <= self.kv_rows <= tile
        self.original = layer.forward
        assert layer.cp_group is None or layer.cp_group.size() == 1
        self.reset()

    def reset(self):
        self.length = 0
        self.data = {}
        self.record = dict(kv_rows=self.kv_rows, prefill=0, decode=0, kv_hits=0, q_rows=0, diagnostics=[])

    def append(self, key, rows, end, capacity):
        if key not in self.data or self.data[key].shape[0] < capacity:
            buf = rows.new_empty((capacity, *rows.shape[1:]))
            if self.length:
                buf[: self.length].copy_(self.data[key][: self.length])
            self.data[key] = buf
        self.data[key][self.length : end].copy_(rows)
        return self.data[key][:end]

    def forward(self, hidden_states, packed_seq_params=None, **kw):
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states.squeeze(1)
        cu = packed_seq_params.cu_seqlens_q
        end = int(cu[1])
        assert x.ndim == 2 and len(cu) in (2, 3) and end > 0
        start = self.length
        r = self.record
        if not start:
            p, wv = project(self.layer, x)
            p["kv"] = F.pad(p["kv"][:, None], (0, 64))
            out, prefill_ix = attend(self.layer, p, wv, cu, 0, len(x), len(x))
            for key in ("kv", "ik", "gates"):
                self.append(key, p[key][:end], end, len(x))
            self.append("outputs", out[:end], end, len(x))
            r["prefill"] = end
            r["q_rows"] = len(x)
            if self.diagnose:
                self._ix = prefill_ix[:end].clone()
                assert bits_diff(out, self.original(hidden_states, packed_seq_params, **kw)[0][:, 0]) == 0
        else:
            assert end == start + 1, (end, start)
            tile = self.tile
            row = F.pad(x[start:end], (0, 0, 0, tile - 1))
            p, wv = project(self.layer, row, kv_rows=self.kv_rows, score_rows=len(x))
            assert len(p["kv"]) == len(p["ik"]) == len(p["gates"]) == self.kv_rows
            p["kv"] = F.pad(p["kv"][:1, None], (0, 64))
            for key in ("kv", "ik", "gates"):
                p[key] = self.append(key, p[key][:1], end, len(x))
            last, indices = attend(self.layer, p, wv, cu[:2], start, 1, tile)
            valid = self.append("outputs", last, end, len(x))
            out = F.pad(valid, (0, 0, 0, len(x) - end))
            r["decode"] += 1
            r["kv_hits"] += start
            r["q_rows"] += 1
            if self.diagnose:
                self.diagnostic(x, p, cu, end, valid, indices)
        self.length = end
        return out.unsqueeze(1), None

    def diagnostic(self, x, p, cu, end, valid, indices):
        """Shadow computation only for probes. Never used to form sampler output."""
        full, wv = project(self.layer, x)
        full["kv"] = F.pad(full["kv"][:, None], (0, 64))
        y, ix = attend(self.layer, full, wv, cu, 0, len(x), len(x))
        row = {k: bits_diff(p[k][:end], full[k][:end]) for k in ("kv", "ik", "gates")}
        for k in ("q", "iq", "weights"):
            row[k] = bits_diff(p[k][:1], full[k][end - 1 : end])
        row["indices"] = bits_diff(indices, ix[end - 1 : end])
        row["out"] = bits_diff(valid, y[:end])
        with torch.no_grad():
            raw = self.layer.kv_a_proj_with_mqa(x[end - 1 : end])
            native = self.layer.kv_a_layernorm(raw)
            row["kv_1row"] = bits_diff(native, full["kv"][end - 1 : end, 0, :-64])
            row["kv_1row_raw"] = bits_diff(raw, self.layer.kv_a_proj_with_mqa(x)[end - 1 : end])
        if row["out"]:
            row["out_new"] = bits_diff(valid[-1:], y[end - 1 : end])
            row["first_row"] = int(
                (valid.contiguous().view(torch.uint8) != y[:end].contiguous().view(torch.uint8))
                .any(-1)
                .nonzero()[0]
            )
        if self.length > 0:
            row["past_ix"] = bits_diff(self._ix, ix[: end - 1])
        self._ix = ix[:end].clone()
        self.record["diagnostics"].append(row)


class RolloutCache:
    def __init__(self, model, tile=1, diagnose=False):
        self.model = model
        self.layers = {k: LayerCache(m, tile, diagnose) for k, m in glm5.iter_dsa_layers(model)}
        assert len(self.layers) >= 1 and tile > 0, f"Expected >=1 NopeDSAttention layer, got {len(self.layers)}"

    def __enter__(self):
        assert not self.model.training
        for c in self.layers.values():
            c.reset()
            c.layer.forward = c.forward
        return self

    def __exit__(self, *exc):
        for c in self.layers.values():
            c.layer.forward = c.original
            c.data.clear()
            c._ix = None

    def summary(self, prompt, n):
        hits = (n - 1) * prompt + (n - 1) * (n - 2) // 2
        for c in self.layers.values():
            assert c.record["prefill"] == prompt and c.record["decode"] == n - 1
            assert c.record["kv_hits"] == hits and c.length == prompt + n - 1
            assert not c.data and c.layer.forward == c.original
        return {k: c.record for k, c in self.layers.items()}
