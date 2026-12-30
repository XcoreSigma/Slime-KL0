# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Decode with only one live input and aligned dummy rows, using absolute DSA indices."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from slime_kl0.megatron.integrations import glm5
from slime_kl0.megatron.rollout.cache import dsa_cache
from slime_kl0.megatron.rollout.cache.dsa_cache import LayerCache, RolloutCache
from slime_kl0.megatron.rollout.cache.dsa_pools import select


class CompactLayer(LayerCache):
    def forward(self, hidden_states, packed_seq_params=None, **kw):
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states.squeeze(1)
        cu = packed_seq_params.cu_seqlens_q
        start = self.length
        if not start:
            end = int(cu[1])
            p, wv = dsa_cache.project(self.layer, x)
            p["kv"] = F.pad(p["kv"][:, None], (0, 64))
            out, _ = dsa_cache.attend(self.layer, p, wv, cu, 0, len(x), len(x))
            for key in ("kv", "ik", "gates"):
                self.append(key, p[key][:end], end, len(x))
            self.record.update(prefill=end, q_rows=len(x))
        else:
            assert len(x) == self.tile
            end = start + 1
            capacity = (end + self.tile - 1) // self.tile * self.tile
            p, wv = dsa_cache.project(self.layer, x, score_rows=capacity)
            p["kv"] = F.pad(p["kv"][:1, None], (0, 64))
            for key in ("kv", "ik", "gates"):
                p[key] = self.append(key, p[key][:1], end, capacity)
            ix = select(self, p, end, capacity)
            last, _ = dsa_cache.attend(self.layer, p, wv, None, start, 1, self.tile, indices=ix)
            out = F.pad(last, (0, 0, 0, len(x) - 1))
            self.record["decode"] += 1
            self.record["kv_hits"] += start
            self.record["q_rows"] += 1
        self.length = end
        return out.unsqueeze(1), None


class CompactDSA(RolloutCache):
    def __init__(self, model, tile=128, diagnose=False):
        assert not diagnose and tile == 128
        self.model = model
        self.layers = {k: CompactLayer(m, tile, False) for k, m in glm5.iter_dsa_layers(model)}
        assert len(self.layers) >= 1, f"Expected >=1 NopeDSAttention layer, got {len(self.layers)}"
