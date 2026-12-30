# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Rollout-local KDA cache: commit FP32 state only at 64-token training chunk boundaries."""
from __future__ import annotations

from functools import lru_cache

import torch
from torch.nn import functional as F

from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.integrations import glm5

BLOCK = 64


@lru_cache(maxsize=128)
def _bounds(device, length):
    # Only immutable shape metadata is shared across layers / requests.
    return torch.tensor([0, length], dtype=torch.int32, device=device)


def boundaries(x):
    if parse_bool_env("REUSE_BOUNDS", True):
        return _bounds(x.device, x.size(1))
    return torch.tensor([0, x.size(1)], dtype=torch.int32, device=x.device)


def project(layer, x, live, history):
    """x is [1, padded, H]. Keep only real projected rows and convolution history."""
    shape = (layer.heads, layer.head_dim)
    qkv = []
    for name in ("q", "k", "v"):
        raw = getattr(layer, name + "_proj")(x)[:, :live]
        conv = getattr(layer, name + "_conv1d")
        width = conv.kernel_size[0] - 1
        if name in history:
            raw = torch.cat([history[name], raw], dim=1)
        history[name] = raw[:, -width:].clone()
        y, _ = conv(raw, cu_seqlens=boundaries(raw))
        qkv.append(y[:, -live:].unflatten(-1, shape))
    gate = layer.f_b_proj(layer.f_a_proj(x))[:, :live].unflatten(-1, shape)
    beta = layer.b_proj(x).sigmoid()[:, :live]
    return (*qkv, gate, beta)


def core(layer, fields, state=None, recurrent=False, commit=True):
    from fla.ops.kda.fused_recurrent import fused_recurrent_kda

    attention = glm5.get_glm5_attention_module()
    q, k, v, gate, beta = fields
    kw = dict(
        g=gate,
        beta=beta,
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        lower_bound=layer.lower_bound,
        use_gate_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        initial_state=state,
        output_final_state=commit,
    )
    if recurrent:
        return fused_recurrent_kda(q, k, v, **kw)
    return attention.chunk_kda(
        q, k, v, safe_gate=True, chunk_size=BLOCK, cu_seqlens=boundaries(q), **kw
    )


def finish(layer, x, y):
    gate = layer.g_b_proj(layer.g_a_proj(x)).reshape(-1, layer.head_dim)
    live = y.size(1)
    padded = F.pad(y, (0, 0, 0, 0, 0, x.size(1) - live))
    z = layer.o_norm(padded.reshape(-1, layer.head_dim), gate)
    return layer.o_proj(z.reshape(1, x.size(1), -1))[:, :live].transpose(0, 1).contiguous()


class Cache:
    def __init__(self, layer, tile=128, diagnose=False, incremental=False):
        self.layer, self.tile, self.diagnose = layer, tile, diagnose
        self.incremental = incremental
        self.original = layer.forward
        self.reset()

    def reset(self):
        self.length = 0
        self.history = {}
        self.pending = self.state = self.outputs = None
        self.stats = dict(prefill=0, decode=0, committed=0, replay_rows=0, max_rows=0, checked=0)

    def advance(self, x, live):
        layer = self.layer
        fields = project(layer, x, live, self.history)
        old = self.length % BLOCK
        if old:
            fields = tuple(torch.cat([a, b], dim=1) for a, b in zip(self.pending, fields, strict=True))
        complete = (live + old) // BLOCK * BLOCK
        ys = []
        if complete:
            first = tuple(a[:, :complete].contiguous() for a in fields)
            y, self.state = core(layer, first, self.state)
            assert self.state.dtype == torch.float32
            ys.append(y)
            self.stats["committed"] += complete // BLOCK
        self.pending = None
        if complete < live + old:
            self.pending = tuple(a[:, complete:].clone() for a in fields)
            y, _ = core(layer, self.pending, self.state, commit=False)
            ys.append(y)
        if self.length:
            self.stats["decode"] += 1
            self.stats["replay_rows"] += live + old
            self.stats["max_rows"] = max(self.stats["max_rows"], live + old)
        else:
            self.stats["prefill"] = live
        self.length += live
        out = ys[0] if len(ys) == 1 else torch.cat(ys, dim=1)
        return finish(layer, x, out[:, old:])

    def forward(self, hidden_states, packed_seq_params=None, **kw):
        assert not self.layer.training and not torch.is_grad_enabled()
        x = hidden_states
        start = self.length
        if start and self.incremental:
            assert len(x) == self.tile
            out = self.advance(x.transpose(0, 1), 1)
            return F.pad(out, (0, 0, 0, 0, 0, len(x) - 1)), None
        end = int(packed_seq_params.cu_seqlens_q[1])
        assert start == 0 or end == start + 1
        row = F.pad(x[start:end], (0, 0, 0, 0, 0, self.tile - 1)) if start else x
        out = self.advance(row.transpose(0, 1), end - start)
        if self.incremental:
            return F.pad(out, (0, 0, 0, 0, 0, len(x) - end)), None
        if self.outputs is None or len(self.outputs) < len(x):
            buf = torch.zeros_like(x)
            if start:
                buf[:start].copy_(self.outputs[:start])
            self.outputs = buf
        self.outputs[start:end].copy_(out)
        if self.diagnose:
            ref = self.original(hidden_states, packed_seq_params=packed_seq_params, **kw)[0]
            if not torch.equal(self.outputs[:end].view(torch.uint8), ref[:end].view(torch.uint8)):
                raise AssertionError(("KDA divergence", end, start))
            self.stats["checked"] += 1
        return self.outputs, None


class KdaRollout:
    def __init__(self, model, tile=128, diagnose=False, incremental=False):
        self.layers = {k: Cache(mod, tile, diagnose, incremental) for k, mod in glm5.iter_kda_layers(model)}
        assert len(self.layers) >= 1, f"Expected >=1 KimiDeltaAttention layer, got {len(self.layers)}"

    def __enter__(self):
        for c in self.layers.values():
            assert not c.layer.training
            c.layer.forward = c.forward
        return self

    def __exit__(self, *exc):
        self.report = {}
        for k, c in self.layers.items():
            c.layer.forward = c.original
            self.report[k] = c.stats.copy()
            c.reset()
            assert (
                c.layer.forward == c.original
                and c.state is c.pending is c.outputs is None
                and not c.history
            )
