# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Make FP32 indexer.weights_proj sequence-length invariant via fixed 128-row tiles.

``PooledIndexer.forward`` computes ``F.linear(x.float(), self.weights_proj.weight.float())``
using ``F.linear`` directly rather than calling ``self.weights_proj(x)``. Because it bypasses
``nn.Linear.forward``, ``tiled.install(model, 'attn')`` does NOT tile ``weights_proj``.

At long rollout lengths (e.g. prompt ~2K + response 512, padded length > 2560), cuBLAS FP32
GEMM can pick a different kernel/split-K between full-sequence training (e.g. M=2688) and
single-tile decode (M=128) or changing capacity (M=2176..2688). A 1-ULP shift in indexer
weights occasionally flips a near-tie top-k pool boundary in ``pooled_indexer_topk``, causing
isolated ~1e-4 to 0.04 logprob mismatches (~1 in 2048 tokens) at R=512.

Patching ``PooledIndexer.forward`` and exposing the active tile policy via ``get_active_tile()``
(consumed by ``slime_kl0.megatron.rollout.cache.dsa_cache.project``) ensures ``weights_proj`` and
``index_kpool_compress_gate`` execute identical ``[128, H]`` GEMMs across prefill, decode,
and training without upward monkey-patching into the rollout layer.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from slime_kl0.megatron.integrations import glm5

_ACTIVE_TILE: int | None = None


def get_active_tile() -> int | None:
    """Return the active indexer tiling width when installed, else ``None``."""
    return _ACTIVE_TILE


def tiled_fp32_linear(x: torch.Tensor, weight: torch.Tensor, tile: int = 128) -> torch.Tensor:
    """Compute ``F.linear(x.float(), weight.float())`` in fixed ``tile``-row chunks."""
    n = x.shape[0]
    if n <= tile:
        return F.linear(x.float(), weight.float())
    assert n % tile == 0, f"Expected row count divisible by {tile}, got {n}"
    w_f = weight.float()
    return torch.cat([F.linear(xi.float(), w_f) for xi in x.split(tile, dim=0)], dim=0)


def tiled_bf16_linear(x: torch.Tensor, weight: torch.Tensor, tile: int = 128) -> torch.Tensor:
    """Compute ``F.linear(x, weight)`` in fixed ``tile``-row chunks."""
    if x.shape[0] <= tile:
        return F.linear(x, weight)
    return torch.cat([F.linear(xi, weight) for xi in x.split(tile, dim=0)], dim=0)


def install(tile: int = 128):
    """Patch ``PooledIndexer.forward`` and activate tiled indexer projection for rollout caches.

    Returns a callable that restores ``PooledIndexer.forward`` and the previous tile state.
    """
    global _ACTIVE_TILE

    glm_attn = glm5.get_glm5_attention_module()
    PooledIndexer = glm_attn.PooledIndexer
    restorers = []

    def _uninstall():
        while restorers:
            restorers.pop()()

    try:
        if not getattr(PooledIndexer, "_weights_tiled_installed", False):

            @torch.no_grad()
            def _tiled_indexer_forward(self, x, q, packed_seq_params, cp_group):
                index_q = self.wq_b(q).view(-1, self.heads, self.dim)
                index_k = self.k_norm(self.wk(x))
                weights = tiled_fp32_linear(x, self.weights_proj.weight, tile=tile) * (self.heads * self.dim) ** -0.5
                gates = tiled_bf16_linear(x, self.index_kpool_compress_gate, tile=tile)
                cp_size = cp_group.size() if cp_group is not None else 1
                cp_rank = cp_group.rank() if cp_group is not None else 0
                if cp_size > 1:
                    pooled_inputs = glm_attn.gather_from_sequence_parallel_region(
                        torch.cat([index_k, gates], dim=-1), group=cp_group
                    )
                    index_k, gates = pooled_inputs.chunk(2, dim=-1)
                return glm_attn.pooled_indexer_topk(
                    index_q,
                    index_k,
                    weights,
                    gates,
                    self.index_kpool_compress_ape,
                    packed_seq_params.cu_seqlens_q,
                    self.topk,
                    self.pool_size,
                    query_start=cp_rank * x.shape[0],
                )

            orig_fwd = PooledIndexer.forward
            PooledIndexer._orig_forward = orig_fwd
            PooledIndexer.forward = _tiled_indexer_forward
            PooledIndexer._weights_tiled_installed = True

            def _restore_indexer():
                PooledIndexer.forward = orig_fwd
                PooledIndexer._weights_tiled_installed = False

            restorers.append(_restore_indexer)

        prev_tile = _ACTIVE_TILE
        _ACTIVE_TILE = tile

        def _restore_tile(prev=prev_tile):
            global _ACTIVE_TILE
            _ACTIVE_TILE = prev

        restorers.append(_restore_tile)
    except Exception:
        _uninstall()
        raise

    return _uninstall
