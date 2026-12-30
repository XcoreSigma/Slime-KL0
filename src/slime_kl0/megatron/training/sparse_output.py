# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""P1: Sparse response-tile output_layer for bit-exact KL0 training acceleration.

During training (CP=1), only 128-row tiles overlapping response logit positions
``[offset + total_len - resp_len - 1, offset + total_len - 1)`` receive non-zero
upstream gradients. Skipping inactive tiles in ``output_layer`` forward and
backward yields bit-exact logits, gradients, and Adam updates while cutting
``output_layer`` compute and ``[T, V]`` logits VRAM by up to 17x on 2K+16.
"""
from __future__ import annotations

from typing import Any

from slime_kl0.megatron.determinism.tiled import get_raw_forward
from slime_kl0.megatron.integrations.megatron import get_cp_world_size
from slime_kl0.megatron.integrations.slime import get_slime_model_module

try:
    import torch
except ImportError:
    torch = None

_TILE: int = 128
_PENDING_LAYOUT: dict[str, Any] | None = None
_ACTIVE_LAYOUT: dict[str, Any] | None = None
_ORIG_GET_BATCH = None
_STATS: dict[str, int] = {
    "sparse_calls": 0,
    "dense_calls": 0,
    "tiles_executed": 0,
    "tiles_total": 0,
}


def compute_layout(
    total_lengths: list[int],
    response_lengths: list[int],
    tile: int = 128,
) -> dict[str, Any] | None:
    """Build compact active-tile metadata from packed batch sequence lengths."""
    if not total_lengths or not response_lengths:
        return None
    active: set[int] = set()
    offset = 0
    for total_len, resp_len in zip(total_lengths, response_lengths, strict=True):
        if resp_len > 0:
            start = offset + total_len - resp_len - 1
            end = offset + total_len - 1
            if start < 0 or end <= start:
                return None
            for t in range(start // tile, (end - 1) // tile + 1):
                active.add(t)
        offset += total_len
    if not active:
        return None
    active_tiles = sorted(active)
    return {
        "tile": tile,
        "active_tiles": active_tiles,
        "tile_to_pos": {t: idx for idx, t in enumerate(active_tiles)},
        "compact_rows": len(active_tiles) * tile,
    }


def get_active_layout(rows: int | None = None) -> dict[str, Any] | None:
    """Return the active compact layout if it matches ``rows`` (when given)."""
    layout = _ACTIVE_LAYOUT
    if layout is None:
        return None
    if rows is not None and layout["compact_rows"] != rows:
        return None
    return layout


def clear_state() -> None:
    global _PENDING_LAYOUT, _ACTIVE_LAYOUT
    _PENDING_LAYOUT = None
    _ACTIVE_LAYOUT = None


def get_stats() -> dict[str, int]:
    return dict(_STATS)


def reset_stats() -> None:
    for k in _STATS:
        _STATS[k] = 0


def _arm_from_batch(batch: dict[str, Any], tile: int) -> None:
    global _PENDING_LAYOUT, _ACTIVE_LAYOUT
    _PENDING_LAYOUT = None
    _ACTIVE_LAYOUT = None
    try:
        if get_cp_world_size() != 1:
            return
    except Exception:
        pass
    totals = batch.get("total_lengths")
    resps = batch.get("response_lengths")
    if totals is not None and resps is not None:
        _PENDING_LAYOUT = compute_layout(totals, resps, tile=tile)


def uninstall(model, *, unhook_get_batch: bool = True) -> int:
    """Restore ``output_layer.forward`` and ``slime.backends.megatron_utils.model.get_batch``."""
    global _ORIG_GET_BATCH
    restored = 0
    if unhook_get_batch and _ORIG_GET_BATCH is not None:
        sm = get_slime_model_module()
        sm.get_batch = _ORIG_GET_BATCH
        _ORIG_GET_BATCH = None
        restored += 1

    if model is not None:
        for name, mod in model.named_modules():
            if not name.endswith(".output_layer"):
                continue
            raw_fn = getattr(mod, "_slime_kl0_raw_forward", None)
            if raw_fn is not None:
                mod.forward = raw_fn
                delattr(mod, "_slime_kl0_raw_forward")
                restored += 1

    clear_state()
    return restored


def install(model, *, tile: int = 128, hook_get_batch: bool = True):
    """Install sparse active-tile forward on ``output_layer`` and hook ``get_batch``."""
    global _TILE, _ORIG_GET_BATCH

    # Validate target modules BEFORE mutating any global hook or module state.
    output_layers = [mod for name, mod in model.named_modules() if name.endswith(".output_layer")]
    assert len(output_layers) >= 1, "No output_layer module found on model"

    sm = get_slime_model_module() if hook_get_batch else None

    _TILE = tile
    clear_state()

    for mod in output_layers:
        # Recover raw unwrapped forward if tiled.split_forward was installed first.
        raw_forward = get_raw_forward(mod)
        mod._slime_kl0_raw_forward = raw_forward

        def _make_forward(module, raw_fn):
            def sparse_tiled(x, *args, **kwargs):
                global _ACTIVE_LAYOUT
                dim = 0 if x.size(0) > 1 else 1
                seq_len = x.size(dim)
                layout = _PENDING_LAYOUT
                if (
                    module.training
                    and torch.is_grad_enabled()
                    and layout is not None
                    and seq_len > tile
                    and seq_len % tile == 0
                ):
                    num_tiles = seq_len // tile
                    active_tiles = layout["active_tiles"]
                    if active_tiles[-1] < num_tiles:
                        chunks = [
                            raw_fn(x.narrow(dim, t * tile, tile), *args, **kwargs)
                            for t in active_tiles
                        ]
                        _ACTIVE_LAYOUT = layout
                        _STATS["sparse_calls"] += 1
                        _STATS["tiles_executed"] += len(active_tiles)
                        _STATS["tiles_total"] += num_tiles
                        if isinstance(chunks[0], tuple):
                            assert all(y[1] is None for y in chunks)
                            return torch.cat([y[0] for y in chunks], dim), None
                        return torch.cat(chunks, dim)

                _ACTIVE_LAYOUT = None
                _STATS["dense_calls"] += 1
                if x.numel() // x.shape[-1] <= tile:
                    return raw_fn(x, *args, **kwargs)
                assert seq_len % tile == 0
                chunks = [raw_fn(xi, *args, **kwargs) for xi in x.split(tile, dim)]
                if isinstance(chunks[0], tuple):
                    assert all(y[1] is None for y in chunks)
                    return torch.cat([y[0] for y in chunks], dim), None
                return torch.cat(chunks, dim)

            return sparse_tiled

        mod.forward = _make_forward(mod, raw_forward)

    if hook_get_batch:
        if _ORIG_GET_BATCH is None:
            _ORIG_GET_BATCH = sm.get_batch
        orig_gb = _ORIG_GET_BATCH

        def wrapped_get_batch(*args, **kwargs):
            batch = orig_gb(*args, **kwargs)
            _arm_from_batch(batch, tile)
            return batch

        sm.get_batch = wrapped_get_batch

    return len(output_layers)
