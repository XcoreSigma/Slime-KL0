# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Fixed 128-row tiles at module boundaries for sequence-length invariance."""
try:
    import torch
except ImportError:
    torch = None


def split_forward(mod, tile: int = 128):
    original = mod.forward
    if not hasattr(mod, "_slime_kl0_raw_forward"):
        mod._slime_kl0_raw_forward = original
        mod._slime_kl0_tiled_set_raw = True

    def tiled(x, *args, **kwargs):
        if x.numel() // x.shape[-1] <= tile:
            return original(x, *args, **kwargs)
        dim = 0 if x.size(0) > 1 else 1
        assert x.size(dim) % tile == 0
        chunks = [original(xi, *args, **kwargs) for xi in x.split(tile, dim)]
        if isinstance(chunks[0], tuple):
            assert all(y[1] is None for y in chunks)
            return torch.cat([y[0] for y in chunks], dim), None
        return torch.cat(chunks, dim)

    mod.forward = tiled
    return original


def get_raw_forward(mod):
    """Return the un-tiled forward callable if ``mod`` was wrapped by ``split_forward``."""
    return getattr(mod, "_slime_kl0_raw_forward", mod.forward)


def restore_forward(mod, original) -> None:
    """Restore ``mod.forward`` and remove any ``_slime_kl0_raw_forward`` added by ``split_forward``."""
    mod.forward = original
    if getattr(mod, "_slime_kl0_tiled_set_raw", False):
        if hasattr(mod, "_slime_kl0_raw_forward"):
            delattr(mod, "_slime_kl0_raw_forward")
        delattr(mod, "_slime_kl0_tiled_set_raw")


def install(model, mode: str, *, tile: int = 128):
    originals = []
    for k, v in model.named_modules():
        if mode == "attn" and ".self_attention." in k and isinstance(v, torch.nn.Linear):
            originals.append((v, split_forward(v, tile=tile)))
        if mode == "rest" and (
            (k.endswith(".mlp") and type(v).__name__ == "MLP") or k.endswith(".output_layer")
        ):
            originals.append((v, split_forward(v, tile=tile)))
        if mode == "mlp" and k.endswith(".mlp") and type(v).__name__ == "MLP":
            originals.append((v, split_forward(v, tile=tile)))
        if mode == "output" and k.endswith(".output_layer"):
            originals.append((v, split_forward(v, tile=tile)))
    return originals
