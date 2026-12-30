"""Make FP32 MoE routing projection invariant to decode row count."""
import torch


def install(model, *, tile: int = 128):
    modules = [mod for name, mod in model.named_modules() if name.endswith(".mlp.router")]
    assert len(modules) >= 1, "Expected at least one MoE router module"
    originals = []
    for router in modules:
        original = router.gating
        originals.append((router, original))

        def _make_aligned(orig):
            def aligned(x):
                assert x.shape[0] % tile == 0
                return torch.cat([orig(z) for z in x.split(tile)])

            return aligned

        router.gating = _make_aligned(original)
    return originals
