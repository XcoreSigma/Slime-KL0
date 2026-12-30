"""BLAKE3 tensor hashing and deterministic model/optimizer/RNG state snapshots."""
from __future__ import annotations

import hashlib
import random
from typing import Any, Iterable


class Blake3Hasher:
    """Reusable pinned-memory BLAKE3 hasher for CUDA/CPU tensors and optimizer state."""

    def __init__(self, stage_bytes: int = 128 * 1024**2, *, stage: Any = None):
        self._stage_bytes = stage_bytes
        self._stage = stage

    @property
    def stage(self):
        if self._stage is None:
            import torch

            self._stage = torch.empty(self._stage_bytes, dtype=torch.uint8, pin_memory=True)
        return self._stage

    def digest(self, tensor: Any) -> str:
        import blake3
        import torch

        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
        stage = self.stage
        h = blake3.blake3(max_threads=6)
        for part in raw.split(stage.numel()):
            buf = stage[: part.numel()]
            buf.copy_(part)
            h.update(memoryview(buf.numpy()))
        return h.hexdigest()

    def snapshot(self, named_tensors: Iterable[tuple[str, Any]]) -> dict[str, str]:
        return {name: self.digest(x) for name, x in named_tensors}

    def optimizer_state(self, optimizer: Any) -> dict[str, Any]:
        import torch

        values: dict[str, Any] = {}
        for idx, child in enumerate(getattr(optimizer, "chained_optimizers", [optimizer])):
            inner = child.optimizer
            if inner is None:
                continue
            for j, group in enumerate(inner.param_groups):
                prefix = f"{idx}.{j}"
                values[prefix + ".lr"] = float(group["lr"])
                if "step" in group:
                    values[prefix + ".step"] = int(group["step"])
                for k, p in enumerate(group["params"]):
                    key = f"{prefix}.{k}."
                    values[key + "main"] = self.digest(p)
                    for name, v in inner.state.get(p, {}).items():
                        values[key + name] = self.digest(v) if torch.is_tensor(v) else v
        for field in ("exp_avg", "exp_avg_sq"):
            assert any(key.endswith("." + field) for key in values), list(values)[:10]
        return values


def capture_checkpoint_state(ctx: Any, step: int) -> dict[str, Any]:
    """Capture bit-exact digests of model params, optimizer, scheduler, and all RNG streams."""
    import numpy as np
    import torch
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    return dict(
        step=step,
        cursor=step * 2,
        consumed=ctx.args.consumed_train_samples,
        model=ctx.snapshot(ctx.model.named_parameters()),
        optim=ctx.optimizer_state(),
        schedule=ctx.scheduler.state_dict(),
        cpu=ctx.digest(torch.get_rng_state()),
        cuda=ctx.digest(torch.cuda.get_rng_state()),
        tracker=ctx.snapshot(get_cuda_rng_tracker().get_states().items()),
        python=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
        numpy=hashlib.sha256(
            np.random.get_state()[1].tobytes() + repr(np.random.get_state()[2:]).encode()
        ).hexdigest(),
    )
