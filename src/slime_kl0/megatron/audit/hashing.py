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

    def optimizer_param_map(self, optimizer: Any, model: Any) -> dict[str, dict[str, Any]]:
        return optimizer_param_map(optimizer, model)


def _extract_gbuf_param_range(child: Any, model_param: Any) -> tuple[int, int] | None:
    """Return ``(start, end)`` slice owned by this rank in a Megatron DistributedOptimizer, if present."""
    gbuf_map = getattr(child, "model_param_gbuf_map", None)
    gbuf_ranges = getattr(child, "gbuf_ranges", None)
    if not gbuf_map or not gbuf_ranges:
        return None
    try:
        loc = gbuf_map[model_param]
        gbuf_idx, dtype, bucket_idx = loc
        param_range = gbuf_ranges[gbuf_idx][dtype][bucket_idx]["param_map"][model_param]["param"]
        return int(param_range.start), int(param_range.end)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def _build_child_shard_to_model_map(child: Any) -> dict[int, Any]:
    """Build ``id(optimizer_param) -> model_param`` for Megatron optimizer wrappers."""
    shard_to_model: dict[int, Any] = {}
    group_pairs = (
        ("shard_fp32_groups", "model_fp32_groups"),
        ("shard_fp32_from_float16_groups", "model_float16_groups"),
        ("shard_float16_groups", "model_float16_groups"),
        ("fp32_from_float16_groups", "float16_groups"),
        ("fp32_from_fp32_groups", "fp32_groups"),
    )
    for shard_attr, model_attr in group_pairs:
        shard_groups = getattr(child, shard_attr, None)
        model_groups = getattr(child, model_attr, None)
        if not shard_groups or not model_groups:
            continue
        for s_grp, m_grp in zip(shard_groups, model_groups):
            for sp, mp in zip(s_grp, m_grp):
                shard_to_model[id(sp)] = mp
    return shard_to_model


def optimizer_param_map(optimizer: Any, model: Any) -> dict[str, dict[str, Any]]:
    """Map every ``'{idx}.{group}.{param}'`` optimizer audit index to its model parameter metadata.

    Supports Megatron ``ChainedOptimizer`` / ``DistributedOptimizer`` / ``Float16Optimizer``
    as well as plain PyTorch optimizers. Keys match the exact prefix used by
    ``Blake3Hasher.optimizer_state``.
    """
    by_param_id: dict[int, tuple[str, Any]] = {}
    by_main_param_id: dict[int, tuple[str, Any]] = {}
    if model is not None:
        for name, mp in model.named_parameters():
            by_param_id[id(mp)] = (name, mp)
            main_p = getattr(mp, "main_param", None)
            if main_p is not None:
                by_main_param_id[id(main_p)] = (name, mp)

    mapping: dict[str, dict[str, Any]] = {}
    for idx, child in enumerate(getattr(optimizer, "chained_optimizers", [optimizer])):
        if hasattr(child, "optimizer"):
            inner = child.optimizer
        else:
            inner = child
        if inner is None:
            continue
        shard_to_model = _build_child_shard_to_model_map(child)
        for j, group in enumerate(inner.param_groups):
            prefix = f"{idx}.{j}"
            for k, p in enumerate(group["params"]):
                key = f"{prefix}.{k}"
                resolved = None
                mp = shard_to_model.get(id(p))
                if mp is not None and id(mp) in by_param_id:
                    resolved = by_param_id[id(mp)]
                elif id(p) in by_main_param_id:
                    resolved = by_main_param_id[id(p)]
                elif id(p) in by_param_id:
                    resolved = by_param_id[id(p)]

                name = resolved[0] if resolved is not None else None
                model_param = resolved[1] if resolved is not None else None
                entry: dict[str, Any] = {
                    "name": name,
                    "shard_numel": int(p.numel()) if hasattr(p, "numel") else None,
                    "shard_dtype": str(p.dtype) if hasattr(p, "dtype") else None,
                }
                if model_param is not None:
                    if hasattr(model_param, "dtype"):
                        entry["dtype"] = str(model_param.dtype)
                    if hasattr(model_param, "shape"):
                        entry["shape"] = [int(s) for s in model_param.shape]
                    if hasattr(model_param, "numel"):
                        entry["numel"] = int(model_param.numel())
                    prange = _extract_gbuf_param_range(child, model_param)
                    if prange is not None:
                        entry["shard_start"], entry["shard_end"] = prange
                mapping[key] = entry
    return mapping


def resolve_optimizer_diff_keys(
    diff_keys: Iterable[str],
    param_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Annotate ``optimizer_state`` diff keys (e.g. ``'0.0.19.exp_avg'``) with model parameter names."""
    resolved: list[dict[str, Any]] = []
    for key in diff_keys:
        parts = key.split(".")
        if len(parts) >= 4:
            param_index = ".".join(parts[:3])
            field = ".".join(parts[3:])
            meta = param_map.get(param_index)
            resolved.append(
                {
                    "key": key,
                    "param_index": param_index,
                    "field": field,
                    "name": meta.get("name") if meta else None,
                    "meta": meta,
                }
            )
        else:
            resolved.append(
                {
                    "key": key,
                    "param_index": None,
                    "field": parts[-1] if parts else key,
                    "name": None,
                    "meta": None,
                }
            )
    return resolved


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
