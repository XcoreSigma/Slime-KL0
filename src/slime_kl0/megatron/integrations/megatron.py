# Modified for Slime-KL0.
"""Distributed Megatron/slime runtime initialization, HF loading, and process-group helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Callable

from slime_kl0.megatron.audit.hashing import Blake3Hasher
from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.integrations.glm5 import attach_dsa_bwd_observer


def get_tp_group():
    from megatron.core import mpu

    return mpu.get_tensor_model_parallel_group()


def get_cp_world_size() -> int:
    from megatron.core import mpu

    return mpu.get_context_parallel_world_size()


def get_te_grouped_mlp_cls():
    from megatron.core.transformer.moe.experts import TEGroupedMLP

    return TEGroupedMLP


@dataclass
class RuntimeContext:
    rank: int
    local_rank: int
    world_size: int
    run_dir: Path
    args: Any
    models: list[Any]
    model: Any
    optimizer: Any
    scheduler: Any
    model_config: Any
    sm: Any
    data_iterator_cls: Any
    get_tokenizer: Any
    dsa_bwd_calls: list[int]
    dsa_bwd_kernel: Any
    _hash_stage: Any
    hasher: Blake3Hasher | None = field(default=None, repr=False)

    def _get_hasher(self) -> Blake3Hasher:
        if self.hasher is None:
            self.hasher = Blake3Hasher(stage=self._hash_stage)
        return self.hasher

    def digest(self, tensor: Any) -> str:
        return self._get_hasher().digest(tensor)

    def snapshot(self, values) -> dict[str, str]:
        return self._get_hasher().snapshot(values)

    def optimizer_state(self) -> dict[str, Any]:
        return self._get_hasher().optimizer_state(self.optimizer)

    def optimizer_param_map(self) -> dict[str, dict[str, Any]]:
        return self._get_hasher().optimizer_param_map(self.optimizer, self.model)

    def save(self, filename: str, data: Any) -> Path:
        p = self.run_dir / f"{self.rank}-{filename}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
        tmp.replace(p)
        return p


def init_runtime(
    *,
    dsa_backend: str | None = None,
    mem_fraction: float | None = None,
    install_dsa_bwd: bool = True,
    require_deterministic: bool = True,
    dsa_bwd_resolver: Callable[[str], Any] | None = None,
) -> RuntimeContext:
    """Initialize distributed NCCL/Megatron/slime runtime and load HF weights."""
    import torch
    import torch.distributed as dist
    from megatron.training.global_vars import get_tokenizer
    from slime.backends.megatron_utils import initialize, model as sm
    from slime.backends.megatron_utils.data import DataIterator
    from slime.backends.megatron_utils.hf_to_megatron.common import SafetensorReader
    from slime.utils.arguments import parse_args
    from slime_plugins.models.glm5.ops import sparse_mla

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    run_dir = Path(os.environ["RUN_DIR"])
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(local_rank)
    frac = mem_fraction if mem_fraction is not None else (0.10 if parse_bool_env("NARROW", False) else 0.62)
    torch.cuda.set_per_process_memory_fraction(frac)

    args = parse_args()
    args.rank = rank
    args.local_rank = local_rank
    if require_deterministic:
        assert args.deterministic_mode, "KL0 runtime requires --deterministic-mode"

    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    initialize.init(args)
    args.load = args.hf_checkpoint
    print("BUILD", rank, flush=True)
    models, opt, sched = sm.setup_model_and_optimizer(args)

    seen: set[str] = set()
    orig_read = SafetensorReader.get_tensor

    def _trace_read(reader, name):
        seen.add(name)
        return orig_read(reader, name)

    SafetensorReader.get_tensor = _trace_read
    sm.load_checkpoint(models, opt, sched, {})
    SafetensorReader.get_tensor = orig_read
    (run_dir / f"{rank}-read.json").write_text(json.dumps(sorted(seen)))
    print("HF_LOADED", rank, len(seen), flush=True)

    model = models[0]
    model.role = "actor"
    model.train()
    cfg = sm.get_model_config(model)
    cfg.grad_scale_func = opt.scale_loss
    cfg.timers = None
    cfg.finalize_model_grads_func = sm._finalize_model_grads
    assert not args.overlap_grad_reduce and not args.overlap_param_gather
    print("BUILT", rank, sum(p.numel() for p in model.parameters()), flush=True)

    calls: list[int] = []
    kernel = sparse_mla.sparse_mla_bwd
    if install_dsa_bwd:
        mode = dsa_backend or os.getenv("DSA_BACKEND", "persistent")
        assert mode in ("atomic", "blocked", "persistent"), f"Unsupported DSA mode: {mode}"
        if mode != "atomic":
            if dsa_bwd_resolver is None:
                raise ValueError(
                    "init_runtime(install_dsa_bwd=True) requires dsa_bwd_resolver or "
                    "calling install_kl0() / slime_kl0.megatron.installer.install_dsa_backward()"
                )
            kernel = dsa_bwd_resolver(mode)
            sparse_mla.sparse_mla_bwd = kernel

    stage = torch.empty(128 * 1024**2, dtype=torch.uint8, pin_memory=True)
    ctx = RuntimeContext(
        rank=rank,
        local_rank=local_rank,
        world_size=dist.get_world_size(),
        run_dir=run_dir,
        args=args,
        models=models,
        model=model,
        optimizer=opt,
        scheduler=sched,
        model_config=cfg,
        sm=sm,
        data_iterator_cls=DataIterator,
        get_tokenizer=get_tokenizer,
        dsa_bwd_calls=calls,
        dsa_bwd_kernel=kernel,
        _hash_stage=stage,
        hasher=Blake3Hasher(stage=stage),
    )
    if install_dsa_bwd:
        attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
    return ctx


__all__ = [
    "RuntimeContext",
    "attach_dsa_bwd_observer",
    "get_cp_world_size",
    "get_te_grouped_mlp_cls",
    "get_tp_group",
    "init_runtime",
]
