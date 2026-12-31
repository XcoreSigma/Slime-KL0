"""Deterministic CPU test double matching the ``megatron-kl0==0.2.0`` top-level API."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import types
from typing import Any


class Vec(list):
    def tolist(self) -> list[Any]:
        return list(self)


@dataclass
class FakeKL0Config:
    rollout_backend: str = "piecewise_graph"
    moe_dispatcher: str = "deepep"
    moe_expert_gemm: str = "deepgemm"

    @classmethod
    def from_env(cls) -> "FakeKL0Config":
        return cls()


@dataclass
class FakeRuntimeContext:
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


@dataclass(frozen=True)
class FakeRolloutRequest:
    request_id: int
    prompt: tuple[int, ...]
    max_new_tokens: int
    seed: int
    eos_token_ids: frozenset[int] = field(default_factory=frozenset)


def fake_make_request_seed(seed_base: int, step_id: int, req_idx: int) -> int:
    return int(seed_base) + int(step_id) * 1_000_003 + int(req_idx) * 997


def default_generate(ctx: Any, config: Any, prompts: Sequence[Sequence[int]], max_new_tokens: int, seed: int) -> Any:
    model = ctx.model
    seqs = []
    lps = []
    for idx, prompt in enumerate(prompts):
        resp = [100 + model.weight_step * 10 + ((seed + idx + step) % 5) for step in range(max_new_tokens)]
        seqs.append(Vec([*prompt, *resp]))
        lps.append(Vec(model.logprobs_for(prompt, resp)))
    return types.SimpleNamespace(seqs=seqs, sampler_logprobs=lps, rollout_ms=1.0, prefill_ms=0.4, decode_ms=0.6)


def default_generate_continuous(
    ctx: Any,
    config: Any,
    requests: Sequence[FakeRolloutRequest],
    *,
    slot_capacity: int,
    per_request_rng: bool = True,
) -> Any:
    if not per_request_rng:
        raise AssertionError("shared continuous rollout must pass per_request_rng=True")
    model = ctx.model
    completed = []
    for req in requests:
        resp_len = min(req.max_new_tokens, 2)
        resp = [200 + model.weight_step * 10 + ((req.seed + step) % 7) for step in range(resp_len)]
        stop_reason = "eos" if resp_len < req.max_new_tokens else "max_tokens"
        completed.append(
            types.SimpleNamespace(
                request_id=req.request_id,
                tokens=Vec([*req.prompt, *resp]),
                sampler_logprobs=Vec(model.logprobs_for(req.prompt, resp)),
                prompt_len=len(req.prompt),
                response_len=resp_len,
                stop_reason=stop_reason,
            )
        )
    return types.SimpleNamespace(completed=completed, metrics=types.SimpleNamespace(slot_capacity=slot_capacity))


def make_fake_megatron_kl0(
    *,
    version: str | None = "0.2.0",
    generate_fn: Callable[..., Any] | None = None,
    generate_continuous_fn: Callable[..., Any] | None = None,
) -> tuple[types.ModuleType, types.SimpleNamespace]:
    """Construct a top-level ``megatron_kl0`` double and an inspection tracker."""
    tracker = types.SimpleNamespace(
        engines=[],
        open_calls=0,
        close_calls=0,
        generate_calls=[],
        continuous_calls=[],
        reset_sync_calls=[],
    )
    gen_impl = generate_fn or default_generate
    cont_impl = generate_continuous_fn or default_generate_continuous

    class FakeKL0Engine:
        def __init__(self, ctx: Any, config: Any) -> None:
            self.ctx = ctx
            self.config = config
            self.opened = False
            self.closed_count = 0
            tracker.engines.append(self)

        def open(self) -> dict[str, Any]:
            self.opened = True
            tracker.open_calls += 1
            disp = getattr(self.config, "moe_dispatcher", "deepep")
            gemm = getattr(self.config, "moe_expert_gemm", "deepgemm")
            return {
                "installed": True,
                "engine": self,
                "moe_dispatcher": disp,
                "moe_dispatcher_verified": {
                    "dispatcher": disp,
                    "verified": True,
                    "moe_layers": 1,
                },
                "moe_expert_gemm": gemm,
                "moe_expert_gemm_backward": "te",
                "moe_expert_gemm_layers": 1,
                "deepgemm_jit_cache": {"path": "/tmp/fake_dg_cache", "mode": "explicit", "reusable": True},
            }

        def close(self) -> None:
            if not self.opened:
                return
            self.opened = False
            self.closed_count += 1
            tracker.close_calls += 1

        def generate(self, prompts: Sequence[Sequence[int]], max_new_tokens: int, seed: int) -> Any:
            tracker.generate_calls.append((self.ctx, self.config, list(prompts), max_new_tokens, seed))
            return gen_impl(self.ctx, self.config, prompts, max_new_tokens, seed)

        def generate_continuous(
            self,
            requests: Sequence[FakeRolloutRequest],
            *,
            slot_capacity: int,
            per_request_rng: bool = True,
        ) -> Any:
            tracker.continuous_calls.append((self.ctx, self.config, list(requests), slot_capacity, per_request_rng))
            return cont_impl(
                self.ctx,
                self.config,
                requests,
                slot_capacity=slot_capacity,
                per_request_rng=per_request_rng,
            )

    def fake_reset_cpu_sync_group(*, destroy: bool = False) -> None:
        tracker.reset_sync_calls.append(destroy)

    mod = types.ModuleType("megatron_kl0")
    if version is not None:
        mod.__version__ = version
    mod.KL0Config = FakeKL0Config
    mod.RuntimeContext = FakeRuntimeContext
    mod.KL0Engine = FakeKL0Engine
    mod.RolloutRequest = FakeRolloutRequest
    mod.make_request_seed = fake_make_request_seed
    mod.reset_cpu_sync_group = fake_reset_cpu_sync_group
    mod.VALID_MOE_DISPATCHERS = ("alltoall", "deepep")
    mod.VALID_MOE_EXPERT_GEMMS = ("te", "deepgemm")
    mod.DEFAULT_MOE_DISPATCHER = "deepep"
    mod.DEFAULT_MOE_EXPERT_GEMM = "deepgemm"
    mod.COMPAT_MOE_DISPATCHER = "alltoall"
    mod.COMPAT_MOE_EXPERT_GEMM = "te"
    mod.megatron_dispatcher_args = lambda d="deepep": (
        ("--moe-token-dispatcher-type", "alltoall")
        if str(d).strip().lower() == "alltoall"
        else ("--moe-token-dispatcher-type", "flex", "--moe-enable-deepep", "--moe-flex-dispatcher-backend", "deepep")
    )
    mod.configure_deepgemm_jit_cache = lambda *a, **kw: {"dir": "/tmp/fake_dg_cache", "mode": "reuse", "isolated": False}
    return mod, tracker
