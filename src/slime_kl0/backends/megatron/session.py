"""Shared-instance Megatron rollout sessions and fixed/continuous generation adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...audit import Trace

if TYPE_CHECKING:
    from slime_kl0.megatron import KL0Config
    from slime_kl0.megatron.integrations.megatron import RuntimeContext

_SUPPORTED_SHARED_BACKENDS = ("seq", "batched_eager", "piecewise_graph")
_BACKEND_CODES = {name: idx + 1 for idx, name in enumerate(_SUPPORTED_SHARED_BACKENDS)}
_MODE_CODES = {"fixed": 1, "continuous": 2}


class SharedGenerationError(RuntimeError):
    """Raised when a shared Megatron session cannot safely execute rollout."""


class CollectiveSyncError(SharedGenerationError):
    """Raised when EP ranks disagree or fail pre-flight collective synchronization."""


def _version_checksum(weight_version: str) -> int:
    digest = hashlib.blake2b(weight_version.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def _validate_prompts_mapping(prompts: Mapping[str, Sequence[int]]) -> list[tuple[str, tuple[int, ...]]]:
    if not prompts:
        raise ValueError("expected prompts and a positive response length")
    items: list[tuple[str, tuple[int, ...]]] = []
    for key, prompt in prompts.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("each request needs an ID and a prompt")
        tokens = tuple(prompt)
        if not tokens:
            raise ValueError("each request needs an ID and a prompt")
        if any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("invalid prompt token")
        items.append((key, tokens))
    return items


def _validate_weight_version(weight_version: str) -> str:
    if not isinstance(weight_version, str) or not weight_version.strip():
        raise ValueError("missing weight_version")
    return weight_version


def _validate_shared_context(ctx: RuntimeContext, config: KL0Config) -> None:
    if config.rollout_backend not in _SUPPORTED_SHARED_BACKENDS:
        raise ValueError("expected a Megatron generation backend")
    if ctx.args.tensor_model_parallel_size != 1 or ctx.args.rollout_temperature != 1:
        raise ValueError("shared rollout requires TP=1 and temperature=1")


def _default_collective_min_max(values: Sequence[int]) -> tuple[list[int], list[int]]:
    """Run MIN and MAX reductions across distributed ranks when torch.distributed is active."""
    if importlib.util.find_spec("torch") is None:
        vals = [int(v) for v in values]
        return list(vals), list(vals)

    import torch
    import torch.distributed as dist_mod

    if not dist_mod.is_available() or not dist_mod.is_initialized() or dist_mod.get_world_size() <= 1:
        vals = [int(v) for v in values]
        return list(vals), list(vals)

    lo = torch.tensor(list(values), dtype=torch.int64, device="cuda" if dist_mod.get_backend() == "nccl" else "cpu")
    hi = lo.clone()
    dist_mod.all_reduce(lo, op=dist_mod.ReduceOp.MIN)
    dist_mod.all_reduce(hi, op=dist_mod.ReduceOp.MAX)
    return [int(x) for x in lo.tolist()], [int(x) for x in hi.tolist()]


def coordinate_preflight(
    *,
    local_ok: bool,
    weight_version: str,
    response_length: int,
    step_shape: int,
    backend: str,
    mode: str = "fixed",
    extra_state: int = 0,
    collective_min_max: Callable[[Sequence[int]], tuple[list[int], list[int]]] | None = None,
) -> None:
    """Verify all EP ranks are healthy and aligned before entering GPU collectives.

    Compares elementwise MIN and MAX of:
    ``[ok, version_checksum, response_length, step_shape, backend_code, mode_code, extra_state]``.
    - In ``fixed`` mode, ``response_length`` is the decode length and ``step_shape`` is the
      actual padded local batch size executed on each rank.
    - In ``continuous`` mode, ``response_length`` is ``0`` and ``step_shape`` is ``slot_capacity``.
    - ``extra_state`` lets callers coordinate additional rank-wide state (e.g. pending update flag).
    """
    reducer = collective_min_max or _default_collective_min_max
    vector = [
        1 if local_ok else 0,
        _version_checksum(weight_version) if local_ok else 0,
        int(response_length) if local_ok else 0,
        int(step_shape) if local_ok else 0,
        _BACKEND_CODES.get(backend, 0) if local_ok else 0,
        _MODE_CODES.get(mode, 0) if local_ok else 0,
        int(extra_state) if local_ok else 0,
    ]
    mins, maxs = reducer(vector)
    if len(mins) != len(vector) or len(maxs) != len(vector):
        raise CollectiveSyncError("collective pre-flight reducer returned malformed bounds")
    if mins[0] == 0:
        raise CollectiveSyncError("at least one EP rank failed pre-flight validation")
    if mins[1] != maxs[1]:
        raise CollectiveSyncError("EP ranks disagree on weight_version before rollout")
    if mins[2] != maxs[2]:
        raise CollectiveSyncError("EP ranks disagree on response_length before rollout")
    if mins[3] != maxs[3]:
        label = "padded batch size" if mode == "fixed" else "slot_capacity"
        raise CollectiveSyncError(f"EP ranks disagree on {label} before rollout")
    if mins[4] != maxs[4]:
        raise CollectiveSyncError("EP ranks disagree on rollout backend before rollout")
    if mins[5] != maxs[5]:
        raise CollectiveSyncError("EP ranks disagree on rollout mode before rollout")
    if mins[6] != maxs[6]:
        raise CollectiveSyncError("EP ranks disagree on synchronization state")


class SharedMegatronSession:
    """Explicit lifecycle controller for shared-instance Megatron rollout and updates.

    When ``initial_weight_version`` is provided, the session is version-bound: generation calls
    cannot override the bound version, and only ``advance_weight_version()`` transitions it.
    When ``initial_weight_version`` is ``None`` (as in ``shared_megatron()``), the caller owns
    and supplies ``weight_version`` explicitly per call.
    """

    def __init__(
        self,
        ctx: RuntimeContext,
        config: KL0Config,
        *,
        initial_weight_version: str | int | None = None,
        collective_min_max: Callable[[Sequence[int]], tuple[list[int], list[int]]] | None = None,
    ) -> None:
        _validate_shared_context(ctx, config)
        self.ctx = ctx
        self.config = config
        self._model = ctx.model
        self._collective_min_max = collective_min_max
        self._report: Any = None
        self._active = False
        self._tainted = False
        self._taint_reason: str | None = None
        self._weight_version: str | None = (
            _validate_weight_version(str(initial_weight_version))
            if initial_weight_version is not None
            else None
        )
        self._update_count = 0

    @property
    def is_active(self) -> bool:
        return self._active and not self._tainted and self.ctx.model is self._model

    @property
    def tainted(self) -> bool:
        return self._tainted

    @property
    def taint_reason(self) -> str | None:
        return self._taint_reason

    @property
    def weight_version(self) -> str | None:
        return self._weight_version

    @property
    def update_count(self) -> int:
        return self._update_count

    @property
    def model_id(self) -> int:
        return id(self._model)

    def open(self) -> "SharedMegatronSession":
        """Install KL0 patches once on ``ctx.model``."""
        if self._active:
            raise RuntimeError("shared session is already active")
        if self.ctx.model is not self._model:
            raise RuntimeError("shared model changed before session opened")
        from slime_kl0.megatron import install_kl0

        run_dir = Path(self.ctx.run_dir)
        report = install_kl0(self._model, self.config, kda_cache_dir=run_dir / f"kda{self.ctx.rank}")
        enter = getattr(report, "__enter__", None)
        if callable(enter):
            report = enter()
        self._report = report
        self._active = True
        self._tainted = False
        self._taint_reason = None
        return self

    def close(self) -> None:
        """Idempotently uninstall KL0 patches and release session state."""
        report = self._report
        self._active = False
        self._report = None
        if report is None:
            return
        exit_fn = getattr(report, "__exit__", None)
        if callable(exit_fn):
            exit_fn(None, None, None)
        else:
            uninstall = getattr(report, "uninstall", None)
            if callable(uninstall):
                uninstall()

    def __enter__(self) -> "SharedMegatronSession":
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def mark_tainted(self, reason: str) -> None:
        """Block subsequent rollouts until the session is explicitly closed and rebuilt."""
        self._tainted = True
        self._taint_reason = reason

    def on_world_reset(self, *, destroy: bool = False) -> None:
        """Drop cached Gloo CPU sync handles when WORLD is torn down or reloaded."""
        from slime_kl0.megatron.rollout.continuous import reset_cpu_sync_group

        reset_cpu_sync_group(destroy=destroy)

    def advance_weight_version(self, next_version: str | int | None = None) -> str:
        """Record an in-place optimizer update on the shared model and advance bound version."""
        self._ensure_active()
        if self._weight_version is None:
            raise RuntimeError("cannot advance weight_version on an unbound shared session")
        self._update_count += 1
        if next_version is None:
            if self._weight_version.isdigit():
                self._weight_version = str(int(self._weight_version) + 1)
            else:
                self._weight_version = f"{self._weight_version}+u{self._update_count}"
        else:
            candidate = _validate_weight_version(str(next_version))
            if candidate == self._weight_version:
                raise ValueError(f"weight_version must change after update: {candidate!r}")
            self._weight_version = candidate
        return self._weight_version

    def _resolve_generation_version(self, requested: str | None) -> str:
        if self._weight_version is not None:
            if requested is not None:
                candidate = _validate_weight_version(requested)
                if candidate != self._weight_version:
                    raise ValueError(
                        f"cannot override bound weight_version {self._weight_version!r} with {candidate!r}"
                    )
            return self._weight_version
        if requested is None:
            raise ValueError("missing weight_version")
        return _validate_weight_version(requested)

    def _ensure_active(self) -> None:
        if self._tainted:
            raise SharedGenerationError(f"shared model session is tainted: {self._taint_reason}")
        if not self._active or self.ctx.model is not self._model:
            raise RuntimeError("shared model is no longer active")

    def generate(
        self,
        prompts: Mapping[str, Sequence[int]],
        *,
        weight_version: str | None = None,
        response_length: int,
        seed: int,
        pad_to: int | None = None,
        dummy_prompt: Sequence[int] | None = None,
        sync_preflight: bool = False,
        preflight_error: Exception | None = None,
    ) -> list[Trace]:
        """Run fixed-length shared Megatron rollout.

        When ``sync_preflight=True``, any local validation or ``preflight_error`` is folded
        into ``coordinate_preflight`` so every EP rank participates in the collective check
        before raising, avoiding single-rank collective deadlocks.
        """
        from slime_kl0.megatron.rollout.backends import run_rollout

        local_error: Exception | None = preflight_error
        version = ""
        items: list[tuple[str, tuple[int, ...]]] = []
        padded_prompts: list[tuple[int, ...]] = []
        if local_error is None:
            try:
                self._ensure_active()
                version = self._resolve_generation_version(weight_version)
                if type(response_length) is not int or response_length < 1:
                    raise ValueError("expected prompts and a positive response length")
                if pad_to is not None:
                    if type(pad_to) is not int or pad_to < 1:
                        raise ValueError("pad_to must be a positive integer")
                    if len(prompts) > pad_to:
                        raise ValueError("local prompt count exceeds pad_to")
                    if prompts:
                        items = _validate_prompts_mapping(prompts)
                else:
                    items = _validate_prompts_mapping(prompts)

                target_count = len(items) if pad_to is None else pad_to
                padded_prompts = [p for _, p in items]
                if len(padded_prompts) < target_count:
                    if dummy_prompt is None:
                        if not items:
                            raise ValueError("dummy_prompt is required when an EP rank has zero local prompts")
                        pad_tokens = items[0][1]
                    else:
                        pad_tokens = tuple(dummy_prompt)
                        if not pad_tokens or any(type(t) is not int or t < 0 for t in pad_tokens):
                            raise ValueError("invalid dummy_prompt")
                    padded_prompts.extend([pad_tokens] * (target_count - len(padded_prompts)))
            except Exception as exc:
                local_error = exc

        if sync_preflight:
            try:
                coordinate_preflight(
                    local_ok=local_error is None,
                    weight_version=version if local_error is None else "",
                    response_length=response_length if local_error is None else 0,
                    step_shape=len(padded_prompts) if local_error is None else 0,
                    backend=self.config.rollout_backend,
                    mode="fixed",
                    collective_min_max=self._collective_min_max,
                )
            except CollectiveSyncError as sync_exc:
                if local_error is not None:
                    raise CollectiveSyncError(str(local_error)) from local_error
                raise sync_exc
        if local_error is not None:
            raise local_error

        training = self._model.training
        try:
            result = run_rollout(
                self.ctx,
                self.config,
                self.config.rollout_backend,
                padded_prompts,
                response_length,
                seed,
            )
        except Exception as exc:
            if sync_preflight:
                self.mark_tainted(f"rollout failure: {exc}")
            raise
        finally:
            self._model.train(training)

        if result.sampler_logprobs is None:
            raise ValueError("missing original sampler logprobs")
        if len(result.seqs) != len(padded_prompts) or len(result.sampler_logprobs) != len(padded_prompts):
            raise ValueError("rollout output count does not match input batch")

        real_count = len(items)
        traces: list[Trace] = []
        for (key, prompt), seq, lp in zip(
            items,
            result.seqs[:real_count],
            result.sampler_logprobs[:real_count],
            strict=True,
        ):
            tokens = tuple(seq.tolist())
            if tokens[: len(prompt)] != prompt or len(tokens) != len(prompt) + response_length:
                raise ValueError("rollout returned a different prompt or response length")
            if len(lp) != response_length:
                raise ValueError("incomplete sampler logprobs")
            traces.append(Trace(key, version, tokens, tuple(lp.tolist())))
        return traces

    def generate_continuous(
        self,
        requests: Sequence[tuple[str, Sequence[int], int, int]],
        *,
        weight_version: str | None = None,
        slot_capacity: int,
        eos_token_ids: Sequence[int] | set[int] | frozenset[int] = (),
        sync_preflight: bool = False,
        preflight_error: Exception | None = None,
    ) -> tuple[list[Trace], list[str], Any]:
        """Run slot-based continuous-batching rollout on the shared Megatron model.

        Passes ``per_request_rng=True`` to ``rollout_continuous`` so every request's seed is
        honored deterministically regardless of rank or slot assignment.
        """
        from slime_kl0.megatron.rollout.continuous import RolloutRequest, rollout_continuous

        local_error: Exception | None = preflight_error
        version = ""
        parsed: list[tuple[str, tuple[int, ...], int, int]] = []
        eos_set = frozenset(int(tok) for tok in eos_token_ids)
        if local_error is None:
            try:
                self._ensure_active()
                version = self._resolve_generation_version(weight_version)
                if type(slot_capacity) is not int or slot_capacity < 1:
                    raise ValueError("slot_capacity must be a positive integer")
                for req_id, prompt, max_new, req_seed in requests:
                    if not isinstance(req_id, str) or not req_id.strip():
                        raise ValueError("each request needs a non-empty string request_id")
                    ptoks = tuple(prompt)
                    if not ptoks or any(type(t) is not int or t < 0 for t in ptoks):
                        raise ValueError("invalid prompt token")
                    if type(max_new) is not int or max_new < 1:
                        raise ValueError("max_new_tokens must be a positive integer")
                    if type(req_seed) is not int:
                        raise ValueError("seed must be an integer")
                    parsed.append((req_id, ptoks, max_new, req_seed))
            except Exception as exc:
                local_error = exc

        if sync_preflight:
            try:
                coordinate_preflight(
                    local_ok=local_error is None,
                    weight_version=version if local_error is None else "",
                    response_length=0,
                    step_shape=slot_capacity if local_error is None else 0,
                    backend=self.config.rollout_backend,
                    mode="continuous",
                    collective_min_max=self._collective_min_max,
                )
            except CollectiveSyncError as sync_exc:
                if local_error is not None:
                    raise CollectiveSyncError(str(local_error)) from local_error
                raise sync_exc
        if local_error is not None:
            raise local_error

        rollout_reqs = [
            RolloutRequest(
                request_id=idx,
                prompt=ptoks,
                max_new_tokens=max_new,
                seed=req_seed,
                eos_token_ids=eos_set,
            )
            for idx, (_, ptoks, max_new, req_seed) in enumerate(parsed)
        ]

        training = self._model.training
        try:
            result = rollout_continuous(
                self.ctx,
                self.config,
                self.config.rollout_backend,
                rollout_reqs,
                slot_capacity=slot_capacity,
                per_request_rng=True,
            )
        except Exception as exc:
            if sync_preflight:
                self.mark_tainted(f"continuous rollout failure: {exc}")
            raise
        finally:
            self._model.train(training)

        if len(result.completed) != len(parsed):
            raise ValueError("continuous rollout output count does not match input batch")

        traces: list[Trace] = []
        stop_reasons: list[str] = []
        for (req_id, prompt, max_new, _), comp in zip(parsed, result.completed, strict=True):
            tokens = tuple(comp.tokens.tolist())
            lp = tuple(comp.sampler_logprobs.tolist())
            resp_len = comp.response_len
            if tokens[: len(prompt)] != prompt or len(tokens) != len(prompt) + resp_len:
                raise ValueError("continuous rollout returned misaligned prompt or response length")
            if resp_len < 1 or resp_len > max_new or len(lp) != resp_len:
                raise ValueError("continuous rollout returned incomplete sampler logprobs")
            traces.append(Trace(req_id, version, tokens, lp))
            stop_reasons.append(comp.stop_reason)
        return traces, stop_reasons, result.metrics


@contextmanager
def shared_megatron(ctx: RuntimeContext, config: KL0Config):
    """Keep one patch installation across rollout, replay and optimizer steps.

    All expert-parallel ranks must enter and generate in lockstep. The caller
    owns distributed initialization, training, policy versions and teardown.
    """
    from slime_kl0.megatron import install_kl0

    session = SharedMegatronSession(ctx, config, initial_weight_version=None)
    with install_kl0(ctx.model, config, kda_cache_dir=ctx.run_dir / f"kda{ctx.rank}") as report:
        session._report = report
        session._active = True
        try:
            yield session.generate
        finally:
            session._active = False
            session._report = None


__all__ = [
    "CollectiveSyncError",
    "SharedGenerationError",
    "SharedMegatronSession",
    "coordinate_preflight",
    "shared_megatron",
]
