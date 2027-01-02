"""EP rank participation planning, pre-flight guards, and lockstep Ray dispatch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...backends.megatron import CollectiveSyncError, coordinate_preflight


@dataclass(frozen=True)
class EPRankShard:
    """One EP rank's local slice for fixed-length lockstep generation."""

    rank: int
    original_indices: tuple[int, ...]
    request_ids: tuple[str, ...]
    prompts: tuple[tuple[int, ...], ...]
    pad_to: int
    dummy_prompt: tuple[int, ...]


@dataclass(frozen=True)
class EPRankPlan:
    """Lockstep fixed-length EP plan covering every rank ``0..world_size-1``."""

    world_size: int
    total_requests: int
    pad_to: int
    shards: tuple[EPRankShard, ...]

    def reassemble(self, rank_outputs: Sequence[Sequence[Any]]) -> list[Any]:
        """Restore outputs across all EP ranks back into original sample order."""
        if len(rank_outputs) != self.world_size:
            raise CollectiveSyncError(
                f"expected outputs from {self.world_size} EP ranks, got {len(rank_outputs)}"
            )
        ordered: list[Any] = [None] * self.total_requests
        seen = 0
        for shard, outputs in zip(self.shards, rank_outputs, strict=True):
            if len(outputs) != len(shard.original_indices):
                raise CollectiveSyncError(
                    f"rank {shard.rank} returned {len(outputs)} outputs, expected {len(shard.original_indices)}"
                )
            for orig_idx, item in zip(shard.original_indices, outputs, strict=True):
                ordered[orig_idx] = item
                seen += 1
        if seen != self.total_requests:
            raise CollectiveSyncError("incomplete EP reassembly")
        return ordered


def _group_and_slice_contiguous(
    items: Sequence[tuple[int, tuple[int, ...], Any]],
    world_size: int,
) -> list[list[tuple[int, tuple[int, ...], Any]]]:
    """Stable-group items by exact prompt tokens, then slice contiguously into balanced buckets.

    Preserves first-seen prompt group order and within-group input order so identical prompts
    (e.g. GRPO ``n_samples_per_prompt`` copies) co-locate on the same rank(s) while keeping
    per-rank counts balanced within ``<= 1`` (first ``n % world_size`` ranks get ``q + 1`` items,
    remaining ranks get ``q`` items).
    """
    grouped: dict[tuple[int, ...], list[tuple[int, tuple[int, ...], Any]]] = {}
    for item in items:
        grouped.setdefault(item[1], []).append(item)

    ordered: list[tuple[int, tuple[int, ...], Any]] = []
    for group_items in grouped.values():
        ordered.extend(group_items)

    q, r = divmod(len(ordered), world_size)
    buckets: list[list[tuple[int, tuple[int, ...], Any]]] = []
    start = 0
    for rank in range(world_size):
        size = q + (1 if rank < r else 0)
        buckets.append(ordered[start : start + size])
        start += size
    return buckets


def plan_fixed_ep_shards(
    request_ids: Sequence[str],
    prompts: Sequence[Sequence[int]],
    *,
    world_size: int,
    dummy_prompt: Sequence[int] | None = None,
) -> EPRankPlan:
    """Distribute prompts across all EP ranks with prompt-grouped contiguous slicing.

    Identical prompts are stably clustered by first appearance and sliced into contiguous
    balanced blocks (rank sizes differ by at most 1, ``pad_to = ceil(n / world_size)``).
    Even when ``len(prompts) < world_size`` (some ranks receive zero real prompts), every rank
    receives a valid ``dummy_prompt`` and ``pad_to >= 1`` so all ranks execute identical EP
    collectives in lockstep. Dummy outputs are stripped on each rank before returning traces.
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if len(request_ids) != len(prompts) or not prompts:
        raise ValueError("expected non-empty matching request_ids and prompts")
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("request_ids must be unique within a rollout batch")

    norm_prompts = [tuple(p) for p in prompts]
    for p in norm_prompts:
        if not p or any(type(t) is not int or t < 0 for t in p):
            raise ValueError("invalid prompt token in EP plan")

    if dummy_prompt is not None:
        pad_tokens = tuple(dummy_prompt)
        if not pad_tokens or any(type(t) is not int or t < 0 for t in pad_tokens):
            raise ValueError("invalid dummy_prompt")
    else:
        pad_tokens = norm_prompts[0]

    items = [
        (idx, prompt, req_id)
        for idx, (req_id, prompt) in enumerate(zip(request_ids, norm_prompts, strict=True))
    ]
    buckets = _group_and_slice_contiguous(items, world_size)

    pad_to = max(len(bucket) for bucket in buckets)
    shards = tuple(
        EPRankShard(
            rank=rank,
            original_indices=tuple(item[0] for item in bucket),
            request_ids=tuple(item[2] for item in bucket),
            prompts=tuple(item[1] for item in bucket),
            pad_to=pad_to,
            dummy_prompt=pad_tokens,
        )
        for rank, bucket in enumerate(buckets)
    )
    return EPRankPlan(
        world_size=world_size,
        total_requests=len(prompts),
        pad_to=pad_to,
        shards=shards,
    )


@dataclass(frozen=True)
class ContinuousEPShard:
    """One EP rank's local queue for continuous-batching generation."""

    rank: int
    original_indices: tuple[int, ...]
    requests: tuple[tuple[str, tuple[int, ...], int, int], ...]


@dataclass(frozen=True)
class ContinuousEPPlan:
    """Lockstep continuous-batching EP plan across all ranks ``0..world_size-1``."""

    world_size: int
    total_requests: int
    shards: tuple[ContinuousEPShard, ...]

    def reassemble(self, rank_outputs: Sequence[Sequence[Any]]) -> list[Any]:
        if len(rank_outputs) != self.world_size:
            raise CollectiveSyncError(
                f"expected outputs from {self.world_size} EP ranks, got {len(rank_outputs)}"
            )
        ordered: list[Any] = [None] * self.total_requests
        for shard, outputs in zip(self.shards, rank_outputs, strict=True):
            if len(outputs) != len(shard.original_indices):
                raise CollectiveSyncError(
                    f"rank {shard.rank} returned {len(outputs)} outputs, expected {len(shard.original_indices)}"
                )
            for orig_idx, item in zip(shard.original_indices, outputs, strict=True):
                ordered[orig_idx] = item
        return ordered


def plan_continuous_ep_shards(
    request_ids: Sequence[str],
    prompts: Sequence[Sequence[int]],
    max_new_tokens: Sequence[int],
    seeds: Sequence[int],
    *,
    world_size: int,
) -> ContinuousEPPlan:
    """Distribute variable-length continuous requests across all EP ranks with prompt grouping.

    Identical prompts are stably clustered by first appearance and sliced into contiguous
    balanced blocks (rank sizes differ by at most 1, allowing empty shards when ``n < world_size``).
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    n = len(prompts)
    if not n or not (len(request_ids) == len(max_new_tokens) == len(seeds) == n):
        raise ValueError("expected non-empty matching request_ids, prompts, max_new_tokens, and seeds")
    if len(set(request_ids)) != n:
        raise ValueError("request_ids must be unique within a rollout batch")

    items: list[tuple[int, tuple[int, ...], tuple[str, tuple[int, ...], int, int]]] = []
    for idx in range(n):
        ptoks = tuple(prompts[idx])
        if not ptoks or any(type(t) is not int or t < 0 for t in ptoks):
            raise ValueError("invalid prompt token in continuous EP plan")
        budget = max_new_tokens[idx]
        if type(budget) is not int or budget < 1:
            raise ValueError("max_new_tokens entries must be positive integers")
        items.append((idx, ptoks, (request_ids[idx], ptoks, budget, int(seeds[idx]))))

    buckets = _group_and_slice_contiguous(items, world_size)
    shards = tuple(
        ContinuousEPShard(
            rank=rank,
            original_indices=tuple(item[0] for item in bucket),
            requests=tuple(item[2] for item in bucket),
        )
        for rank, bucket in enumerate(buckets)
    )
    return ContinuousEPPlan(world_size=world_size, total_requests=n, shards=shards)


def _default_ray_call_all(
    actors: Sequence[Any],
    method_name: str,
    per_rank_args: Sequence[tuple[Any, ...]],
    per_rank_kwargs: Sequence[Mapping[str, Any]],
) -> list[Any]:
    """Invoke ``method_name`` on Ray actor handles (or local actor doubles if no ``.remote``)."""
    first_method = getattr(actors[0], method_name)
    if hasattr(first_method, "remote"):
        import ray

        refs = [
            getattr(actor, method_name).remote(*args, **kwargs)
            for actor, args, kwargs in zip(actors, per_rank_args, per_rank_kwargs, strict=True)
        ]
        return list(ray.get(refs))
    return [
        getattr(actor, method_name)(*args, **kwargs)
        for actor, args, kwargs in zip(actors, per_rank_args, per_rank_kwargs, strict=True)
    ]


class RayActorCoordinator:
    """Driver-side lockstep dispatcher with fail-fast error propagation across EP actors."""

    def __init__(
        self,
        actors: Sequence[Any],
        *,
        remote_caller: Callable[
            [Sequence[Any], str, Sequence[tuple[Any, ...]], Sequence[Mapping[str, Any]]],
            list[Any],
        ]
        | None = None,
    ) -> None:
        if not actors:
            raise ValueError("expected at least one actor handle")
        self.actors = tuple(actors)
        self._remote_caller = remote_caller or _default_ray_call_all

    @property
    def world_size(self) -> int:
        return len(self.actors)

    def call_all(
        self,
        method_name: str,
        per_rank_args: Sequence[tuple[Any, ...]] | None = None,
        per_rank_kwargs: Sequence[Mapping[str, Any]] | None = None,
        *,
        on_failure: Callable[[Exception], None] | None = None,
    ) -> list[Any]:
        """Dispatch ``method_name`` to every rank in lockstep and fail cleanly if any rank raises."""
        args_list = [() for _ in self.actors] if per_rank_args is None else list(per_rank_args)
        kwargs_list = [{} for _ in self.actors] if per_rank_kwargs is None else list(per_rank_kwargs)
        if len(args_list) != self.world_size or len(kwargs_list) != self.world_size:
            raise CollectiveSyncError("per-rank call arguments must cover every EP actor")
        try:
            results = self._remote_caller(self.actors, method_name, args_list, kwargs_list)
        except Exception as exc:
            if on_failure is not None:
                try:
                    on_failure(exc)
                except Exception:
                    pass
            if isinstance(exc, CollectiveSyncError):
                raise
            raise CollectiveSyncError(f"EP lockstep call {method_name!r} failed: {exc}") from exc
        if len(results) != self.world_size:
            raise CollectiveSyncError(
                f"EP lockstep call {method_name!r} returned {len(results)} results for {self.world_size} ranks"
            )
        return results

    def verify_uniform_version(
        self,
        rank_payloads: Sequence[Mapping[str, Any]],
        *,
        expected_version: str | None = None,
    ) -> str:
        """Ensure every EP rank generated under the exact same policy weight_version."""
        versions: list[str] = []
        for idx, payload in enumerate(rank_payloads):
            ver = payload.get("weight_version")
            if not isinstance(ver, str) or not ver.strip():
                raise CollectiveSyncError(f"rank {idx} returned missing weight_version")
            versions.append(ver)
        unique = set(versions)
        if len(unique) != 1:
            raise CollectiveSyncError(f"EP ranks reported inconsistent weight versions: {versions}")
        resolved = versions[0]
        if expected_version is not None and resolved != expected_version:
            raise CollectiveSyncError(
                f"EP ranks reported weight_version {resolved!r}, expected {expected_version!r}"
            )
        return resolved


__all__ = [
    "CollectiveSyncError",
    "ContinuousEPPlan",
    "ContinuousEPShard",
    "EPRankPlan",
    "EPRankShard",
    "RayActorCoordinator",
    "coordinate_preflight",
    "plan_continuous_ep_shards",
    "plan_fixed_ep_shards",
]
