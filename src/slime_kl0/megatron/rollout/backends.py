# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Unified rollout execution backends shared by the KL0 trainer and E2E benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Sequence

from slime_kl0.megatron.config import KL0Config, VALID_ROLLOUT_BACKENDS
from slime_kl0.megatron.integrations.megatron import RuntimeContext, get_tp_group
from slime_kl0.megatron.integrations.slime import (
    forward_packed_batch,
    get_slime_logprob_fn,
    prepare_packed_batch,
)
from slime_kl0.megatron.rollout.continuous import (
    CompletedSequence,
    ContinuousBatchScheduler,
    ContinuousRolloutMetrics,
    ContinuousRolloutResult,
    RolloutRequest,
    build_rollout_requests,
    make_request_seed,
    reset_cpu_sync_group,
    rollout_continuous,
)


@dataclass
class RolloutResult:
    """Outputs and timing measurements from a rollout execution."""

    seqs: list[Any]
    sampler_logprobs: list[Any] | None
    rollout_ms: float
    prefill_ms: float
    decode_ms: float


def get_sample_logprob_fn(cfg: KL0Config, *, native: bool = False):
    """Select the exact rollout logprob kernel matching the trainer."""
    if not native and cfg.triton_det_logprob:
        from slime_kl0.megatron.kernels.det_logprob import calculate_log_probs_and_entropy

        return calculate_log_probs_and_entropy
    return get_slime_logprob_fn()


def _make_eval_batch(tokens: Any, count: int) -> dict[str, Any]:
    import torch

    return dict(
        tokens=[tokens],
        total_lengths=[len(tokens)],
        response_lengths=[count],
        loss_masks=[torch.ones(count, device=tokens.device, dtype=torch.int)],
    )


def decode_single_token_step(
    ctx: RuntimeContext,
    tokens: Any,
    compact: bool,
    gen: Any,
    calc_lp: Callable[..., Any],
    tp_group: Any,
    batch_fn: Callable[[Any, int], dict[str, Any]],
    *,
    forced_token: Any = None,
    check_row: bool = False,
    clone_for_lp: bool = False,
):
    """Run one single-sequence forward pass, token draw, and exact logprob calculation."""
    import torch

    a = ctx.args
    raw = batch_fn(tokens[-1:], 0) if compact else batch_fn(tokens, 1)
    data = prepare_packed_batch(ctx.sm, ctx.data_iterator_cls, a, raw)
    logits = forward_packed_batch(ctx.model, data)
    row = logits[0, 0 if compact else len(tokens) - 1].float().clone()
    if check_row:
        assert row.isfinite().all() and row.std() > 0
    new = (
        forced_token
        if forced_token is not None
        else torch.multinomial(row.softmax(0), 1, generator=gen)
    )
    row_in = row[None].clone() if clone_for_lp else row[None]
    lp, _ = calc_lp(
        row_in,
        new,
        tp_group,
        chunk_size=a.log_probs_chunk_size,
    )
    return new, lp, row


def sample_single_sequence(
    ctx: RuntimeContext,
    cfg: KL0Config,
    prompt: Sequence[int],
    seed: int,
    count: int,
    *,
    sample_calc_lp: Callable[..., Any] | None = None,
    marks: Sequence[Any] | None = None,
    forced: Any = None,
    make_batch_fn: Callable[[Any, int], dict[str, Any]] | None = None,
):
    """Sample one sequence step-by-step using the active rollout cache context."""
    import torch

    calc_lp = sample_calc_lp if sample_calc_lp is not None else get_sample_logprob_fn(cfg)
    batch_fn = make_batch_fn if make_batch_fn is not None else _make_eval_batch
    tp_group = get_tp_group()
    m = ctx.model

    with torch.no_grad():
        m.eval()
        tokens = torch.tensor(prompt, dtype=torch.long, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(seed)
        rows = []
        logp = []
        if marks:
            marks[0].record()
        for step_idx in range(count):
            compact = cfg.compact_decode and len(tokens) > len(prompt)
            forced_token = forced[step_idx : step_idx + 1] if forced is not None else None
            new, value, row = decode_single_token_step(
                ctx,
                tokens,
                compact,
                gen,
                calc_lp,
                tp_group,
                batch_fn,
                forced_token=forced_token,
                check_row=not marks,
                clone_for_lp=True,
            )
            logp.append(value.reshape(()) if marks else value.item())
            if not marks:
                rows.append(row)
            tokens = torch.cat([tokens, new])
            if marks:
                marks[step_idx + 1].record()
        if marks:
            return tokens, torch.stack(logp), None
        return tokens, torch.tensor(logp, device="cuda"), torch.stack(rows)


def rollout_sequential(
    ctx: RuntimeContext,
    cfg: KL0Config,
    prompts_local: Sequence[Sequence[int]],
    resp_len: int,
    seed_base: int,
    *,
    sample_calc_lp: Callable[..., Any] | None = None,
    make_batch_fn: Callable[[Any, int], dict[str, Any]] | None = None,
):
    """Run single-sequence dual-cache rollout (``CompactDSA`` + ``KdaRollout``) over local prompts."""
    import torch

    from slime_kl0.megatron.rollout.cache.compact_dsa import CompactDSA
    from slime_kl0.megatron.rollout.cache.kda_cache import KdaRollout

    calc_lp = sample_calc_lp if sample_calc_lp is not None else get_sample_logprob_fn(cfg)
    batch_fn = make_batch_fn if make_batch_fn is not None else _make_eval_batch
    m = ctx.model
    tp_group = get_tp_group()

    with torch.no_grad():
        m.eval()
        full_seqs = []
        full_lps = []
        prefill_ms = 0.0
        decode_ms = 0.0
        for b, p in enumerate(prompts_local):
            gen = torch.Generator(device="cuda").manual_seed(seed_base + b)
            tokens = torch.tensor(p, dtype=torch.long, device="cuda")
            lps = []
            with CompactDSA(m, cfg.cache_tile), KdaRollout(m, cfg.cache_tile, False, True):
                for step_idx in range(resp_len):
                    compact = step_idx > 0
                    t0 = time.perf_counter()
                    nxt, lp, _ = decode_single_token_step(
                        ctx,
                        tokens,
                        compact,
                        gen,
                        calc_lp,
                        tp_group,
                        batch_fn,
                        check_row=False,
                        clone_for_lp=False,
                    )
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1000.0
                    if compact:
                        decode_ms += dt
                    else:
                        prefill_ms += dt
                    lps.append(lp.reshape(()))
                    tokens = torch.cat([tokens, nxt])
            full_seqs.append(tokens)
            full_lps.append(torch.stack(lps))
        return full_seqs, full_lps, prefill_ms, decode_ms


def rollout_batched(
    ctx: RuntimeContext,
    cfg: KL0Config,
    backend: str,
    prompts_local: Sequence[Sequence[int]],
    resp_len: int,
    seed_base: int,
    *,
    sample_calc_lp: Callable[..., Any] | None = None,
    make_batch_fn: Callable[[Any, int], dict[str, Any]] | None = None,
):
    """Run batched dual-cache rollout via ``piecewise_graph`` or ``batched_eager``."""
    import torch

    assert backend in ("piecewise_graph", "batched_eager"), f"Invalid batched backend: {backend!r}"
    use_graph = backend == "piecewise_graph"
    use_v2 = use_graph or (cfg.fast_mhc and cfg.fast_dsa)
    calc_lp = sample_calc_lp if sample_calc_lp is not None else get_sample_logprob_fn(cfg)
    batch_fn = make_batch_fn if make_batch_fn is not None else _make_eval_batch
    m = ctx.model
    a = ctx.args
    B = len(prompts_local)
    tp_group = get_tp_group()

    with torch.no_grad():
        m.eval()
        gen = torch.Generator(device="cuda").manual_seed(seed_base)
        seqs = [torch.tensor(p, dtype=torch.long, device="cuda") for p in prompts_local]
        first_toks = []
        logps = [[] for _ in range(B)]

        max_len = max(len(p) for p in prompts_local) + resp_len + cfg.cache_tile
        graph_dec = None
        if use_graph:
            from slime_kl0.megatron.rollout.graph_decode import get_graph_decoder

            graph_dec = get_graph_decoder(
                m,
                batch_size=B,
                tile=cfg.cache_tile,
                max_seq_len=max_len,
                mask_dummy=cfg.moe_mask_dummy,
            )
            rollout_ctx = graph_dec.rollout_context()
        elif use_v2:
            from slime_kl0.megatron.rollout.cache.batched_cache_v2 import BatchedDualRolloutV2

            rollout_ctx = BatchedDualRolloutV2(
                m,
                batch_size=B,
                tile=cfg.cache_tile,
                max_seq_len=max_len,
                mask_dummy=cfg.moe_mask_dummy,
            )
        else:
            from slime_kl0.megatron.rollout.cache.batched_cache import BatchedDualRollout

            rollout_ctx = BatchedDualRollout(m, batch_size=B, tile=cfg.cache_tile)

        with rollout_ctx as cache:
            t_pre0 = time.perf_counter()
            for b in range(B):
                cache.set_prefill(b)
                raw = batch_fn(seqs[b], 1)
                data = prepare_packed_batch(ctx.sm, ctx.data_iterator_cls, a, raw)
                logits = forward_packed_batch(m, data)
                row = logits[0, len(seqs[b]) - 1].float().clone()
                nxt = torch.multinomial(row.softmax(0), 1, generator=gen)
                lp, _ = calc_lp(row[None], nxt, tp_group, chunk_size=a.log_probs_chunk_size)
                first_toks.append(nxt[0])
                logps[b].append(lp.reshape(()))
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

            cur_toks = torch.stack(first_toks)
            gen_cols = [cur_toks]

            if use_v2 and not use_graph:
                raw_dec = batch_fn(cur_toks, 0)
                static_dec = prepare_packed_batch(ctx.sm, ctx.data_iterator_cls, a, raw_dec)
                dec_tokens = static_dec["tokens"]
                dec_psp = static_dec["packed_seq_params"]
                dec_mask = static_dec["full_loss_masks"]

            cache.set_decode()
            t_dec0 = time.perf_counter()
            for _ in range(resp_len - 1):
                if use_graph:
                    logits = graph_dec.step(cur_toks)
                elif use_v2:
                    dec_tokens[0, :B].copy_(cur_toks)
                    logits = m(
                        input_ids=dec_tokens,
                        position_ids=None,
                        attention_mask=None,
                        labels=None,
                        packed_seq_params=dec_psp,
                        loss_mask=dec_mask,
                    )
                else:
                    raw = batch_fn(cur_toks, 0)
                    data = prepare_packed_batch(ctx.sm, ctx.data_iterator_cls, a, raw)
                    logits = forward_packed_batch(m, data)
                rows = logits[0, :B].float().clone()
                nxt = torch.multinomial(rows.softmax(-1), 1, generator=gen).reshape(B)
                lp, _ = calc_lp(rows, nxt, tp_group, chunk_size=a.log_probs_chunk_size)
                lp_flat = lp.reshape(B)
                for b in range(B):
                    logps[b].append(lp_flat[b])
                cur_toks = nxt
                gen_cols.append(cur_toks)
            torch.cuda.synchronize()
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        gen_mat = torch.stack(gen_cols, dim=1)
        full_seqs = [torch.cat([seqs[b], gen_mat[b]]) for b in range(B)]
        full_lps = [torch.stack(logps[b]) for b in range(B)]
        return full_seqs, full_lps, prefill_ms, decode_ms


def run_rollout(
    ctx: RuntimeContext,
    cfg: KL0Config,
    backend: str,
    prompts_local: Sequence[Sequence[int]],
    resp_len: int,
    seed_base: int,
    *,
    sample_calc_lp: Callable[..., Any] | None = None,
    make_batch_fn: Callable[[Any, int], dict[str, Any]] | None = None,
) -> RolloutResult:
    """Dispatch rollout across ``piecewise_graph``, ``batched_eager``, ``seq``, or ``native_train``."""
    if backend not in VALID_ROLLOUT_BACKENDS:
        raise ValueError(f"Unsupported rollout backend {backend!r}; expected one of {VALID_ROLLOUT_BACKENDS}")

    if backend == "native_train":
        import torch

        gen = torch.Generator(device="cuda").manual_seed(seed_base)
        seqs = [
            torch.cat(
                [
                    torch.tensor(p, dtype=torch.long, device="cuda"),
                    torch.randint(100, 150000, (resp_len,), device="cuda", generator=gen),
                ]
            )
            for p in prompts_local
        ]
        return RolloutResult(seqs=seqs, sampler_logprobs=None, rollout_ms=0.0, prefill_ms=0.0, decode_ms=0.0)

    import torch

    t_r0 = time.perf_counter()
    if backend in ("piecewise_graph", "batched_eager"):
        seqs, sampler_lps, pre_ms, dec_ms = rollout_batched(
            ctx,
            cfg,
            backend,
            prompts_local,
            resp_len,
            seed_base,
            sample_calc_lp=sample_calc_lp,
            make_batch_fn=make_batch_fn,
        )
    else:
        seqs, sampler_lps, pre_ms, dec_ms = rollout_sequential(
            ctx,
            cfg,
            prompts_local,
            resp_len,
            seed_base,
            sample_calc_lp=sample_calc_lp,
            make_batch_fn=make_batch_fn,
        )
    torch.cuda.synchronize()
    rollout_ms = (time.perf_counter() - t_r0) * 1000.0
    return RolloutResult(
        seqs=seqs,
        sampler_logprobs=sampler_lps,
        rollout_ms=rollout_ms,
        prefill_ms=pre_ms,
        decode_ms=dec_ms,
    )


__all__ = [
    "CompletedSequence",
    "ContinuousBatchScheduler",
    "ContinuousRolloutMetrics",
    "ContinuousRolloutResult",
    "RolloutRequest",
    "RolloutResult",
    "build_rollout_requests",
    "decode_single_token_step",
    "get_sample_logprob_fn",
    "make_request_seed",
    "reset_cpu_sync_group",
    "rollout_batched",
    "rollout_continuous",
    "rollout_sequential",
    "run_rollout",
    "sample_single_sequence",
]
