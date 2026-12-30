# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Public end-to-end Slime-KL0 rollout + training benchmark and strict-KL0 verifier.

Supports four execution backends via ``ROLLOUT_BACKEND`` (or ``KL0Config.rollout_backend``):
  - ``piecewise_graph`` (default): piecewise CUDA-graph batched decode + batched V2 cache
  - ``batched_eager``: eager batched dual-cache decode (``BatchedDualRolloutV2``
    when Triton mHC/DSA kernels are enabled, otherwise ``BatchedDualRollout``)
  - ``seq``: single-sequence dual-cache rollout (``CompactDSA`` + ``KdaRollout``)
  - ``native_train``: Megatron training-only baseline without KL0 rollout patches

When ``CHECK_KL0=1`` (default), verifies bit-exact sampler vs trainer logprobs on BOTH:
  - ``rep == 0`` (warmup / CUDA-graph capture pass)
  - ``rep == 1`` (first timed replay pass AFTER ``optimizer.step()`` updates weights)
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import statistics
from typing import Any

from slime_kl0.megatron.audit.kl0 import (
    TrainingAuditObserver,
    compare_logprobs,
    merge_kl0_rep_stats,
    reduce_kl0_stats,
)
from slime_kl0.megatron.config import KL0Config, VALID_ROLLOUT_BACKENDS, normalize_rollout_backend, parse_bool_env
from slime_kl0.megatron.installer import install_dsa_backward, install_kl0
from slime_kl0.megatron.integrations.slime import get_slime_loss_module
from slime_kl0.megatron.rollout.backends import (
    build_rollout_requests,
    get_sample_logprob_fn,
    make_request_seed,
    reset_cpu_sync_group,
    rollout_continuous,
    run_rollout,
)
from slime_kl0.megatron.training.prompts import build_prompt_pool
from slime_kl0.megatron.training.runtime import attach_dsa_bwd_observer, init_runtime
from slime_kl0.megatron.training.step import make_single_batch, run_train_step

VALID_E2E_BACKENDS = VALID_ROLLOUT_BACKENDS


def parse_cases(spec: str) -> list[tuple[int, int]]:
    """Parse ``'R:B,R:B,...'`` benchmark sweep specification."""
    cases: list[tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid case spec {item!r}; expected 'response_len:b_global'")
        resp_len, b_global = int(parts[0]), int(parts[1])
        if resp_len <= 0 or b_global <= 0:
            raise ValueError(f"Case dimensions must be positive, got {(resp_len, b_global)}")
        cases.append((resp_len, b_global))
    if not cases:
        raise ValueError("CASES must contain at least one 'response_len:b_global' entry")
    return cases


def parse_int_list(spec: str | None, *, name: str) -> list[int] | None:
    """Parse an optional comma-separated list of positive integers."""
    if spec is None or not spec.strip():
        return None
    vals = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"{name} must contain positive integers, got {spec!r}")
    return vals


def parse_eos_ids(spec: str | None, tokenizer: Any = None) -> list[int]:
    """Parse ``EOS_TOKEN_IDS`` (``'auto'`` or comma-separated non-negative ints)."""
    if spec is None or not spec.strip():
        return []
    raw = spec.strip().lower()
    if raw == "auto":
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is None:
            return []
        return [int(eos)] if isinstance(eos, int) else [int(x) for x in eos]
    vals = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if any(v < 0 for v in vals):
        raise ValueError(f"EOS_TOKEN_IDS must be non-negative integers, got {spec!r}")
    return vals


def resolve_backend(cfg: KL0Config) -> str:
    """Resolve active E2E backend from ``ROLLOUT_BACKEND`` or ``KL0Config``."""
    raw = (os.getenv("ROLLOUT_BACKEND") or cfg.rollout_backend).strip()
    backend = normalize_rollout_backend(raw)
    if backend not in VALID_E2E_BACKENDS:
        raise ValueError(f"Unsupported E2E backend {raw!r}; expected one of {VALID_E2E_BACKENDS}")
    if backend == "piecewise_graph" and not (cfg.fast_mhc and cfg.fast_dsa):
        raise ValueError("rollout_backend='piecewise_graph' requires fast_mhc=True and fast_dsa=True")
    return backend


def main():
    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer

    cfg = KL0Config.from_env()
    backend = resolve_backend(cfg)
    cases = parse_cases(os.getenv("CASES", "16:4,512:4,512:64"))
    repeats = int(os.getenv("REPEATS", "1"))
    if repeats < 1:
        raise ValueError(f"REPEATS must be >= 1, got {repeats}")
    prompt_len = int(os.getenv("PROMPT_LEN", "2048"))
    if prompt_len <= 0:
        raise ValueError(f"PROMPT_LEN must be positive, got {prompt_len}")
    continuous_batch = parse_bool_env("CONTINUOUS_BATCH", False)
    prompt_lens_cycle = parse_int_list(os.getenv("PROMPT_LENS"), name="PROMPT_LENS")
    resp_budgets_cycle = parse_int_list(os.getenv("RESP_BUDGETS"), name="RESP_BUDGETS")
    slot_capacity_global = int(os.getenv("SLOT_CAPACITY", "0"))
    slot_capacity_local_env = int(os.getenv("SLOT_CAPACITY_LOCAL", "0"))
    per_request_rng = parse_bool_env("PER_REQUEST_RNG", False)

    if continuous_batch and backend not in ("piecewise_graph", "batched_eager"):
        raise ValueError(
            f"CONTINUOUS_BATCH=1 requires ROLLOUT_BACKEND in ('piecewise_graph', 'batched_eager'), got {backend!r}"
        )

    mem_fraction = cfg.mem_fraction if cfg.mem_fraction is not None else 0.80
    ctx = init_runtime(
        dsa_backend=cfg.dsa_backward,
        mem_fraction=mem_fraction,
        install_dsa_bwd=False,
        require_deterministic=(backend != "native_train"),
    )
    a, m = ctx.args, ctx.model
    rank = ctx.rank
    world_size = ctx.world_size
    assert a.tensor_model_parallel_size == 1 and a.rollout_temperature == 1

    if backend != "native_train":
        report = install_kl0(m, cfg, kda_cache_dir=ctx.run_dir / f"kda{rank}")
        installed_info = dict(report)
        sample_calc_lp = get_sample_logprob_fn(cfg, native=False)
    else:
        install_dsa_backward(cfg)
        installed_info = {"mode": "native_train", "dsa_backward": cfg.dsa_backward}
        sample_calc_lp = get_sample_logprob_fn(cfg, native=True)

    attach_dsa_bwd_observer(ctx)

    tok = AutoTokenizer.from_pretrained(a.hf_checkpoint, trust_remote_code=True)
    eos_token_ids = parse_eos_ids(os.getenv("EOS_TOKEN_IDS"), tokenizer=tok)
    raw_lines = Path(a.prompt_data).read_text().splitlines()
    min_prompts = max(512, max(b for _, b in cases))
    max_prompt_len = max(prompt_lens_cycle) if prompt_lens_cycle else prompt_len
    all_prompts = build_prompt_pool(
        raw_lines,
        lambda text: tok.encode(text, add_special_tokens=False),
        max_prompt_len,
        min_prompts=min_prompts,
    )

    def make_batch(tokens, count):
        return make_single_batch(tokens, count, rank=rank)

    check_kl0 = parse_bool_env("CHECK_KL0", True)
    strict_kl0 = parse_bool_env("STRICT_KL0", True)

    results = []
    step_counter = 0

    with TrainingAuditObserver(get_slime_loss_module(), capturing=False) as observer:
        for resp_len, b_global in cases:
            assert b_global % world_size == 0, f"b_global={b_global} must be divisible by world_size={world_size}"
            b_local = b_global // world_size
            prompts_local = []
            budgets_local = []
            for j in range(b_local):
                g_idx = rank + world_size * j
                cycle_idx = j + rank
                plen = prompt_lens_cycle[cycle_idx % len(prompt_lens_cycle)] if prompt_lens_cycle else prompt_len
                prompts_local.append(all_prompts[g_idx][:plen])
                rbudget = resp_budgets_cycle[cycle_idx % len(resp_budgets_cycle)] if resp_budgets_cycle else resp_len
                budgets_local.append(rbudget)

            if continuous_batch:
                if slot_capacity_local_env > 0:
                    slot_cap_local = slot_capacity_local_env
                elif slot_capacity_global > 0:
                    assert (
                        slot_capacity_global % world_size == 0
                    ), f"SLOT_CAPACITY={slot_capacity_global} must be divisible by world_size={world_size}"
                    slot_cap_local = slot_capacity_global // world_size
                else:
                    slot_cap_local = min(b_local, cfg.cache_tile)
            else:
                slot_cap_local = b_local

            rollout_times = []
            prefill_times = []
            decode_times = []
            train_times = []
            peak_vrams = []
            cb_decode_steps_trials = []
            cb_gen_tokens_trials = []
            cb_slot_util_trials = []
            cb_last_metrics = None
            rep_stats = []
            kl0_stats = None

            base_seed = 9000 if backend == "native_train" else 4242
            req_ids_local = [j * world_size + rank for j in range(b_local)]

            for rep in range(repeats + 1):
                is_warmup = rep == 0
                dist.barrier()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                seed_base = make_request_seed(base_seed, step_counter, rank)
                if continuous_batch:
                    reqs_local = build_rollout_requests(
                        prompts_local,
                        budgets_local,
                        base_seed,
                        eos_token_ids=eos_token_ids,
                        request_ids=req_ids_local,
                        step_idx=step_counter,
                    )
                    cb_res = rollout_continuous(
                        ctx,
                        cfg,
                        backend,
                        reqs_local,
                        slot_capacity=slot_cap_local,
                        seed_base=seed_base,
                        per_request_rng=per_request_rng,
                        sample_calc_lp=sample_calc_lp,
                        make_batch_fn=make_batch,
                    )
                    rollout_seqs = cb_res.seqs
                    rollout_lps = cb_res.sampler_logprobs
                    train_resp_arg = cb_res.response_lengths
                    expected_local_toks = sum(cb_res.response_lengths)
                    r_ms_local = cb_res.rollout_ms
                    pre_ms_local = cb_res.prefill_ms
                    dec_ms_local = cb_res.decode_ms
                else:
                    rollout_res = run_rollout(
                        ctx,
                        cfg,
                        backend,
                        prompts_local,
                        resp_len,
                        seed_base,
                        sample_calc_lp=sample_calc_lp,
                        make_batch_fn=make_batch,
                    )
                    cb_res = None
                    rollout_seqs = rollout_res.seqs
                    rollout_lps = rollout_res.sampler_logprobs
                    train_resp_arg = resp_len
                    expected_local_toks = b_local * resp_len
                    r_ms_local = rollout_res.rollout_ms
                    pre_ms_local = rollout_res.prefill_ms
                    dec_ms_local = rollout_res.decode_ms

                dist.barrier()
                torch.cuda.synchronize()
                observer.reset()
                do_check = check_kl0 and (backend != "native_train") and (rep in (0, 1))
                observer.set_capturing(do_check)
                try:
                    train_res = run_train_step(
                        ctx,
                        step_counter,
                        rollout_seqs,
                        train_resp_arg,
                        b_global=b_global,
                    )
                finally:
                    observer.set_capturing(False)

                vec = torch.tensor(
                    [
                        r_ms_local,
                        pre_ms_local,
                        dec_ms_local,
                        train_res.train_ms,
                        train_res.peak_gib,
                    ],
                    dtype=torch.float64,
                    device="cuda",
                )
                dist.all_reduce(vec, op=dist.ReduceOp.MAX)
                r_max, pre_max, dec_max, t_max, pk_max = vec.tolist()

                if cb_res is not None:
                    m_cb = cb_res.metrics
                    sum_vec = torch.tensor(
                        [
                            m_cb.total_generated_tokens,
                            m_cb.active_slot_steps,
                            m_cb.prefill_calls,
                            m_cb.idle_prefill_calls,
                            m_cb.eos_stops,
                            m_cb.max_token_stops,
                        ],
                        dtype=torch.int64,
                        device="cuda",
                    )
                    dist.all_reduce(sum_vec, op=dist.ReduceOp.SUM)
                    max_steps_t = torch.tensor([m_cb.decode_steps], dtype=torch.int64, device="cuda")
                    dist.all_reduce(max_steps_t, op=dist.ReduceOp.MAX)
                    g_gen, g_act_steps, g_prefills, g_idle_prefills, g_eos, g_max_stops = [
                        int(x) for x in sum_vec.tolist()
                    ]
                    g_dec_steps = int(max_steps_t.item())
                    denom = g_dec_steps * slot_cap_local * world_size
                    g_util = (g_act_steps / denom) if denom > 0 else 1.0
                    cb_last_metrics = dict(
                        slot_capacity_global=slot_cap_local * world_size,
                        slot_capacity_local=slot_cap_local,
                        decode_steps=g_dec_steps,
                        active_slot_steps=g_act_steps,
                        slot_utilization=g_util,
                        total_generated_tokens=g_gen,
                        prefill_calls=g_prefills,
                        idle_prefill_calls=g_idle_prefills,
                        eos_stops=g_eos,
                        max_token_stops=g_max_stops,
                    )

                kl0_rep = None
                if do_check:
                    s_cat = torch.cat(rollout_lps)
                    t_cat = torch.cat(observer.logprobs)
                    assert s_cat.shape == t_cat.shape == (expected_local_toks,), (
                        f"Logprob shape mismatch: sampler={s_cat.shape}, trainer={t_cat.shape}, "
                        f"expected=({expected_local_toks},)"
                    )
                    local_stats = compare_logprobs(s_cat, t_cat)
                    kl0_rep = reduce_kl0_stats(local_stats)
                    kl0_stats = merge_kl0_rep_stats(kl0_stats, kl0_rep, rep)
                    if strict_kl0:
                        assert kl0_rep["bit_diffs"] == 0, (
                            f"Strict KL0 check failed on backend={backend} continuous={int(continuous_batch)} "
                            f"R={resp_len} B={b_global} rep={rep}: "
                            f"bit_diffs={kl0_rep['bit_diffs']} max_abs={kl0_rep['max_abs_lp_diff']}"
                        )

                rep_entry = dict(
                    rep=rep,
                    step=step_counter,
                    is_warmup=is_warmup,
                    rollout_ms=r_max,
                    prefill_ms=pre_max,
                    decode_ms=dec_max,
                    train_ms=t_max,
                    peak_gib=pk_max,
                    continuous_metrics=dict(cb_last_metrics) if cb_last_metrics is not None else None,
                    kl0_check=kl0_rep,
                )
                rep_stats.append(rep_entry)

                if not is_warmup:
                    rollout_times.append(r_max)
                    prefill_times.append(pre_max)
                    decode_times.append(dec_max)
                    train_times.append(t_max)
                    peak_vrams.append(pk_max)
                    if cb_last_metrics is not None:
                        cb_decode_steps_trials.append(cb_last_metrics["decode_steps"])
                        cb_gen_tokens_trials.append(cb_last_metrics["total_generated_tokens"])
                        cb_slot_util_trials.append(cb_last_metrics["slot_utilization"])
                step_counter += 1

            r_med = statistics.median(rollout_times)
            t_med = statistics.median(train_times)
            e2e_med = r_med + t_med
            gen_toks = int(statistics.median(cb_gen_tokens_trials)) if cb_gen_tokens_trials else (b_global * resp_len)
            rec = dict(
                backend=backend,
                continuous_batch=continuous_batch,
                per_request_rng=per_request_rng,
                prompt_len=prompt_len,
                prompt_lens=prompt_lens_cycle,
                response_len=resp_len,
                resp_budgets=resp_budgets_cycle,
                eos_token_ids=eos_token_ids,
                b_global=b_global,
                b_local=b_local,
                slot_capacity_global=slot_cap_local * world_size,
                slot_capacity_local=slot_cap_local,
                rollout_ms_med=r_med,
                prefill_ms_med=statistics.median(prefill_times),
                decode_ms_med=statistics.median(decode_times),
                train_ms_med=t_med,
                e2e_ms_med=e2e_med,
                peak_gib=max(peak_vrams),
                gen_tokens=gen_toks,
                rollout_tok_per_s=(gen_toks / (r_med / 1000.0)) if r_med > 0 else 0.0,
                e2e_tok_per_s=(gen_toks / (e2e_med / 1000.0)) if e2e_med > 0 else 0.0,
                continuous_metrics=cb_last_metrics,
                rep_stats=rep_stats,
                kl0_check=kl0_stats,
                rollout_trials=rollout_times,
                train_trials=train_times,
            )
            results.append(rec)
            if rank == 0:
                cb_tag = ""
                if continuous_batch and cb_last_metrics is not None:
                    cb_tag = (
                        f" cb_slots={slot_cap_local * world_size} "
                        f"dec_steps={cb_last_metrics['decode_steps']} "
                        f"util={cb_last_metrics['slot_utilization']:.3f} "
                        f"eos={cb_last_metrics['eos_stops']} "
                        f"gen_toks={gen_toks}"
                    )
                print(
                    f"SLIME_KL0_E2E backend={backend} R={resp_len:4d} B={b_global:3d}{cb_tag} "
                    f"roll={r_med:8.1f}ms (pre={rec['prefill_ms_med']:6.1f} dec={rec['decode_ms_med']:7.1f}) "
                    f"train={t_med:8.1f}ms e2e={e2e_med:8.1f}ms "
                    f"roll_tps={rec['rollout_tok_per_s']:7.1f} e2e_tps={rec['e2e_tok_per_s']:7.1f} "
                    f"peak={rec['peak_gib']:5.2f}GiB kl0={kl0_stats}",
                    flush=True,
                )

    if rank == 0:
        summary = dict(
            backend=backend,
            continuous_batch=continuous_batch,
            per_request_rng=per_request_rng,
            preset=os.getenv("KL0_PRESET", "default"),
            config=asdict(cfg),
            installed_patches=installed_info,
            cases=cases,
            repeats=repeats,
            results=results,
        )
        suffix = f"{backend}_continuous_summary.json" if continuous_batch else f"{backend}_summary.json"
        (ctx.run_dir / suffix).write_text(json.dumps(summary, indent=2, sort_keys=True))
        print("SLIME_KL0_E2E_DONE", backend, flush=True)

    dist.barrier()
    dist.destroy_process_group()
    reset_cpu_sync_group()


if __name__ == "__main__":
    main()
