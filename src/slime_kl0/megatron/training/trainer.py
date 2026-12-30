# Modified for Slime-KL0.
"""Single-framework Megatron strict KL0 rollout + training entrypoint."""
from __future__ import annotations

import json
import os

import torch
import torch.distributed as dist

from slime_kl0.megatron.audit.kl0 import TrainingAuditObserver, compare_logits, compare_logprobs
from slime_kl0.megatron.config import KL0Config, parse_bool_env
from slime_kl0.megatron.determinism import dynamic_rows, fixed_moe
from slime_kl0.megatron.installer import install_kl0
from slime_kl0.megatron.integrations.slime import get_slime_loss_module
from slime_kl0.megatron.rollout.backends import get_sample_logprob_fn, sample_single_sequence
from slime_kl0.megatron.rollout.flex_rollout import run_flex_step
from slime_kl0.megatron.rollout.sampling import sample_step
from slime_kl0.megatron.training import resp_logprob, sparse_output
from slime_kl0.megatron.training.prompts import build_natural_prompts
from slime_kl0.megatron.training.runtime import attach_dsa_bwd_observer, init_runtime
from slime_kl0.megatron.training.step import make_single_batch, run_train_step


def main():
    cfg = KL0Config.from_env()
    ctx = init_runtime(dsa_backend=cfg.dsa_backward, mem_fraction=cfg.mem_fraction, install_dsa_bwd=False)
    a, m, opt, sm = ctx.args, ctx.model, ctx.optimizer, ctx.sm
    assert a.rollout_temperature == 1 and a.tensor_model_parallel_size == 1

    install_kl0(m, cfg, kda_cache_dir=ctx.run_dir / f"kda{ctx.rank}")
    attach_dsa_bwd_observer(ctx)

    n = int(os.getenv("N", "16"))
    steps = int(os.getenv("STEPS", "4"))
    audit = parse_bool_env("AUDIT", False)
    row_stats = parse_bool_env("ROW_STATS", False)
    online_grpo_mode = parse_bool_env("ONLINE_GRPO", False)
    checkpoint_mode = parse_bool_env("CHECKPOINT", False) or bool(os.getenv("RESUME", "").strip())
    checkpoint_step = int(os.getenv("CHECKPOINT_STEP", str(steps)))
    tok = ctx.get_tokenizer()
    grpo_groups = None
    prompts = None
    if online_grpo_mode:
        from slime_kl0.megatron.training.online_grpo import prepare_groups

        grpo_groups = prepare_groups(
            tok,
            steps,
            prompt_len=int(os.getenv("PROMPT_LIMIT", "2051") or "2051"),
            data_path=a.prompt_data,
        )
    elif parse_bool_env("NATURAL", False):
        prompts = build_natural_prompts(tok, ctx.rank, steps, ctx.save, world_size=ctx.world_size)
    else:
        prompts = [tok.tokenize(json.loads(s)["prompt"][0]["content"])[:80] for s in open(a.prompt_data)]
        raw_limit = os.getenv("PROMPT_LIMIT", "").strip()
        if raw_limit and int(raw_limit) > 0:
            length = int(raw_limit)
            assert 0 < length <= a.seq_length - n
            prompts = [(p * ((length + len(p) - 1) // len(p)))[:length] for p in prompts]

    start_step = 0
    if checkpoint_mode:
        from slime_kl0.megatron.training.checkpoint import restore_checkpoint

        start_step = restore_checkpoint(ctx)

    initial = ctx.snapshot(m.named_parameters())
    ctx.save("initial", initial)
    if audit:
        ctx.save("opt_map", ctx.optimizer_param_map())
    print("WEIGHTS_VERIFIED", ctx.rank, flush=True)

    def make_batch(tokens, count):
        return make_single_batch(tokens, count, rank=ctx.rank)

    sample_calc_lp = get_sample_logprob_fn(cfg)

    def sample(prompt, seed, marks=None, forced=None, count=None):
        total_gen = n if count is None else count
        return sample_single_sequence(
            ctx,
            cfg,
            prompt,
            seed,
            total_gen,
            sample_calc_lp=sample_calc_lp,
            marks=marks,
            forced=forced,
            make_batch_fn=make_batch,
        )

    if parse_bool_env("MATCH_ROWS", False):
        dynamic_rows.install(m)
        raw_sample = sample

        def sample(prompt, seed, marks=None, forced=None, count=None):
            with dynamic_rows.request(len(prompt) + (count if count is not None else n)):
                return raw_sample(prompt, seed, marks, forced, count)

    observer = None
    if audit:
        def _extract_logit_rows(logits, kw):
            end = kw["total_lengths"][0] - 1
            count = kw["response_lengths"][0]
            layout = sparse_output.get_active_layout(logits.size(1)) if cfg.sparse_output_layer else None
            return resp_logprob.extract_rows(logits[0], end - count, end, layout)

        observer = TrainingAuditObserver(
            get_slime_loss_module(),
            optimizer=opt,
            model=m,
            snapshot_fn=ctx.snapshot,
            extract_logit_rows=_extract_logit_rows,
            capture_grads=True,
            capturing=True,
        ).install()

    def train_and_verify(i, tokens, sampled, rows, advantage=None):
        resp_len = len(sampled)
        if observer is not None:
            observer.reset()
        step_res = run_train_step(
            ctx,
            i,
            [tokens],
            resp_len,
            b_global=ctx.world_size,
            advantage=advantage,
            sync_cuda=False,
        )
        result = dict(
            tokens=tokens.tolist(),
            sampler=sampled.tolist(),
            grad_norm=step_res.grad_norm,
            backward_calls=step_res.backward_calls,
            padded_lengths=step_res.padded_lengths,
        )
        if observer is not None:
            train_lp = torch.cat(observer.logprobs)
            assert train_lp.shape == sampled.shape == (resp_len,)
            lp_stats = compare_logprobs(sampled, train_lp)
            result.update(
                trainer=train_lp.tolist(),
                different=lp_stats["bit_diffs"],
                max_abs=lp_stats["max_abs_lp_diff"],
                mean_abs=lp_stats["mean_abs_lp_diff"],
            )
            if rows is not None:
                ref = torch.cat(observer.logit_rows)
                result.update(compare_logits(rows, ref))
            result["audit"] = dict(
                grad=observer.grad_snapshot,
                updated=ctx.snapshot(m.named_parameters()),
                adam=ctx.optimizer_state(),
                loss={k: float(v) for k, v in step_res.loss.items()},
            )
        ctx.save(f"kl{i}", result)
        if row_stats:
            ctx.save(f"rows{i}", fixed_moe.stats)
            fixed_moe.stats.clear()
        print(
            "KL_TEST",
            ctx.rank,
            i,
            {k: v for k, v in result.items() if not isinstance(v, (list, dict))},
            f"train_ms={step_res.train_ms:.1f}",
            f"peak_gib={step_res.peak_gib:.2f}",
            flush=True,
        )

    try:
        if parse_bool_env("BENCH", False):
            from slime_kl0.megatron.bench.timing import run_profile

            run_profile(ctx, sample, make_batch, prompts[:steps], n)
        elif online_grpo_mode:
            from slime_kl0.megatron.training.online_grpo import draw_group

            for i in range(start_step, steps):
                got, adv = draw_group(ctx, i, grpo_groups, tok, sample, n)
                train_and_verify(i, *got, advantage=adv)
                if checkpoint_mode and (i + 1) == checkpoint_step:
                    from slime_kl0.megatron.training.checkpoint import commit_checkpoint

                    commit_checkpoint(ctx, i + 1)
        elif parse_bool_env("FLEX", False):
            for i in range(start_step, steps):
                got = run_flex_step(ctx, i, prompts[i], sample, make_batch)
                train_and_verify(i, *got)
                if checkpoint_mode and (i + 1) == checkpoint_step:
                    from slime_kl0.megatron.training.checkpoint import commit_checkpoint

                    commit_checkpoint(ctx, i + 1)
        else:
            for i in range(start_step, steps):
                got = sample_step(
                    m,
                    sample,
                    prompts[i],
                    4242 + ctx.rank + ctx.world_size * i,
                    n,
                    ctx.save,
                    i,
                    sm=sm,
                    data_iterator_cls=ctx.data_iterator_cls,
                    args=a,
                )
                train_and_verify(i, *got)
                if checkpoint_mode and (i + 1) == checkpoint_step:
                    from slime_kl0.megatron.training.checkpoint import commit_checkpoint

                    commit_checkpoint(ctx, i + 1)
    finally:
        if observer is not None:
            observer.uninstall()

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
