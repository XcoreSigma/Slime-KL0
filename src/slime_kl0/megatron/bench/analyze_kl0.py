"""Verify and summarize fixed-token KL0 vs native Megatron ablation runs."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

RUN_ORDER = [
    ("native_base", "原生 Megatron 基线 (首次)"),
    ("native_base2", "原生 Megatron 基线 (末次复测)"),
    ("add_lp1", "原生 + LP_CHUNK=1 (全序列逐行)"),
    ("add_kda", "原生 + CAUSAL_DIAG=1 (KDA 因果对角块)"),
    ("add_tiles", "原生 + 全部 128 行投影切分 (TILED+MHC+ROUTER)"),
    ("add_tiled_out", "原生 + 仅 output_layer 128 行切分"),
    ("add_tiled_mlp", "原生 + 仅稠密 MLP 128 行切分"),
    ("add_tiled_attn", "原生 + 仅注意力 Linear 128 行切分"),
    ("add_mhc_rtr", "原生 + 仅 mHC/Router 128 行切分"),
    ("add_stable_ix", "原生 + STABLE_IX=1 (稳定 DSA 索引)"),
    ("add_moe_floor", "原生 + TRAIN_PAD=floor (MoE 256 行下限)"),
    ("add_pcta", "原生 + Persistent CTA DSA 反向"),
    ("add_det_env", "原生 + 确定性环境与开关 (DET_MODE=1)"),
    ("kl0_lp256", "全套 KL0 仅改 LP_CHUNK=256"),
    ("kl0_resp_lp1_v2", "全套 KL0 仅响应 16 token 做 LP_CHUNK=1"),
    ("kl0_full", "当前推荐全套 KL0 训练配置"),
]


def load_run(results_dir: Path, run_id: str):
    log_text = (results_dir / f"{run_id}.log").read_text()
    assert log_text.rstrip().endswith("DONE"), f"{run_id}.log missing DONE"
    metas = [json.loads((results_dir / run_id / f"{r}-meta.json").read_text()) for r in range(4)]
    timings = [json.loads((results_dir / run_id / f"{r}-timing.json").read_text()) for r in range(4)]
    assert all(len(t) == 16 for t in timings)
    return metas, timings


def check_gpu_log(results_dir: Path, run_id: str):
    lines = (results_dir / f"{run_id}.gpu.log").read_text().splitlines()
    other_max_util = 0.0
    for ln in lines:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) == 4 and parts[0].isdigit():
            idx = int(parts[0])
            util = float(parts[2])
            if idx in (0, 1, 2, 3):
                other_max_util = max(other_max_util, util)
    return other_max_util


def main():
    results_dir = Path(sys.argv[1])
    ref_tokens = None
    ref_initial = None
    summary_rows = []
    step_rows = []

    native_mean = None
    native_med = None

    for run_id, label in RUN_ORDER:
        metas, timings = load_run(results_dir, run_id)
        tok_hashes = [m["tokens_sha256"] for m in metas]
        init_digests = [m["initial"] for m in metas]
        if ref_tokens is None:
            ref_tokens = tok_hashes
            ref_initial = init_digests
        else:
            assert tok_hashes == ref_tokens, f"Token mismatch in {run_id}"
            assert init_digests == ref_initial, f"Initial weight mismatch in {run_id}"

        slow_ms = []
        peak_gibs = []
        exact_cnt = 0
        total_cnt = 0
        for step in range(16):
            group = [timings[r][step] for r in range(4)]
            assert {g["rank"] for g in group} == {0, 1, 2, 3}
            assert {g["step"] for g in group} == {step}
            exact_cnt += sum(int(g["grad_norm_exact"]) for g in group)
            total_cnt += 4
            slow = max(group, key=lambda x: x["train_ms"])
            peak = max(g["peak_gib"] for g in group)
            step_rows.append(
                dict(
                    run_id=run_id,
                    step=step,
                    warmup=int(step < 4),
                    slowest_rank=slow["rank"],
                    train_ms=slow["train_ms"],
                    min_rank_ms=min(g["train_ms"] for g in group),
                    peak_gib=peak,
                    grad_norm=slow["grad_norm"],
                    exact_all4=int(all(g["grad_norm_exact"] for g in group)),
                )
            )
            if step >= 4:
                slow_ms.append(slow["train_ms"])
                peak_gibs.append(peak)

        m_val = mean(slow_ms)
        med_val = median(slow_ms)
        if run_id == "native_base":
            native_mean = m_val
            native_med = med_val

        other_util = check_gpu_log(results_dir, run_id)
        summary_rows.append(
            dict(
                run_id=run_id,
                label=label,
                steps=len(slow_ms),
                mean_ms=round(m_val, 2),
                median_ms=round(med_val, 2),
                min_ms=round(min(slow_ms), 2),
                max_ms=round(max(slow_ms), 2),
                delta_mean_ms=round(m_val - native_mean, 2),
                delta_median_ms=round(med_val - native_med, 2),
                ratio_median=round(med_val / native_med, 3),
                peak_gib=round(max(peak_gibs), 2),
                exact_grad_norms=f"{exact_cnt}/{total_cnt}",
                other_gpu_max_util=other_util,
            )
        )

    out_summary = results_dir / "summary.csv"
    with out_summary.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    out_steps = results_dir / "steps.csv"
    with out_steps.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
        w.writeheader()
        w.writerows(step_rows)

    print(f"PASS: All {len(RUN_ORDER)} runs verified identical 64 token sequences & identical initial HF weights!")
    print(f"{'run_id':<15} {'mean_ms':>9} {'med_ms':>9} {'d_med':>9} {'ratio':>7} {'peakGiB':>8} {'exact':>8}")
    for r in summary_rows:
        print(
            f"{r['run_id']:<15} {r['mean_ms']:9.2f} {r['median_ms']:9.2f} "
            f"{r['delta_median_ms']:+9.2f} {r['ratio_median']:6.2f}x {r['peak_gib']:8.2f} {r['exact_grad_norms']:>8}"
        )


if __name__ == "__main__":
    assert __debug__
    main()
