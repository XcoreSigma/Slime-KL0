"""Aggregate overlapping CUDA event ranges once, with breakdowns local to the slowest rank."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys


def phase(name: str) -> str:
    if name.startswith("comm."):
        return "collective"
    if name.startswith("re."):
        return "recompute"
    if name.startswith("fw."):
        return "forward"
    if name.startswith("bw."):
        return "backward"
    if name.startswith("opt."):
        return "optimizer"
    return name


def tile_span(prompt_len: int, response_len: int, tile: int = 128) -> tuple[int, int]:
    """Return half-open [start_tile, end_tile) covering prediction positions for response tokens."""
    first = (prompt_len - 1) // tile
    last = (prompt_len + response_len - 2) // tile
    return first, last + 1


def partition(record: dict) -> dict[str, float]:
    end = record["span_ms"]
    assert 0 < end < float("inf")
    edges: dict[float, list[tuple[int, bool]]] = defaultdict(list)
    for i, (name, a, b) in enumerate(record["ranges"]):
        assert 0 <= a <= b <= end + 0.01, (name, a, b, end)
        if b > a and a < end:
            edges[a].append((i, True))
            edges[min(b, end)].append((i, False))
    edges[end]
    active: set[int] = set()
    totals: dict[str, float] = defaultdict(float)
    last = 0.0

    def key(i: int):
        name, a, b = record["ranges"][i]
        # Most specific active interval. Collectives are accounted only once.
        return (name.startswith("comm."), -(b - a), a, i)

    for t, changes in sorted(edges.items()):
        if t > last:
            tag = record["ranges"][max(active, key=key)][0] if active else "other"
            totals[tag] += t - last
        last = t
        for i, start in changes:
            if start:
                active.add(i)
            else:
                active.remove(i)
    assert abs(sum(totals.values()) - end) < 0.01
    return dict(totals)


def summarize(records: list[dict]) -> dict[str, float]:
    stages: dict[str, float] = defaultdict(float)
    for r in records:
        for name, v in partition(r).items():
            stages[phase(name)] += v
    return {k: v / len(records) for k, v in stages.items()}


def analyze(folder: Path, *, world_size: int = 4, warmup_steps: int = 4) -> list[dict]:
    steps = [json.loads((folder / f"{rank}-timing.json").read_text()) for rank in range(world_size)]
    assert len({len(x) for x in steps}) == 1 and len(steps[0]) >= warmup_steps + 2
    traced, plain = [], []
    for group in zip(*steps, strict=True):
        assert len({(x["step"], x["traced"]) for x in group}) == 1
        assert {x["rank"] for x in group} == set(range(world_size))
        slow = max(group, key=lambda r: r["train_ms"])
        if slow["step"] < warmup_steps:
            continue
        if slow["traced"]:
            traced.append(slow)
        else:
            plain.append(slow)
    assert traced and plain
    for label, group in [("traced", traced), ("plain", plain)]:
        print(label, len(group), "train median ms", round(median(r["train_ms"] for r in group), 3))
    details = []
    for group in zip(*steps, strict=True):
        if not group[0]["traced"] or group[0]["step"] < warmup_steps:
            continue
        slow = max(group, key=lambda x: x["train_ms"])
        for record in group:
            details.append(
                dict(
                    step=record["step"],
                    rank=record["rank"],
                    slowest=int(record is slow),
                    wall_ms=record["train_ms"],
                    stream_ms=record["span_ms"],
                    **summarize([record]),
                )
            )
    with (folder.parent / (folder.name + "_ranks.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in details for k in row)), restval=0)
        w.writeheader()
        w.writerows(details)
    total = sum(x["span_ms"] for x in traced)
    breakdown = [partition(x) for x in traced]
    keys = set().union(*breakdown)
    out = []
    for k in keys:
        values = [d.get(k, 0.0) for d in breakdown]
        out.append(
            dict(
                stage=phase(k),
                name=k,
                mean_ms=sum(values) / len(values),
                median_ms=median(values),
                pct=100 * sum(values) / total,
            )
        )
    out.sort(key=lambda x: -x["mean_ms"])
    with (folder.parent / (folder.name + "_breakdown.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("mean ms", {k: round(v, 2) for k, v in summarize(traced).items()})
    for row in out[:12]:
        print(row["name"], round(row["mean_ms"], 2), round(row["pct"], 2))
    return out


if __name__ == "__main__":
    assert __debug__
    analyze(Path(sys.argv[1]))
