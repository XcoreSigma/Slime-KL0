# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Unit tests for timeline interval partitioning, tile span boundaries, and rank summaries."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from slime_kl0.megatron.bench.timeline import analyze, partition, tile_span


class TestTimeline(unittest.TestCase):
    def test_nested_intervals_and_collective_priority(self):
        data = dict(
            span_ms=20,
            ranges=[
                ("bw.schedule", 1, 19),
                ("re.kda", 3, 10),
                ("comm.all_reduce", 8, 12),
                ("comm.all_reduce", 9, 11),
            ],
        )
        self.assertEqual(
            partition(data),
            {"other": 2, "bw.schedule": 9, "re.kda": 5, "comm.all_reduce": 4},
        )

    def test_empty_ranges(self):
        self.assertEqual(partition(dict(span_ms=9, ranges=[])), dict(other=9))

    def test_corrupt_ranges_rejected(self):
        for a, b in [(-1, 3), (0, 11), (2, 1)]:
            with self.assertRaises(AssertionError):
                partition(dict(span_ms=10, ranges=[("x", a, b)]))

    def test_slowest_rank_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "trace"
            root.mkdir()
            for r in range(4):
                rows = [
                    dict(
                        step=i,
                        rank=r,
                        traced=i % 2 == 1,
                        train_ms=20 + r,
                        span_ms=10,
                        ranges=[("fw.layer", 0, r + 1), ("bw.schedule", r + 1, 10)],
                    )
                    for i in range(16)
                ]
                (root / f"{r}-timing.json").write_text(json.dumps(rows))
            with contextlib.redirect_stdout(io.StringIO()):
                result = analyze(root)
            self.assertEqual([row["pct"] for row in result], [60, 40])
            self.assertEqual(len((root.parent / "trace_ranks.csv").read_text().splitlines()), 25)

    def test_response_tile_span_boundaries(self):
        for prompt in (1, 113, 114, 128, 129, 2043, 2051, 2165, 2177):
            for n in (1, 16, 128, 129):
                self.assertEqual(
                    set(range(*tile_span(prompt, n))),
                    {i // 128 for i in range(prompt - 1, prompt - 1 + n)},
                )


if __name__ == "__main__":
    unittest.main()
