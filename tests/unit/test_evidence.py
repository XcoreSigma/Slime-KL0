"""Exercise the process boundary used by slime's rollout and train hooks."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from slime_kl0.integrations.slime.dual_engine import (
    DualEngineAuditError,
    DualEngineAuditRecorder,
    audit_batch,
    capture_sample,
)
from slime_kl0.integrations.slime.evidence import load_batch
from slime_kl0.integrations.slime.samples import training_traces_from_rollout_data


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = SimpleNamespace(kl0_trace_dir=tmp.name, rank=3, kl0_training_weight_version=5)
        self.sample = SimpleNamespace(
            tokens=[9, 7],
            response_length=1,
            metadata={},
            index=8,
            rollout_log_probs=[-0.0],
            weight_versions=["5"],
        )
        self.data = dict(
            sample_indices=[8],
            tokens=[[9, 7]],
            response_lengths=[1],
            rollout_log_probs=[[-0.0]],
            log_probs=[[-0.0]],
            loss_masks=[[1]],
        )

    def test_across_processes_and_reordering(self):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                """
import sys
from types import SimpleNamespace
from slime_kl0.integrations.slime.dual_engine import capture_sample
for i in (4, 8):
    sample = SimpleNamespace(index=i, metadata={"kl0_request_id": str(i)}, tokens=[i, 7],
                             response_length=1, rollout_log_probs=[-float(i)], weight_versions=[5])
    capture_sample(SimpleNamespace(kl0_trace_dir=sys.argv[1]), sample, rollout_id=2)
""",
                self.args.kl0_trace_dir,
            ],
            check=True,
        )
        data = dict(
            sample_indices=[8, 4],
            tokens=[[8, 7], [4, 7]],
            response_lengths=[1, 1],
            rollout_log_probs=[[-8.0], [-4.0]],
            log_probs=[[-8.0], [-4.0]],
        )
        self.assertTrue(audit_batch(self.args, 2, data).exact)
        self.assertNotIn("weight_versions", data)
        output = Path(self.args.kl0_trace_dir, "rollout-2/rank-3.jsonl")
        self.assertEqual(
            [json.loads(row)["rollout"]["request_id"] for row in output.read_text().splitlines()], ["8", "4"]
        )
        with self.assertRaises(FileExistsError):
            audit_batch(self.args, 2, data)

    def test_training_iteration_does_not_change_loss_groups(self):
        from slime_kl0 import Trace
        from slime_kl0.integrations.slime.samples import apply_trace_to_sample

        samples = [SimpleNamespace(index=i, rollout_id=rid) for i, rid in enumerate((None, None, 7, 7))]
        for item in samples:
            apply_trace_to_sample(item, Trace(str(item.index), "1", (1, 2), (-1.0,)), rollout_id=42)
            self.assertEqual(item.metadata["kl0_rollout_id"], 42)
        groups = [s.rollout_id if s.rollout_id is not None else s.index for s in samples]
        self.assertEqual(groups, [0, 1, 7, 7])

    def test_missing_and_reused_evidence(self):
        capture_sample(self.args, self.sample, rollout_id=1, evaluation=True)
        with self.assertRaises(FileNotFoundError):
            load_batch(self.args.kl0_trace_dir, 1, self.data)
        with self.assertRaisesRegex(ValueError, "weight_versions"):
            training_traces_from_rollout_data(self.data, weight_version=5)
        capture_sample(self.args, self.sample, rollout_id=1)
        with self.assertRaises(FileExistsError):
            capture_sample(self.args, self.sample, rollout_id=1)
        with self.assertRaises(FileNotFoundError):
            load_batch(self.args.kl0_trace_dir, 2, self.data)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_batch(self.args.kl0_trace_dir, 1, {k: v * 2 for k, v in self.data.items()})

    def test_transit_and_version_checks(self):
        capture_sample(self.args, self.sample, rollout_id=1)
        for key, value in (
            ("rollout_log_probs", [[0.0]]),
            ("loss_masks", [[0]]),
            ("tokens", [[0, 7]]),
            ("response_lengths", [True]),
            ("kl0_request_ids", ["wrong"]),
            ("weight_versions", [[4, 5]]),
            ("weight_versions", [6]),
            ("log_probs", [[float("nan")]]),
            ("sample_indices", None),
            ("rollout_log_probs", None),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit_batch(self.args, 1, dict(self.data, **{key: value}))
        self.args.kl0_training_weight_version = 6
        with self.assertRaises(DualEngineAuditError):
            audit_batch(self.args, 1, self.data)
        self.args.kl0_training_weight_version = None
        with self.assertRaises(ValueError):
            audit_batch(self.args, 1, self.data)

    def test_strict_mode_preserves_drift_for_diagnosis(self):
        capture_sample(self.args, self.sample, rollout_id=1)
        self.args.kl0_audit_policy = "strict"
        self.data["log_probs"] = [[0.0]]
        with self.assertRaisesRegex(DualEngineAuditError, "1/1"):
            audit_batch(self.args, 1, self.data)
        self.assertTrue(Path(self.args.kl0_trace_dir, "rollout-1/rank-3.jsonl").is_file())

    def test_incomplete_export_rejected(self):
        recorder = DualEngineAuditRecorder()
        recorder.record_sample(self.sample, rollout_id=3)
        self.assertFalse(recorder.audit_training_batch(4, self.data, training_weight_version=5).exact)
        with self.assertRaises(DualEngineAuditError):
            recorder.write_jsonl(Path(self.args.kl0_trace_dir, "missing.jsonl"))

    def test_async_dual_engine_cross_rollout_and_staleness_reporting(self):
        from slime_kl0.integrations.slime.dual_engine import create_dual_engine_audit_actor_cls
        from slime_kl0.integrations.slime.options import add_kl0_arguments
        import argparse

        parser = add_kl0_arguments(argparse.ArgumentParser())
        parsed = parser.parse_args(
            [
                "--kl0-backend",
                "sglang",
                "--kl0-policy",
                "report",
                "--kl0-trace-dir",
                self.args.kl0_trace_dir,
                "--kl0-run-dir",
                "/tmp/run",
                "--kl0-actor-registry-name",
                "reg-1",
                "--kl0-tokenizer-path",
                "/models/tok",
                "--kl0-reward-fn-path",
                "pkg.reward",
                "--kl0-continuous-batching",
                "--kl0-slot-capacity",
                "32",
                "--kl0-eos-token-ids",
                "154820,154827,154829",
                "--kl0-allow-stale-versions",
            ]
        )
        self.assertTrue(parsed.kl0_allow_stale_versions)
        self.assertTrue(parsed.kl0_continuous_batching)
        self.assertEqual(parsed.kl0_slot_capacity, 32)
        self.assertEqual(parsed.kl0_eos_token_ids, "154820,154827,154829")
        self.assertEqual(parsed.kl0_trace_dir, self.args.kl0_trace_dir)

        async_args = SimpleNamespace(
            kl0_backend="sglang",
            kl0_policy="report",
            kl0_trace_dir=self.args.kl0_trace_dir,
            kl0_allow_stale_versions=True,
            rank=2,
            kl0_training_weight_version="7",
        )
        # Sample 10 captured with rollout_id=None (fully_async worker) at weight version 5 (lag=2).
        s_stale = SimpleNamespace(
            tokens=[9, 7],
            response_length=1,
            metadata={},
            index=10,
            rollout_log_probs=[-0.5],
            weight_versions=["5"],
        )
        # Sample 11 captured under rollout_id=0 at weight version 7 (lag=0, on-policy),
        # consumed later at rollout_id=3.
        s_fresh = SimpleNamespace(
            tokens=[11, 12],
            response_length=1,
            metadata={},
            index=11,
            rollout_log_probs=[-0.25],
            weight_versions=["7"],
        )
        capture_sample(async_args, s_stale, rollout_id=None)
        capture_sample(async_args, s_fresh, rollout_id=0)

        # Default sync load_batch rejects cross-rollout lookup.
        batch_data = {
            "sample_indices": [10, 11],
            "tokens": [[9, 7], [11, 12]],
            "response_lengths": [1, 1],
            "rollout_log_probs": [[-0.5], [-0.25]],
            "log_probs": [[-0.375], [-0.25]],
            "loss_masks": [[1], [1]],
        }
        with self.assertRaises(FileNotFoundError):
            load_batch(self.args.kl0_trace_dir, 3, batch_data, allow_cross_rollout=False)

        # Mixed batch: 1 stale (diff=0.125) + 1 same-version (exact=0.0).
        # Stale diff MUST NOT pollute same-version bit_diffs/max_abs, and exact MUST stay False!
        report = audit_batch(async_args, 3, batch_data)
        self.assertEqual(report.compared_requests, 2)
        self.assertEqual(report.consumed_positions, 2)
        self.assertEqual(report.same_version_requests, 1)
        self.assertEqual(report.same_version_positions, 1)
        self.assertEqual(report.same_version_bit_diffs, 0)
        self.assertEqual(report.same_version_max_abs, 0.0)
        self.assertEqual(report.positions, 1)
        self.assertEqual(report.bit_diffs, 0)
        self.assertEqual(report.max_abs, 0.0)
        self.assertEqual(report.stale_requests, 1)
        self.assertEqual(report.stale_positions, 1)
        self.assertEqual(report.stale_bit_diffs, 1)
        self.assertAlmostEqual(report.stale_max_abs, 0.125)
        self.assertEqual(report.max_weight_version_lag, 2)
        self.assertAlmostEqual(report.mean_weight_version_lag, 1.0)
        self.assertFalse(report.exact)

        summary_path = Path(self.args.kl0_trace_dir, "rollout-3/rank-2.summary.json")
        jsonl_path = Path(self.args.kl0_trace_dir, "rollout-3/rank-2.jsonl")
        self.assertTrue(summary_path.is_file())
        self.assertTrue(jsonl_path.is_file())
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["consumed_positions"], 2)
        self.assertEqual(summary["same_version_positions"], 1)
        self.assertEqual(summary["same_version_bit_diffs"], 0)
        self.assertEqual(summary["same_version_max_abs"], 0.0)
        self.assertEqual(summary["stale_positions"], 1)
        self.assertEqual(summary["stale_bit_diffs"], 1)
        self.assertAlmostEqual(summary["stale_max_abs"], 0.125)
        self.assertTrue(summary["kl0_covered"])
        self.assertFalse(summary["exact"])
        self.assertEqual(summary["max_weight_version_lag"], 2)
        self.assertEqual(summary["stale_requests"], 1)
        # Only lag==0 pair is exported to strict-schema JSONL.
        self.assertEqual(len(jsonl_path.read_text(encoding="utf-8").splitlines()), 1)

        # All-stale batch (0 same-version samples): same-version fields MUST be unavailable (None),
        # never reported as 0 bit_diffs / 0.0 max_abs / KL0!
        s_stale2 = SimpleNamespace(
            tokens=[13, 14, 15],
            response_length=2,
            metadata={},
            index=15,
            rollout_log_probs=[-0.5, -0.25],
            weight_versions=["6"],
        )
        capture_sample(async_args, s_stale2, rollout_id=None)
        stale_only = {
            "sample_indices": [15],
            "tokens": [[13, 14, 15]],
            "response_lengths": [2],
            "rollout_log_probs": [[-0.5, -0.25]],
            "log_probs": [[-0.5, -0.25]],
            "loss_masks": [[1, 1]],
        }
        stale_report = audit_batch(async_args, 5, stale_only)
        self.assertEqual(stale_report.same_version_positions, 0)
        self.assertIsNone(stale_report.same_version_bit_diffs)
        self.assertIsNone(stale_report.same_version_max_abs)
        self.assertEqual(stale_report.stale_positions, 2)
        self.assertEqual(stale_report.stale_bit_diffs, 0)
        self.assertEqual(stale_report.stale_max_abs, 0.0)
        # Even if stale bit_diffs == 0, stale samples MUST NEVER pass exact/KL0!
        self.assertFalse(stale_report.exact)
        stale_summary = json.loads(Path(self.args.kl0_trace_dir, "rollout-5/rank-2.summary.json").read_text())
        self.assertFalse(stale_summary["kl0_covered"])
        self.assertFalse(stale_summary["exact"])
        self.assertIsNone(stale_summary["bit_diffs"])
        self.assertIsNone(stale_summary["max_abs"])
        self.assertIsNone(stale_summary["same_version_bit_diffs"])
        self.assertIsNone(stale_summary["same_version_max_abs"])
        self.assertEqual(stale_summary["stale_positions"], 2)
        self.assertEqual(stale_summary["consumed_positions"], 2)
        self.assertFalse(Path(self.args.kl0_trace_dir, "rollout-5/rank-2.jsonl").exists())

        # Strict policy is rejected in async mode.
        strict_async_args = SimpleNamespace(**vars(async_args))
        strict_async_args.kl0_policy = "strict"
        with self.assertRaisesRegex(ValueError, "report policy"):
            audit_batch(strict_async_args, 4, batch_data)

        # Future rollout version (> train version) is still rejected even in async report mode.
        s_future = SimpleNamespace(
            tokens=[5, 6],
            response_length=1,
            metadata={},
            index=12,
            rollout_log_probs=[-0.5],
            weight_versions=["9"],
        )
        capture_sample(async_args, s_future, rollout_id=4)
        with self.assertRaises(DualEngineAuditError):
            audit_batch(
                async_args,
                4,
                {
                    "sample_indices": [12],
                    "tokens": [[5, 6]],
                    "response_lengths": [1],
                    "rollout_log_probs": [[-0.5]],
                    "log_probs": [[-0.5]],
                    "loss_masks": [[1]],
                },
            )

        # DualEngineAuditActorMixin keeps args.kl0_training_weight_version & args.rank synced.
        class _DummyBase:
            def __init__(self, rank: int) -> None:
                self._rank = rank
                self.args = SimpleNamespace()
                self.weight_updater = SimpleNamespace(weight_version=0)
                self.seen_versions: list[str] = []

            def train_actor(self, rollout_id, rollout_data, external_data=None):
                self.seen_versions.append(self.args.kl0_training_weight_version)

            def update_weights(self):
                self.weight_updater.weight_version += 1
                return "ok"

        dual_cls = create_dual_engine_audit_actor_cls(_DummyBase)
        actor = dual_cls(rank=5)
        self.assertEqual(actor.update_weights(), "ok")
        self.assertEqual(actor.args.kl0_training_weight_version, "1")
        self.assertEqual(actor.args.rank, 5)
        actor.train_actor(0, {})
        self.assertEqual(actor.seen_versions, ["1"])
        self.assertEqual(actor.update_weights(), "ok")
        state = actor.get_kl0_dual_state()
        self.assertEqual(state["rank"], 5)
        self.assertEqual(state["weight_version"], "2")
