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
