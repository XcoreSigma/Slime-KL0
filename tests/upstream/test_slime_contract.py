"""Optional checks against a real slime source tree without launching Ray or GPUs."""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from slime_kl0.audit.layerwise import summarize_layers


@unittest.skipUnless(os.getenv("KL0_TEST_SLIME_ROOT"), "set KL0_TEST_SLIME_ROOT to an upstream checkout")
class SlimeContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ["KL0_TEST_SLIME_ROOT"]).resolve()

    def test_sample_and_hooks(self):
        types = ast.parse((self.root / "slime/utils/types.py").read_text())
        sample = next(node for node in types.body if isinstance(node, ast.ClassDef) and node.name == "Sample")
        fields = {
            a.target.id
            for a in sample.body
            if isinstance(a, ast.AnnAssign) and isinstance(a.target, ast.Name)
        }
        self.assertFalse(
            {"tokens", "response_length", "loss_mask", "rollout_log_probs", "weight_versions"} - fields
        )
        args = (self.root / "slime/utils/arguments.py").read_text()
        for option in (
            "--rollout-sample-hook-path",
            "--rollout-function-path",
            "--custom-megatron-init-path",
        ):
            self.assertIn(option, args)
        loss = (self.root / "slime/backends/megatron_utils/loss.py").read_text()
        self.assertIn("train_rollout_logprob_abs_diff", loss)

    def test_original_comparator(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train/rank0").mkdir(parents=True)
            (root / "rollout/worker").mkdir(parents=True)
            ids = torch.tensor([11, 22, 33])
            layers = {i: torch.arange(12, dtype=torch.float32).reshape(3, 4) + i for i in range(6)}
            torch.save(
                {"input_ids": ids, "cu_seqlens": torch.tensor([0, 3]), "layers": layers},
                root / "train/rank0/actor_Pass0.pt",
            )
            for change in (None, 3):
                batch = {
                    "x.forward_batch_info.input_ids": ids,
                    "x.forward_batch_info.positions": torch.arange(3),
                    "x.forward_batch_info.rids": ["r"],
                    "x.forward_batch_info.extend_seq_lens": torch.tensor([3]),
                }
                for i, row in layers.items():
                    observed = row.clone()
                    observed[-1] += 42  # Unscored terminal position
                    if i == change:
                        observed[0, 0] += 1
                    batch[f"x.layers.{i}"] = {"residual_sum": observed}
                torch.save(batch, root / "rollout/worker/Chunk0.pt")
                path = root / f"report-{change}.json"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(self.root / "tests/glm52_layerwise_comparator.py"),
                        "--megatron-dir",
                        str(root / "train"),
                        "--sglang-dir",
                        str(root / "rollout"),
                        "--layers",
                        *map(str, range(6)),
                        "--max-hidden-diff",
                        "0",
                        "--output-json",
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(proc.returncode, int(change is not None), proc.stderr)
                result = summarize_layers(json.loads(path.read_text()), expected_layers=6)
                self.assertEqual(result["first_differing_layer"], change)
                self.assertEqual(result["tokens_per_layer"], 2)
