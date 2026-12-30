"""The same evidence must have the same meaning across execution backends."""

import importlib.util
import unittest
from pathlib import Path

from slime_kl0 import Backend, Trace, compare
from slime_kl0.audit import compare_logits, compare_tensor_logprobs
from slime_kl0.cli import audit_file
from slime_kl0.config import AuditPolicy, resolve_policy

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class PolicyTests(unittest.TestCase):
    def test_string_backend_defaults(self):
        self.assertIs(resolve_policy("megatron"), AuditPolicy.STRICT)
        self.assertIs(resolve_policy("sglang"), AuditPolicy.REPORT)
        with self.assertRaises(ValueError):
            resolve_policy("other", "report")

    def test_independent_policy(self):
        for backend in (Backend.MEGATRON, Backend.SGLANG):
            for policy in AuditPolicy:
                self.assertEqual(resolve_policy(backend, policy.value), policy)
        self.assertFalse(
            audit_file(EXAMPLES / "megatron.jsonl", Backend.MEGATRON, policy="report")["strict"]
        )
        self.assertTrue(audit_file(EXAMPLES / "sglang.jsonl", Backend.SGLANG, policy="strict")["strict"])
        with self.assertRaises(ValueError):
            resolve_policy(Backend.SGLANG, "ignore")

    def test_report_still_rejects_wrong_backend(self):
        with self.assertRaises(ValueError):
            audit_file(EXAMPLES / "megatron.jsonl", Backend.SGLANG, policy="report")


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class TensorTests(unittest.TestCase):
    def test_same_fp32_contract(self):
        import torch

        from slime_kl0.megatron.audit.kl0 import compare_logprobs

        x = torch.tensor([-0.0, -1.0, -2.5])
        for y in (x.clone(), torch.tensor([0.0, -1.00000001, -2.0]), x.flip(0)):
            traces = [Trace("r", "v", (1, 2, 3, 4), tuple(t.tolist())) for t in (x, y)]
            expected = compare(*traces)
            self.assertEqual(compare_tensor_logprobs(x, y), expected)
            self.assertEqual(compare_logprobs(x, y)["bit_diffs"], expected.bit_diffs)

    def test_reject_invalid_evidence(self):
        import torch

        for t in (torch.empty(0), torch.tensor([float("inf")]), torch.zeros(2, dtype=torch.bfloat16)):
            for compare_fn in (compare_logits, compare_tensor_logprobs):
                with self.assertRaises(ValueError):
                    compare_fn(t[None], t[None])
        with self.assertRaises(ValueError):
            compare_tensor_logprobs(torch.zeros(2, 1), torch.zeros(2))

    def test_full_distribution(self):
        import torch

        x = torch.tensor([[0.0, -1.0], [2.0, -3.0]]).t()
        self.assertEqual(compare_logits(x, x)["kl_per_position"], [0.0, 0.0])
        y = x.clone()
        y[0, 1] += 1.0
        recorded = compare_logits(x, y)
        self.assertEqual(recorded["logit_mismatches"], 1)
        self.assertGreater(recorded["kl_per_position"][0], 0.0)
