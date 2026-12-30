"""CPU checks for the public audit API, backend boundaries and lifecycle."""

import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from slime_kl0 import Backend, Trace, compare
from slime_kl0.backends.sglang import from_response
from slime_kl0.backends.megatron import shared_megatron
from slime_kl0.cli import main
from slime_kl0.integrations.slime import from_sample
from slime_kl0.megatron import KL0Config

ROOT = Path(__file__).resolve().parents[1]


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.trace = Trace("q", "42", (1, 2, 3), (-1.0, -0.0))

    def test_fp32_rounding_and_signed_zero(self):
        target = replace(self.trace, logprobs=(-1.000000001, 0.0))
        report = compare(self.trace, target)
        self.assertEqual((report.positions, report.bit_diffs, report.first_diff), (2, 1, 1))
        self.assertEqual(report.max_abs, 0.0)

    def test_misaligned_records(self):
        for change in (dict(weight_version="43"), dict(request_id="r"),
                       dict(tokens=(0, 2, 3)), dict(tokens=(1, 2, 4)), dict(logprobs=(-1.0,))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.trace, replace(self.trace, **change))

    def test_invalid_values(self):
        for invalid in (float("nan"), float("inf"), 1e99, 10**500, True, None):
            with self.assertRaises(ValueError):
                replace(self.trace, logprobs=(invalid,))
        for change in (dict(tokens=(1, 2)), dict(tokens=(False, 1, 2)),
                       dict(logprobs=()), dict(weight_version=" ")):
            with self.assertRaises(ValueError):
                replace(self.trace, **change)

    def test_original_sglang_and_slime_values(self):
        sample = SimpleNamespace(tokens=[1, 2, 3], response_length=2, weight_versions=[42],
                                 rollout_log_probs=[-1., -0.], log_probs=[-2., -2.])
        raw = {"output_ids": [2, 3], "meta_info": {"weight_version": "42",
               "output_token_logprobs": [[-1., 2, None], [-0., 3, None]]}}
        trace = from_sample(sample, request_id="q")
        sample.rollout_log_probs[0] = -3.
        self.assertEqual(compare(trace, from_response(raw, request_id="q", prompt_tokens=[1])).bit_diffs, 0)
        raw["output_ids"].reverse()
        with self.assertRaises(ValueError):
            from_response(raw, request_id="q", prompt_tokens=[1])
        del raw["meta_info"]["weight_version"]
        with self.assertRaisesRegex(ValueError, "weight_version"):
            from_response(raw, request_id="q", prompt_tokens=[1])

    def test_incomplete_or_mixed_sample(self):
        fields = dict(tokens=[1, 2, 3], response_length=2, weight_versions=["1"],
                      rollout_log_probs=[-1., -2.])
        for change in (dict(weight_versions=[]), dict(weight_versions=["1", "2"]),
                       dict(loss_mask=[1, 0]), dict(rollout_log_probs=None), dict(response_length=3)):
            with self.assertRaises(ValueError):
                from_sample(SimpleNamespace(**(fields | change)), request_id="r")

    def invoke(self, path, backend, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = main(["audit", str(path), "--backend", backend, *args])
        return code, json.loads(out.getvalue()) if out.getvalue() else None

    def test_audit_modes(self):
        examples = ROOT / "examples"
        code, report = self.invoke(examples / "megatron.jsonl", "megatron")
        self.assertEqual((code, report["positions"], report["exact"], report["strict"]), (0, 3, True, True))
        self.assertEqual((report["backend"], report["mode"]), ("megatron", "single"))
        code, report = self.invoke(examples / "sglang.jsonl", "sglang")
        self.assertEqual((report["backend"], report["mode"]), ("sglang", "dual"))
        self.assertEqual((code, report["bit_diffs"], report["max_abs"]), (0, 1, 0.125))
        self.assertEqual(self.invoke(examples / "sglang.jsonl", "sglang", "--strict")[0], 1)
        self.assertEqual(self.invoke(examples / "sglang.jsonl", "megatron")[0], 2)
        with self.assertRaises(NotImplementedError):
            Backend.VLLM.require_available()

    def test_prefixed_cli_flags_and_mode_validation(self):
        path = ROOT / "examples/sglang.jsonl"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["audit", str(path), "--kl0-backend", "sglang", "--kl0-policy", "strict"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out.getvalue())["mode"], "dual")
        self.assertEqual(self.invoke(path, "vllm"), (2, None))
        with TemporaryDirectory() as tmp:
            wrong = Path(tmp) / "mode.jsonl"
            wrong.write_text(json.dumps(dict(json.loads(path.read_text()), mode="single")))
            self.assertEqual(self.invoke(wrong, "sglang", "--policy", "report"), (2, None))

    def test_fail_closed(self):
        line = (ROOT / "examples/sglang.jsonl").read_text().replace('"sglang"', '"megatron"')
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            path.write_text(line)
            self.assertEqual(self.invoke(path, "megatron")[0], 1)
            for invalid in ("", "{}", line * 2, line + "null", line.replace("-1.5", "NaN")):
                path.write_text(invalid)
                self.assertEqual(self.invoke(path, "megatron"), (2, None))


class TestShared(unittest.TestCase):
    def setUp(self):
        self.model = Mock(training=True)
        self.ctx = SimpleNamespace(model=self.model, rank=0, run_dir=Path("runs"),
                                   args=SimpleNamespace(rollout_temperature=1, tensor_model_parallel_size=1))
        self.kw = dict(weight_version="1", response_length=1, seed=123)

    @patch("slime_kl0.megatron.install_kl0")
    @patch("slime_kl0.megatron.rollout.backends.run_rollout")
    def test_sharing_and_cleanup(self, run, install):
        run.return_value = SimpleNamespace(seqs=[Mock(tolist=lambda: [1, 2])],
                                           sampler_logprobs=[Vector([-1.])])
        with shared_megatron(self.ctx, KL0Config()) as generate:
            result = generate({"q": [1]}, **self.kw)
            self.assertEqual(result, [Trace("q", "1", (1, 2), (-1.,))])
            self.assertIs(install.call_args.args[0], self.model)
            self.assertIs(run.call_args.args[0].model, self.model)
            run.side_effect = RuntimeError("decode")
            with self.assertRaisesRegex(RuntimeError, "decode"):
                generate({"q": [1]}, **self.kw)
            self.model.train.assert_called_with(True)
            self.ctx.model = Mock()
            with self.assertRaisesRegex(RuntimeError, "no longer active"):
                generate({"q": [1]}, **self.kw)
        install.return_value.__exit__.assert_called_once()
        self.ctx.model = self.model
        with self.assertRaises(RuntimeError):
            generate({"q": [1]}, **self.kw)

    def test_no_external_engine_package(self):
        # Disable site packages and the caller's PYTHONPATH in the child.
        code = """
import sys
sys.path.insert(0, sys.argv[1])
import slime_kl0
assert 'torch' not in sys.modules
from slime_kl0.megatron.rollout.backends import run_rollout
from slime_kl0.megatron.training.step import run_train_step
"""
        subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT / "src")], check=True)


class Vector(list):
    def tolist(self):
        return list(self)
