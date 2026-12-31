"""CPU checks for the public audit API, backend boundaries and lifecycle."""

import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import types
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from slime_kl0 import Backend, Trace, compare
from slime_kl0.backends.sglang import from_response
from slime_kl0.backends.megatron import (
    REQUIRED_MEGATRON_KL0_VERSION,
    load_megatron_kl0,
    shared_megatron,
)
from slime_kl0.cli import main
from slime_kl0.integrations.slime import from_sample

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
        self.assertEqual(report["architecture"], "homogeneous")
        self.assertEqual((report["backend"], report["mode"]), ("megatron", "single"))
        code, report = self.invoke(examples / "sglang.jsonl", "sglang")
        self.assertEqual(report["architecture"], "heterogeneous")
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

    def test_architecture_is_optional_but_must_match(self):
        record = json.loads((ROOT / "examples/sglang.jsonl").read_text())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            for label in ("heterogeneous", "homogeneous", None):
                path.write_text(json.dumps(dict(record, architecture=label, mode="dual")))
                code, _ = self.invoke(path, "sglang")
                self.assertEqual(code, 0 if label == "heterogeneous" else 2)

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

    def _make_stub_module(
        self,
        *,
        version="0.2.0",
        generate_mock=None,
        close_mock=None,
        open_mock=None,
        with_moe_caps=True,
        with_default_moe_caps=True,
    ):
        gen = generate_mock or Mock(
            return_value=SimpleNamespace(seqs=[Mock(tolist=lambda: [1, 2])], sampler_logprobs=[Vector([-1.0])])
        )
        closer = close_mock or Mock()
        opener = open_mock or Mock(return_value={"installed": True})
        created = []

        class _StubEngine:
            def __init__(self, ctx, config):
                self.ctx = ctx
                self.config = config
                created.append(self)

            def open(self):
                return opener()

            def close(self):
                return closer()

            def generate(self, prompts, max_new_tokens, seed):
                return gen(prompts, max_new_tokens, seed)

            def generate_continuous(self, requests, *, slot_capacity, per_request_rng=True):
                raise NotImplementedError

        mod = types.ModuleType("megatron_kl0")
        if version is not None:
            mod.__version__ = version
        mod.KL0Config = SimpleNamespace
        mod.RuntimeContext = SimpleNamespace
        mod.KL0Engine = _StubEngine
        mod.RolloutRequest = SimpleNamespace
        mod.make_request_seed = lambda b, s, i: b + s + i
        mod.reset_cpu_sync_group = Mock()
        if with_moe_caps:
            mod.VALID_MOE_DISPATCHERS = ("alltoall", "deepep")
            mod.VALID_MOE_EXPERT_GEMMS = ("te", "deepgemm")
        if with_default_moe_caps:
            mod.DEFAULT_MOE_DISPATCHER = "deepep"
            mod.DEFAULT_MOE_EXPERT_GEMM = "deepgemm"
        return mod, created, opener, closer, gen

    def test_sharing_and_cleanup(self):
        mod, created, opener, closer, gen = self._make_stub_module()
        cfg = SimpleNamespace(rollout_backend="piecewise_graph")
        with patch.dict(sys.modules, {"megatron_kl0": mod}):
            with shared_megatron(self.ctx, cfg) as generate:
                result = generate({"q": [1]}, **self.kw)
                self.assertEqual(result, [Trace("q", "1", (1, 2), (-1.0,))])
                self.assertEqual(len(created), 1)
                self.assertIs(created[0].ctx.model, self.model)
                self.assertIs(created[0].config, cfg)
                opener.assert_called_once()
                gen.assert_called_once_with([(1,)], 1, 123)
                gen.side_effect = RuntimeError("decode")
                with self.assertRaisesRegex(RuntimeError, "decode"):
                    generate({"q": [1]}, **self.kw)
                self.model.train.assert_called_with(True)
                self.ctx.model = Mock()
                with self.assertRaisesRegex(RuntimeError, "no longer active"):
                    generate({"q": [1]}, **self.kw)
            closer.assert_called_once()
            self.ctx.model = self.model
            with self.assertRaises(RuntimeError):
                generate({"q": [1]}, **self.kw)

    def test_missing_or_incompatible_megatron_kl0_fails_explicitly(self):
        cfg = SimpleNamespace(rollout_backend="piecewise_graph")
        with patch.dict(sys.modules, {"megatron_kl0": None}):
            with self.assertRaisesRegex(ImportError, REQUIRED_MEGATRON_KL0_VERSION):
                load_megatron_kl0()
            with self.assertRaisesRegex(ImportError, "not installed"):
                with shared_megatron(self.ctx, cfg):
                    pass

        old_mod, *_ = self._make_stub_module(version="0.1.0")
        with patch.dict(sys.modules, {"megatron_kl0": old_mod}):
            with self.assertRaisesRegex(ImportError, "0.1.0"):
                load_megatron_kl0()

        incomplete = types.ModuleType("megatron_kl0")
        incomplete.__version__ = "0.2.0"
        incomplete.KL0Config = SimpleNamespace
        with patch.dict(sys.modules, {"megatron_kl0": incomplete}):
            with self.assertRaisesRegex(ImportError, "missing top-level symbol"):
                load_megatron_kl0()

        bad_engine_mod, *_ = self._make_stub_module(version="0.2.0")
        bad_engine_mod.KL0Engine = type("BrokenEngine", (), {"open": lambda self: None})
        with patch.dict(sys.modules, {"megatron_kl0": bad_engine_mod}):
            with self.assertRaisesRegex(ImportError, "missing method"):
                load_megatron_kl0()

        # Metadata version mismatch is caught when __version__ is unset on an on-disk module.
        no_ver_mod, *_ = self._make_stub_module(version=None)
        no_ver_mod.__file__ = "/fake/site-packages/megatron_kl0/__init__.py"
        with patch.dict(sys.modules, {"megatron_kl0": no_ver_mod}):
            with patch("importlib.metadata.version", return_value="0.1.0"):
                with self.assertRaisesRegex(ImportError, "0.1.0"):
                    load_megatron_kl0()

        # Pre-MoE old 0.2.0 build fails closed on default deepep+deepgemm, succeeds on explicit compat/alltoall+te.
        pre_moe_mod, *_ = self._make_stub_module(version="0.2.0", with_moe_caps=False, with_default_moe_caps=False)
        with patch.dict(sys.modules, {"megatron_kl0": pre_moe_mod}):
            with patch.dict(os.environ, {}, clear=False):
                for k in ("KL0_PRESET", "ROLLOUT_BACKEND", "MOE_DISPATCHER", "MOE_EXPERT_GEMM"):
                    os.environ.pop(k, None)
                with self.assertRaisesRegex(ImportError, "VALID_MOE_DISPATCHERS"):
                    load_megatron_kl0()
            with patch.dict(os.environ, {"KL0_PRESET": "compat"}, clear=False):
                os.environ.pop("MOE_DISPATCHER", None)
                os.environ.pop("MOE_EXPERT_GEMM", None)
                api_compat = load_megatron_kl0()
                self.assertEqual(api_compat.version, "0.2.0")

        # Older 0.2.0 build with VALID_MOE_* but legacy alltoall+te defaults fails closed when relying on defaults.
        legacy_def_mod, *_ = self._make_stub_module(version="0.2.0", with_moe_caps=True, with_default_moe_caps=False)
        with patch.dict(sys.modules, {"megatron_kl0": legacy_def_mod}):
            with patch.dict(os.environ, {}, clear=False):
                for k in ("KL0_PRESET", "ROLLOUT_BACKEND", "MOE_DISPATCHER", "MOE_EXPERT_GEMM"):
                    os.environ.pop(k, None)
                with self.assertRaisesRegex(ImportError, "DEFAULT_MOE_"):
                    load_megatron_kl0()
            # Explicit MOE_DISPATCHER + MOE_EXPERT_GEMM works on that build!
            with patch.dict(
                os.environ,
                {"MOE_DISPATCHER": "deepep", "MOE_EXPERT_GEMM": "deepgemm"},
                clear=False,
            ):
                api_exp = load_megatron_kl0()
                self.assertEqual(api_exp.version, "0.2.0")

    def test_base_package_works_without_megatron_kl0_or_torch(self):
        # Disable site packages and the caller's PYTHONPATH in the child.
        code = """
import sys
sys.path.insert(0, sys.argv[1])
import slime_kl0
from slime_kl0.backends.megatron import load_megatron_kl0
from slime_kl0.integrations.slime import configure_kl0, from_sample
assert 'torch' not in sys.modules
assert 'megatron_kl0' not in sys.modules
try:
    load_megatron_kl0()
except ImportError as exc:
    assert '0.2.0' in str(exc), str(exc)
else:
    raise AssertionError('expected ImportError without megatron_kl0')
"""
        subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT / "src")], check=True)


class Vector(list):
    def tolist(self):
        return list(self)
