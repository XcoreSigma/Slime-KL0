# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Unit and GPU regression tests for FLA Triton autotune pinning (strict KL0 across NB buckets)."""
from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

from slime_kl0.megatron.config import KL0Config
from slime_kl0.megatron.determinism.fla_autotune import (
    PIN_SPECS,
    _PinSpec,
    install as install_fla_autotune,
    select_pinned_config,
    unwrap_autotuner,
)
from slime_kl0.megatron.installer import install_kl0


class _FakeConfig:
    def __init__(self, kwargs, num_warps=4):
        self.kwargs = dict(kwargs)
        self.num_warps = num_warps

    def __repr__(self):
        return f"FakeConfig({self.kwargs}, num_warps={self.num_warps})"


class _FakeAutotuner:
    def __init__(self, configs, cache=None):
        self.configs = list(configs)
        self.cache = dict(cache or {})


class _FakeHeuristics:
    def __init__(self, fn):
        self.fn = fn


class TestFlaAutotuneCPU(unittest.TestCase):
    def test_unwrap_heuristics_and_select_config(self):
        c_bad = _FakeConfig({"BT": 8}, num_warps=8)
        c_pref = _FakeConfig({"BT": 8}, num_warps=2)
        c_other = _FakeConfig({"BT": 16}, num_warps=4)
        at = _FakeAutotuner([c_bad, c_pref, c_other], cache={("k",): c_bad})
        wrapped = _FakeHeuristics(_FakeHeuristics(at))

        self.assertIs(unwrap_autotuner(wrapped), at)
        self.assertIsNone(unwrap_autotuner(object()))

        spec = _PinSpec("m", "k", (("BT", 8),), preferred_num_warps=2, max_threads_per_row=16)
        self.assertIs(select_pinned_config(at.configs, spec), c_pref)

        # Fallback avoids unsafe >= 32 threads/row configs when preferred config is absent.
        self.assertIs(select_pinned_config([c_bad, c_other], spec), c_other)

        # Rejects config list containing only unsafe >= 32 threads/row configs.
        with self.assertRaises(RuntimeError):
            select_pinned_config([c_bad], spec)

    def test_install_restore_and_optional_module(self):
        c_bad = _FakeConfig({"BT": 8}, num_warps=8)
        c_good = _FakeConfig({"BT": 8}, num_warps=2)
        c_kda = _FakeConfig({"BH": 2}, num_warps=1)
        c_kda_alt = _FakeConfig({"BH": 4}, num_warps=4)

        at_l2 = _FakeAutotuner([c_bad, c_good], cache={(128, 1): c_bad})
        at_opt = _FakeAutotuner([c_kda_alt, c_kda], cache={(128, 64, 64): c_kda_alt})

        mod_a = types.ModuleType("_fake_fla_l2")
        mod_a.l2_kernel = _FakeHeuristics(at_l2)
        mod_opt = types.ModuleType("_fake_causal_opt")
        mod_opt.kda_kernel = at_opt

        specs = (
            _PinSpec("_fake_fla_l2", "l2_kernel", (("BT", 8),), preferred_num_warps=2, max_threads_per_row=16),
            _PinSpec("_fake_causal_opt", "kda_kernel", (("BH", 2),), preferred_num_warps=1, optional=True),
        )

        # Without optional module loaded: pins mod_a cleanly and skips optional.
        with patch.dict(sys.modules, {"_fake_fla_l2": mod_a}, clear=False):
            sys.modules.pop("_fake_causal_opt", None)
            pinned, restore = install_fla_autotune(specs)
            self.assertEqual(list(pinned.keys()), ["_fake_fla_l2.l2_kernel"])
            self.assertEqual(at_l2.configs, [c_good])
            self.assertEqual(at_l2.cache, {})
            restore()
            self.assertEqual(at_l2.configs, [c_bad, c_good])
            self.assertEqual(at_l2.cache, {(128, 1): c_bad})

        # With optional module loaded: pins both and restores both.
        with patch.dict(sys.modules, {"_fake_fla_l2": mod_a, "_fake_causal_opt": mod_opt}, clear=False):
            pinned, restore = install_fla_autotune(specs)
            self.assertEqual(len(pinned), 2)
            self.assertEqual(at_l2.configs, [c_good])
            self.assertEqual(at_opt.configs, [c_kda])
            self.assertEqual(at_opt.cache, {})
            restore()
            self.assertEqual(at_l2.configs, [c_bad, c_good])
            self.assertEqual(at_opt.configs, [c_kda_alt, c_kda])
            self.assertEqual(at_opt.cache, {(128, 64, 64): c_kda_alt})

    def test_install_atomic_rollback_on_partial_failure(self):
        c1 = _FakeConfig({"BT": 8}, num_warps=2)
        c2 = _FakeConfig({"BT": 16}, num_warps=4)
        at_ok = _FakeAutotuner([c1, c2], cache={"k": c2})
        mod_ok = types.ModuleType("_fake_ok_mod")
        mod_ok.ok_kernel = at_ok
        mod_bad = types.ModuleType("_fake_bad_mod")

        specs = (
            _PinSpec("_fake_ok_mod", "ok_kernel", (("BT", 8),), preferred_num_warps=2, max_threads_per_row=16),
            _PinSpec("_fake_bad_mod", "missing_kernel", (("BT", 8),), preferred_num_warps=2),
        )
        with patch.dict(sys.modules, {"_fake_ok_mod": mod_ok, "_fake_bad_mod": mod_bad}, clear=False):
            with self.assertRaises(AttributeError):
                install_fla_autotune(specs)
        # Earlier autotuner must be rolled back completely.
        self.assertEqual(at_ok.configs, [c1, c2])
        self.assertEqual(at_ok.cache, {"k": c2})

    def test_install_kl0_records_and_uninstalls_fla_autotune(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_bf16_reduced_precision_reduction=True))
        )
        restored = []
        cfg = KL0Config(
            dsa_backward="atomic",
            causal_kda=False,
            pin_fla_autotune=True,
            stable_dsa_index=False,
            tiled_linear=False,
            tiled_mhc=False,
            tiled_router=False,
            tiled_indexer=False,
            disable_bf16_reduced_precision=True,
            moe_capacity_rows=0,
            response_only_logprob=False,
            sparse_output_layer=False,
            triton_det_logprob=False,
            fast_mhc=False,
            fast_dsa=False,
            fast_moe_pad=False,
            piecewise_graph_decode=False,
            moe_mask_dummy=False,
        )
        with patch.dict(sys.modules, {"torch": fake_torch}), patch.object(
            KL0Config, "validate", return_value=cfg
        ), patch(
            "slime_kl0.megatron.determinism.fla_autotune.install",
            return_value=({"fla.modules.l2norm.l2norm_fwd_kernel": "BT: 8, num_warps: 2"}, lambda: restored.append(1)),
        ):
            report = install_kl0(model=None, config=cfg)
            self.assertIn("fla_autotune", report)
            report.uninstall()
        self.assertEqual(restored, [1])


class TestFlaAutotuneGPU(unittest.TestCase):
    def test_pinned_fla_l2norm_and_norm_gate_are_nb_bucket_invariant(self):
        try:
            import torch
            import triton  # noqa: F401
            from fla.modules.fused_norm_gate import layer_norm_gated_fwd, layer_norm_gated_fwd_kernel
            from fla.modules.l2norm import l2norm_fwd, l2norm_fwd_kernel
        except ImportError:
            self.skipTest("Requires GPU container deps (torch, triton, fla)")
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA GPU")

        at_l2 = unwrap_autotuner(l2norm_fwd_kernel)
        at_ng = unwrap_autotuner(layer_norm_gated_fwd_kernel)
        orig_l2_len = len(at_l2.configs)
        orig_ng_len = len(at_ng.configs)
        self.assertGreater(orig_l2_len, 1)
        self.assertGreater(orig_ng_len, 1)

        pinned, restore = install_fla_autotune(PIN_SPECS)
        try:
            self.assertEqual(len(at_l2.configs), 1)
            self.assertEqual(len(at_ng.configs), 1)
            self.assertIn("fla.modules.l2norm.l2norm_fwd_kernel", pinned)
            self.assertIn("fla.modules.fused_norm_gate.layer_norm_gated_fwd_kernel", pinned)

            torch.manual_seed(0)
            # Construct T > 2048 * 32 * 2 (NB=3) and compare slices at NB=1 (decode), NB=2 (prefill), NB=3 (train).
            # 2064 tokens * 64 heads = 132,096 rows -> NB=3.
            x_full = torch.randn(1, 2064, 64, 128, dtype=torch.bfloat16, device="cuda")
            y_train, _ = l2norm_fwd(x_full)
            y_prefill, _ = l2norm_fwd(x_full[:, :2048])
            y_decode, _ = l2norm_fwd(x_full[:, 2048:2064])

            self.assertTrue(torch.equal(y_train[:, :2048].view(torch.uint8), y_prefill.view(torch.uint8)))
            self.assertTrue(torch.equal(y_train[:, 2048:2064].view(torch.uint8), y_decode.view(torch.uint8)))

            # Same NB=1 vs NB=2 vs NB=3 invariance check for layer_norm_gated_fwd.
            g_full = torch.randn_like(x_full)
            w = torch.randn(128, dtype=torch.bfloat16, device="cuda")
            n_train = layer_norm_gated_fwd(
                x_full.reshape(-1, 128), g_full.reshape(-1, 128), w, None, is_rms_norm=True
            )[0].reshape(1, 2064, 64, 128)
            n_decode = layer_norm_gated_fwd(
                x_full[:, 2048:2064].reshape(-1, 128),
                g_full[:, 2048:2064].reshape(-1, 128),
                w,
                None,
                is_rms_norm=True,
            )[0].reshape(1, 16, 64, 128)
            self.assertTrue(torch.equal(n_train[:, 2048:2064].view(torch.uint8), n_decode.view(torch.uint8)))
        finally:
            restore()

        self.assertEqual(len(at_l2.configs), orig_l2_len)
        self.assertEqual(len(at_ng.configs), orig_ng_len)


if __name__ == "__main__":
    unittest.main()
