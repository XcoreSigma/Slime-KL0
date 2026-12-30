# Modified for Slime-KL0.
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

    def test_pin_specs_include_causal_conv1d_and_kda_bwd_cumsum_kernels(self):
        names = {(s.module_name, s.attr_name) for s in PIN_SPECS}
        expected = {
            ("fla.modules.conv.triton.kernels", "causal_conv1d_fwd_kernel"),
            ("fla.modules.conv.triton.kernels", "causal_conv1d_bwd_kernel"),
            ("fla.modules.conv.triton.kernels", "causal_conv1d_update_kernel"),
            ("fla.ops.kda.gate", "kda_gate_fwd_kernel"),
            ("fla.ops.kda.gate", "kda_gate_bwd_kernel"),
            ("fla.ops.utils.cumsum", "chunk_local_cumsum_vector_kernel"),
            ("fla.ops.kda.wy_fast", "recompute_w_u_fwd_kda_kernel"),
            ("fla.ops.kda.wy_fast", "prepare_wy_repr_bwd_kda_kernel"),
            ("fla.ops.common.chunk_delta_h", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"),
            ("fla.ops.common.chunk_delta_h", "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64"),
            ("fla.ops.gla.chunk", "chunk_gla_fwd_kernel_o"),
            ("fla.ops.kda.chunk_bwd", "chunk_kda_bwd_kernel_dAv"),
            ("fla.ops.kda.chunk_bwd", "chunk_kda_bwd_kernel_wy_dqkg_fused"),
            ("fla.ops.kda.chunk_intra", "chunk_kda_bwd_kernel_intra"),
        }
        self.assertTrue(expected.issubset(names), f"Missing specs: {expected - names}")

        # Verify conv1d specs select the canonical (BD=64, num_warps=4) config and restore cleanly.
        c_alt = _FakeConfig({"BD": 16}, num_warps=32)
        c_pref = _FakeConfig({"BD": 64}, num_warps=4)
        at_fwd = _FakeAutotuner([c_alt, c_pref], cache={("k",): c_alt})
        at_bwd = _FakeAutotuner([c_alt, c_pref], cache={("k",): c_alt})
        at_upd = _FakeAutotuner([c_alt, c_pref], cache={("k",): c_alt})
        conv_mod = types.ModuleType("fla.modules.conv.triton.kernels")
        conv_mod.causal_conv1d_fwd_kernel = _FakeHeuristics(at_fwd)
        conv_mod.causal_conv1d_bwd_kernel = _FakeHeuristics(at_bwd)
        conv_mod.causal_conv1d_update_kernel = _FakeHeuristics(at_upd)

        # Verify kda_gate_bwd_kernel selects ({}, num_warps=4) and restores cleanly.
        g_alt = _FakeConfig({}, num_warps=8)
        g_pref = _FakeConfig({}, num_warps=4)
        at_gate_bwd = _FakeAutotuner([g_alt, g_pref], cache={("g",): g_alt})
        gate_mod = types.ModuleType("fla.ops.kda.gate")
        gate_mod.kda_gate_bwd_kernel = _FakeHeuristics(at_gate_bwd)

        # Verify chunk_local_cumsum_vector_kernel selects (BS=32, num_warps=4) over BS=64.
        cs_alt = _FakeConfig({"BS": 64}, num_warps=4)
        cs_pref = _FakeConfig({"BS": 32}, num_warps=4)
        at_cumsum = _FakeAutotuner([cs_alt, cs_pref], cache={("cs",): cs_alt})
        cumsum_mod = types.ModuleType("fla.ops.utils.cumsum")
        cumsum_mod.chunk_local_cumsum_vector_kernel = _FakeHeuristics(at_cumsum)

        target_specs = tuple(
            s
            for s in PIN_SPECS
            if s.module_name in {"fla.modules.conv.triton.kernels", "fla.ops.utils.cumsum"}
            or (s.module_name == "fla.ops.kda.gate" and s.attr_name == "kda_gate_bwd_kernel")
        )
        with patch.dict(
            sys.modules,
            {
                "fla.modules.conv.triton.kernels": conv_mod,
                "fla.ops.kda.gate": gate_mod,
                "fla.ops.utils.cumsum": cumsum_mod,
            },
            clear=False,
        ):
            pinned, restore = install_fla_autotune(target_specs)
            self.assertEqual(len(pinned), 5)
            self.assertEqual(at_fwd.configs, [c_pref])
            self.assertEqual(at_bwd.configs, [c_pref])
            self.assertEqual(at_upd.configs, [c_pref])
            self.assertEqual(at_gate_bwd.configs, [g_pref])
            self.assertEqual(at_cumsum.configs, [cs_pref])
            self.assertEqual(at_bwd.cache, {})
            self.assertEqual(at_gate_bwd.cache, {})
            self.assertEqual(at_cumsum.cache, {})
            restore()
            self.assertEqual(at_fwd.configs, [c_alt, c_pref])
            self.assertEqual(at_bwd.configs, [c_alt, c_pref])
            self.assertEqual(at_upd.configs, [c_alt, c_pref])
            self.assertEqual(at_gate_bwd.configs, [g_alt, g_pref])
            self.assertEqual(at_cumsum.configs, [cs_alt, cs_pref])
            self.assertEqual(at_bwd.cache, {("k",): c_alt})
            self.assertEqual(at_gate_bwd.cache, {("g",): g_alt})
            self.assertEqual(at_cumsum.cache, {("cs",): cs_alt})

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

    def test_pinned_causal_conv1d_bwd_is_deterministic_and_preserves_packed_boundaries(self):
        try:
            import torch
            import torch.nn.functional as F
            import triton  # noqa: F401
            from fla.modules import ShortConvolution
            from fla.modules.conv.triton.kernels import (
                causal_conv1d_bwd_kernel,
                causal_conv1d_fwd_kernel,
                causal_conv1d_update_kernel,
            )
        except ImportError:
            self.skipTest("Requires GPU container deps (torch, triton, fla)")
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA GPU")

        at_fwd = unwrap_autotuner(causal_conv1d_fwd_kernel)
        at_bwd = unwrap_autotuner(causal_conv1d_bwd_kernel)
        at_upd = unwrap_autotuner(causal_conv1d_update_kernel)
        orig_lens = (len(at_fwd.configs), len(at_bwd.configs), len(at_upd.configs))
        self.assertGreater(orig_lens[1], 1)

        pinned, restore = install_fla_autotune(PIN_SPECS)
        try:
            self.assertEqual(len(at_fwd.configs), 1)
            self.assertEqual(len(at_bwd.configs), 1)
            self.assertEqual(len(at_upd.configs), 1)
            self.assertIn("fla.modules.conv.triton.kernels.causal_conv1d_bwd_kernel", pinned)

            torch.manual_seed(7)
            cu_list = [0, 17, 145, 300]
            T, D, W = cu_list[-1], 256, 4
            cu = torch.tensor(cu_list, dtype=torch.int32, device="cuda")
            x_base = torch.randn(1, T, D, dtype=torch.bfloat16, device="cuda")
            dy = torch.randn(1, T, D, dtype=torch.bfloat16, device="cuda")
            conv = ShortConvolution(D, W, bias=False, activation="silu", device="cuda", dtype=torch.bfloat16)

            # Packed variable-length FP64 reference (strict isolation across cu_seqlens segments).
            x64 = x_base.detach().double().requires_grad_(True)
            w64 = conv.weight.detach().squeeze(1).double().requires_grad_(True)
            segs = []
            for bos, eos in zip(cu_list[:-1], cu_list[1:]):
                seg = x64[0, bos:eos].transpose(0, 1).unsqueeze(0)
                seg_out = F.silu(F.conv1d(F.pad(seg, (W - 1, 0)), w64.unsqueeze(1), groups=D))
                segs.append(seg_out.squeeze(0).transpose(0, 1))
            y64 = torch.cat(segs, dim=0).unsqueeze(0)
            y64.backward(dy.detach().double())

            dx_ref = None
            dw_ref = None
            for _ in range(5):
                x = x_base.clone().requires_grad_(True)
                conv.zero_grad(set_to_none=True)
                y, _ = conv(x, cu_seqlens=cu)
                y.backward(dy)
                if dx_ref is None:
                    dx_ref = x.grad.detach().clone()
                    dw_ref = conv.weight.grad.detach().clone()
                    self.assertLess((y.double() - y64).abs().max().item(), 5e-2)
                    self.assertLess((dx_ref.double() - x64.grad).abs().max().item(), 5e-2)
                    self.assertLess((dw_ref.squeeze(1).double() - w64.grad).abs().max().item(), 2e-1)
                else:
                    self.assertTrue(torch.equal(x.grad.view(torch.int16), dx_ref.view(torch.int16)))
                    self.assertTrue(torch.equal(conv.weight.grad.view(torch.int16), dw_ref.view(torch.int16)))
        finally:
            restore()

        self.assertEqual((len(at_fwd.configs), len(at_bwd.configs), len(at_upd.configs)), orig_lens)

    def test_pinned_chunk_local_cumsum_reverse_is_deterministic_across_repeats(self):
        try:
            import torch
            import triton  # noqa: F401
            from fla.ops.utils.cumsum import chunk_local_cumsum, chunk_local_cumsum_vector_kernel
        except ImportError:
            self.skipTest("Requires GPU container deps (torch, triton, fla)")
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA GPU")

        at_cs = unwrap_autotuner(chunk_local_cumsum_vector_kernel)
        orig_len = len(at_cs.configs)
        self.assertGreater(orig_len, 1)

        pinned, restore = install_fla_autotune(PIN_SPECS)
        try:
            self.assertEqual(len(at_cs.configs), 1)
            self.assertIn("fla.ops.utils.cumsum.chunk_local_cumsum_vector_kernel", pinned)
            self.assertEqual(at_cs.configs[0].kwargs.get("BS"), 32)

            torch.manual_seed(11)
            cu = torch.tensor([0, 31, 145, 300], dtype=torch.int32, device="cuda")
            dg = torch.randn(1, 300, 16, 128, dtype=torch.float32, device="cuda")
            ref = chunk_local_cumsum(dg, chunk_size=64, reverse=True, cu_seqlens=cu)
            for _ in range(5):
                out = chunk_local_cumsum(dg, chunk_size=64, reverse=True, cu_seqlens=cu)
                self.assertTrue(torch.equal(out.view(torch.int32), ref.view(torch.int32)))
        finally:
            restore()

        self.assertEqual(len(at_cs.configs), orig_len)


if __name__ == "__main__":
    unittest.main()
