# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Pure-Python tests for KL0Config parsing, validation, and package syntax integrity."""
import ast
from dataclasses import fields
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from slime_kl0.megatron.config import KL0Config


class TestConfigAndIntegrity(unittest.TestCase):
    def test_defaults_valid(self):
        cfg = KL0Config().validate()
        self.assertEqual(cfg.dsa_backward, "persistent")
        self.assertEqual(cfg.train_moe_pad, "floor")
        self.assertEqual(cfg.rollout_moe_pad, "active")
        self.assertTrue(cfg.response_only_logprob)
        self.assertTrue(cfg.pin_fla_autotune)
        self.assertTrue(cfg.fast_mhc)
        self.assertTrue(cfg.fast_dsa)
        self.assertTrue(cfg.fast_moe_pad)
        self.assertTrue(cfg.piecewise_graph_decode)
        self.assertTrue(cfg.moe_mask_dummy)

    def test_legacy_positional_argument_order_preserved(self):
        # Positional construction from a363422 must keep all legacy slots intact
        # and leave newly appended pin_fla_autotune enabled by default.
        cfg = KL0Config("persistent", 132, 512, 1200, True, True, False)
        self.assertEqual(cfg.dsa_backward, "persistent")
        self.assertEqual(cfg.persistent_ctas, 132)
        self.assertEqual(cfg.persistent_threads, 512)
        self.assertEqual(cfg.persistent_workspace_mib, 1200)
        self.assertTrue(cfg.check_dsa_indices)
        self.assertTrue(cfg.causal_kda)
        self.assertFalse(cfg.stable_dsa_index)
        self.assertTrue(cfg.pin_fla_autotune)

        legacy_prefix = [
            "dsa_backward",
            "persistent_ctas",
            "persistent_threads",
            "persistent_workspace_mib",
            "check_dsa_indices",
            "causal_kda",
            "stable_dsa_index",
            "tiled_linear",
            "tiled_mhc",
            "tiled_router",
            "tiled_indexer",
            "disable_bf16_reduced_precision",
            "train_moe_pad",
            "rollout_moe_pad",
            "moe_capacity_rows",
            "response_only_logprob",
            "sparse_output_layer",
            "triton_det_logprob",
            "fast_mhc",
            "fast_dsa",
            "fast_moe_pad",
            "piecewise_graph_decode",
            "moe_mask_dummy",
            "cache_tile",
            "compact_decode",
            "reuse_kda_bounds",
            "rollout_backend",
            "mem_fraction",
            "triton_pin_mode",
        ]
        actual_names = [f.name for f in fields(KL0Config)]
        self.assertEqual(actual_names[: len(legacy_prefix)], legacy_prefix)
        self.assertEqual(actual_names[len(legacy_prefix) :], ["pin_fla_autotune"])

    def test_env_overrides(self):
        env = {
            "DSA_BACKEND": "blocked",
            "TRAIN_PAD": "fixed",
            "MOE_PAD": "bucket",
            "EXPERT_ROWS": "4096",
            "RESP_ONLY_LP": "0",
            "CAUSAL_DIAG": "false",
            "PIN_FLA_AUTOTUNE": "0",
            "FAST_MHC": "0",
            "FAST_DSA": "0",
            "PIECEWISE_GRAPH": "0",
            "FAST_MOE_PAD": "0",
            "MOE_MASK_DUMMY": "0",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = KL0Config.from_env()
        self.assertEqual(cfg.dsa_backward, "blocked")
        self.assertEqual(cfg.train_moe_pad, "fixed")
        self.assertEqual(cfg.rollout_moe_pad, "bucket")
        self.assertEqual(cfg.moe_capacity_rows, 4096)
        self.assertFalse(cfg.response_only_logprob)
        self.assertFalse(cfg.causal_kda)
        self.assertFalse(cfg.pin_fla_autotune)
        self.assertFalse(cfg.fast_mhc)
        self.assertFalse(cfg.fast_dsa)
        self.assertFalse(cfg.piecewise_graph_decode)
        self.assertFalse(cfg.fast_moe_pad)
        self.assertFalse(cfg.moe_mask_dummy)

    def test_presets_and_env(self):
        default_cfg = KL0Config.preset("default")
        self.assertTrue(
            default_cfg.fast_mhc
            and default_cfg.fast_dsa
            and default_cfg.fast_moe_pad
            and default_cfg.triton_det_logprob
        )
        self.assertEqual(default_cfg.rollout_backend, "piecewise_graph")

        compat = KL0Config.preset("compat")
        self.assertFalse(compat.fast_mhc)
        self.assertFalse(compat.fast_dsa)
        self.assertFalse(compat.fast_moe_pad)
        self.assertFalse(compat.triton_det_logprob)
        self.assertFalse(compat.piecewise_graph_decode)
        self.assertFalse(compat.moe_mask_dummy)
        self.assertEqual(compat.rollout_backend, "seq")

        with patch.dict(os.environ, {"KL0_PRESET": "compat", "MEM_FRACTION": "0.75"}, clear=False):
            os.environ.pop("ROLLOUT_BACKEND", None)
            cfg = KL0Config.from_env()
        self.assertFalse(cfg.fast_mhc)
        self.assertFalse(cfg.triton_det_logprob)
        self.assertEqual(cfg.rollout_backend, "seq")
        self.assertAlmostEqual(cfg.mem_fraction, 0.75)

        with patch.dict(os.environ, {"ROLLOUT_BACKEND": "native_train"}, clear=False):
            cfg_native = KL0Config.from_env()
        self.assertEqual(cfg_native.rollout_backend, "native_train")

        with patch.dict(os.environ, {"PIECEWISE_GRAPH": "0", "ROLLOUT_BACKEND": ""}, clear=False):
            os.environ.pop("KL0_PRESET", None)
            cfg_eager = KL0Config.from_env()
        self.assertEqual(cfg_eager.rollout_backend, "batched_eager")

        with self.assertRaises(ValueError):
            KL0Config.preset("nonexistent")
        with self.assertRaises(ValueError):
            KL0Config.preset("p2")

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            KL0Config(dsa_backward="unknown").validate()
        with self.assertRaises(ValueError):
            KL0Config(train_moe_pad="bad").validate()
        with self.assertRaises(ValueError):
            KL0Config(cache_tile=0).validate()
        with self.assertRaises(ValueError):
            KL0Config(rollout_backend="bad").validate()
        with self.assertRaises(ValueError):
            KL0Config(mem_fraction=1.5).validate()

    def test_all_python_sources_parse_cleanly(self):
        repo_root = Path(__file__).resolve().parent.parent
        py_files = list((repo_root / "src").rglob("*.py")) + list((repo_root / "tests").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 20)
        checked_mods = (
            "torch",
            "os",
            "F",
            "tl",
            "triton",
            "dist",
            "math",
            "json",
            "re",
            "time",
            "np",
            "Path",
            "blake3",
            "sys",
            "functools",
        )
        for path in py_files:
            tree = ast.parse(path.read_text(), filename=str(path))
            imports: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        imports.add(alias.asname or alias.name)
            used = {
                node.value.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in checked_mods
            }
            missing = sorted(used - imports)
            self.assertEqual(missing, [], f"{path} references {missing} without importing them")

    def test_markdown_local_links_valid(self):
        import re

        repo_root = Path(__file__).resolve().parent.parent
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        broken = []
        for md in sorted(repo_root.rglob("*.md")):
            for match in link_re.finditer(md.read_text()):
                href = match.group(1).split("#")[0].strip()
                if not href or href.startswith(("http://", "https://", "mailto:")):
                    continue
                if not (md.parent / href).resolve().exists():
                    broken.append((str(md.relative_to(repo_root)), href))
        self.assertEqual(broken, [], f"Broken markdown links found: {broken}")


if __name__ == "__main__":
    unittest.main()
