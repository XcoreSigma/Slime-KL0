"""Repository-wide AST, markdown link, and megatron_kl0 boundary checks."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestRepoIntegrity(unittest.TestCase):
    def test_all_python_sources_parse_cleanly(self):
        py_files = list((REPO_ROOT / "src").rglob("*.py")) + list((REPO_ROOT / "tests").rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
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
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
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
        link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        broken = []
        for md in sorted(REPO_ROOT.rglob("*.md")):
            for match in link_re.finditer(md.read_text(encoding="utf-8")):
                href = match.group(1).split("#")[0].strip()
                if not href or href.startswith(("http://", "https://", "mailto:")):
                    continue
                if not (md.parent / href).resolve().exists():
                    broken.append((str(md.relative_to(REPO_ROOT)), href))
        self.assertEqual(broken, [], f"Broken markdown links found: {broken}")

    def test_slime_adapters_use_only_top_level_megatron_kl0_api(self):
        violations: list[str] = []
        for root_name in ("src", "tests"):
            root = REPO_ROOT / root_name
            for path in sorted(root.rglob("*.py")):
                rel = path.relative_to(REPO_ROOT).as_posix()
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if (
                                alias.name == "slime_kl0.megatron"
                                or alias.name.startswith("slime_kl0.megatron.")
                                or alias.name == "slime_kl0.models"
                                or alias.name.startswith("slime_kl0.models.")
                            ):
                                violations.append(f"{rel}: imports removed {alias.name}")
                            if root_name == "src" and alias.name.startswith("megatron_kl0."):
                                violations.append(f"{rel}: imports private submodule {alias.name}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        if (
                            node.module == "slime_kl0.megatron"
                            or node.module.startswith("slime_kl0.megatron.")
                            or node.module == "slime_kl0.models"
                            or node.module.startswith("slime_kl0.models.")
                        ):
                            violations.append(f"{rel}: imports removed {node.module}")
                        if root_name == "src" and node.module.startswith("megatron_kl0."):
                            violations.append(f"{rel}: imports private submodule {node.module}")
        self.assertEqual(violations, [], "Boundary violations:\n" + "\n".join(violations))

    def test_no_legacy_provenance_headers(self):
        marker = "Modified for " + "Slime-KL0"
        checked = [
            *sorted((REPO_ROOT / "src").rglob("*.py")),
            *sorted((REPO_ROOT / "tests").rglob("*.py")),
            *sorted((REPO_ROOT / "scripts").glob("*.sh")),
            *sorted(REPO_ROOT.rglob("*.md")),
        ]
        offenders = [
            path.relative_to(REPO_ROOT).as_posix()
            for path in checked
            if marker in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(offenders, [], f"Legacy provenance markers remain: {offenders}")

    def test_scripts_require_megatron_kl0_and_resolve_e2e_env(self):
        script = REPO_ROOT / "scripts" / "run_e2e.sh"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_bin = td_path / "bin"
            fake_bin.mkdir()
            torchrun_stub = fake_bin / "torchrun"
            torchrun_stub.write_text(
                "#!/bin/bash\n"
                "echo ROLLOUT_BACKEND=${ROLLOUT_BACKEND-<UNSET>}\n"
                "echo CASES=${CASES-<UNSET>}\n"
                "echo KL0_PRESET=${KL0_PRESET-<UNSET>}\n"
                "echo MOE_DISPATCHER=${MOE_DISPATCHER-<UNSET>}\n"
                "echo MOE_EXPERT_GEMM=${MOE_EXPERT_GEMM-<UNSET>}\n"
                "echo DET_MODE=${DET_MODE-<UNSET>}\n"
                "echo LP_CHUNK=${LP_CHUNK-<UNSET>}\n"
                "echo NVTE=${NVTE_ALLOW_NONDETERMINISTIC_ALGO-<UNSET>}\n"
                "echo ARGS=$*\n",
                encoding="utf-8",
            )
            torchrun_stub.chmod(0o755)

            base_env = {
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                "HF_CHECKPOINT": str(td_path / "hf"),
                "PROMPT_DATA": str(td_path / "prompts.jsonl"),
                "GPUS": "0,1,2,3",
            }

            # Missing megatron_kl0 fails closed before torchrun with actionable 0.2.0 message.
            missing_env = dict(base_env, RUN_DIR=str(td_path / "missing"))
            res_missing = subprocess.run(
                ["bash", str(script)],
                env=missing_env,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(res_missing.returncode, 0)
            self.assertIn("0.2.0", res_missing.stderr)

            # With a pre-MoE 0.2.0 stub, compat (alltoall+te) succeeds, while default deepep+deepgemm fails closed!
            fake_engine_root = td_path / "megatron_kl0_stub"
            stub_pkg = fake_engine_root / "src" / "megatron_kl0"
            stub_pkg.mkdir(parents=True)
            (stub_pkg / "__init__.py").write_text(
                '__version__ = "0.2.0"\n'
                "class KL0Config: pass\n"
                "class RuntimeContext: pass\n"
                "class RolloutRequest: pass\n"
                "class KL0Engine:\n"
                "    def open(self): pass\n"
                "    def close(self): pass\n"
                "    def generate(self, *a, **kw): pass\n"
                "    def generate_continuous(self, *a, **kw): pass\n"
                "def make_request_seed(*a, **kw): return 0\n"
                "def reset_cpu_sync_group(*a, **kw): pass\n",
                encoding="utf-8",
            )
            env_compat = dict(
                base_env,
                MEGATRON_KL0_ROOT=str(fake_engine_root),
                KL0_PRESET="compat",
                RUN_DIR=str(td_path / "compat"),
            )
            out = subprocess.check_output(["bash", str(script)], env=env_compat, text=True)
            parsed = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
            self.assertEqual(parsed["DET_MODE"], "1")
            self.assertEqual(parsed["LP_CHUNK"], "1")
            self.assertEqual(parsed["MOE_DISPATCHER"], "alltoall")
            self.assertEqual(parsed["MOE_EXPERT_GEMM"], "te")
            self.assertIn("-m megatron_kl0.bench.e2e", parsed["ARGS"])
            self.assertIn("--moe-token-dispatcher-type alltoall", parsed["ARGS"])
            self.assertIn("--deterministic-mode", parsed["ARGS"])

            # Default deepep+deepgemm fails closed on pre-MoE 0.2.0 stub.
            legacy_pre_moe = subprocess.run(
                ["bash", str(script)],
                env=dict(base_env, MEGATRON_KL0_ROOT=str(fake_engine_root), RUN_DIR=str(td_path / "legacy_pre_moe")),
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(legacy_pre_moe.returncode, 0)
            self.assertIn("VALID_MOE_DISPATCHERS", legacy_pre_moe.stderr)

            # Adding VALID_MOE_* alone (old 0.2.0 build with alltoall+te defaults) still rejects default launch,
            # while full capability stub with DEFAULT_MOE_* enables default deepep+deepgemm.
            with (stub_pkg / "__init__.py").open("a") as module:
                module.write('VALID_MOE_DISPATCHERS = ("alltoall", "deepep")\n')
                module.write('VALID_MOE_EXPERT_GEMMS = ("te", "deepgemm")\n')
                module.write('DEFAULT_MOE_DISPATCHER = "deepep"\n')
                module.write('DEFAULT_MOE_EXPERT_GEMM = "deepgemm"\n')

            # Verify parameterized 8L/16L model args, default deepep+deepgemm, and 2-node 16-GPU launch wiring.
            env_16gpu = dict(
                base_env,
                MEGATRON_KL0_ROOT=str(fake_engine_root),
                RUN_DIR=str(td_path / "scale16"),
                NUM_LAYERS="12",
                NNODES="2",
                NODE_RANK="1",
                MASTER_ADDR="10.0.0.1",
                NPROC="8",
                GPUS="0,1,2,3,4,5,6,7",
            )
            out_16 = subprocess.check_output(["bash", str(script)], env=env_16gpu, text=True)
            parsed_16 = dict(line.split("=", 1) for line in out_16.splitlines() if "=" in line)
            self.assertEqual(parsed_16["CASES"], "16:16,512:16,512:64")
            self.assertEqual(parsed_16["MOE_DISPATCHER"], "deepep")
            self.assertEqual(parsed_16["MOE_EXPERT_GEMM"], "deepgemm")
            self.assertIn("--nnodes=2", parsed_16["ARGS"])
            self.assertIn("--node-rank=1", parsed_16["ARGS"])
            self.assertIn("--nproc-per-node=8", parsed_16["ARGS"])
            self.assertIn("--num-layers 12", parsed_16["ARGS"])
            self.assertIn("--moe-layer-freq [0]*3+[1]*9", parsed_16["ARGS"])
            self.assertIn("--expert-model-parallel-size 16", parsed_16["ARGS"])
            self.assertIn("--actor-num-nodes 2", parsed_16["ARGS"])
            self.assertIn("--actor-num-gpus-per-node 8", parsed_16["ARGS"])
            self.assertIn(
                "--moe-token-dispatcher-type flex --moe-enable-deepep --moe-flex-dispatcher-backend deepep",
                parsed_16["ARGS"],
            )

            kl0_script = REPO_ROOT / "scripts" / "run_kl0.sh"
            env_kl0_8l = dict(
                base_env,
                MEGATRON_KL0_ROOT=str(fake_engine_root),
                RUN_DIR=str(td_path / "kl0_8l"),
                NUM_LAYERS="8",
                NPROC="8",
                GPUS="0,1,2,3,4,5,6,7",
            )
            out_kl0 = subprocess.check_output(["bash", str(kl0_script)], env=env_kl0_8l, text=True)
            parsed_kl0 = dict(line.split("=", 1) for line in out_kl0.splitlines() if "=" in line)
            self.assertIn("-m megatron_kl0.training.trainer", parsed_kl0["ARGS"])
            self.assertIn("--num-layers 8", parsed_kl0["ARGS"])
            self.assertIn("--moe-layer-freq [0]*3+[1]*5", parsed_kl0["ARGS"])
            self.assertIn("--expert-model-parallel-size 8", parsed_kl0["ARGS"])
            self.assertEqual(parsed_kl0["MOE_DISPATCHER"], "deepep")
            self.assertEqual(parsed_kl0["MOE_EXPERT_GEMM"], "deepgemm")
            self.assertIn(
                "--moe-token-dispatcher-type flex --moe-enable-deepep --moe-flex-dispatcher-backend deepep",
                parsed_kl0["ARGS"],
            )

            # Single-flag overrides and native_train defaults / invalid combo rejection.
            env_single_override = dict(
                base_env,
                MEGATRON_KL0_ROOT=str(fake_engine_root),
                RUN_DIR=str(td_path / "e2e_only_a2a"),
                MOE_DISPATCHER="alltoall",
            )
            p_ov = dict(
                line.split("=", 1)
                for line in subprocess.check_output(["bash", str(script)], env=env_single_override, text=True).splitlines()
                if "=" in line
            )
            self.assertEqual((p_ov["MOE_DISPATCHER"], p_ov["MOE_EXPERT_GEMM"]), ("alltoall", "deepgemm"))
            self.assertIn("--moe-token-dispatcher-type alltoall", p_ov["ARGS"])

            env_native = dict(
                base_env,
                MEGATRON_KL0_ROOT=str(fake_engine_root),
                RUN_DIR=str(td_path / "e2e_native"),
                ROLLOUT_BACKEND="native_train",
            )
            p_nt = dict(
                line.split("=", 1)
                for line in subprocess.check_output(["bash", str(script)], env=env_native, text=True).splitlines()
                if "=" in line
            )
            self.assertEqual((p_nt["MOE_DISPATCHER"], p_nt["MOE_EXPERT_GEMM"]), ("alltoall", "te"))

            bad_native = subprocess.run(
                ["bash", str(script)],
                env=dict(
                    base_env,
                    MEGATRON_KL0_ROOT=str(fake_engine_root),
                    RUN_DIR=str(td_path / "e2e_native_bad"),
                    ROLLOUT_BACKEND="native_train",
                    MOE_EXPERT_GEMM="deepgemm",
                ),
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(bad_native.returncode, 0)
            self.assertIn("MOE_EXPERT_GEMM=te", bad_native.stderr)

            bad_disp = subprocess.run(
                ["bash", str(script)],
                env=dict(base_env, MEGATRON_KL0_ROOT=str(fake_engine_root), RUN_DIR=str(td_path / "bad_disp"), MOE_DISPATCHER="hybridep"),
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(bad_disp.returncode, 0)
            self.assertIn("Unsupported MOE_DISPATCHER", bad_disp.stderr)


if __name__ == "__main__":
    unittest.main()
