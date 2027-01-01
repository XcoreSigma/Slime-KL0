"""The slime driver derives the architecture from a single backend choice."""

import argparse
import os
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from slime_kl0 import Architecture, Backend, EngineMode
from slime_kl0.integrations.slime import (
    add_kl0_arguments,
    configure_kl0,
    megatron_actor_runtime_env,
    megatron_dispatcher_cli_args,
)
from slime_kl0.integrations.slime.entrypoint import (
    SHARED_ROLLOUT_FUNCTION_PATH,
    create_shared_training_models,
    validate_shared_ray_args,
)
from slime_kl0.integrations.slime.options import backend_policy
from slime_kl0.integrations.slime.shared_actor import SharedMegatronActorMixin


def arguments(*argv):
    parser = add_kl0_arguments(argparse.ArgumentParser())
    parser.set_defaults(
        get_mismatch_metrics=True,
        kl0_trace_dir="/tmp/job",
        kl0_actor_registry_name="job",
        rollout_function_path="slime.rollout.sglang_rollout.generate_rollout",
    )
    return parser.parse_args(argv)


class BackendSelectionTests(unittest.TestCase):
    def test_import_does_not_change_sglang_cache(self):
        env = dict(os.environ, DG_JIT_CACHE_DIR="/tmp/driver")
        env.pop("SGLANG_DG_CACHE_DIR", None)
        subprocess.run([sys.executable, "-B", "-c",
                        "import os, slime_kl0.integrations.slime; "
                        "assert 'SGLANG_DG_CACHE_DIR' not in os.environ"], env=env, check=True)

    def test_shared_driver_recovers_only_sglang_redirect_and_forwards_toggles(self):
        from slime_kl0.integrations.slime import entrypoint
        wrapper = SimpleNamespace(envs=SimpleNamespace(SGLANG_DG_CACHE_DIR=SimpleNamespace(get=lambda: "/tmp/sg")))
        flags = {"MEGATRON_KL0_GRAPH_MOE_STATIC": "0", "MEGATRON_KL0_DEEPGEMM_MASKED_EVAL": "0",
                 "MEGATRON_KL0_DEEPGEMM_MASKED_MAX_TOKENS": "128"}
        with patch.object(entrypoint, "_DRIVER_DG_CACHE", "/tmp/driver"), patch.dict(
            sys.modules, {"sglang.srt.layers.deep_gemm_wrapper.compile_utils": wrapper}
        ), patch.dict(os.environ, flags, clear=True):
            for observed, expected in [("/tmp/sg", "/tmp/driver"), ("/tmp/new", "/tmp/new")]:
                os.environ["DG_JIT_CACHE_DIR"] = observed
                configure_kl0(arguments("--kl0-backend", "megatron"))
                env = megatron_actor_runtime_env()
                self.assertEqual(env["DG_JIT_CACHE_DIR"], expected)
                self.assertEqual(env["SGLANG_DG_CACHE_DIR"], expected)
                self.assertEqual({k: env[k] for k in flags}, flags)

    def test_driver_selection_survives_manager_env_and_rejects_actor_drift(self):
        args = arguments("--kl0-backend", "megatron")
        args.moe_token_dispatcher_type = "alltoall"
        with patch.dict(os.environ, {"KL0_PRESET": "compat"}, clear=True):
            configure_kl0(args)
        with patch.dict(os.environ, {}, clear=True):
            validate_shared_ray_args(args)
            actor = SharedMegatronActorMixin()
            module = "slime_kl0.integrations.slime.shared_actor.load_megatron_kl0"
            with patch(module) as load:
                cfg = SimpleNamespace(moe_dispatcher="alltoall", moe_expert_gemm="te")
                load.return_value.KL0Config.from_env.return_value = cfg
                self.assertIs(actor._build_kl0_config(args), cfg)
                cfg.moe_expert_gemm = "deepgemm"
                with self.assertRaisesRegex(ValueError, "moe_expert_gemm"):
                    actor._build_kl0_config(args)
                cfg.moe_dispatcher = "deepep"
                with self.assertRaisesRegex(ValueError, "moe_dispatcher"):
                    actor._build_kl0_config(args)

    def test_names_modes_and_availability(self):
        self.assertEqual(
            {b.value: b.mode.value for b in Backend}, {"megatron": "single", "sglang": "dual", "vllm": "dual"}
        )
        self.assertIs(Backend.MEGATRON.architecture, Architecture.HOMOGENEOUS)
        self.assertIs(Backend.SGLANG.architecture, Architecture.HETEROGENEOUS)
        self.assertIs(Backend.VLLM.architecture, Architecture.HETEROGENEOUS)
        self.assertIs(Backend.MEGATRON.mode, EngineMode.SINGLE)
        self.assertIs(Backend.SGLANG.mode, EngineMode.DUAL)
        with self.assertRaisesRegex(NotImplementedError, "vLLM"):
            configure_kl0(arguments("--kl0-backend", "vllm"))

    def test_megatron_binds_shared_factory_and_honors_policy(self):
        with patch.dict(os.environ, {}, clear=False):
            for k in ("KL0_PRESET", "ROLLOUT_BACKEND", "MOE_DISPATCHER", "MOE_EXPERT_GEMM"):
                os.environ.pop(k, None)
            args = arguments("--kl0-backend", "megatron")
            self.assertIs(configure_kl0(args), create_shared_training_models)
            self.assertEqual(args.rollout_function_path, SHARED_ROLLOUT_FUNCTION_PATH)
            self.assertEqual(args.kl0_policy, "strict")
            self.assertEqual((args.kl0_architecture, args.kl0_engine_mode), ("homogeneous", "single"))
            self.assertEqual((args.kl0_moe_dispatcher, args.kl0_moe_expert_gemm), ("deepep", "deepgemm"))
            self.assertFalse(hasattr(args, "rollout_sample_hook_path"))
            args = arguments("--kl0-backend", "megatron", "--kl0-policy", "report")
            configure_kl0(args)
            self.assertEqual(backend_policy(args, Backend.MEGATRON).value, "report")

    def test_megatron_pre_construction_dispatcher_flags_and_actor_env(self):
        # Default CLI flags and actor runtime env use deepep + deepgemm.
        self.assertEqual(
            megatron_dispatcher_cli_args(env={}),
            (
                "--moe-token-dispatcher-type",
                "flex",
                "--moe-enable-deepep",
                "--moe-flex-dispatcher-backend",
                "deepep",
            ),
        )
        self.assertEqual(
            megatron_dispatcher_cli_args(env={"KL0_PRESET": "compat"}),
            ("--moe-token-dispatcher-type", "alltoall"),
        )
        self.assertEqual(
            megatron_dispatcher_cli_args(env={"MOE_DISPATCHER": "alltoall"}),
            ("--moe-token-dispatcher-type", "alltoall"),
        )
        actor_env = megatron_actor_runtime_env(
            env={"DG_JIT_CACHE_DIR": "/tmp/dg_cache", "MEGATRON_KL0_DEEPGEMM_CACHE_MODE": "reuse"}
        )
        self.assertEqual(actor_env["MOE_DISPATCHER"], "deepep")
        self.assertEqual(actor_env["MOE_EXPERT_GEMM"], "deepgemm")
        self.assertEqual(actor_env["DG_JIT_CACHE_DIR"], "/tmp/dg_cache")
        self.assertEqual(actor_env["SGLANG_DG_CACHE_DIR"], "/tmp/dg_cache")
        self.assertEqual(actor_env["MEGATRON_KL0_DEEPGEMM_CACHE_MODE"], "reuse")
        self.assertNotIn("KL0_PRESET", actor_env)
        compat_env = megatron_actor_runtime_env(env={"KL0_PRESET": "compat"})
        self.assertEqual(compat_env["KL0_PRESET"], "compat")
        self.assertEqual((compat_env["MOE_DISPATCHER"], compat_env["MOE_EXPERT_GEMM"]), ("alltoall", "te"))

        # Pre-model-construction Megatron args validation rejects mismatched dispatcher flags.
        with patch.dict(os.environ, {}, clear=False):
            for k in ("KL0_PRESET", "ROLLOUT_BACKEND", "MOE_DISPATCHER", "MOE_EXPERT_GEMM"):
                os.environ.pop(k, None)
            bad_args = arguments("--kl0-backend", "megatron")
            bad_args.moe_token_dispatcher_type = "alltoall"
            with self.assertRaisesRegex(ValueError, "MOE_DISPATCHER=alltoall"):
                configure_kl0(bad_args)

            ok_args = arguments("--kl0-backend", "megatron")
            ok_args.moe_token_dispatcher_type = "flex"
            ok_args.moe_enable_deepep = True
            ok_args.moe_flex_dispatcher_backend = "deepep"
            configure_kl0(ok_args)
            self.assertEqual((ok_args.kl0_moe_dispatcher, ok_args.kl0_moe_expert_gemm), ("deepep", "deepgemm"))

        # Compat / explicit alltoall accepts alltoall args and rejects flex args.
        with patch.dict(os.environ, {"KL0_PRESET": "compat"}, clear=False):
            os.environ.pop("MOE_DISPATCHER", None)
            os.environ.pop("MOE_EXPERT_GEMM", None)
            a2a_args = arguments("--kl0-backend", "megatron")
            a2a_args.moe_token_dispatcher_type = "alltoall"
            configure_kl0(a2a_args)
            self.assertEqual((a2a_args.kl0_moe_dispatcher, a2a_args.kl0_moe_expert_gemm), ("alltoall", "te"))

            flex_args = arguments("--kl0-backend", "megatron")
            flex_args.moe_token_dispatcher_type = "flex"
            with self.assertRaisesRegex(ValueError, "alltoall"):
                configure_kl0(flex_args)

        # Heterogeneous SGLang backend is NOT constrained by Megatron KL0 MoE dispatcher defaults.
        factory = object()
        modules = {"slime.ray.placement_group": SimpleNamespace(create_training_models=factory)}
        with patch.dict(sys.modules, modules):
            with patch.dict(os.environ, {}, clear=False):
                for k in ("KL0_PRESET", "ROLLOUT_BACKEND", "MOE_DISPATCHER", "MOE_EXPERT_GEMM"):
                    os.environ.pop(k, None)
                sg_args = arguments("--kl0-backend", "sglang")
                sg_args.moe_token_dispatcher_type = "alltoall"
                self.assertIs(configure_kl0(sg_args), factory)
                self.assertFalse(hasattr(sg_args, "kl0_moe_dispatcher"))

    def test_sglang_preserves_upstream_rollout_and_weight_updates(self):
        factory = object()
        modules = {"slime.ray.placement_group": SimpleNamespace(create_training_models=factory)}
        with patch.dict(sys.modules, modules):
            args = arguments("--kl0-backend", "sglang")
            args.rollout_sample_hook_path = ["project.on_sample"]
            original = args.rollout_function_path
            for _ in range(2):
                self.assertIs(configure_kl0(args), factory)
            self.assertEqual(args.rollout_function_path, original)
            self.assertEqual(args.kl0_policy, "report")
            self.assertEqual(
                args.rollout_sample_hook_path,
                ["slime_kl0.integrations.slime.dual_engine.capture_sample", "project.on_sample"],
            )
            self.assertEqual(
                args.rollout_data_postprocess_path, "slime_kl0.integrations.slime.dual_engine.audit_batch"
            )
            args = arguments("--kl0-backend", "sglang", "--kl0-policy", "strict")
            configure_kl0(args)
            self.assertEqual((args.kl0_architecture, args.kl0_engine_mode), ("heterogeneous", "dual"))
            self.assertEqual(backend_policy(args, Backend.SGLANG).value, "strict")

    def test_reject_conflicting_routes_without_overwriting_user_hooks(self):
        args = arguments("--kl0-backend", "sglang")
        with self.assertRaisesRegex(ValueError, "expected KL0 backend"):
            validate_shared_ray_args(args)
        args.rollout_data_postprocess_path = "project.on_train"
        with self.assertRaisesRegex(ValueError, "postprocess"):
            configure_kl0(args)
        self.assertEqual(args.rollout_data_postprocess_path, "project.on_train")
        args = arguments("--kl0-backend", "megatron")
        args.rollout_function_path = "project.rollout"
        with self.assertRaisesRegex(ValueError, "custom rollout"):
            configure_kl0(args)
        self.assertEqual(args.rollout_function_path, "project.rollout")
        args = arguments("--kl0-backend", "megatron")
        args.rollout_sample_hook_path = ["project.on_sample"]
        with self.assertRaisesRegex(ValueError, "hooks"):
            configure_kl0(args)

    def test_megatron_actor_runtime_env_propagates_caches_and_decode_flags(self):
        from slime_kl0.integrations.slime.entrypoint import megatron_actor_runtime_env

        env = {
            "MEGATRON_KL0_CACHE_MODE": "reuse",
            "MEGATRON_KL0_CACHE_ROOT": "/nvme/kl0_cache",
            "TRITON_CACHE_DIR": "/nvme/kl0_cache/triton",
            "TILELANG_CACHE_DIR": "/nvme/kl0_cache/tilelang",
            "TILELANG_KERNEL_CACHE_USE_LIB_STAMP": "1",
            "CUDA_CACHE_PATH": "/nvme/kl0_cache/cuda",
            "TORCH_EXTENSIONS_DIR": "/nvme/kl0_cache/torch_ext",
            "MEGATRON_KL0_KDA_CACHE_DIR": "/nvme/kl0_cache/kda",
            "MEGATRON_KL0_LEADER_PRECOMPILE": "1",
            "DG_JIT_CACHE_DIR": "/nvme/kl0_cache/deepgemm",
            "MEGATRON_KL0_DEEPGEMM_DIRECT_DEEPEP": "1",
            "MEGATRON_KL0_GRAPH_DSA_MLA": "1",
        }
        got = megatron_actor_runtime_env(env)
        for k, v in env.items():
            self.assertEqual(got[k], v)
        self.assertEqual(got["SGLANG_DG_CACHE_DIR"], "/nvme/kl0_cache/deepgemm")
        self.assertEqual(got["MOE_DISPATCHER"], "deepep")
        self.assertEqual(got["MOE_EXPERT_GEMM"], "deepgemm")
