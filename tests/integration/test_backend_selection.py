"""The slime driver derives the architecture from a single backend choice."""

import argparse
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from slime_kl0 import Architecture, Backend, EngineMode
from slime_kl0.integrations.slime import add_kl0_arguments, configure_kl0
from slime_kl0.integrations.slime.entrypoint import (
    SHARED_ROLLOUT_FUNCTION_PATH,
    create_shared_training_models,
    validate_shared_ray_args,
)
from slime_kl0.integrations.slime.options import backend_policy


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
        args = arguments("--kl0-backend", "megatron")
        self.assertIs(configure_kl0(args), create_shared_training_models)
        self.assertEqual(args.rollout_function_path, SHARED_ROLLOUT_FUNCTION_PATH)
        self.assertEqual(args.kl0_policy, "strict")
        self.assertEqual((args.kl0_architecture, args.kl0_engine_mode), ("homogeneous", "single"))
        self.assertFalse(hasattr(args, "rollout_sample_hook_path"))
        args = arguments("--kl0-backend", "megatron", "--kl0-policy", "report")
        configure_kl0(args)
        self.assertEqual(backend_policy(args, Backend.MEGATRON).value, "report")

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
