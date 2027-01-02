"""Opt-in CPU test with real Ray handles and synthetic model output."""

import gc
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from uuid import uuid4


@unittest.skipUnless(os.getenv("KL0_TEST_LOCAL_RAY") == "1", "set KL0_TEST_LOCAL_RAY=1 for local Ray")
class LocalRayTests(unittest.TestCase):
    def test_registry_between_driver_and_rollout_process(self):
        import ray
        from slime_kl0.integrations.slime.entrypoint import (
            bind_shared_actors,
            configure_kl0,
            unbind_shared_actors,
        )

        @ray.remote(num_cpus=0)
        class Actor:
            def generate_shared_rollout(self, prompts, **kwargs):
                return {
                    "weight_version": "5",
                    "traces": [
                        dict(request_id=k, weight_version="5", tokens=[*p, 8], logprobs=[-0.25])
                        for k, p in prompts.items()
                    ],
                }

            def replay(self, rank, directory, samples):
                from slime_kl0.integrations.slime.shared_actor import audit_shared_rollout_data

                batch = dict(
                    sample_indices=[s.index for s in samples],
                    tokens=[s.tokens for s in samples],
                    response_lengths=[s.response_length for s in samples],
                    rollout_log_probs=[s.rollout_log_probs for s in samples],
                    log_probs=[[-0.25] for s in samples],
                )
                report = audit_shared_rollout_data(
                    batch,
                    rollout_id=0,
                    rank=rank,
                    weight_version="5",
                    trace_dir=directory,
                )
                return report.positions

        @ray.remote
        def manager(args):
            samples = [[SimpleNamespace(index=i, tokens=[i + 1], rollout_id=None)] for i in range(3)]
            source = SimpleNamespace(get_samples=lambda n: samples)
            from importlib import import_module
            module, name = args.rollout_function_path.rsplit(".", 1)
            output = getattr(import_module(module), name)(args, 0, source)
            return os.getpid(), [group[0] for group in output.samples]

        self.assertFalse(ray.is_initialized(), "use a fresh Python process for this test")
        ray.init(
            address="local",
            num_cpus=2,
            num_gpus=0,
            include_dashboard=False,
            object_store_memory=128 * 1024**2,
            _node_ip_address="127.0.0.1",
        )
        self.addCleanup(ray.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            name = "kl0-test-" + uuid4().hex
            args = SimpleNamespace(
                kl0_backend="megatron",
                kl0_actor_registry_name=name,
                kl0_trace_dir=tmp,
                rollout_num_gpus=0,
                get_mismatch_metrics=True,
                rollout_batch_size=3,
                rollout_max_response_len=1,
            )
            configure_kl0(args)
            actors = [Actor.remote(), Actor.remote()]
            bind_shared_actors(actors, registry_name=name)
            try:
                gc.collect()
                pid, samples = ray.get(manager.remote(args), timeout=45)
                self.assertNotEqual(pid, os.getpid())
                self.assertEqual([s.tokens for s in samples], [[1, 8], [2, 8], [3, 8]])
                checks = [actor.replay.remote(i, tmp, samples[i::2][::-1]) for i, actor in enumerate(actors)]
                self.assertEqual(ray.get(checks, timeout=30), [2, 1])
                batch_file = Path(tmp, "rollout-0", "batch.json")
                self.assertTrue(batch_file.is_file())
                import json

                payload = json.loads(batch_file.read_text(encoding="utf-8"))
                self.assertEqual(payload["version"], 1)
                self.assertEqual(payload["rollout_id"], 0)
                self.assertEqual(len(payload["samples"]), 3)
            finally:
                unbind_shared_actors(name)
