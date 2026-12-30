"""Two real CPU workers must agree whether to enter training."""

from datetime import timedelta
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import torch.distributed as dist
    import torch.multiprocessing as mp
except ImportError:
    dist = None


def _worker(rank, root):
    from slime_kl0.integrations.slime.dual_engine import audit_batch, capture_sample
    from slime_kl0.backends.megatron import coordinate_preflight, CollectiveSyncError

    dist.init_process_group(
        "gloo",
        init_method=(Path(root) / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        args = SimpleNamespace(rank=rank, kl0_trace_dir=root, kl0_training_weight_version=1)
        sample = SimpleNamespace(
            index=rank,
            tokens=[1, 2],
            response_length=1,
            metadata={},
            weight_versions=[1],
            rollout_log_probs=[-1.0],
        )
        batch = dict(
            sample_indices=[rank],
            tokens=[[1, 2]],
            response_lengths=[1],
            rollout_log_probs=[[-1.0]],
            log_probs=[[-1.0]],
        )
        capture_sample(args, sample, rollout_id=0)
        if not audit_batch(args, 0, batch).exact:
            raise AssertionError("matching batch should pass")
        if rank == 0:
            capture_sample(args, sample, rollout_id=1)
        with unittest.TestCase().assertRaises(FileNotFoundError if rank else RuntimeError):
            audit_batch(args, 1, batch)
        with unittest.TestCase().assertRaises(CollectiveSyncError):
            coordinate_preflight(
                local_ok=True,
                weight_version="1",
                response_length=1,
                step_shape=rank + 1,
                backend="seq",
                mode="fixed",
            )
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist and dist.is_available() and dist.is_gloo_available(), "requires PyTorch Gloo")
class CollectiveAuditTests(unittest.TestCase):
    def test_failure_on_one_rank_blocks_all_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_worker, args=(tmp,), nprocs=2)
