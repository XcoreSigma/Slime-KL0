"""Unit tests for optimizer-index-to-parameter-name mapping in audit hashing."""
from __future__ import annotations

from pathlib import Path
import types
import unittest

from slime_kl0.megatron.audit.hashing import (
    Blake3Hasher,
    optimizer_param_map,
    resolve_optimizer_diff_keys,
)
from slime_kl0.megatron.integrations.megatron import RuntimeContext


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], dtype: str = "torch.bfloat16"):
        self.shape = shape
        self.dtype = dtype
        n = 1
        for s in shape:
            n *= s
        self._numel = n
        self.main_param = None

    def numel(self) -> int:
        return self._numel


class TestOptimizerParamMap(unittest.TestCase):
    def test_distributed_optimizer_chained_mapping_with_gbuf_ranges(self):
        p_fp32 = _FakeTensor((64,), "torch.float32")
        p_conv_q = _FakeTensor((8192, 1, 4), "torch.bfloat16")
        p_conv_k = _FakeTensor((8192, 1, 4), "torch.bfloat16")
        p_expert = _FakeTensor((2048, 4096), "torch.bfloat16")

        s_fp32 = _FakeTensor((16,), "torch.float32")
        s_conv_q = _FakeTensor((32768,), "torch.float32")
        s_conv_k = _FakeTensor((16384,), "torch.float32")
        s_expert = _FakeTensor((2048 * 4096,), "torch.float32")

        p_conv_q.main_param = s_conv_q
        p_conv_k.main_param = s_conv_k

        dense_inner = types.SimpleNamespace(
            param_groups=[{"lr": 1e-6, "params": [s_fp32, s_conv_q, s_conv_k]}]
        )
        dense_child = types.SimpleNamespace(
            optimizer=dense_inner,
            shard_fp32_groups=[[s_fp32]],
            model_fp32_groups=[[p_fp32]],
            shard_fp32_from_float16_groups=[[s_conv_q, s_conv_k]],
            model_float16_groups=[[p_conv_q, p_conv_k]],
            model_param_gbuf_map={
                p_conv_q: (0, "bf16", 0),
                p_conv_k: (0, "bf16", 0),
            },
            gbuf_ranges=[
                {
                    "bf16": [
                        {
                            "param_map": {
                                p_conv_q: {"param": types.SimpleNamespace(start=0, end=32768)},
                                p_conv_k: {"param": types.SimpleNamespace(start=0, end=16384)},
                            }
                        }
                    ]
                }
            ],
        )

        # Second chained optimizer (e.g. expert params) using main_param fallback without shard_* groups.
        p_expert.main_param = s_expert
        expert_inner = types.SimpleNamespace(param_groups=[{"lr": 1e-6, "params": [s_expert]}])
        expert_child = types.SimpleNamespace(optimizer=expert_inner)

        chained = types.SimpleNamespace(chained_optimizers=[dense_child, expert_child])
        model = types.SimpleNamespace(
            named_parameters=lambda: [
                ("layers.0.self_attention.A_log", p_fp32),
                ("layers.0.self_attention.q_conv1d.weight", p_conv_q),
                ("layers.0.self_attention.k_conv1d.weight", p_conv_k),
                ("layers.3.mlp.experts.linear_fc1.weight0", p_expert),
            ]
        )

        pmap = Blake3Hasher().optimizer_param_map(chained, model)
        self.assertEqual(set(pmap.keys()), {"0.0.0", "0.0.1", "0.0.2", "1.0.0"})
        self.assertEqual(pmap["0.0.0"]["name"], "layers.0.self_attention.A_log")
        self.assertEqual(pmap["0.0.0"]["shard_numel"], 16)
        self.assertEqual(pmap["0.0.1"]["name"], "layers.0.self_attention.q_conv1d.weight")
        self.assertEqual(pmap["0.0.1"]["shard_start"], 0)
        self.assertEqual(pmap["0.0.1"]["shard_end"], 32768)
        self.assertEqual(pmap["0.0.1"]["shape"], [8192, 1, 4])
        self.assertEqual(pmap["0.0.2"]["name"], "layers.0.self_attention.k_conv1d.weight")
        self.assertEqual(pmap["0.0.2"]["shard_end"], 16384)
        self.assertEqual(pmap["1.0.0"]["name"], "layers.3.mlp.experts.linear_fc1.weight0")

        resolved = resolve_optimizer_diff_keys(
            ["0.0.1.exp_avg", "0.0.1.exp_avg_sq", "0.0.1.main", "0.0.lr"],
            pmap,
        )
        self.assertEqual(resolved[0]["name"], "layers.0.self_attention.q_conv1d.weight")
        self.assertEqual(resolved[0]["field"], "exp_avg")
        self.assertEqual(resolved[2]["field"], "main")
        self.assertIsNone(resolved[3]["param_index"])
        self.assertEqual(resolved[3]["field"], "lr")

    def test_plain_pytorch_optimizer_and_unmapped_entry(self):
        p1 = _FakeTensor((16, 16), "torch.float32")
        p_orphan = _FakeTensor((8,), "torch.float32")
        opt = types.SimpleNamespace(param_groups=[{"lr": 1e-4, "params": [p1, p_orphan]}])
        model = types.SimpleNamespace(named_parameters=lambda: [("proj.weight", p1)])

        pmap = optimizer_param_map(opt, model)
        self.assertEqual(pmap["0.0.0"]["name"], "proj.weight")
        self.assertEqual(pmap["0.0.0"]["numel"], 256)
        self.assertIsNone(pmap["0.0.1"]["name"])
        self.assertEqual(pmap["0.0.1"]["shard_numel"], 8)

    def test_float16_optimizer_and_runtime_context_delegation(self):
        p_bf16 = _FakeTensor((32, 8), "torch.bfloat16")
        p_fp32_copy = _FakeTensor((32, 8), "torch.float32")
        inner = types.SimpleNamespace(param_groups=[{"lr": 1e-5, "params": [p_fp32_copy]}])
        opt = types.SimpleNamespace(
            optimizer=inner,
            fp32_from_float16_groups=[[p_fp32_copy]],
            float16_groups=[[p_bf16]],
        )
        model = types.SimpleNamespace(named_parameters=lambda: [("decoder.norm.weight", p_bf16)])
        ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=1,
            run_dir=Path("/tmp/slime_kl0_opt_map_test"),
            args=None,
            models=[model],
            model=model,
            optimizer=opt,
            scheduler=None,
            model_config=None,
            sm=None,
            data_iterator_cls=None,
            get_tokenizer=None,
            dsa_bwd_calls=[],
            dsa_bwd_kernel=None,
            _hash_stage=None,
        )
        pmap = ctx.optimizer_param_map()
        self.assertEqual(pmap["0.0.0"]["name"], "decoder.norm.weight")
        self.assertEqual(pmap["0.0.0"]["dtype"], "torch.bfloat16")
        self.assertEqual(pmap["0.0.0"]["shard_dtype"], "torch.float32")
        self.assertEqual(pmap["0.0.0"]["numel"], 256)
        self.assertEqual(pmap["0.0.0"]["shard_numel"], 256)


if __name__ == "__main__":
    unittest.main()
