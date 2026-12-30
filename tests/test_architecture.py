# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Architecture regression tests: layer DAG and shared execution paths."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from slime_kl0.megatron.audit.kl0 import TrainingAuditObserver, merge_kl0_rep_stats
from slime_kl0.megatron.config import KL0Config
from slime_kl0.megatron.installer import install_dsa_backward
from slime_kl0.megatron.integrations.megatron import RuntimeContext, attach_dsa_bwd_observer
from slime_kl0.megatron.rollout.backends import RolloutResult, run_rollout

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "slime_kl0" / "megatron"

CLI_MODULES: set[str] = {
    "slime_kl0.megatron.training.trainer",
    "slime_kl0.megatron.bench.e2e",
}

LAYER_RANK: dict[str, int] = {
    "config": 0,
    "patch_registry": 0,
    "audit": 1,
    "integrations": 2,
    "kernels": 3,
    "determinism": 4,
    "rollout": 5,
    "training": 6,
    "installer": 7,
    "__init__": 8,
    "bench": 8,
    "cli": 9,
}

ALLOWED_LAYER_DEPS: dict[str, set[str]] = {
    "config": {"config"},
    "patch_registry": {"patch_registry"},
    "audit": {"config", "audit"},
    "integrations": {"config", "audit", "integrations"},
    "kernels": {"config", "audit", "integrations", "kernels"},
    "determinism": {"config", "audit", "integrations", "kernels", "determinism"},
    "rollout": {"config", "audit", "integrations", "kernels", "determinism", "rollout"},
    "training": {"config", "audit", "integrations", "kernels", "determinism", "rollout", "training"},
    "installer": {
        "config",
        "patch_registry",
        "audit",
        "integrations",
        "kernels",
        "determinism",
        "rollout",
        "training",
        "installer",
    },
    "__init__": {"config", "installer", "patch_registry"},
    "bench": {
        "config",
        "patch_registry",
        "audit",
        "integrations",
        "kernels",
        "determinism",
        "rollout",
        "training",
        "installer",
        "bench",
    },
    "cli": {
        "config",
        "patch_registry",
        "audit",
        "integrations",
        "kernels",
        "determinism",
        "rollout",
        "training",
        "installer",
        "bench",
        "cli",
    },
}

def _rel_path_to_module_name(rel_path: str) -> str:
    parts = rel_path.split("/")
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1].removesuffix(".py")
    return ".".join(["slime_kl0.megatron", *parts]) if parts else "slime_kl0.megatron"


def _module_name_to_layer(full_mod: str) -> str:
    if full_mod in CLI_MODULES:
        return "cli"
    if full_mod == "slime_kl0.megatron":
        return "__init__"
    if full_mod.startswith("slime_kl0.megatron."):
        return full_mod.split(".")[2]
    return full_mod


def _module_layer(rel_path: str) -> str:
    return _module_name_to_layer(_rel_path_to_module_name(rel_path))


def _resolve_relative_base(rel_path: str, level: int, module: str | None) -> str:
    """Resolve a Python relative import (``level >= 1``) inside ``src/slime_kl0/megatron`` to a full module name."""
    parts = rel_path.split("/")
    is_pkg_init = parts[-1] == "__init__.py"
    pkg_parts = ["slime_kl0.megatron", *parts[:-1]]
    # For ``from . import x`` (level=1), stay in pkg_parts; for level=2, go up 1 package, etc.
    up = level - 1
    if up > len(pkg_parts) - 1:
        raise ValueError(f"Relative import escapes slime_kl0.megatron package in {rel_path}: level={level}")
    base_parts = pkg_parts[: len(pkg_parts) - up]
    if module:
        base_parts = [*base_parts, *module.split(".")]
    elif not is_pkg_init and level == 0:
        raise ValueError("level=0 is not a relative import")
    return ".".join(base_parts)


def _extract_slime_kl0_imports_from_source(source: str, rel_path: str) -> list[tuple[str, str]]:
    """Return list of (target_layer, full_module_path) imported from slime_kl0.megatron.*, including relative imports."""
    tree = ast.parse(source, filename=rel_path)
    found: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "slime_kl0.megatron" or alias.name.startswith("slime_kl0.megatron."):
                    found.append((_module_name_to_layer(alias.name), alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                base = _resolve_relative_base(rel_path, node.level, node.module)
                if node.module:
                    # Could import a submodule (e.g. ``from ..training import trainer``) or a symbol.
                    for alias in node.names:
                        candidate = f"{base}.{alias.name}"
                        if candidate in CLI_MODULES:
                            found.append((_module_name_to_layer(candidate), candidate))
                        else:
                            found.append((_module_name_to_layer(base), base))
                else:
                    for alias in node.names:
                        full = f"{base}.{alias.name}" if alias.name != "*" else base
                        found.append((_module_name_to_layer(full), full))
            elif node.module:
                if node.module == "slime_kl0.megatron":
                    for alias in node.names:
                        full = f"slime_kl0.megatron.{alias.name}"
                        found.append((_module_name_to_layer(full), full))
                elif node.module.startswith("slime_kl0.megatron."):
                    for alias in node.names:
                        candidate = f"{node.module}.{alias.name}"
                        if candidate in CLI_MODULES:
                            found.append((_module_name_to_layer(candidate), candidate))
                        else:
                            found.append((_module_name_to_layer(node.module), node.module))
    return found


def _extract_slime_kl0_imports(path: Path) -> list[tuple[str, str]]:
    rel = path.relative_to(SRC_ROOT).as_posix()
    return _extract_slime_kl0_imports_from_source(path.read_text(), rel)


class TestArchitectureBoundaries(unittest.TestCase):
    def test_layer_graph_is_strictly_acyclic(self):
        # Verify ALLOWED_LAYER_DEPS obeys LAYER_RANK with zero upward or cyclic edges.
        for src_layer, targets in ALLOWED_LAYER_DEPS.items():
            self.assertIn(src_layer, LAYER_RANK)
            for dst_layer in targets:
                self.assertIn(dst_layer, LAYER_RANK)
                self.assertLessEqual(
                    LAYER_RANK[dst_layer],
                    LAYER_RANK[src_layer],
                    f"Upward layer rule {src_layer}({LAYER_RANK[src_layer]}) -> {dst_layer}({LAYER_RANK[dst_layer]})",
                )
        # No non-CLI layer may import the top-level CLI orchestration layer.
        for src_layer, targets in ALLOWED_LAYER_DEPS.items():
            if src_layer != "cli":
                self.assertNotIn("cli", targets)

    def test_acyclic_layer_dependency_direction(self):
        violations = []
        for path in sorted(SRC_ROOT.rglob("*.py")):
            rel = path.relative_to(SRC_ROOT).as_posix()
            layer = _module_layer(rel)
            self.assertIn(layer, ALLOWED_LAYER_DEPS, f"Unregistered layer {layer!r} for {rel}")
            allowed = ALLOWED_LAYER_DEPS[layer]
            for target_layer, full_mod in _extract_slime_kl0_imports(path):
                if target_layer not in allowed:
                    violations.append(f"{rel} (layer={layer}) illegally imports {full_mod} (layer={target_layer})")
        self.assertEqual(violations, [], "Layer dependency violations:\n" + "\n".join(violations))

    def test_relative_import_extraction_and_cli_boundary(self):
        sample = (
            "from . import trainer\n"
            "from .step import run_train_step\n"
            "from ..installer import install_kl0\n"
            "from ..bench.timing import run_profile\n"
            "from ..bench import e2e\n"
        )
        extracted = _extract_slime_kl0_imports_from_source(sample, "training/prompts.py")
        self.assertEqual(
            extracted,
            [
                ("cli", "slime_kl0.megatron.training.trainer"),
                ("training", "slime_kl0.megatron.training.step"),
                ("installer", "slime_kl0.megatron.installer"),
                ("bench", "slime_kl0.megatron.bench.timing"),
                ("cli", "slime_kl0.megatron.bench.e2e"),
            ],
        )

    def test_top_level_init_is_thin_facade(self):
        init_src = (SRC_ROOT / "__init__.py").read_text()
        tree = ast.parse(init_src)
        top_defs = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        self.assertEqual(top_defs, [], f"__init__.py should be a thin facade, found defs: {top_defs}")


class TestSharedExecutionPaths(unittest.TestCase):
    def test_training_audit_observer_and_rep_merge(self):
        class _FakeTensor:
            def __init__(self, vals):
                self.vals = list(vals)

            def detach(self):
                return self

            def float(self):
                return self

            def clone(self):
                return _FakeTensor(self.vals)

            def flatten(self):
                return self

        orig_calls = []

        def _orig_get_lp(logits, **kw):
            orig_calls.append((logits, kw))
            return None, {"log_probs": [_FakeTensor([1.0, 2.0])]}

        loss_mod = types.SimpleNamespace(get_log_probs_and_entropy=_orig_get_lp)
        step_calls = []
        opt = types.SimpleNamespace(step=lambda *a, **kw: step_calls.append("step"))
        param = types.SimpleNamespace(requires_grad=True, main_grad="g0")
        model = types.SimpleNamespace(named_parameters=lambda: [("w", param)])

        obs = TrainingAuditObserver(
            loss_mod,
            optimizer=opt,
            model=model,
            snapshot_fn=lambda pairs: {k: str(v) for k, v in pairs},
            extract_logit_rows=lambda logits, kw: _FakeTensor([logits]),
            capture_grads=True,
            capturing=True,
        )
        with obs:
            self.assertIsNot(loss_mod.get_log_probs_and_entropy, _orig_get_lp)
            loss_mod.get_log_probs_and_entropy(99, total_lengths=[10], response_lengths=[2])
            opt.step()
            self.assertEqual(len(obs.logprobs), 1)
            self.assertEqual(obs.logprobs[0].vals, [1.0, 2.0])
            self.assertEqual(obs.logit_rows[0].vals, [99])
            self.assertEqual(obs.grad_snapshot, {"w": "g0"})

            obs.reset()
            obs.set_capturing(False)
            loss_mod.get_log_probs_and_entropy(100)
            self.assertEqual(obs.logprobs, [])
            self.assertEqual(obs.logit_rows, [])

        # Uninstall restores both hooks cleanly.
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_get_lp)
        self.assertEqual(len(step_calls), 1)

        acc = merge_kl0_rep_stats(None, {"bit_diffs": 0, "total_positions": 100, "max_abs_lp_diff": 0.0}, 0)
        acc = merge_kl0_rep_stats(acc, {"bit_diffs": 2, "total_positions": 100, "max_abs_lp_diff": 1e-4}, 1)
        self.assertEqual(acc["bit_diffs"], 2)
        self.assertEqual(acc["total_positions"], 200)
        self.assertAlmostEqual(acc["max_abs_lp_diff"], 1e-4)
        self.assertEqual(acc["checked_reps"], [0, 1])

    def test_rollout_backends_dispatch(self):
        cfg = KL0Config.preset("default")
        fake_ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=1,
            run_dir=Path("/tmp/slime_kl0_arch_test"),
            args=None,
            models=[],
            model=None,
            optimizer=None,
            scheduler=None,
            model_config=None,
            sm=None,
            data_iterator_cls=None,
            get_tokenizer=None,
            dsa_bwd_calls=[],
            dsa_bwd_kernel=None,
            _hash_stage=None,
        )
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(synchronize=lambda: None)

        batched_calls = []
        seq_calls = []

        def _fake_batched(ctx, c, backend, prompts, resp_len, seed_base, **kw):
            batched_calls.append((backend, len(prompts), resp_len, seed_base))
            return ["s"], ["lp"], 1.5, 2.5

        def _fake_seq(ctx, c, prompts, resp_len, seed_base, **kw):
            seq_calls.append((len(prompts), resp_len, seed_base))
            return ["s2"], ["lp2"], 3.0, 4.0

        with patch.dict(sys.modules, {"torch": fake_torch}):
            with patch("slime_kl0.megatron.rollout.backends.rollout_batched", side_effect=_fake_batched), patch(
                "slime_kl0.megatron.rollout.backends.rollout_sequential", side_effect=_fake_seq
            ):
                r1 = run_rollout(fake_ctx, cfg, "piecewise_graph", [[1, 2]], 16, 42)
                self.assertIsInstance(r1, RolloutResult)
                self.assertEqual(r1.prefill_ms, 1.5)
                self.assertEqual(r1.decode_ms, 2.5)

                r2 = run_rollout(fake_ctx, cfg, "batched_eager", [[1, 2], [3, 4]], 16, 43)
                self.assertEqual(r2.seqs, ["s"])

                r3 = run_rollout(fake_ctx, cfg, "seq", [[1, 2]], 8, 44)
                self.assertEqual(r3.prefill_ms, 3.0)
                self.assertEqual(r3.decode_ms, 4.0)

                with self.assertRaises(ValueError):
                    run_rollout(fake_ctx, cfg, "invalid_backend", [[1, 2]], 8, 45)

        self.assertEqual(batched_calls, [("piecewise_graph", 1, 16, 42), ("batched_eager", 2, 16, 43)])
        self.assertEqual(seq_calls, [(1, 8, 44)])

    def test_install_dsa_backward_preserves_observer(self):
        recorded = []

        def native_fn(q, *a, **kw):
            recorded.append(("native", q.shape[0]))
            return "native"

        def fake_blocked(q, *a, **kw):
            recorded.append(("blocked", q.shape[0]))
            return "blocked"

        slime_plugins = types.ModuleType("slime_plugins")
        slime_models = types.ModuleType("slime_plugins.models")
        glm5_pkg = types.ModuleType("slime_plugins.models.glm5")
        glm5_ops = types.ModuleType("slime_plugins.models.glm5.ops")
        sparse_mla = types.ModuleType("slime_plugins.models.glm5.ops.sparse_mla")
        sparse_mla.sparse_mla_bwd = native_fn
        glm5_ops.sparse_mla = sparse_mla
        glm5_pkg.ops = glm5_ops
        slime_models.glm5 = glm5_pkg
        slime_plugins.models = slime_models

        fake_blocked_mod = types.ModuleType("slime_kl0.megatron.kernels.blocked_dsa")
        fake_blocked_mod.blocked = fake_blocked

        ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=1,
            run_dir=Path("/tmp/slime_kl0_arch_test"),
            args=None,
            models=[],
            model=None,
            optimizer=None,
            scheduler=None,
            model_config=None,
            sm=None,
            data_iterator_cls=None,
            get_tokenizer=None,
            dsa_bwd_calls=[],
            dsa_bwd_kernel=None,
            _hash_stage=None,
        )
        cfg = KL0Config(dsa_backward="blocked")
        mods = {
            "slime_plugins": slime_plugins,
            "slime_plugins.models": slime_models,
            "slime_plugins.models.glm5": glm5_pkg,
            "slime_plugins.models.glm5.ops": glm5_ops,
            "slime_plugins.models.glm5.ops.sparse_mla": sparse_mla,
            "slime_kl0.megatron.kernels.blocked_dsa": fake_blocked_mod,
        }
        import slime_kl0.megatron.kernels as kernels_pkg

        with patch.dict(sys.modules, mods):
            with patch.object(kernels_pkg, "blocked_dsa", fake_blocked_mod, create=True):
                attach_dsa_bwd_observer(ctx, sparse_mla_module=sparse_mla)
                restore = install_dsa_backward(cfg)
                self.assertEqual(sparse_mla.sparse_mla_bwd(types.SimpleNamespace(shape=(256,))), "blocked")
                restore()
                self.assertEqual(sparse_mla.sparse_mla_bwd(types.SimpleNamespace(shape=(128,))), "native")

        self.assertEqual(ctx.dsa_bwd_calls, [256, 128])
        self.assertEqual(recorded, [("blocked", 256), ("native", 128)])

    def test_training_step_shared_helper(self):
        from slime_kl0.megatron.training.step import make_multi_batch, make_single_batch, run_train_step

        fake_torch = types.ModuleType("torch")
        fake_torch.int = "int32"
        fake_torch.ones = lambda n, device=None, dtype=None: ("ones", n, device, dtype)
        fake_torch.full = lambda shape, val, device=None: ("full", shape, val, device)
        fake_torch.cuda = types.SimpleNamespace(synchronize=lambda: None, max_memory_allocated=lambda: 2**30)

        train_calls = []

        class _FakeModel:
            def __init__(self):
                self.in_train = False

            def train(self):
                self.in_train = True

        def _fake_train_one_step(args, step_idx, zero, iters, models, opt, sched, b_local, b_global):
            train_calls.append((step_idx, b_local, b_global, iters[0]))
            ctx.dsa_bwd_calls.append(128)
            return {"pg_loss": 0.5}, 1.25

        ctx = RuntimeContext(
            rank=1,
            local_rank=1,
            world_size=4,
            run_dir=Path("/tmp/slime_kl0_step_test"),
            args="args",
            models=["m"],
            model=_FakeModel(),
            optimizer="opt",
            scheduler="sched",
            model_config=None,
            sm=types.SimpleNamespace(train_one_step=_fake_train_one_step),
            data_iterator_cls=lambda batch, mbs: (batch, mbs),
            get_tokenizer=None,
            dsa_bwd_calls=[],
            dsa_bwd_kernel=None,
            _hash_stage=None,
        )

        with patch.dict(sys.modules, {"torch": fake_torch}):
            b1 = make_single_batch([1, 2, 3, 4], 2, rank=1)
            self.assertEqual(b1["total_lengths"], [4])
            self.assertEqual(b1["response_lengths"], [2])

            bm = make_multi_batch([[1, 2, 3], [4, 5, 6, 7]], 2, rank=1)
            self.assertEqual(bm["total_lengths"], [3, 4])

            res = run_train_step(ctx, 3, [[1, 2, 3], [4, 5, 6]], 2, b_global=8)
            self.assertTrue(ctx.model.in_train)
            self.assertEqual(res.grad_norm, 1.25)
            self.assertEqual(res.backward_calls, 1)
            self.assertEqual(res.padded_lengths, [128])
            self.assertAlmostEqual(res.peak_gib, 1.0)
            self.assertEqual(len(train_calls), 1)
            self.assertEqual(train_calls[0][:3], (3, 2, 8))

    def test_slime_prepare_and_forward_packed_batch(self):
        from slime_kl0.megatron.integrations.slime import DEFAULT_BATCH_KEYS, forward_packed_batch, prepare_packed_batch

        captured = {}

        def _fake_get_batch(iterator, keys, pad_mult, allgather_cp):
            captured["iterator"] = iterator
            captured["keys"] = keys
            captured["pad_mult"] = pad_mult
            captured["allgather_cp"] = allgather_cp
            return {
                "tokens": "packed_tokens",
                "packed_seq_params": "psp",
                "full_loss_masks": "masks",
            }

        sm = types.SimpleNamespace(get_batch=_fake_get_batch)
        args = types.SimpleNamespace(data_pad_size_multiplier=128, allgather_cp=False)
        raw_batch = {"tokens": [[1, 2, 3]], "total_lengths": [3]}

        packed = prepare_packed_batch(sm, lambda raw, idx: (raw, idx), args, raw_batch)
        self.assertEqual(captured["iterator"], (raw_batch, [[0]]))
        self.assertEqual(captured["keys"], list(DEFAULT_BATCH_KEYS))
        self.assertEqual(captured["pad_mult"], 128)
        self.assertFalse(captured["allgather_cp"])

        fwd_calls = []

        def _fake_model(**kw):
            fwd_calls.append(kw)
            return "logits"

        out = forward_packed_batch(_fake_model, packed)
        self.assertEqual(out, "logits")
        self.assertEqual(
            fwd_calls[0],
            dict(
                input_ids="packed_tokens",
                position_ids=None,
                attention_mask=None,
                labels=None,
                packed_seq_params="psp",
                loss_mask="masks",
            ),
        )

    def test_training_audit_observer_install_failure_rollback_and_reinstall(self):
        def _orig_lp(logits, **kw):
            return None, {"log_probs": []}

        loss_mod = types.SimpleNamespace(get_log_probs_and_entropy=_orig_lp)
        model = types.SimpleNamespace(named_parameters=lambda: [])
        snap = lambda pairs: dict(pairs)

        # Case 1: capture_grads=True with missing dependencies must not mutate loss_mod.
        obs1 = TrainingAuditObserver(loss_mod, capture_grads=True)
        with self.assertRaises(ValueError):
            obs1.install()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)
        obs1.uninstall()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)

        # Case 2: optimizer missing .step must fail before mutating loss_mod, then reinstall cleanly once fixed.
        opt_no_step = types.SimpleNamespace()
        obs2 = TrainingAuditObserver(
            loss_mod, optimizer=opt_no_step, model=model, snapshot_fn=snap, capture_grads=True
        )
        with self.assertRaises(AttributeError):
            obs2.install()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)
        obs2.uninstall()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)

        orig_step_calls = []

        def _orig_step(*a, **kw):
            orig_step_calls.append("ok")

        opt_no_step.step = _orig_step
        obs2.install()
        self.assertIsNot(loss_mod.get_log_probs_and_entropy, _orig_lp)
        self.assertIsNot(opt_no_step.step, _orig_step)
        opt_no_step.step()
        self.assertEqual(orig_step_calls, ["ok"])
        obs2.uninstall()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)
        self.assertIs(opt_no_step.step, _orig_step)

        # Case 3: assignment failure on optimizer.step must roll back already-patched loss_mod.
        class _ReadOnlyStepOptimizer:
            def step(self, *a, **kw):
                return None

            def __setattr__(self, name, value):
                if name == "step":
                    raise RuntimeError("optimizer.step is read-only")
                super().__setattr__(name, value)

        ro_opt = _ReadOnlyStepOptimizer()
        obs3 = TrainingAuditObserver(loss_mod, optimizer=ro_opt, model=model, snapshot_fn=snap, capture_grads=True)
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            obs3.install()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)
        obs3.uninstall()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)

        # Case 4: write-then-raise setter on optimizer.step must still be rolled back to orig_step.
        class _WriteThenRaiseStepOptimizer:
            def __init__(self, orig):
                self._step = orig

            @property
            def step(self):
                return self._step

            @step.setter
            def step(self, value):
                self._step = value
                if value is not _orig_step:
                    raise RuntimeError("write-then-raise on step")

        wtr_opt = _WriteThenRaiseStepOptimizer(_orig_step)
        obs4 = TrainingAuditObserver(loss_mod, optimizer=wtr_opt, model=model, snapshot_fn=snap, capture_grads=True)
        with self.assertRaisesRegex(RuntimeError, "write-then-raise"):
            obs4.install()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)
        self.assertIs(wtr_opt.step, _orig_step)
        obs4.uninstall()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)
        self.assertIs(wtr_opt.step, _orig_step)

        # Reinstall with a valid optimizer and uninstall cleanly.
        writable_opt = types.SimpleNamespace(step=_orig_step)
        obs3.optimizer = writable_opt
        obs3.install()
        self.assertIsNot(loss_mod.get_log_probs_and_entropy, _orig_lp)
        self.assertIsNot(writable_opt.step, _orig_step)
        obs3.uninstall()
        self.assertIs(loss_mod.get_log_probs_and_entropy, _orig_lp)
        self.assertIs(writable_opt.step, _orig_step)

    def test_training_step_timer_starts_before_batch_and_iterator_creation(self):
        from slime_kl0.megatron.training.step import run_train_step

        events: list[str] = []
        tick = [0.0]

        def _fake_perf_counter():
            events.append("perf_counter")
            val = tick[0]
            tick[0] += 0.010
            return val

        def _fake_ones(n, device=None, dtype=None):
            events.append("batch_alloc")
            return ("ones", n)

        fake_torch = types.ModuleType("torch")
        fake_torch.int = "int32"
        fake_torch.ones = _fake_ones
        fake_torch.full = lambda shape, val, device=None: ("full", shape, val)
        fake_torch.cuda = types.SimpleNamespace(
            synchronize=lambda: events.append("cuda_sync"),
            max_memory_allocated=lambda: 2**30,
        )

        class _FakeModel:
            def train(self):
                events.append("model_train")

        def _fake_data_iter(batch, mbs):
            events.append("data_iterator")
            return (batch, mbs)

        def _fake_train_one_step(*a, **kw):
            events.append("train_one_step")
            ctx.dsa_bwd_calls.append(128)
            return {"pg_loss": 0.1}, 1.0

        ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=1,
            run_dir=Path("/tmp/slime_kl0_step_timer"),
            args="args",
            models=["m"],
            model=_FakeModel(),
            optimizer="opt",
            scheduler="sched",
            model_config=None,
            sm=types.SimpleNamespace(train_one_step=_fake_train_one_step),
            data_iterator_cls=_fake_data_iter,
            get_tokenizer=None,
            dsa_bwd_calls=[],
            dsa_bwd_kernel=None,
            _hash_stage=None,
        )

        with patch.dict(sys.modules, {"torch": fake_torch}), patch(
            "slime_kl0.megatron.training.step.time.perf_counter", side_effect=_fake_perf_counter
        ):
            res = run_train_step(ctx, 0, [[1, 2, 3], [4, 5, 6]], 2, b_global=2)

        self.assertAlmostEqual(res.train_ms, 10.0)
        # Timer start must happen before batch allocation and iterator creation, and end after cuda_sync.
        t0_idx = events.index("perf_counter")
        t1_idx = len(events) - 1 - events[::-1].index("perf_counter")
        self.assertLess(t0_idx, events.index("batch_alloc"))
        self.assertLess(events.index("batch_alloc"), events.index("data_iterator"))
        self.assertLess(events.index("data_iterator"), events.index("train_one_step"))
        self.assertLess(events.index("train_one_step"), events.index("cuda_sync"))
        self.assertLess(events.index("cuda_sync"), t1_idx)

    def test_shared_single_token_decode_path_for_sample_and_sequential(self):
        from slime_kl0.megatron.rollout.backends import rollout_sequential, sample_single_sequence

        class _FakeTensor:
            def __init__(self, data):
                self.data = list(data) if isinstance(data, (list, tuple)) else [data]
                self.device = "cuda"

            def __len__(self):
                return len(self.data)

            def __getitem__(self, item):
                if isinstance(item, tuple) and len(item) == 2:
                    # logits[0, pos] -> row tensor
                    return _FakeTensor([1.0, 2.0, float(item[1])])
                if item is None:
                    return self
                if isinstance(item, slice):
                    return _FakeTensor(self.data[item])
                return self.data[item]

            def float(self):
                return self

            def clone(self):
                return _FakeTensor(self.data)

            def isfinite(self):
                return types.SimpleNamespace(all=lambda: True)

            def std(self):
                return 1.0

            def softmax(self, dim):
                return self

            def reshape(self, *shape):
                return self

            def item(self):
                return float(self.data[0])

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, *exc):
                return None

        class _FakeGen:
            def __init__(self, device=None):
                self.seed = None

            def manual_seed(self, seed):
                self.seed = seed
                return self

        fake_torch = types.ModuleType("torch")
        fake_torch.long = "int64"
        fake_torch.int = "int32"
        fake_torch.no_grad = lambda: _NoGrad()
        fake_torch.tensor = lambda vals, dtype=None, device=None: _FakeTensor(vals)
        fake_torch.Generator = _FakeGen
        fake_torch.ones = lambda n, device=None, dtype=None: _FakeTensor([1] * n)
        fake_torch.cat = lambda parts: _FakeTensor([x for p in parts for x in p.data])
        fake_torch.stack = lambda parts: _FakeTensor([p.data for p in parts])
        draw_counter = [100]

        def _fake_multinomial(probs, num_samples, generator=None):
            val = draw_counter[0]
            draw_counter[0] += 1
            return _FakeTensor([val])

        fake_torch.multinomial = _fake_multinomial
        fake_torch.cuda = types.SimpleNamespace(synchronize=lambda: None)

        step_records = []

        class _FakeModel:
            def eval(self):
                pass

            def __call__(self, **kw):
                tokens = kw["input_ids"]
                step_records.append(("fwd", list(tokens.data)))
                return _FakeTensor([0.0])

        def _fake_get_batch(iterator, keys, pad_mult, allgather_cp):
            raw, _ = iterator
            return {
                "tokens": raw["tokens"][0],
                "packed_seq_params": "psp",
                "full_loss_masks": "mask",
            }

        def _fake_calc_lp(row, tok, tp_group, chunk_size=1):
            step_records.append(("lp", tok.data[0], chunk_size))
            return _FakeTensor([-0.5 - tok.data[0] * 0.01]), None

        ctx = RuntimeContext(
            rank=0,
            local_rank=0,
            world_size=1,
            run_dir=Path("/tmp/slime_kl0_shared_seq"),
            args=types.SimpleNamespace(
                data_pad_size_multiplier=128, allgather_cp=False, log_probs_chunk_size=1
            ),
            models=[],
            model=_FakeModel(),
            optimizer=None,
            scheduler=None,
            model_config=None,
            sm=types.SimpleNamespace(get_batch=_fake_get_batch),
            data_iterator_cls=lambda raw, idx: (raw, idx),
            get_tokenizer=None,
            dsa_bwd_calls=[],
            dsa_bwd_kernel=None,
            _hash_stage=None,
        )
        cfg = KL0Config.preset("compat")

        class _DummyCtx:
            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return None

        fake_compact_mod = types.ModuleType("slime_kl0.megatron.rollout.cache.compact_dsa")
        fake_compact_mod.CompactDSA = _DummyCtx
        fake_kda_mod = types.ModuleType("slime_kl0.megatron.rollout.cache.kda_cache")
        fake_kda_mod.KdaRollout = _DummyCtx

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "slime_kl0.megatron.rollout.cache.compact_dsa": fake_compact_mod,
                "slime_kl0.megatron.rollout.cache.kda_cache": fake_kda_mod,
            },
        ), patch("slime_kl0.megatron.rollout.backends.get_tp_group", return_value="tp0"):
            # 1) sample_single_sequence with forced tokens & audit rows
            forced = _FakeTensor([77, 88])
            toks, lps, rows = sample_single_sequence(
                ctx, cfg, [10, 20], seed=42, count=2, sample_calc_lp=_fake_calc_lp, forced=forced
            )
            self.assertEqual(toks.data, [10, 20, 77, 88])
            self.assertEqual(len(lps.data), 2)
            self.assertEqual(len(rows.data), 2)

            # 2) sample_single_sequence with CUDA-event marks omits rows and records N+1 marks
            recorded_marks = []
            marks = [types.SimpleNamespace(record=lambda i=i: recorded_marks.append(i)) for i in range(3)]
            toks_m, lps_m, rows_m = sample_single_sequence(
                ctx, cfg, [10, 20], seed=42, count=2, sample_calc_lp=_fake_calc_lp, marks=marks
            )
            self.assertIsNone(rows_m)
            self.assertEqual(recorded_marks, [0, 1, 2])
            self.assertEqual(toks_m.data, [10, 20, 100, 101])

            # 3) rollout_sequential reuses the exact same decode_single_token_step
            seqs, seq_lps, pre_ms, dec_ms = rollout_sequential(
                ctx, cfg, [[10, 20]], resp_len=2, seed_base=42, sample_calc_lp=_fake_calc_lp
            )
            self.assertEqual(seqs[0].data, [10, 20, 102, 103])
            self.assertEqual(len(seq_lps[0].data), 2)
            self.assertGreaterEqual(pre_ms, 0.0)
            self.assertGreaterEqual(dec_ms, 0.0)

        # Verify compact decode happened on step 1 for all three runs (full prompt on step 0, single token on step 1).
        fwds = [rec[1] for rec in step_records if rec[0] == "fwd"]
        self.assertEqual(fwds, [[10, 20], [77], [10, 20], [100], [10, 20], [102]])


if __name__ == "__main__":
    unittest.main()
