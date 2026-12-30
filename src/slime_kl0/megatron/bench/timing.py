# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""One update per step, with request-local CUDA events and optional warmup CPU/CUPTI traces."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import functools
import math
import os
import re
import time

from slime_kl0.megatron.config import parse_bool_env
from slime_kl0.megatron.integrations import glm5
from slime_kl0.megatron.integrations.megatron import RuntimeContext
from slime_kl0.megatron.integrations.slime import get_slime_loss_module


PROFILE_FORBIDDEN_FLAGS = ("ROW_STATS", "AUDIT", "CHECK_LAYERS", "SHADOW", "FIXED")


def check_profile_env() -> None:
    active = [k for k in PROFILE_FORBIDDEN_FLAGS if parse_bool_env(k, False)]
    if active:
        raise AssertionError(
            f"Profiling requires diagnostic/audit flags to be disabled, but active: {', '.join(active)}"
        )


class Trace:
    def __init__(self):
        self.enabled = False
        self.events = []
        self.ranges = []
        self.shapes = {}
        self.seen = set()
        self.stream = None

    def begin(self):
        import torch

        self.events = []
        self.ranges = []
        self.shapes = {}
        self.seen = set()
        self.enabled = True
        self.stream = torch.cuda.current_stream()
        self.mark()

    def mark(self):
        import torch

        e = torch.cuda.Event(enable_timing=True)
        e.record(self.stream)
        self.events.append(e)
        return len(self.events) - 1

    @contextmanager
    def section(self, name):
        if not self.enabled:
            yield
            return
        idx = self.mark()
        try:
            yield
        finally:
            self.ranges.append((name, idx, self.mark()))

    def finish(self):
        self.mark()
        self.enabled = False

    def result(self):
        stamps = [self.events[0].elapsed_time(e) for e in self.events]
        return dict(
            shapes=self.shapes,
            span_ms=stamps[-1],
            ranges=[(k, stamps[l], stamps[r]) for k, l, r in self.ranges],
        )

    def wrap(self, obj, key, label):
        if not callable(getattr(obj, key, None)):
            return
        orig = getattr(obj, key)

        @functools.wraps(orig)
        def measured(*args, **kwargs):
            import torch

            if not self.enabled:
                return orig(*args, **kwargs)
            tag = label
            if label in ("dsa_index", "kda_chunk"):
                tag = ("re." if torch.is_grad_enabled() else "fw.") + label
            with self.section(tag):
                value = orig(*args, **kwargs)
            if label == "logprob":
                logits = args[0] if args else kwargs["logits"]
                self.shapes["loss_logits"] = list(logits.shape)
            return value

        setattr(obj, key, measured)

    def module(self, module, key):
        original = module.forward

        @functools.wraps(original)
        def measured(*args, **kwargs):
            import torch

            if not self.enabled:
                return original(*args, **kwargs)
            prefix = "re." if key in self.seen else "fw."
            self.seen.add(key)
            with self.section(prefix + key):
                out = original(*args, **kwargs)
            if key == "output_layer":
                y = out[0] if isinstance(out, tuple) else out
                self.shapes["projection"] = list(y.shape)
            if torch.is_grad_enabled():
                x = args[0] if args else kwargs.get("hidden_states")
                y = out[0] if isinstance(out, tuple) else out
                if torch.is_tensor(x) and x.requires_grad and torch.is_tensor(y) and y.requires_grad:
                    start = []

                    def enter(_g):
                        start.append(self.mark())

                    def leave(_g):
                        if start:
                            self.ranges.append(("bw." + key, start.pop(), self.mark()))

                    y.register_hook(enter)
                    x.register_hook(leave)
            return out

        module.forward = measured

    def install(self, ctx: RuntimeContext):
        import torch.distributed as dist
        from megatron.core.pipeline_parallel import schedules

        loss_module = get_slime_loss_module()
        attention = glm5.get_glm5_attention_module()
        NopeDSAttention = attention.NopeDSAttention

        m, opt, sm, cfg = ctx.model, ctx.optimizer, ctx.sm, ctx.model_config
        self.wrap(schedules, "backward_step", "bw.schedule")
        self.wrap(cfg, "finalize_model_grads_func", "finalize_grads")
        self.wrap(sm, "loss_function", "loss")
        self.wrap(loss_module, "get_log_probs_and_entropy", "logprob")
        self.wrap(attention, "pooled_indexer_topk", "dsa_index")
        self.wrap(attention, "chunk_kda", "kda_chunk")
        self.wrap(sm, "get_batch", "batch")
        self.wrap(m, "zero_grad_buffer", "clear_grads")
        self.wrap(opt, "zero_grad", "clear_grads")
        self.wrap(opt, "step", "opt.step")
        for name in (
            "all_to_all_single",
            "all_to_all",
            "all_reduce",
            "all_gather_into_tensor",
            "reduce_scatter_tensor",
            "all_gather",
            "reduce_scatter",
            "barrier",
        ):
            self.wrap(dist, name, "comm." + name)
        dsa_indices = {
            re.search(r"decoder\.layers\.(\d+)", name).group(1)
            for name, mod in m.named_modules()
            if isinstance(mod, NopeDSAttention) and re.search(r"decoder\.layers\.(\d+)", name)
        }
        for name, module in m.named_modules():
            match = re.search(r"decoder\.layers\.(\d+)(.*)$", name)
            if match:
                idx, part = match.groups()
                if part not in (
                    "",
                    ".self_attention",
                    ".mlp",
                    ".mlp.experts",
                    ".mlp.router",
                    ".mlp.shared_experts",
                    ".self_attention.indexer",
                ):
                    continue
                tag = part.lstrip(".") or "layer"
                tag = tag.replace("self_attention", "dsa" if idx in dsa_indices else "kda")
                self.module(module, f"L{idx}.{tag}")
            elif name.endswith((".output_layer", ".embedding", ".decoder.final_layernorm")):
                self.module(module, name.split(".")[-1])
        self.wrap(m, "forward", "fw.model")


def run_profile(ctx: RuntimeContext, sample, make_batch, prompts, n: int):
    check_profile_env()
    import torch
    import torch.distributed as dist
    from slime_kl0.megatron.rollout.cache.compact_dsa import CompactDSA
    from slime_kl0.megatron.rollout.cache.kda_cache import KdaRollout
    tr = Trace()
    tr.install(ctx)
    rows = []
    m = ctx.model
    for i, p in enumerate(prompts):
        enabled = i % 4 in (1, 2) and i != 2
        m.eval()
        marks = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
        with CompactDSA(m, 128), KdaRollout(m, 128, False, True):
            tokens, lp, _ = sample(p, 4242 + ctx.rank + ctx.world_size * i, marks)
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        detail = os.getenv("DETAIL", "none")
        cpu = gpu = None
        if i == 2 and detail in ("cpu", "both"):
            import cProfile

            cpu = cProfile.Profile()
            cpu.enable()
        if i == 3 and detail in ("gpu", "both"):
            from torch.profiler import ProfilerActivity, profile

            gpu = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            gpu.start()

        t0 = time.perf_counter()
        if enabled:
            tr.begin()
        m.train()
        ctx.dsa_bwd_calls.clear()
        it = ctx.data_iterator_cls(make_batch(tokens, n), [[0]])
        _, norm = ctx.sm.train_one_step(
            ctx.args, i, 0, [it], ctx.models, ctx.optimizer, ctx.scheduler, 1, ctx.world_size
        )
        if enabled:
            tr.finish()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) * 1000

        if cpu:
            cpu.disable()
            from pstats import Stats

            stats = Stats(cpu).stats
            entries = [
                dict(fn=f"{path}:{line} {name}", calls=nc, self_ms=tt * 1000, inclusive_ms=ct * 1000)
                for (path, line, name), (_, nc, tt, ct, _) in stats.items()
            ]
            ctx.save("cpu", sorted(entries, key=lambda e: -e["self_ms"])[:100])
        if gpu:
            gpu.stop()
            kernels = defaultdict(list)
            for ev in gpu.events():
                if ev.device_type == torch.autograd.DeviceType.CUDA:
                    kernels[ev.name].append(ev.time_range.elapsed_us() / 1000)
            ctx.save(
                "kernels",
                sorted(
                    [dict(name=k, calls=len(v), sum_ms=sum(v)) for k, v in kernels.items()],
                    key=lambda e: -e["sum_ms"],
                ),
            )

        assert len(ctx.dsa_bwd_calls) >= 1 and 0 < float(norm) < math.inf
        row = dict(
            step=i,
            rank=ctx.rank,
            train_ms=wall,
            traced=enabled,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        if enabled:
            row.update(tr.result())
        rows.append(row)
        ctx.save("timing", rows)
        ctx.save(f"bench{i}", dict(tokens=tokens.tolist(), logp=lp.tolist(), grad_norm=float(norm)))
        if ctx.rank == 0:
            print("SEGMENT", i, enabled, round(wall, 2), len(row.get("ranges", [])), flush=True)
