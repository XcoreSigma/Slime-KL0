"""Pin matching Triton autotune choices within the current process for cross-node replay."""
from __future__ import annotations

import json
from pathlib import Path


def install(mode: str, *, config_dir: Path | None = None, src_file: str = "config006.json", dst_file: str = "config028.json"):
    from triton.runtime.autotuner import Autotuner
    from triton.runtime.jit import JITFunction

    base = Path(config_dir) if config_dir is not None else Path("results")
    src = json.loads((base / src_file).read_text())
    dst = json.loads((base / dst_file).read_text())
    choices = {}
    selected = {
        "pair": {"kda_gate_bwd_kernel", "causal_conv1d_bwd_kernel"},
        "gate": {"kda_gate_bwd_kernel"},
        "conv": {"causal_conv1d_bwd_kernel"},
    }
    assert mode in (*selected, "all"), f"Unsupported pin mode: {mode}"
    for key in sorted(src.keys() & dst.keys()):
        a, b = src[key], dst[key]
        assert a["name"] == b["name"] and a["key"] == b["key"]
        if a["config"] == b["config"]:
            continue
        if mode != "all" and b["name"] not in selected[mode]:
            continue
        choices[b["name"], tuple(b["key"])] = b["config"]

    orig = Autotuner.check_disk_cache

    def checked(self, tuning_key, configs, bench_fn):
        fn = self.fn
        while not isinstance(fn, JITFunction):
            fn = fn.fn
        desired = choices.get((fn.__name__, tuning_key))
        if desired is None:
            return orig(self, tuning_key, configs, bench_fn)
        options = [c for c in configs if all(getattr(c, k) == v for k, v in desired.items())]
        assert len(options) == 1, (fn.__name__, options)
        self.cache[tuning_key] = options[0]
        print("PINNED", fn.__name__, desired, flush=True)
        return True

    Autotuner.check_disk_cache = checked
    return orig
