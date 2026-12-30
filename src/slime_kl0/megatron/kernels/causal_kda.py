# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Process-local workaround for FLA token-parallel KDA with head_dim=128.

Eliminates FLA safe_gate prefix-length dependence by switching to the causal
token-parallel diagonal block path with compile-time BK=128 specialization.
"""
import importlib.util
from pathlib import Path
import sys

from slime_kl0.megatron.integrations import glm5


_ORIG_TOKEN_PARALLEL = None
_ORIG_CHUNK_KDA = None


def uninstall() -> bool:
    global _ORIG_TOKEN_PARALLEL, _ORIG_CHUNK_KDA
    if _ORIG_TOKEN_PARALLEL is None and _ORIG_CHUNK_KDA is None:
        return False
    from fla.ops.kda import chunk_intra

    attention = glm5.get_glm5_attention_module()

    if _ORIG_TOKEN_PARALLEL is not None:
        chunk_intra.chunk_kda_fwd_intra_token_parallel = _ORIG_TOKEN_PARALLEL
        _ORIG_TOKEN_PARALLEL = None
    if _ORIG_CHUNK_KDA is not None:
        attention.chunk_kda = _ORIG_CHUNK_KDA
        _ORIG_CHUNK_KDA = None
    return True


def install(directory: Path):
    global _ORIG_TOKEN_PARALLEL, _ORIG_CHUNK_KDA
    from fla.ops.kda import chunk_intra, chunk_intra_token_parallel

    attention = glm5.get_glm5_attention_module()

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    src = Path(chunk_intra_token_parallel.__file__).read_text()
    original = "BK: tl.constexpr = triton.next_power_of_2(K)"
    assert src.count(original) == 1
    local = directory / "causal_head128.py"
    local.write_text(src.replace(original, "tl.static_assert(K == 128)\n    BK: tl.constexpr = 128"))
    spec = importlib.util.spec_from_file_location("causal_head128", local)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if _ORIG_TOKEN_PARALLEL is None:
        _ORIG_TOKEN_PARALLEL = chunk_intra.chunk_kda_fwd_intra_token_parallel
    chunk_intra.chunk_kda_fwd_intra_token_parallel = mod.chunk_kda_fwd_intra_token_parallel
    orig = _ORIG_CHUNK_KDA or attention.chunk_kda
    _ORIG_CHUNK_KDA = orig

    def causal_diag(*args, **kw):
        assert kw["use_gate_in_kernel"] and kw["lower_bound"] == -5.0 and kw["safe_gate"]
        assert args[0].shape[-1] == 128
        kw["safe_gate"] = False
        return orig(*args, **kw)

    attention.chunk_kda = causal_diag
    return orig, causal_diag
