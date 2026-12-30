# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Keep the FP32 mHC projection's row geometry invariant in prefill and decode."""
import inspect
import torch
import torch.nn.functional as F


def project(x, w):
    assert x.shape[0] % 128 == 0 and x.ndim == 3 and x.shape[1] == 1
    return torch.cat([F.linear(t, w) for t in x.split(128)])


def install():
    from slime_kl0.megatron.integrations import glm5

    layer = glm5.get_glm5_layer_module()

    original = layer.mhc_pre
    src = inspect.getsource(original)
    key = "F.linear(xf, weight.float())"
    assert src.count(key) == 1
    env = dict(original.__globals__, fixed_projection=project)
    exec(compile(src.replace(key, "fixed_projection(xf, weight.float())"), "<mhc_tiles>", "exec"), env)
    layer.mhc_pre = env["mhc_pre"]
    return original
