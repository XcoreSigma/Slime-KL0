"""Temporary test doubles that leave other imports and PyTorch registrations intact."""
from contextlib import contextmanager
import sys


@contextmanager
def stub_modules(replacements, *, absent=()):
    # patch.dict(sys.modules, ...) discards every import made during the test.
    # Reimporting torch.distributed then attempts to register c10d operators twice.
    missing = object()
    old = {k: sys.modules.get(k, missing) for k in (*replacements, *absent)}
    for key in absent:
        sys.modules.pop(key, None)
    sys.modules.update(replacements)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is missing:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
