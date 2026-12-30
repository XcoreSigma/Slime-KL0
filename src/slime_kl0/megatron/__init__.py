# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""slime_kl0.megatron: Single-framework Megatron strict KL0, deterministic backward, and dual-cache rollout."""
from __future__ import annotations

from slime_kl0.megatron.config import KL0Config, parse_bool_env
from slime_kl0.megatron.installer import install_kl0
from slime_kl0.megatron.patch_registry import InstallReport, PatchRegistry

__all__ = ["InstallReport", "KL0Config", "PatchRegistry", "install_kl0", "parse_bool_env"]
