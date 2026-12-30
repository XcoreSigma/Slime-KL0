"""Options shared by slime's training driver and its rollout and replay hooks."""

from ...backends import Backend
from ...config import AuditPolicy, resolve_policy


def add_kl0_arguments(parser):
    """Pass to slime.utils.arguments.parse_args as add_custom_arguments."""
    group = parser.add_argument_group("KL0 for slime")
    group.add_argument(
        "--kl0-backend",
        required=True,
        choices=[b.value for b in Backend],
        help="Rollout framework. Megatron uses homogeneous rollout and training, SGLang uses a heterogeneous pair. vLLM is planned.",
    )
    group.add_argument(
        "--kl0-policy",
        choices=[p.value for p in AuditPolicy],
        help="How to handle measured drift. Defaults to strict for Megatron and report for SGLang.",
    )
    group.add_argument(
        "--kl0-trace-dir",
        type=str,
        default=None,
        help="Job-specific shared filesystem directory for immutable rollout audit evidence.",
    )
    group.add_argument(
        "--kl0-run-dir",
        type=str,
        default=None,
        help="Per-job working directory for Megatron KL0 runtime caches and diagnostics.",
    )
    group.add_argument(
        "--kl0-actor-registry-name",
        type=str,
        default=None,
        help="Named Ray registry actor used by RolloutManager to locate shared Megatron actors.",
    )
    group.add_argument(
        "--kl0-tokenizer-path",
        type=str,
        default=None,
        help="Serializable HF tokenizer path resolved inside RolloutManager.",
    )
    group.add_argument(
        "--kl0-reward-fn-path",
        type=str,
        default=None,
        help="Serializable module.callable reward function path resolved inside RolloutManager.",
    )
    group.add_argument(
        "--kl0-continuous-batching",
        action="store_true",
        default=False,
        help="Enable slot-based continuous batching for the Megatron rollout backend.",
    )
    group.add_argument(
        "--kl0-slot-capacity",
        type=int,
        default=16,
        help="Per-rank decode slot capacity for Megatron continuous batching.",
    )
    group.add_argument(
        "--kl0-eos-token-ids",
        type=str,
        default=None,
        help="Comma-separated EOS token IDs for Megatron continuous batching (empty string disables EOS stopping).",
    )
    group.add_argument(
        "--kl0-allow-stale-versions",
        action="store_true",
        default=False,
        help="Allow off-policy stale weight versions in dual-engine report-mode audits (fully-async rollout).",
    )
    return parser


def backend_policy(args, expected: Backend) -> AuditPolicy:
    """Validate a hook's provider before reading observations or installing patches."""
    backend = Backend(getattr(args, "kl0_backend", expected.value))
    if backend is not expected:
        raise ValueError(f"expected KL0 backend {expected.value}, got {backend.value}")
    policy = getattr(args, "kl0_policy", None)
    if policy is None:
        # Existing applications can also call the individual hooks without the driver.
        if backend is Backend.SGLANG:
            policy = getattr(args, "kl0_audit_policy", None)
        elif hasattr(args, "kl0_strict_audit"):
            policy = AuditPolicy.STRICT if args.kl0_strict_audit else AuditPolicy.REPORT
    return resolve_policy(backend, policy)
