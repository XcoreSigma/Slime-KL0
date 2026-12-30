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
        help="Rollout framework. Megatron uses one engine, SGLang uses two. vLLM is planned.",
    )
    group.add_argument(
        "--kl0-policy",
        choices=[p.value for p in AuditPolicy],
        help="How to handle measured drift. Defaults to strict for Megatron and report for SGLang.",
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
