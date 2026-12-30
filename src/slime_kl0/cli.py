"""Streaming paired-trace audit with no GPU dependencies."""

import argparse
import json
import sys
from pathlib import Path

from .audit import Trace, compare
from .audit.layerwise import summarize_layers
from .backends import Backend
from .config import AuditPolicy, resolve_policy


def audit_file(path: Path, backend: Backend, *, strict: bool = False, policy: str | None = None) -> dict:
    if strict and policy == "report":
        raise ValueError("strict and report are mutually exclusive")
    selected = resolve_policy(backend, "strict" if strict else policy)
    seen = set()
    positions = diffs = 0
    max_abs = 0.0
    first_diff = None
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                if record["backend"] != backend.value:
                    raise ValueError("backend does not match selection")
                if "architecture" in record and record["architecture"] != backend.architecture.value:
                    raise ValueError("training–inference architecture does not match backend")
                if "mode" in record and record["mode"] != backend.mode.value:
                    raise ValueError("engine mode does not match backend")
                rollout = Trace(**record["rollout"])
                training = Trace(**record["training"])
                result = compare(rollout, training)
                key = (rollout.weight_version, rollout.request_id)
                if key in seen:
                    raise ValueError("duplicate request within a policy version")
                seen.add(key)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
            positions += result.positions
            diffs += result.bit_diffs
            max_abs = max(max_abs, result.max_abs)
            if first_diff is None and result.first_diff is not None:
                first_diff = {"line": number, "response_index": result.first_diff}
    if not seen:
        raise ValueError("audit file contains no samples")
    return {
        "backend": backend.value,
        "architecture": backend.architecture.value,
        "mode": backend.mode.value,
        "strict": selected is AuditPolicy.STRICT,
        "policy": selected.value,
        "requests": len(seen),
        "positions": positions,
        "bit_diffs": diffs,
        "max_abs": max_abs,
        "first_diff": first_diff,
        "exact": diffs == 0,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="slime-kl0")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="compare paired JSONL traces")
    audit.add_argument("path", type=Path)
    audit.add_argument(
        "--backend", "--kl0-backend", choices=[b.value for b in Backend], required=True,
        help="Rollout framework with Megatron training. Megatron is homogeneous, SGLang heterogeneous. vLLM is planned.",
    )
    group = audit.add_mutually_exclusive_group()
    group.add_argument("--policy", "--kl0-policy", choices=[p.value for p in AuditPolicy])
    group.add_argument(
        "--strict",
        action="store_const",
        dest="policy",
        const="strict",
        help="fail on any observed bit difference",
    )
    layers = commands.add_parser("layerwise", help="check the upstream layer comparator JSON")
    layers.add_argument("path", type=Path)
    layers.add_argument("--layers", type=int, required=True, help="expected decoder layer count")
    args = parser.parse_args(argv)
    try:
        if args.command == "layerwise":
            report = summarize_layers(json.loads(args.path.read_text()), expected_layers=args.layers)
            failed = not report["zero_abs"]
        else:
            report = audit_file(args.path, Backend(args.backend), policy=args.policy)
            failed = report["strict"] and not report["exact"]
    except (OSError, TypeError, ValueError, OverflowError, NotImplementedError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
