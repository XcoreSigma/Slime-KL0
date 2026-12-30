"""Streaming paired-trace audit with no GPU dependencies."""

import argparse
import json
from pathlib import Path
import sys

from .audit import Trace, compare
from .backends import Backend


def audit_file(path: Path, backend: Backend, *, strict: bool = False) -> dict:
    backend.require_available()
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
                first_diff = dict(line=number, response_index=result.first_diff)
    if not seen:
        raise ValueError("audit file contains no samples")
    return dict(backend=backend.value, mode=backend.mode, strict=strict or backend.strict,
                requests=len(seen), positions=positions, bit_diffs=diffs, max_abs=max_abs,
                first_diff=first_diff, exact=diffs == 0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="slime-kl0")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="compare paired JSONL traces")
    audit.add_argument("path", type=Path)
    audit.add_argument("--backend", choices=[b.value for b in Backend], required=True)
    audit.add_argument("--strict", action="store_true", help="also fail on drift for separate engines")
    args = parser.parse_args(argv)
    try:
        report = audit_file(args.path, Backend(args.backend), strict=args.strict)
    except (OSError, ValueError, NotImplementedError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, allow_nan=False))
    return int(report["strict"] and not report["exact"])


if __name__ == "__main__":
    raise SystemExit(main())
