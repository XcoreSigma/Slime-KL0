#!/bin/bash
# Training-step profiling wrapper around scripts/run_kl0.sh (disables audit hashes during timing).
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
export BENCH=1
export AUDIT=0
export STEPS=${STEPS:-16}
export N=${N:-16}
export DETAIL=${DETAIL:-cpu}
exec bash "$REPO_ROOT/scripts/run_kl0.sh"
