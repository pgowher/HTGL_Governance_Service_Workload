#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
source "$HERE/host.env"
export HTGL_RUN_ID="${HTGL_RUN_ID:-$(hostname -s)_pgv3_$(date -u +%Y%m%dT%H%M%SZ)}"
PROFILE="${1:-smoke}"
if [[ "$PROFILE" != smoke && "$PROFILE" != full ]]; then exit 2; fi
PY="${HTGL_BENCH_PYTHON:-$ROOT/.venv-bench/bin/python}"
if [[ "$PROFILE" == full ]]; then
  test -f "$HERE/protocol_digest.txt" || { echo "Register the reviewed v3 protocol BEFORE the run"; exit 1; }
  sha256sum -c "$HERE/protocol_digest.txt"
fi
RES="$ROOT/bench/results_v3/$HTGL_RUN_ID"
if [[ -e "$RES" ]]; then echo "Run ID already exists; use a new HTGL_RUN_ID"; exit 1; fi
mkdir -p "$RES/env" "$RES/logs"
{
  date -u
  uname -a
  lscpu
  free -h
  "$PY" --version
  "$PY" -m pip freeze
  docker version
  git rev-parse HEAD || true
  git status --short || true
  sha256sum "$HERE/BENCH_PROTOCOL.json" "$HERE/pg_bench_v3.py" "$HERE/common.py" "$HERE/host.env"
} > "$RES/env/environment.txt" 2>&1
taskset -c "$GEN_CPUS" "$PY" "$HERE/pg_bench_v3.py" --profile "$PROFILE" 2>&1 | tee "$RES/logs/pg_$PROFILE.log"
echo "Saved $RES"
