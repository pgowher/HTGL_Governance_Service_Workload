#!/usr/bin/env bash
# Verify that the migrated project reproduces on this machine (no benchmarks).
#   bash bench/v2/verify_migration.sh DIR
# Steps: source digests, test suite, v2 pipeline manifest check, full reproducibility runner.
set -uo pipefail
OUT="${1:?usage: verify_migration.sh DIR}"
mkdir -p "$OUT"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
status=0
step() { echo "--- $1"; shift; "$@"; rc=$?; echo "--- exit=$rc"; [ $rc -eq 0 ] || status=1; }

step "1/4 archived source digests"      .venv-htgl/bin/python fetch_sources.py --verify
step "2/4 test suite"                   .venv-dev/bin/python -m pytest -q tests/
step "3/4 v2 pipeline manifest check"   .venv-htgl/bin/python pipeline_v2.py --check
PY312="$(uv python find 3.12)"
step "4/4 reproducibility runner (fresh venv, v1 digest + v2 manifest)" \
  "$PY312" run_experiment.py --venv .venv-runner --record-dir "$OUT/records" \
     --output-dir "$OUT/run_data" --artifact-dir "$OUT/run_art" --figure-dir "$OUT/run_fig"
echo "verify_migration overall status: $status (0 = all passed)"
exit $status
