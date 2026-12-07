#!/usr/bin/env bash
# Orchestrates the v2 benchmark campaign on the Ubuntu Ryzen machine. Every phase logs to
# bench/results_v2/<RUN_ID>/logs/<phase>.log. The RUN_ID is fixed at first use (bench/v2/.run_id).
#
#   bash bench/v2/run_all.sh <phase>
#
# Phases (in HTGL_Ryzen_Runbook.docx order):
#   env            capture hardware/software environment
#   verify         migration check: digests, tests, pipeline manifest, reproducibility runner
#   smoke          short PostgreSQL + Trillian runs to catch setup errors
#   fabric_setup   one-time Fabric test-network + chaincode setup
#   smoke_fabric   short Fabric/Caliper run
#   pg             full PostgreSQL protocol (~4.5 h)
#   trillian       full Trillian protocol (~2.5 h)
#   fabric         full Fabric/Caliper protocol (~1 h)
#   collect        package results for sending back
#   new_run        start a fresh RUN_ID (only if told to)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$HERE/host.env"

PHASE="${1:-}"
case "$PHASE" in
  env|verify|smoke|fabric_setup|smoke_fabric|pg|trillian|fabric|collect) ;;
  new_run) rm -f "$HERE/.run_id"; echo "RUN_ID reset."; exit 0 ;;
  *) sed -n '2,17p' "$0"; exit 2 ;;
esac
if [ -z "${HTGL_RUN_ID:-}" ]; then
  if [ -f "$HERE/.run_id" ]; then HTGL_RUN_ID="$(cat "$HERE/.run_id")"
  else HTGL_RUN_ID="$(hostname -s)_$(date +%Y%m%dT%H%M)"; echo "$HTGL_RUN_ID" > "$HERE/.run_id"; fi
fi
export HTGL_RUN_ID
RES="$ROOT/bench/results_v2/$HTGL_RUN_ID"
LOGS="$RES/logs"
mkdir -p "$LOGS"
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" || true
PY="$ROOT/.venv-bench/bin/python"
GEN=(taskset -c "$GEN_CPUS")

phase() {
  local name="$1"; shift
  echo "=== $name start $(date -Is) run=$HTGL_RUN_ID ===" | tee -a "$LOGS/$name.log"
  set +e
  "$@" 2>&1 | tee -a "$LOGS/$name.log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "=== $name exit=$rc $(date -Is) ===" | tee -a "$LOGS/$name.log"
  return "$rc"
}

require_protocol() {
  if [ ! -f "$HERE/protocol_digest.txt" ]; then
    echo "Protocol not registered (bench/v2/protocol_digest.txt missing). See HTGL_Ryzen_Runbook.docx, step D4."; exit 1
  fi
  sha256sum -c "$HERE/protocol_digest.txt" >/dev/null || { echo "BENCH_PROTOCOL.json changed after registration."; exit 1; }
}

case "$PHASE" in
  env)          phase env bash "$HERE/capture_env.sh" "$RES/env" ;;
  verify)       phase verify bash "$HERE/verify_migration.sh" "$RES/verify" ;;
  smoke)        phase smoke_pg "${GEN[@]}" "$PY" "$HERE/pg_bench_v2.py" --profile smoke
                phase smoke_trillian "${GEN[@]}" "$PY" "$HERE/trillian_bench_v2.py" --profile smoke ;;
  fabric_setup) phase fabric_setup bash "$HERE/fabric/setup_fabric.sh" ;;
  smoke_fabric) phase smoke_fabric env PROFILE=smoke "${GEN[@]}" bash "$HERE/fabric/run_fabric.sh" ;;
  pg)           require_protocol; phase pg "${GEN[@]}" "$PY" "$HERE/pg_bench_v2.py" --profile full ;;
  trillian)     require_protocol; phase trillian "${GEN[@]}" "$PY" "$HERE/trillian_bench_v2.py" --profile full ;;
  fabric)       require_protocol; phase fabric env PROFILE=full "${GEN[@]}" bash "$HERE/fabric/run_fabric.sh" ;;
  collect)      phase collect bash "$HERE/collect_results.sh" ;;
esac
echo "Phase '$PHASE' finished. Logs: $LOGS"
