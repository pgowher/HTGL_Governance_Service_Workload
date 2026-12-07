#!/usr/bin/env bash
# B3 benchmark: Hyperledger Caliper 0.6.0 against the Fabric test network (run setup_fabric.sh first).
#   PROFILE=smoke|full HTGL_RUN_ID=... bash bench/v2/fabric/run_fabric.sh
# Run it under the generator CPU set (run_all.sh does this with taskset).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V2="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$V2/../.." && pwd)"
# shellcheck disable=SC1091
source "$V2/host.env"
: "${HTGL_RUN_ID:?HTGL_RUN_ID must be set}"
PROFILE="${PROFILE:-full}"
FS="${FABRIC_DIR:-$HOME/htgl-fabric}/fabric-samples"
OUT="$ROOT/bench/results_v2/$HTGL_RUN_ID/fabric_$PROFILE"
PY="$ROOT/.venv-bench/bin/python"
mkdir -p "$OUT/latencies"

if [ "$PROFILE" = "full" ]; then REPS=3; else REPS=1; fi

cd "$HERE/caliper"
if [ ! -d node_modules/@hyperledger/caliper-cli ]; then
  [ -f package.json ] || npm init -y >/dev/null
  npm install --no-audit --no-fund @hyperledger/caliper-cli@0.6.0
  npx caliper bind --caliper-bind-sut fabric:fabric-gateway
fi
sed "s#__FS__#$FS#g" networkconfig.template.yaml > networkconfig.yaml

# Re-pin Fabric containers (chaincode containers may have been recreated).
for c in $(docker ps --format '{{.Names}}' | grep -E '^(peer|orderer|dev-peer)'); do
  docker update --cpuset-cpus "$SUT_CPUS" "$c" >/dev/null
done

# Resource sampling of the Fabric containers every 5 s (stopped at exit).
( while true; do docker stats --no-stream --format '{{.Name}},{{.CPUPerc}},{{.MemUsage}}' \
    | sed "s/^/$(date +%s),/" >> "$OUT/docker_stats.csv"; sleep 5; done ) &
STATS_PID=$!
trap 'kill $STATS_PID 2>/dev/null || true' EXIT

for rep in $(seq 0 $((REPS - 1))); do
  "$PY" make_benchconfig.py --profile "$PROFILE" --rep "$rep" --out-dir "$OUT/latencies" --file "benchconfig_rep$rep.yaml"
  npx caliper launch manager --caliper-workspace ./ --caliper-networkconfig networkconfig.yaml \
      --caliper-benchconfig "benchconfig_rep$rep.yaml" --caliper-flow-only-test 2>&1 | tee "$OUT/caliper_rep$rep.log"
  [ -f report.html ] && mv report.html "$OUT/report_rep$rep.html"
  cp "benchconfig_rep$rep.yaml" "$OUT/"
done

{
  echo "{"
  echo "  \"protocol_sha256\": \"$(sha256sum "$V2/BENCH_PROTOCOL.json" | cut -d' ' -f1)\","
  echo "  \"profile\": \"$PROFILE\", \"repetitions\": $REPS,"
  echo "  \"fabric_version\": \"2.5.16\", \"caliper\": \"0.6.0 fabric:fabric-gateway\","
  echo "  \"configtx\": \"$(grep -E 'BatchTimeout|MaxMessageCount' "$FS/test-network/configtx/configtx.yaml" | tr -s ' ' | tr '\n' ';')\","
  echo "  \"sut_cpus\": \"$SUT_CPUS\", \"gen_cpus\": \"$GEN_CPUS\""
  echo "}"
} > "$OUT/run_config.json"
echo "Fabric results in $OUT"
