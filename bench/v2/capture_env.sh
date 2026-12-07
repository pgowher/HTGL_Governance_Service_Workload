#!/usr/bin/env bash
# Record the hardware/software environment of a benchmark run into DIR.
#   bash bench/v2/capture_env.sh DIR
set -uo pipefail
OUT="${1:?usage: capture_env.sh DIR}"
mkdir -p "$OUT"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
{
  echo "date_utc: $(date -u -Is)"
  echo "hostname: $(hostname)"
  echo "kernel: $(uname -r)"
  grep PRETTY_NAME /etc/os-release
  echo "governors: $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c | tr '\n' ' ')"
  echo "docker: $(docker version --format '{{.Server.Version}}' 2>/dev/null)"
  echo "docker_root: $(docker info --format '{{.DockerRootDir}}' 2>/dev/null)"
  echo "uv: $(uv --version 2>/dev/null)"
  echo "python_bench: $(.venv-bench/bin/python --version 2>&1)"
  echo "node: $(node --version 2>/dev/null)"
  echo "go: $(go version 2>/dev/null)"
  echo "git_head: $(git rev-parse HEAD 2>/dev/null)"
  echo "git_dirty_files: $(git status --porcelain 2>/dev/null | wc -l)"
  echo "protocol_sha256: $(sha256sum bench/v2/BENCH_PROTOCOL.json | cut -d' ' -f1)"
  echo "protocol_registered: $(cat bench/v2/protocol_digest.txt 2>/dev/null)"
} > "$OUT/summary.txt"
lscpu > "$OUT/lscpu.txt"
lscpu -e=CPU,CORE,SOCKET,NODE,MAXMHZ > "$OUT/lscpu_topology.txt"
free -h > "$OUT/memory.txt"
lsblk -d -o NAME,MODEL,TRAN,ROTA,SIZE > "$OUT/disks.txt"
cp bench/v2/host.env "$OUT/host.env"
docker info > "$OUT/docker_info.txt" 2>&1
for ref in \
  "postgres:16.4@sha256:e62fbf9d3e2b49816a32c400ed2dba83e3b361e6833e624024309c35d334b412" \
  "gcr.io/trillian-opensource-ci/db_server:v1.4.0@sha256:0794abd3bdf44a567f5d6ef18a0b76802f388611b63aae33eaf28c3b0c5964d8" \
  "ghcr.io/sigstore/scaffolding/trillian_log_server@sha256:beffee16bb07b5cb051dc4e476d3a1063521ed5ae0b670efc7fe6f3507d94d2b" \
  "ghcr.io/sigstore/scaffolding/trillian_log_signer@sha256:79d57af375cfa997ed5452cc0c02c0396d909fcc91d11065586f119490aa9214" \
  "hyperledger/fabric-peer:2.5.16" "hyperledger/fabric-orderer:2.5.16"; do
  echo "$ref -> $(docker image inspect "$ref" --format '{{json .RepoDigests}}' 2>/dev/null || echo MISSING)"
done > "$OUT/images.txt"
.venv-bench/bin/python -m pip freeze 2>/dev/null > "$OUT/bench_packages.txt" || uv pip list --python .venv-bench/bin/python > "$OUT/bench_packages.txt"
echo "environment captured in $OUT"
