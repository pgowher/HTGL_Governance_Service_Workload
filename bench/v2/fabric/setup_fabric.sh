#!/usr/bin/env bash
# One-time setup of the Fabric 2.5.16 test network with the governance chaincode (B3).
# Safe to re-run: it tears the network down and brings it up fresh.
#   bash bench/v2/fabric/setup_fabric.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
V2="$(cd "$HERE/.." && pwd)"
# shellcheck disable=SC1091
source "$V2/host.env"
FABRIC_DIR="${FABRIC_DIR:-$HOME/htgl-fabric}"
FABRIC_VERSION="2.5.16"
CC_DIR="$HERE/chaincode/governance"

for tool in docker go node npm jq curl git; do
  command -v "$tool" >/dev/null || { echo "Missing prerequisite: $tool (see HTGL_Ryzen_Runbook.docx, Part B)"; exit 1; }
done

mkdir -p "$FABRIC_DIR"
cd "$FABRIC_DIR"
if [ ! -d fabric-samples ]; then
  curl -sSLO https://raw.githubusercontent.com/hyperledger/fabric/main/scripts/install-fabric.sh
  chmod +x install-fabric.sh
  ./install-fabric.sh --fabric-version "$FABRIC_VERSION" docker binary samples
fi
FS="$FABRIC_DIR/fabric-samples"
export PATH="$FS/bin:$PATH"

# Block cutting: defaults (2 s / 10 tx) cap throughput artificially; protocol sets 250 ms / 500.
CONFIGTX="$FS/test-network/configtx/configtx.yaml"
cp -n "$CONFIGTX" "$CONFIGTX.orig" || true
sed -i -E 's/^(\s*)BatchTimeout: .*/\1BatchTimeout: 250ms/' "$CONFIGTX"
sed -i -E 's/^(\s*)MaxMessageCount: .*/\1MaxMessageCount: 500/' "$CONFIGTX"
grep -nE "BatchTimeout|MaxMessageCount" "$CONFIGTX"

# Chaincode dependencies (pinned contract API v2.0.0).
( cd "$CC_DIR" && GOTOOLCHAIN=local go get github.com/hyperledger/fabric-contract-api-go/v2@v2.0.0 \
                && GOTOOLCHAIN=local go mod tidy )

cd "$FS/test-network"
./network.sh down
./network.sh up createChannel -c mychannel
./network.sh deployCC -c mychannel -ccn governance -ccp "$CC_DIR" -ccl go

# Smoke invoke + query through the peer CLI (Org1), then pin all Fabric containers to the SUT cores.
export FABRIC_CFG_PATH="$FS/config"
export CORE_PEER_TLS_ENABLED=true CORE_PEER_LOCALMSPID=Org1MSP
export CORE_PEER_TLS_ROOTCERT_FILE="$FS/test-network/organizations/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt"
export CORE_PEER_MSPCONFIGPATH="$FS/test-network/organizations/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp"
export CORE_PEER_ADDRESS=localhost:7051
ORDERER_CA="$FS/test-network/organizations/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem"
ORG2_CA="$FS/test-network/organizations/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/tls/ca.crt"
peer chaincode invoke -o localhost:7050 --ordererTLSHostnameOverride orderer.example.com --tls --cafile "$ORDERER_CA" \
  -C mychannel -n governance --peerAddresses localhost:7051 --tlsRootCertFiles "$CORE_PEER_TLS_ROOTCERT_FILE" \
  --peerAddresses localhost:9051 --tlsRootCertFiles "$ORG2_CA" \
  -c '{"function":"RecordEvent","Args":["smoke-1","consent","aGVsbG8="]}' --waitForEvent
peer chaincode query -C mychannel -n governance -c '{"function":"GetEvent","Args":["smoke-1"]}'

for c in $(docker ps --format '{{.Names}}' | grep -E '^(peer|orderer|dev-peer)'); do
  docker update --cpuset-cpus "$SUT_CPUS" "$c" >/dev/null
  echo "pinned $c -> $SUT_CPUS"
done
echo "Fabric test network ready at $FS (governance chaincode deployed)."
