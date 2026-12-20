#!/usr/bin/env bash
# Package the results of the current RUN_ID for sending back to the laptop.
# Creates ~/htgl_results_<RUN_ID>.tar.gz and a .sha256 file next to it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
: "${HTGL_RUN_ID:?HTGL_RUN_ID must be set (run via run_all.sh collect)}"
REL="bench/results_v2/$HTGL_RUN_ID"
ARCHIVE="$HOME/htgl_results_${HTGL_RUN_ID}.tar.gz"
cd "$ROOT"
[ -d "$REL" ] || { echo "No results at $REL"; exit 1; }
# Commits made on this machine (e.g. the protocol registration) travel back as patches.
mkdir -p "$REL/git"
git rev-parse HEAD > "$REL/git/head.txt"
git status --porcelain > "$REL/git/status.txt"
git diff > "$REL/git/uncommitted.diff"
if git rev-parse -q --verify refs/tags/ryzen-base >/dev/null; then
  rm -f "$REL/git/"*.patch
  git format-patch -q ryzen-base..HEAD -o "$REL/git"
else
  echo "tag ryzen-base missing: no patches exported" > "$REL/git/NO_PATCHES.txt"
fi
tar -czf "$ARCHIVE" \
  --exclude="$REL/verify/run_data" --exclude="$REL/verify/run_art" --exclude="$REL/verify/run_fig" \
  --exclude="$REL/logs/collect.log" \
  "$REL" bench/v2/BENCH_PROTOCOL.json bench/v2/host.env \
  $( [ -f bench/v2/protocol_digest.txt ] && echo bench/v2/protocol_digest.txt )
( cd "$(dirname "$ARCHIVE")" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256" )
echo "Created: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
echo "Checksum: $ARCHIVE.sha256"
echo "Copy BOTH files to the laptop folder /home/gowher/Desktop/TSC/incoming/ (HTGL_Ryzen_Runbook.docx, step G2)."
