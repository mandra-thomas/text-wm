#!/usr/bin/env bash
# Copy every research output from ICE to durable local storage and verify it by checksum.
#
#   bash scripts/research/preserve_from_ice.sh [DEST]
#
# DEST defaults to ../text-wm-runs-archive/research_2026-12 (outside the repository). Copies
# /storage/ice1/2/1/gmat3/research/ (code checkouts excluded: they are git bundles of pushed branches; caches excluded;
# base-model weights are never stored there). Incremental: rerun as often as wanted. After copying it computes SHA-256
# of every file on ICE and locally and writes MANIFEST_<date>.sha256 plus VERIFY_<date>.txt listing any mismatch.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${1:-${HERE}/../text-wm-runs-archive/research_2026-12}"
SRC=/storage/ice1/2/1/gmat3/research
STAMP=$(date +%Y-%m-%d_%H%M)
mkdir -p "$DEST"
rsync -a --partial --exclude=/A/code/ --exclude=/B/code/ --exclude=/C/code/ --exclude=/D/code/ --exclude=/E/code/ \
  --exclude=.cache/ --exclude=__pycache__/ --exclude='*.bundle' "ice:${SRC}/" "$DEST/"
# remote manifest (relative paths), same exclusions
ssh -o BatchMode=yes ice "cd ${SRC} && find . -type f ! -path './*/code/*' ! -path '*/.cache/*' ! -path '*/__pycache__/*' ! -name '*.bundle' -print0 | sort -z | xargs -0 sha256sum" > "$DEST/MANIFEST_${STAMP}.sha256"
( cd "$DEST" && shasum -a 256 -c "MANIFEST_${STAMP}.sha256" 2>&1 | grep -v ': OK$' || true ) > "$DEST/VERIFY_${STAMP}.txt"
N=$(wc -l < "$DEST/MANIFEST_${STAMP}.sha256"); BAD=$(grep -c . "$DEST/VERIFY_${STAMP}.txt" || true)
echo "files on ICE: $N; mismatches or missing locally: $BAD (files still being written on ICE show up here); see $DEST/VERIFY_${STAMP}.txt"
du -sh "$DEST"
