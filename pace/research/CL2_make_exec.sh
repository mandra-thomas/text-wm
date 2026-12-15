#!/usr/bin/env bash
# Immutable per-tag execution directory of a CL2 tag on ICE (notes/research/CL2_design.md, section 9):
#   bash pace/research/CL2_make_exec.sh research-CL2-smoke-2026-12-15
# Adapted from CL_make_exec.sh. Clones into /storage/ice1/2/1/gmat3/research/CL2/exec/<tag>/, checks the tag out,
# creates logs/ and .cache/ (writable, listed in .git/info/exclude), and makes everything else read-only.
set -euo pipefail
TAG="${1:?tag}"
[[ "${TAG}" =~ ^research-CL2-(smoke|design-frozen|deviation)- ]] || { echo "not a research-CL2-* tag"; exit 1; }
ROOT=/storage/ice1/2/1/gmat3/research/CL2
DEST="${ROOT}/exec/${TAG}"
[[ ! -e "${DEST}" ]] || { echo "${DEST} exists: exec dirs are immutable; use a new tag"; exit 1; }
URL="${CL2_REPO_URL:-$(git -C "$(dirname "$0")/../.." remote get-url origin)}"
mkdir -p "${ROOT}/exec" "${ROOT}/logs" "${ROOT}/runs"
git clone --quiet --depth 1 --branch "${TAG}" "${URL}" "${DEST}"
[[ "$(git -C "${DEST}" describe --exact-match --tags HEAD)" == "${TAG}" ]] || { echo "checkout is not at ${TAG}"; exit 1; }
mkdir -p "${DEST}/logs" "${DEST}/.cache"
printf 'logs/\n.cache/\n' >> "${DEST}/.git/info/exclude"
chmod -R a-w "${DEST}"
chmod -R u+w "${DEST}/logs" "${DEST}/.cache"
[[ -z "$(git -C "${DEST}" status --porcelain)" ]] || { echo "exec dir not clean"; git -C "${DEST}" status --short | head; exit 1; }
echo "exec dir ${DEST} at $(git -C "${DEST}" rev-parse HEAD) (read-only except logs/ and .cache/)"
