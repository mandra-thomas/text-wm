#!/usr/bin/env bash
# Make the immutable per-tag execution directory of a CL tag on ICE (notes/research/CL_design.md, section 9.1):
#   bash pace/research/CL_make_exec.sh research-CL-smoke-2026-12-15
# Clones the repository from origin into /storage/ice1/2/1/gmat3/research/CL/exec/<tag>/, checks out the tag (detached),
# verifies the tag's commit, and removes write permission from the whole tree. An existing exec dir is never touched.
# Jobs already queued from an older exec dir keep using it; a new tag gets a new exec dir.
set -euo pipefail
TAG="${1:?tag}"
[[ "${TAG}" =~ ^research-CL- ]] || { echo "not a research-CL-* tag"; exit 1; }
ROOT=/storage/ice1/2/1/gmat3/research/CL
DEST="${ROOT}/exec/${TAG}"
[[ ! -e "${DEST}" ]] || { echo "${DEST} exists: exec dirs are immutable; use a new tag"; exit 1; }
URL="${CL_REPO_URL:-$(git -C "$(dirname "$0")/../.." remote get-url origin)}"
mkdir -p "${ROOT}/exec" "${ROOT}/logs" "${ROOT}/runs"
git clone --quiet --no-checkout "${URL}" "${DEST}"
git -C "${DEST}" fetch --quiet --tags origin
git -C "${DEST}" -c advice.detachedHead=false checkout --quiet "refs/tags/${TAG}"
[[ "$(git -C "${DEST}" describe --exact-match --tags HEAD)" == "${TAG}" ]] || { echo "checkout is not at ${TAG}"; exit 1; }
[[ -z "$(git -C "${DEST}" status --porcelain)" ]] || { echo "exec dir not clean"; exit 1; }
chmod -R a-w "${DEST}"
echo "exec dir ${DEST} at $(git -C "${DEST}" rev-parse HEAD) (read-only)"
