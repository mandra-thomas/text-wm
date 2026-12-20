#!/usr/bin/env bash
# NGC4666 job guard (design EXP2; review finding M4). Sourced by pace/_ngc4666.sh; a function so it can be tested.
#
#   ngc_guard <tag> <job> <params file> [<A2 file>]     (run inside the checkout; returns 0 or prints why and 1)
#
# Refuses unless:
#  - <tag>'s name matches the study's tag pattern NGC_TAG_PATTERN, research-paperA-EXP2-<label> (runbook: A1, A2 and
#    logged-deviation tags; review C5);
#  - <tag> is an annotated tag (git cat-file -t gives "tag"), HEAD is its commit and no tracked file differs;
#  - the parameter file (A1), and for core and bracket jobs the A2 file, lies inside this checkout, is tracked at
#    <tag> (git cat-file -e <tag>:<path>) and therefore equals the tagged bytes; and
#  - each such file's SHA-256 appears in the design note at <tag> (the runbook appends it to the addendum).
NGC_TAG_PATTERN='^research-paperA-EXP2-[A-Za-z0-9._-]+$'

ngc_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

ngc_guard() {
  local tag="$1" job="$2" params="$3" a2="${4:-}"
  local top note note_text head_sha tag_sha f abs rel sha
  top="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "ERROR: not inside a git checkout" >&2; return 1; }
  top="$(cd "${top}" && pwd -P)"
  note="notes/research/paperA_cpu/designs/EXP2_nongoal_controls_4666.md"
  if [[ ! "${tag}" =~ ${NGC_TAG_PATTERN} ]]; then
    echo "ERROR: tag name '${tag}' does not match the study's tag pattern ${NGC_TAG_PATTERN}; refusing to score" >&2
    return 1
  fi
  if [[ "$(git cat-file -t "${tag}" 2>/dev/null)" != "tag" ]]; then
    echo "ERROR: ${tag} is not an annotated tag (a lightweight tag or no tag); refusing to score" >&2; return 1
  fi
  head_sha="$(git rev-parse HEAD)"
  tag_sha="$(git rev-parse --verify --quiet "${tag}^{commit}" || true)"
  if [[ -z "${tag_sha}" || "${head_sha}" != "${tag_sha}" ]]; then
    echo "ERROR: HEAD ${head_sha} is not the commit of tag ${tag} (${tag_sha:-missing})" >&2; return 1
  fi
  if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "ERROR: tracked files differ from ${tag}; refusing to score" >&2; return 1
  fi
  local files=("${params}")
  if [[ "${job}" != "smoke" ]]; then files+=("${a2}"); fi
  for f in "${files[@]}"; do
    if [[ -z "${f}" || ! -f "${f}" ]]; then echo "ERROR: addendum file '${f}' missing" >&2; return 1; fi
    abs="$(cd "$(dirname "${f}")" && pwd -P)/$(basename "${f}")"
    case "${abs}" in
      "${top}"/*) rel="${abs#"${top}"/}" ;;
      *) echo "ERROR: ${f} lies outside this checkout; addenda must be committed at ${tag}" >&2; return 1 ;;
    esac
    if ! git cat-file -e "${tag}:${rel}" 2>/dev/null; then
      echo "ERROR: ${rel} is not tracked at ${tag}; commit the addendum under its annotated tag" >&2; return 1
    fi
    sha="$(ngc_sha256 "${abs}")"
    note_text="$(git show "${tag}:${note}" 2>/dev/null || true)"  # no pipe: grep -q under pipefail could fail it
    if ! grep -qF "${sha}" <<<"${note_text}"; then
      echo "ERROR: the SHA-256 of ${rel} (${sha}) is not recorded in the design note at ${tag}" >&2; return 1
    fi
  done
  return 0
}
