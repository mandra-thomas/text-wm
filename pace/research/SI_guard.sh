#!/bin/bash
# Freeze guard for the selective-invariance pilot (sourced by SI_job.sbatch; tested by tests/research/test_si_gpu.py).
#   si_guard smoke   -> refuse unless HEAD is exactly a research-SI-design-frozen-* tag's commit and the tree is clean
#   si_guard full    -> refuse unless a research-SI-design-frozen-* tag is at or below HEAD, the tree is clean, and HEAD
#                       differs from the tag only under notes/
# Prints the tag on success; returns 2 on refusal (the job then exits without work).
si_guard() {
  local mode="$1" tag tag_commit outside
  tag=$(git describe --tags --match 'research-SI-design-frozen-*' --abbrev=0 HEAD 2>/dev/null) \
    || { echo "SI guard: no research-SI-design-frozen-* tag at or below HEAD: refused"; return 2; }
  tag_commit=$(git rev-list -n 1 "${tag}")
  [[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "SI guard: working tree not clean: refused"; return 2; }
  if [[ "${mode}" == "smoke" ]]; then
    [[ "$(git rev-parse HEAD)" == "${tag_commit}" ]] || { echo "SI guard: smoke must run at ${tag}: refused"; return 2; }
  else
    if [[ "$(git rev-parse HEAD)" != "${tag_commit}" ]]; then
      outside=$(git diff --name-only "${tag}..HEAD" | grep -v '^notes/' || true)
      [[ -z "${outside}" ]] || { echo "SI guard: HEAD differs from ${tag} outside notes/: refused"; return 2; }
    fi
  fi
  echo "${tag}"
  return 0
}
