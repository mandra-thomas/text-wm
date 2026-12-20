#!/usr/bin/env bash
# Shared body of the NGC4666 jobs (design EXP2: notes/research/paperA_cpu/designs/EXP2_nongoal_controls_4666.md,
# runbook EXP2_RUNBOOK.md beside it). Sourced by pace/NGC4666_{smoke,core,bracket}.sbatch with NGC_JOB set.
#
# Every cluster path comes from the environment; nothing here names a user or a home directory. The job chain
# (wf/research/ngc/chain.py) submits every job with `sbatch --export=ALL` and the variables in the environment (never
# --export=ALL,VAR="a,b": sbatch cuts the value at a comma); never submit by hand.
#
# Required:
#   NGC_MODEL      one model tag: qwen3.5-9b | qwen3-8b | llama3.1-8b (one model per job; revision 4: Ministral-3-8B
#                  is excluded, M4 = excluded is fixed in the note and the code)
#   NGC_PARAMS     the parameter file of addendum A1 (B only, since revision 4); section 12 items 2 and 3 and M4 are
#                  fixed in the note (wf/research/ngc/params.py FROZEN_*)
#   NGC_A2         the smoke record of addendum A2 (core and bracket jobs only)
#   NGC_OUT        the study's output root; every NGC4666 job (smoke included) writes under it, and the budget
#                  check finds the study's Slurm jobs there (job logs and chain log) and charges them their sacct
#                  elapsed x allocated GPUs (revision 4), so it must be the same folder for the whole study
#   NGC_RUNS_DIR   folder holding rq12_transitions_s0..s2 (archive text-wm-fix12/runs), for the item population
#   NGC_HF_CACHE   Hugging Face hub cache holding the pinned model snapshot (downloaded beforehand; jobs are offline)
#   NGC_TAG        the annotated tag this checkout must be at (A1 tag for the smoke; A2 tag for core and bracket).
#                  pace/_ngc4666_guard.sh refuses a lightweight tag, a checkout not at the tag, and an A1 (or A2)
#                  file that is outside the checkout, untracked at the tag or whose SHA-256 the note does not record
#   SERVE_ENV      the serve2 environment (torch 2.14.1, transformers 5.23.0; design section 4)
# Set by the job chain (wf/research/ngc/chain.py; review M1), never by hand:
#   NGC_TIME_MIN     the wall time the chain gave this job (minutes); the runner stops cleanly before it (exit 5)
#   NGC_RESCORE=1    score into <job>_<model>_r1/ (the one G2 rescore; review M2)
#   NGC_CHAIN_PHASE / NGC_CHAIN_MODEL   after the runner exits, pace/ngc4666_chain_submit.sh submits the next step
# NGC_T0 (the job's start, epoch seconds) is set here at the top: the runner counts GPU-hours from it (review m1).
# Optional:
#   NGC_SACCT          the sacct binary for the budget accounting (default: sacct on PATH; wf/research/ngc/budget.py)
#   NGC_NODE_LOCAL=1   copy the model's cache folder to node-local disk before loading (removed at exit)
#   NGC_EXPECT_TORCH / NGC_EXPECT_TRANSFORMERS   version prefixes checked before scoring (defaults 2.14.1 / 5.23.0)
#
# Exit codes (wf.research.ngc.runner): 0 complete; 2 G0 failed before any score (nothing scored; fix and rerun);
# 3 budget cap B reached (no further NGC4666 job may start); 4 overrun stop at 1.5x projection (inspect the logs for an
# infrastructure fault WITHOUT reading any score, then `python -m wf.research.ngc.chain start --phase ...` resubmits
# the step: it resumes from its checkpoint); 5 clean stop before the wall time (the chain resubmits the same step);
# 6 another NGC4666 job holds the study lock (nothing scored), or took it over during this job (it stops before the
# next item); 7 budget check pending: the budget reached B on fallback counts only, because sacct did not answer after
# its retries (status budget_unverified; NOT budget exhaustion; the chain stops without marking any step and
# `chain start` resumes once sacct answers; clarification 30). A job that ends before scoring (the checks below, the
# guard, the runner's checks, G5, the lock, the budget) appends a refusal record to ${NGC_OUT}/job_refusals.jsonl, so
# the budget fallback charges it its time to refusal, not its wall time. A wall-time kill leaves a valid checkpoint but does not
# reach the chain: restart it with `chain start`; it is the same job (section 7).

: "${NGC_JOB:?the sbatch wrapper sets NGC_JOB}"
# The job's start time, before the guard, the environment check and the model copy (review m1). Always fresh: a value
# inherited from the job that submitted this one would count that job's hours twice (the chain also drops it).
NGC_T0="$(date +%s)"
export NGC_T0
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"

MODEL="${NGC_MODEL:?set NGC_MODEL (one model per job)}"
: "${NGC_PARAMS:?set NGC_PARAMS to the addendum A1 parameter file}"
: "${NGC_OUT:?set NGC_OUT to the study output root (the same for every NGC4666 job)}"
: "${NGC_RUNS_DIR:?set NGC_RUNS_DIR to the folder with rq12_transitions_s0..s2}"
: "${NGC_HF_CACHE:?set NGC_HF_CACHE to the hub cache holding the pinned model snapshot}"
: "${NGC_TAG:?set NGC_TAG to the annotated tag this checkout must be at}"
: "${SERVE_ENV:?set SERVE_ENV to the serve2 environment}"
if [[ "${NGC_JOB}" != "smoke" ]]; then
  : "${NGC_A2:?set NGC_A2 to the addendum A2 smoke record}"
fi

# A refusal record for a job that ends here before scoring (clarification 30; wf/research/ngc/budget.py
# record_refusal writes the same fields). Only inside Slurm. Never fails the job.
ngc_record_refusal() {
  [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
  mkdir -p "${NGC_OUT}" 2>/dev/null || return 0
  printf '{"job_id": "%s", "reason": "%s", "stage": "%s", "step": "%s", "t": %s, "t0": %s}\n' \
    "${SLURM_JOB_ID}" "${2}" "${1}" "${NGC_JOB_STEP:-}" "$(date +%s)" "${NGC_T0}" \
    >> "${NGC_OUT}/job_refusals.jsonl" 2>/dev/null || true
}

[[ -f "${NGC_PARAMS}" ]] || { echo "ERROR: NGC_PARAMS file ${NGC_PARAMS} missing" >&2
  ngc_record_refusal params "NGC_PARAMS file missing"; exit 2; }

# The code that scores must be the tagged code, unmodified, and the addenda the tagged ones (review M4).
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_ngc4666_guard.sh"
ngc_guard "${NGC_TAG}" "${NGC_JOB}" "${NGC_PARAMS}" "${NGC_A2:-}" || { ngc_record_refusal guard "tag guard refused"; exit 2; }
head_sha="$(git rev-parse HEAD)"

export RUNS_DIR="${NGC_RUNS_DIR}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE="${NGC_HF_CACHE}" TRANSFORMERS_CACHE="${NGC_HF_CACHE}"
mkdir -p "${NGC_OUT}"

activate_serve
if python - <<'PY'
import os, sys
import torch, transformers
want_t = os.environ.get("NGC_EXPECT_TORCH", "2.14.1")
want_x = os.environ.get("NGC_EXPECT_TRANSFORMERS", "5.23.0")
ok = torch.__version__.startswith(want_t) and transformers.__version__.startswith(want_x)
print(f"torch {torch.__version__} transformers {transformers.__version__} cuda {torch.cuda.is_available()}")
if not ok or not torch.cuda.is_available():
    sys.exit(f"ERROR: needs the serve2 stack (torch {want_t}, transformers {want_x}) on a GPU")
PY
then :; else ngc_record_refusal env_check "serve2 stack or GPU check failed"; exit 2; fi

if [[ "${NGC_NODE_LOCAL:-0}" == "1" ]]; then
  repo="$(python -c "from wf.research.ngc.params import MODELS; print('models--' + MODELS['${MODEL}'].hf_id.replace('/', '--'))")"
  LOCAL="${TMPDIR:-/tmp}/ngc4666_${SLURM_JOB_ID:-local}"
  mkdir -p "${LOCAL}"
  trap 'rm -rf "${LOCAL}"' EXIT
  [[ -d "${NGC_HF_CACHE}/${repo}" ]] || { echo "ERROR: ${repo} not in NGC_HF_CACHE" >&2
    ngc_record_refusal model_cache "model not in NGC_HF_CACHE"; exit 2; }
  cp -a "${NGC_HF_CACHE}/${repo}" "${LOCAL}/"
  export HF_HUB_CACHE="${LOCAL}" TRANSFORMERS_CACHE="${LOCAL}"
fi

echo "=== NGC4666 ${NGC_JOB} ${MODEL} START $(date) host=$(hostname) commit=${head_sha} tag=${NGC_TAG} ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
args=(--job "${NGC_JOB}" --model "${MODEL}" --params "${NGC_PARAMS}" --out "${NGC_OUT}")
if [[ "${NGC_JOB}" != "smoke" ]]; then args+=(--a2 "${NGC_A2}"); fi
if [[ "${NGC_RESCORE:-}" == "1" ]]; then args+=(--rescore); fi
set +e
python -m wf.research.ngc.runner "${args[@]}"
rc=$?
set -e
case "${rc}" in
  0) echo "=== NGC4666 ${NGC_JOB} ${MODEL} complete $(date) ===" ;;
  2) echo "=== NGC4666 ${NGC_JOB} ${MODEL}: G0 FAILED before any score (see ${NGC_OUT}/${NGC_JOB}_${MODEL}/status.json) ===" ;;
  3) echo "=== NGC4666 ${NGC_JOB} ${MODEL}: BUDGET CAP B reached; start no further NGC4666 job ===" ;;
  4) echo "=== NGC4666 ${NGC_JOB} ${MODEL}: OVERRUN STOP; inspect logs (no scores), then chain start resubmits the step ===" ;;
  5) echo "=== NGC4666 ${NGC_JOB} ${MODEL}: clean stop before the wall time; the chain resubmits the same step ===" ;;
  6) echo "=== NGC4666 ${NGC_JOB} ${MODEL}: another NGC4666 job holds the study lock; nothing scored ===" ;;
  7) echo "=== NGC4666 ${NGC_JOB} ${MODEL}: BUDGET CHECK PENDING (sacct unavailable; not budget exhaustion); chain start resumes once sacct answers ===" ;;
  *) echo "=== NGC4666 ${NGC_JOB} ${MODEL}: exit ${rc} (infrastructure?); no automatic retry; chain start resumes ===" ;;
esac
if [[ -n "${NGC_CHAIN_PHASE:-}" ]]; then
  # The chain decides the next step from the status files (wf/research/ngc/chain.py). Its failure does not change
  # this job's exit code; the chain log under NGC_OUT records what it did.
  bash "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/ngc4666_chain_submit.sh" after --exit "${rc}" \
    || echo "WARNING: the chain could not submit the next step; restart it with chain start" >&2
fi
exit "${rc}"
