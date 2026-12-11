#!/bin/bash
#SBATCH --job-name=SYN-gpu
#SBATCH --no-requeue
#SBATCH --nice=600
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s
#SBATCH --output=/storage/ice1/2/1/gmat3/research/SYN/logs/SYN_gpu_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/SYN/logs/SYN_gpu_%j.err
#
# Synthetic study scoring (notes/research/synthetic_tsys_design.md section 8). Submit with -A coc -q coc-ice -p ice-gpu
# and an explicit -t (pace/research/syn_submit_pilot.sh, syn_submit_main.sh). Variables go before the command, never inside --export.
#   SYN_MODE=pilot SYN_MODELS=a:b:c:d   the competence pilot for every model in one job, then the gate (gates/gate.json)
#   SYN_MODE=main  SYN_MODEL=a SYN_VERSION=main|minimal
#                                       one model's main run at the released size; NOT chained by the pilot: the
#                                       coordinator submits it (syn_submit_main.sh) if the gate passes and pool compute
#                                       remains. Does no work unless gates/gate.json says pass true for this commit
#                                       and these items.
# Every run refuses a dirty checkout or a HEAD that is not the freeze tag.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/SYN
CODE=${R}/code
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=${CODE} XDG_CACHE_HOME=${R}/.cache
unset WF_MOCK_SCORE WF_MOCK_ENV WF_MOCK_AGENT
unset LD_LIBRARY_PATH     # a module CUDA inherited from the submitting shell clashes with the environment's own
DEADLINE=$(TZ=America/New_York date -d '2026-12-16 12:00' +%s)
if [[ $(date +%s) -gt ${DEADLINE} ]]; then echo "started after 2026-12-16 12:00 EST: no work done"; exit 0; fi
mkdir -p "${R}/logs" "${R}/gates"
cd "${CODE}"
TAG=$(git describe --tags --exact-match --match 'research-SYN-design-frozen-*' HEAD 2>/dev/null) || { echo "HEAD is not a SYN freeze tag: refused"; exit 2; }
TAG_COMMIT=$(git rev-parse HEAD)
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
SHA_C=$(cat "${R}/items/items_competence.sha256"); SHA_M=$(cat "${R}/items/items_main.sha256")
SHA_N=$(cat "${R}/items/items_minimal.sha256")
echo "=== SYN ${SYN_MODE:?} START $(date) host=$(hostname) job=${SLURM_JOB_ID:-} tag=${TAG} commit=${TAG_COMMIT} models=${SYN_MODELS:-${SYN_MODEL:-}} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${PY}" -c 'import torch, transformers; v=(torch.__version__, transformers.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0"), v; assert torch.cuda.is_available()'
rc=0
case "${SYN_MODE}" in
  pilot)
    for m in ${SYN_MODELS//:/ }; do
      "${PY}" -m wf.research.syn.score --model "${m}" --version competence --items "${R}/items/items_competence.jsonl" \
        --items-sha "${SHA_C}" --out-root "${R}" || rc=1
    done
    # the gate always runs, so a failed model leaves a record (gate.json, pass false), never a missing file
      "${PY}" -m wf.research.syn.gate --root "${R}" --items "${R}/items/items_competence.jsonl" --items-sha "${SHA_C}" \
        --main-items "${R}/items/items_main.jsonl" --main-items-sha "${SHA_M}" \
        --minimal-items "${R}/items/items_minimal.jsonl" --minimal-items-sha "${SHA_N}" --models "${SYN_MODELS}" \
        --tag-commit "${TAG_COMMIT}" --out "${R}/gates/gate.json" || rc=1
    ;;
  main)
    if ! "${PY}" - "${R}/gates/gate.json" "${TAG_COMMIT}" "${SHA_C}" "${SHA_M}" "${SYN_MODEL:?}" "${SHA_N}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
g = json.loads(p.read_text()) if p.exists() else {}
import re, subprocess
gc = g.get("tag_commit") or ""
same = gc == sys.argv[2]
if not same and re.fullmatch("[0-9a-f]{40}", gc):   # D-SYN1: an earlier freeze tag, with scoring code unchanged since
    at = subprocess.run(["git", "tag", "--points-at", gc, "research-SYN-design-frozen-*"], capture_output=True, text=True)
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", gc, "HEAD"]).returncode == 0
    d = subprocess.run(["git", "diff", "--name-only", gc, "HEAD"], capture_output=True, text=True)
    allowed = r"(notes/.*|tests/.*|scripts/.*|pace/research/syn_.*|wf/research/syn/(analysis|simulate)\.py)"
    bad = [f for f in d.stdout.split("\n") if f and not re.fullmatch(allowed, f)]
    same = bool(at.stdout.strip()) and anc and d.returncode == 0 and not bad
    print("gate commit", gc, "is an earlier freeze tag:", bool(at.stdout.strip()), "scoring files changed:", bad)
ok = (g.get("pass") is True and same
      and g.get("sha256") == {"competence": sys.argv[3], "main": sys.argv[4], "minimal": sys.argv[6]}
      and sys.argv[5] in g.get("models", []))
print("gate:", g.get("pass"), g.get("reason"))
sys.exit(0 if ok else 1)
PY
    then
      echo "gate absent, not passing, or from another commit or items: no work done"; exit 0
    fi
    V=${SYN_VERSION:?}
    [[ "${V}" == main || "${V}" == minimal ]] || { echo "SYN_VERSION must be main or minimal"; exit 2; }
    "${PY}" -m wf.research.syn.score --model "${SYN_MODEL}" --version "${V}" --items "${R}/items/items_${V}.jsonl" \
      --items-sha "$(cat "${R}/items/items_${V}.sha256")" --out-root "${R}" || rc=1
    ;;
  *) echo "unknown SYN_MODE"; exit 2 ;;
esac
echo "=== SYN ${SYN_MODE} END $(date) rc=${rc} ==="
exit ${rc}
