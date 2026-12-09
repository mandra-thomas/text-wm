#!/bin/bash
#SBATCH --job-name=SI-cpu-dryrun
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:30:00
#
# CPU-only dry run of the selective-invariance GPU code (no GPU, no tag, nothing downloaded). Run 2: at the fix commit;
# the model runs in float32 (--dtype float32) because bf16 is emulated single-threaded on these CPUs (run 1, job 7655324).
# Submitted as: D=<dryrun dir> sbatch --export=ALL -A coc -q coc-ice -p coc-cpu -o ... dryrun.sbatch
set -uo pipefail
D=${D:?}
CODE=$D/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$D/.cache OMP_NUM_THREADS=8
cd "$CODE"
OUT=$D/out
rm -rf "$OUT"; mkdir -p "$OUT"
SUM=$OUT/summary.txt
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
echo "host $(hostname) job ${SLURM_JOB_ID:-none} commit $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)" | tee "$SUM"
step() { local name=$1; shift; echo "=== STEP $name $(date +%T)"; if "$@"; then echo "STEP $name PASS" | tee -a "$SUM"; else echo "STEP $name FAIL" | tee -a "$SUM"; fi; }

s_env() { "$PY" -c "import torch, transformers, peft, numpy, scipy; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'cuda', torch.cuda.is_available())" | tee -a "$SUM"; }
s_tok() { "$PY" - "$BPATH" "$OUT/tokcheck.json" <<'PY'
import json, sys
from transformers import AutoTokenizer
from wf.research.si import tokcheck
tok = AutoTokenizer.from_pretrained(sys.argv[1])
r = tokcheck.run_all(tok)
for t in ("Task [A]: find the key.\n", "Task [B]: find the key.\n"):
    ids = tok(t, add_special_tokens=False)["input_ids"]
    r.setdefault("pieces", {})[t] = [tok.decode([i]) for i in ids]
r["first_token_pieces"] = {"success": [tok.decode([i]) for i in r["replies"]["success_first_tokens"]],
                           "failure": [tok.decode([i]) for i in r["replies"]["failure_first_tokens"]]}
json.dump(r, open(sys.argv[2], "w"), indent=1)
print(json.dumps(r, indent=1))
sys.exit(0 if r["pass"] else 1)
PY
}
s_probes() {
  "$PY" scripts/research/SI_build_probes.py --out "$OUT/probes_pilot.jsonl" || return 1
  local got; got=$(sha256sum "$OUT/probes_pilot.jsonl" | cut -d' ' -f1)
  echo "probe sha $got (committed expectation $(grep sha256 pace/research/probes_pilot.expected.json))" | tee -a "$SUM"
  "$PY" scripts/research/SI_build_probes.py --check "$OUT/probes_pilot.jsonl" --expected pace/research/probes_pilot.expected.json | tee -a "$SUM"
  [[ "$got" == "$("$PY" -c "import json;print(json.load(open('pace/research/probes_pilot.expected.json'))['sha256'])")" ]]
}
s_tiny_probes() { "$PY" - "$OUT/probes_pilot.jsonl" "$OUT/probes_tiny.jsonl" <<'PY'
import json, sys
pr = [json.loads(l) for l in open(sys.argv[1])]
main = [p for p in pr if p["set"] == "main"]
pick = [next(p for p in main if p["stratum"] == s) for s in ("retry", "twin", "u_low", "u_high")]
pick += [p for p in pr if p["set"] == "long"][:2] + [p for p in pr if p["set"].startswith("onpol")][:2]
open(sys.argv[2], "w").write("".join(json.dumps(p) + "\n" for p in pick))
from wf.research.si import data as D
print("tiny probes", len(pick), "scoring rows expected", len(D.scoring_jobs(pick, 0)))
PY
}
RUNARGS=(--base "$BPATH" --base-id "$BASE" --seed 0 --probes "$OUT/probes_tiny.jsonl" --lr 3e-4 --n-train 16 --n-val 8 --epochs 1 --bs 4 --dtype float32)
s_run() { local arm=$1; "$PY" -m wf.research.si.run --out "$OUT/smoke/$arm" --arm "$arm" "${RUNARGS[@]}" --tokcheck; }
s_check_run() { "$PY" - "$OUT/smoke/$1" "$OUT/probes_tiny.jsonl" <<'PY'
import json, sys
from pathlib import Path
from wf.research.si import data as D
d = Path(sys.argv[1]); pr = [json.loads(l) for l in open(sys.argv[2])]
need = ["DONE", "config.json", "train_meta.json", "train_log.jsonl", "val.json", "run_meta.json", "scores_final.jsonl",
        "adapter_final/adapter_config.json", "adapter_mid/adapter_config.json", "tokcheck.json"]
missing = [n for n in need if not (d / n).exists()]
rows = [json.loads(l) for l in open(d / "scores_final.jsonl")]
keys = [(r["probe_id"], r["line"]) for r in rows]
exp = {(j[0], j[2]) for j in D.scoring_jobs(pr, 0)}
tm = json.load(open(d / "train_meta.json")); val = json.load(open(d / "val.json"))
ok = (not missing and len(keys) == len(set(keys)) and set(keys) == exp
      and all(r["L_first"] is not None and r["L_full"] is not None for r in rows))
print(json.dumps({"missing": missing, "rows": len(rows), "unique": len(set(keys)), "expected": len(exp),
                  "median_mass_first": sorted(r["mass_first"] for r in rows)[len(rows) // 2],
                  "median_mass_full": sorted(r["mass_full"] for r in rows)[len(rows) // 2],
                  "any_straddle": any(r["straddle"] for r in rows), "train_meta": tm, "val": val,
                  "steps_logged": sum(1 for _ in open(d / "train_log.jsonl"))}, indent=1))
sys.exit(0 if ok else 1)
PY
}
s_resume_done() { "$PY" -m wf.research.si.run --out "$OUT/smoke/SEL" --arm SEL "${RUNARGS[@]}" --tokcheck | tee "$OUT/resume_done.txt"; grep -q "done already" "$OUT/resume_done.txt"; }
s_resume_partial() {
  local d=$OUT/smoke/SEL
  rm -f "$d/DONE"; local m0; m0=$(stat -c %Y "$d/adapter_final/adapter_model.safetensors")
  head -n 10 "$d/scores_final.jsonl" > "$d/s.tmp"; printf '{"probe_id": "torn' >> "$d/s.tmp"; mv "$d/s.tmp" "$d/scores_final.jsonl"
  "$PY" -m wf.research.si.run --out "$d" --arm SEL "${RUNARGS[@]}" --tokcheck || return 1
  local m1; m1=$(stat -c %Y "$d/adapter_final/adapter_model.safetensors")
  [[ "$m0" == "$m1" ]] || { echo "adapter was retrained"; return 1; }
  s_check_run SEL
}
s_config_refusal() {
  rm -f "$OUT/smoke/SEL/DONE"
  if "$PY" -m wf.research.si.run --out "$OUT/smoke/SEL" --arm SEL "${RUNARGS[@]/3e-4/1e-3}" 2> "$OUT/refusal.txt"; then
    echo "mismatched config was accepted"; return 1; fi
  grep -q "refusing to mix runs" "$OUT/refusal.txt" && touch "$OUT/smoke/SEL/DONE"
}
s_resume_other_commit() {   # a notes-only commit after the tag changes git_commit; resuming must still work (m5)
  local d=$OUT/smoke/SEL
  rm -f "$d/DONE"
  "$PY" - "$d/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["git_commit"] = "0000000000000000000000000000000000000000"
json.dump(c, open(sys.argv[1], "w"), indent=1, sort_keys=True)
PY
  "$PY" -m wf.research.si.run --out "$d" --arm SEL "${RUNARGS[@]}" --tokcheck || return 1
  [[ -f "$d/DONE" ]] && grep -q 0000000000 "$d/config.json"
}
s_gate_smoke() { "$PY" scripts/research/SI_gate.py smoke "$OUT/smoke" "$OUT/smoke_gate.json" "$(git rev-parse HEAD)"; cat "$OUT/smoke_gate.json" | head -40; "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$OUT/smoke_gate.json'))['pass'] else 1)"; }
s_budget() {
  "$PY" scripts/research/SI_budget.py --cap 15 --next-est-h 1.5 || return 1
  printf 'JobID|JobName|ElapsedRaw|AllocTRES\n1|SI-stage2|50400|billing=6,cpu=6,gres/gpu:l40s=1,mem=64G,node=1\n' > "$OUT/sacct_fake.txt"
  if "$PY" scripts/research/SI_budget.py --cap 15 --next-est-h 1.5 --sacct-file "$OUT/sacct_fake.txt"; then return 1; fi
  sacct -X -P -S 2026-12-09 -o JobID,JobName,ElapsedRaw,AllocTRES | head -5
}
s_guard() {
  # shellcheck disable=SC1091
  source pace/research/SI_guard.sh
  if si_guard full; then echo "guard accepted an untagged checkout"; return 1; fi
  STAGE=smoke R=$D bash pace/research/SI_job.sbatch > "$OUT/job_untagged.txt" 2>&1; local rc=$?
  cat "$OUT/job_untagged.txt"
  [[ $rc == 0 ]] && grep -q "refused" "$OUT/job_untagged.txt" && ! grep -q "START" "$OUT/job_untagged.txt" || return 1
  local T=${TMPDIR:-/tmp}/si_guard_$$; rm -rf "$T"; git clone -q "$CODE" "$T" || return 1
  ( cd "$T" && git -c user.email=t@example.invalid -c user.name=t tag -a research-SI-frozen-dryrun-local -m t \
      && si_guard smoke && si_guard full \
      && echo x >> notes/research/README.md && git -c user.email=t@example.invalid -c user.name=t commit -qam n \
      && si_guard full && ! si_guard smoke \
      && echo y >> wf/research/si/__init__.py && ! si_guard full \
      && git -c user.email=t@example.invalid -c user.name=t commit -qam c && ! si_guard full ); local r=$?
  rm -rf "$T"; return $r
}

step env s_env
step tokcheck s_tok
step probes_hash s_probes
step tiny_probes s_tiny_probes
step run_SEL s_run SEL
step check_SEL s_check_run SEL
step run_NSEL s_run NSEL@0.25
step check_NSEL s_check_run NSEL@0.25
step resume_done s_resume_done
step resume_partial s_resume_partial
step config_refusal s_config_refusal
step resume_other_commit s_resume_other_commit
step gate_smoke s_gate_smoke
step budget s_budget
step guard s_guard
echo "=== END $(date)"; cat "$SUM"
