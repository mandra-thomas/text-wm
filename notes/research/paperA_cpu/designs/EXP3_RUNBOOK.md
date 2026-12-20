# EXP3 runbook: from freeze to analysis

Design: `EXP3_alfworld_question_free_feasibility.md` (Sections 6, 7, 12 to 14; implementation clarifications in
Section 16). Code: `wf/research/ds_pa/exp3_*.py`. Job scripts: `pace/research/EXP3_*`. Paths below are relative to
the run root `${EXP3_BASE}`; stored data paths are relative to the runs archive.

## 0. Before the freeze tag (no GPU)

1. The owner fixes the secondary size floor (design note Section 16, C1): writes the chosen option in the note's
   revision record and sets `SECONDARY_FLOOR` in `wf/research/ds_pa/exp3_stats.py` to the same value. Until then
   the analysis exits 4. The owner also fixes C16 (G2 criterion 4 and verbs without a template): writes the
   choice in the revision record and sets `C4_UNTEMPLATED` in `wf/research/ds_pa/exp3_gates.py` (`exclude` or
   `nonmatch`); until then the gates stage exits 4. The owner also fixes C18 (the direction in Section 11.3):
   writes the choice in the revision record and sets `ATTRIBUTION_DIRECTION` in `wf/research/ds_pa/exp3_decide.py`
   (`primary_estimate` or `yesno_direction`); until then the analysis exits 4. The owner also reviews C4.
2. Tests pass on the CPU environment:
   `<torchcpu-venv>/bin/python -m pytest -q -p no:cacheprovider -W ignore tests/research/test_exp3_*.py`
   (the analysis tests read the stored yes/no scores `research_2026-12/DSPA/runs/conf_withlist`; they skip without
   the archive, which does not count as passing for the freeze).
3. Cluster-only checks (Section 13 test 5 on the pinned stack and the study tokenizers; see the implementation
   report): run on the cluster from the candidate commit, before the tag.
4. Annotated tag `research-EXP3-design-frozen-<date>` on the commit with the note, code and passing tests.

## 1. Addendum (owner)

Add the json block to `EXP3_parameters.md` (keys and allowed values are documented there), commit, and tag
(`research-EXP3-params-<date>`). `DESIGN_FREEZE_TAG` names the freeze tag. Nothing runs without it (exit 2).

## 2. Execution checkout and environment

    git clone <repo> ${EXP3_BASE}/exec/<exec-tag> && cd ${EXP3_BASE}/exec/<exec-tag> && git checkout <exec-tag>

The directory name must equal a `research-EXP3-*` tag on HEAD, the checkout must be clean, and HEAD must contain
the addendum's `DESIGN_FREEZE_TAG` (checked by `EXP3_env.sh`). Never re-check out a directory with queued jobs.
Environment for `pace/research/EXP3_submit.sh`:

- `EXP3_BASE`, `EXP3_PY` (pinned stack: torch 2.14.1+cu126, transformers 5.23.0; asserted per job), `EXP3_HF`.
- `EXP3_STORED`: the stored yes/no run directory (`research_2026-12/DSPA/runs/conf_withlist` copied to the cluster).
- `EXP3_GPU_ARGS_<TYPE>` for every GPU type in the addendum (dashes become underscores, e.g. `EXP3_GPU_ARGS_A100_80GB`),
  holding the sbatch partition/gres/constraint arguments. Use parentheses for OR constraints. A variable whose
  value contains commas is set before `sbatch --export=ALL`, never inside `--export=ALL,VAR=...` (it is cut).
- `EXP3_CPU_ARGS` (partition for the gates and analysis jobs); optional `EXP3_TIME`, `EXP3_RUN_NAME` (default `main`).
  `EXP3_submit.sh` converts `EXP3_TIME` (any sbatch `-t` form) to `EXP3_LIMIT_S` and exports it, so the clean stop
  happens before the real limit even if the batch environment does not set `SLURM_JOB_END_TIME`.

`EXP3_env.sh` sets `EXP3_CLUSTER=1`, which makes the scorer refuse `--mock`.

## 3. Smoke run (per model)

    pace/research/EXP3_submit.sh <model> smoke

Writes `runs/<run>/<model>/smoke_<model>.json`: counts, seconds per query and per reply, load time, the G0 booleans
(leakage, token check, head check, generation consistency), `tokens_whole_word`, `tail_consistent`, the head-check
max/median, and for every generation-consistency violation only its two gaps (sorted; no condition, no token id).
The condition, greedy first id and argmax id of a violation go to `sealed/smoke_sealed_<model>.json`, which is
never committed or opened before the analysis. No score summaries. Read it as follows.

- **G0 false (exit 5):** stop; investigate and report to the owner before any rerun. Two outcomes only. (a) A bug:
  fix, re-tag and rerun under a new run name (Section 4 below). (b) Final (a property of the model or tokenizer, the
  owner confirms it is not a bug): the model is **not assessable (G0)** (Section 7 counts G0 as a gate). Write its
  status file on any CPU node from the execution checkout:
  `${EXP3_PY} -m wf.research.ds_pa.exp3_score --params ${EXP3_PARAMS} --model <model> --stage g0final --out
  runs/<run>/<model> --g0-final-reason "<owner's confirmation>"`, which writes
  `g0_not_assessable_<model>.json`. Never list such a model in `not_run_budget.json`; the analysis reports it
  "not assessable (G0)" whatever that file says, and refuses (exit 3) a G0-failed model without the status file.
- **Near-tie check (bf16 risk, Section 16 C7).** The tolerance is 1e-3 nat and is not changed. For every entry of
  `gen_consistency_violations`, look at `first_gap` (top-two gap in the cached generation pass) and `top2_gap`
  (in the uncached scoring pass). A violation with both gaps small (below about 0.05 nat) is the bf16 near-tie
  risk: the two passes disagree on a near-tie just above the tolerance. A violation with a large gap is a real
  mismatch between the generation and scoring paths (a bug). Either way the job stopped by design. Report the
  entries to the owner; do not change the tolerance or skip the check. If several models show small-gap
  violations, the owner decides (logged deviation before any Stage 1 score) — the runbook does not.
- **Pace against budget (Section 14).** Multiply `seconds_per_query` and `seconds_per_reply` by the Stage 1 and
  Stage 2 counts (development: 2,857 candidates; confirmatory: 6,325; generation sample: 300 candidates times the
  number of conditions). If the upper estimate exceeds `BUDGET_GPUH`, raise the budget or leave models out in the
  fixed order Gemma-4-31B-it, Mistral-7B-v0.3, Qwen3.5-9B, Qwen3-8B, by the addendum change rule (re-tag before
  the smoke run is over; a logged deviation after).
- `tokens_whole_word` false or `tail_consistent` false: recorded, not a stop; mention them in the results note.
- **Commit the smoke record before the full run (design Section 6).** Copy `smoke_<model>.json` of every model to
  `notes/research/paperA_cpu/designs/EXP3_smoke/` in the repository, add a short `README.md` there (date, run
  name, execution tag, and the reading of each record above), and commit it on the study branch beside the design
  note. Only then submit Stage 1 of any model. The record holds counts, timing, gate booleans and violation gaps
  only; do not add anything from `sealed/`, `smoke_gen_*.jsonl`, `gen_*.jsonl` or any score summary. Push the commit before submitting Stage 1.

## 4. Stage 1 (development, goal-blind, generation sample, bridge)

    pace/research/EXP3_submit.sh <model> 1 <n_shards>

Shard 0 also runs the yes/no bridge (needs `EXP3_STORED`). Each job writes rows and done markers after every state
(resume unit) and stops cleanly before the time limit (exit 3), then resubmits itself up to 3 times. A completed
shard leaves `DONE_1_shard<i>of<n>`. Stage 1 prints no score summary.

**After a G0 failure (exit 5) that has been fixed.** The rows and run metadata of the failed attempt stay in the run
directory and the gates stage reads every Stage 1 record of the model, so the old failure would still count. Rerun
the model's smoke run and Stage 1 under a new `EXP3_RUN_NAME` (for example `main2`) from the corrected, re-tagged
execution checkout (post-freeze fix rule: logged deviation, no score data yet). Never delete the earlier run
directory on the cluster; it is copied off with the rest and named in the results note.

## 5. Gates (CPU)

    pace/research/EXP3_submit.sh <model> gates

Exit 4 while `C4_UNTEMPLATED` is unset (C16); exit 8 if any Stage 1 part is missing (nothing is written in either
case); exit 2 if the model has a final G0 status file. Otherwise writes `gates_<model>.json` (with the addendum sha)
holding only gate booleans, and prints only booleans (Section 6; C19 as revised in review round 2). Every share and
denominator by condition and the descriptive class/sign agreement go to `sealed/gates_sealed_<model>.json`. Stage 1
run metadata keep only the gaps of a consistency violation; its details are in `sealed/violations_*.json`. **Do not open the sealed file or `gen_*.jsonl` before the analysis has run once.** A model with
`stage2_allowed: false` is "not assessable" for the named failed gates; its Stage 2 is refused (exit 7). An empty
criterion-3 or criterion-4 sample fails that criterion (C12).

## 6. Stage 2

    pace/research/EXP3_submit.sh <model> 2 <n_shards> [conds]

Development scores of the other conditions and confirmatory scores of every condition. Refused (exit 7) without a
gates file, with failed gates or with gates written under another addendum; exit 6 if the card is not the
addendum's type. Resume is condition-aware: a run with a condition subset followed by a full run scores only the
rest. If the budget runs out, write `runs/<run>/not_run_budget.json` = `{"models": [...], "reason": "..."}` listing only
models that **passed their gates** (`stage2_allowed: true`) and whose Stage 2 is incomplete, or whose gates never ran
for lack of budget. Never list a model stopped by G0 (Section 3: it gets the G0 status file). Never list a
gate-failed model: it is "not assessable" whatever the budget file says, and the analysis reports it
so (C5). Never list a complete model: the analysis refuses that record (exit 3, C4). To resolve that refusal, remove
the model from `not_run_budget.json` by a logged deviation (dated entry in the deviation record with the model, the
removed mark and the reason, committed with the corrected file), then run the analysis; the model is analysed.

## 7. Copy off, then the analysis (once)

Copy `runs/<run>/` and the logs to the archive with checksums before anything else. Then

    pace/research/EXP3_submit.sh analysis

which runs on the cluster and refuses while a model in MODELS is incomplete and neither gate-failed nor
budget-marked (exit 3), when a gates file was written under another addendum (exit 3), while `SECONDARY_FLOOR` is
unset (exit 4), on mock rows, or on rows of another GPU type. It writes
`analysis/<run>/metrics.json`, `report.md` and `SHA256SUMS`. It runs once; a run under other values is a deviation
reported beside the original. Commit the analysis outputs with the results note.

## Exit codes

Scorer: 0 done; 2 refused (parameters, model not in MODELS, item sha, options, stored yes/no shard layout differs
from the bridge table; all before the model load); 3 clean time-limit stop
(resumable); 4 `C4_UNTEMPLATED` unset (gates stage); 5 G0 failure; 6 GPU type; 7 Stage 2 refused; 8 Stage 1
incomplete at gates. Analysis: 2 parameters; 3 incomplete or inconsistent records (including a G0-failed model
without its status file); 4 `SECONDARY_FLOOR` or `ATTRIBUTION_DIRECTION` unset.
