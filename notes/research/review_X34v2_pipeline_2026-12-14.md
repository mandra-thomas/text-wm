# X34 v2 pipeline implementation review (2026-12-14)

**Summary.** I read the design (§3.3, §5, §6, §8, §9, §10), v1's rules §4–§5, every file under review, and the v1 code it calls. I ran the two test files (21 passed in 42 s). I also ran three probes in the scratchpad, with no repository change:
- a 12-per-class dry build exactly as `build_v2` runs it;
- the readout on partial data and on models that fail v1's gates (it did not crash);
- a duplicate-row resume.

Nothing here leaks a treatment contrast, scores the wrong arms, or lets a job run after a failed gate.
- **Arms.** The `v2` plan scores U and N0 under all three lines and I0 and I1 under the neutral line only. The `v1` plan scores every v1 item set under all three lines, as v1's frozen readout needs. The readouts map correctly: the scorer and the analyses agree on R1 = `aligned|swapped|absent` and R2 = `yn_*`.
- **No contrast leaks.** The smoke can only render the neutral line. The smoke gate reads only neutral rows. Gate B loads no model. G-valid reads only the yes-plus-no mass, and G-gap and G-unc read only the neutral line.
- **Pinning and population.** Every scoring and tokenization job takes its file path and SHA-256 from the build gate, and the submit-time pin must equal it. The population refusals hold: practice items and the dry and validation seeds are refused for evaluation, and evaluation items are refused by the smoke.
- **Tag and dependency chain.** Every job checks for the freeze tag and a clean tree. Builds, Gate B, the tokenization checks and the smoke are chained with `afterok` and `--kill-on-invalid-dep=yes`, and the gate job's exit code follows the gate.

The problems are operational, and several could cost the run given the 16 December deadline:
- Two jobs for the same model and run can write the same score file at once, and nothing locks or detects it (P1).
- Any failure in the optional v1 add-on runs permanently blocks the primary v2 study (P2).
- The GPU constraint drops the brackets this repo uses on ICE (P3).
- The readout's 4-hour limit together with `--deadline` can cancel the readout (P4).
- An empty `squeue` reply turns into a stop time in the past (P5).
- A readout of partial data shows effect estimates before a resubmission decision (P6).
- A systematic scorer error is recorded as "nonfinite" skips and the run is marked done (P7).

I found no blocking finding.

---

**P1 — major — no exclusive lock per (run, variant, model); duplicate keys accepted; readers rewrite score files.**

Location: `wf/research/x34v2/score.py:398-475` (`score_run`), `:100-116` (`read_jsonl` truncates and rewrites); `pace/x34v2_submit.sh:32-45, 105`; `wf/research/x34v2/readout.py:91`.

What is wrong:
- `may_submit` blocks only the same key, and the scoring key includes the run list (`score:primary:qwen3-8b:v2,x4_designed,...`). So submitting `X34V2_RUNS=v2` while the all-runs job is queued or running starts a second job that writes the same `scores/v2/primary/<model>/scores.jsonl`.
- The resubmit check (`active_key`) treats a failed `squeue` as "nothing active", so it allows the resubmission.
- `score_run` takes no lock. Both jobs compute the same to-do list and append the same keys.
- `read_jsonl` in either job, or in a standalone `submit.sh readout`, truncates and rewrites the file whenever it sees a cut last line. Lines another process appended between that read and the rewrite are lost.
- Duplicates are not detected. In my probe, 10 rows appended twice were accepted on resume and `done.json` reported `n_scored` 74 against `n_expected` 64.

Why it matters:
- It wastes GPU time.
- Silent data loss can fail G-complete.
- `done.json` counts become wrong.
- The analyses silently keep the last row of each key.

Fix:
- Take `fcntl.flock` on `run.d/.lock` (non-blocking; exit if held) in `score_run` and `cmd_smoke`, and check `done.json` again after acquiring it.
- Refuse duplicate `(transition_id, condition)` keys in `score_run`'s resume and in `readout.load_scores`.
- Make readers read-only: add a `repair=False` mode to `read_jsonl` and use it in the readout and smoke gate.
- In `may_submit`, also refuse while any queued or running job of the same model is logged under any `score:` key. Fail closed if `squeue` errors.

**P2 — major — the primary v2 study is all-or-nothing on four optional v1 runs, with a gate written once even on infrastructure errors.**

Location: `wf/research/x34v2/build_gate.py:186` (pass = every run passes), `:156-160` (errors are written as failures), `:204-205` (write once); `pace/x34v2_submit.sh:73-75` (the smoke needs every tokenization check); `wf/research/x34v2/score.py:635-641` (the smoke gate needs all four models); `score.py:672-673` (every scoring job needs the global build-gate pass).

What is wrong:
- Any one of the following blocks all v2 scoring: a crossed-build set shortfall, a T1 audit mismatch, an X3 SHA not matching on ICE, a tokenization problem in one v1 X3 file, or a single non-finite smoke score for one model.
- An `OSError`, for example a mistyped `V1_ITEMS` path, becomes a permanent `pass: false` file.
- The only recovery is deleting `build_gate.json`, which contradicts "gate files are written once".

Why it matters: owner decision 4 makes T1 "if affordable", but the code makes it a precondition for T2 and T3, with about two days of access left.

Fix:
- Record pass/fail per run, plus a shared block (dry, practice, versions).
- Make `gates_ok` require the shared block and the run's own entry.
- Make the smoke depend `afterok` on the v2 tokenization check only, with the other runs' checks gating only their own scoring.
- Keep the smoke gate per model, so a model that passes can be scored.
- On an exception, write no gate file and exit nonzero, so the gate can be retried. Write once only after a complete evaluation.

**P3 — major — GPU constraint without brackets, and feature names never used elsewhere in this repo.**

Location: `pace/x34v2_config.sh:25` (`gpu-l40s|gpu-h100|gpu-h200|gpu-a100`); `pace/x34v2_submit.sh:74, 108`.

What is wrong:
- Every other GPU script here uses `(gpu-l40s|gpu-a40|gpu-a100)`, with the comment "brackets because ICE appends &cuda13 to the constraint" (`pace/rq2_score.sbatch:12-13`, `rq3.sbatch:11-12`, and others).
- Without brackets, `a|b|c|d&cuda13` is either rejected or parsed so that only the last term carries `cuda13`.
- `gpu-h100` and `gpu-h200` appear in no other script; if either is not a defined ICE feature, sbatch rejects the request.

Why it matters: if sbatch rejects the smoke submission, `prep` runs `cancel_all` (`submit.sh:75`) and cancels the builds, the gate and the tokenization checks it has just queued.

Fix: use `GPU_CONSTRAINT="(gpu-l40s|gpu-h100|gpu-h200|gpu-a100)"`, and check feature names with `sinfo -o "%f"` before freezing. Optionally submit the smoke without cancelling the CPU chain when it fails, and resubmit only the smoke.

**P4 — major — the readout's limit and `--deadline` interact so the readout can be cancelled; scoring jobs may never start.**

Location: `pace/x34v2_submit.sh:113` and `:142` (readout `-t 4:00:00`, `--deadline=2026-12-16T21:00:00`); `pace/x34v2_score.sbatch:34-37`.

What is wrong:
- Slurm removes a pending job that cannot end before its deadline (start later than the deadline minus the time limit).
- The scoring time guard is built to run until about 20:50 on 16 December. If scoring ends after 17:00, the 4-hour readout can never start and is cancelled with reason "DeadLine". A standalone `submit.sh readout` after 17:00 fails the same way.
- By the same rule, a scoring job with a long `X34V2_SCORE_TIME` never starts once the current time is later than the deadline minus that limit. The guard's clamp to the deadline therefore never takes effect.

Why it matters: the readout is lost on ICE (it can still run off-cluster from copied data), and a late scoring submission silently produces nothing.

Fix:
- Give the readout a measured, shorter limit (for example 1:00:00), and make the scoring stop time the deadline minus that limit minus a margin.
- Submit scoring jobs with `--time-min` so Slurm shrinks the limit to fit the deadline (`%e` then reflects the shrunk limit).
- In `score()`, refuse when the current time plus the limit is past the deadline minus the readout's time.

**P5 — major — `date -d ""` makes the stop time midnight when `squeue` fails.**

Location: `pace/x34v2_score.sbatch:34-35`.

What is wrong:
- `END=$(date -d "$(squeue -h -j ... -o %e)" +%s 2>/dev/null || true)`: if `squeue` fails transiently and prints nothing, GNU `date -d ""` returns the start of today.
- That value passes the `^[0-9]+$` check, so the stop time lies in the past.
- `cmd_eval` still loads the model, marks every run "not started (time guard)", writes no `partial.json`, and exits 3.

Why it matters: the whole GPU allocation is wasted, and it looks like an ordinary time-guard stop.

Fix: capture `squeue`'s output first. Use it only if it is non-empty and parses to a time after now; otherwise fall back to the current time plus `X34V2_LIMIT_S`. Also refuse to score if the stop time minus now is below, say, 15 minutes, and log why.

**P6 — major — a readout of partial data exposes effect estimates before resubmission decisions (risk of outcome-dependent completion).**

Location: `pace/x34v2_submit.sh:113` (readout `afterany`), `:142`; `wf/research/x34v2/readout.py:252-267`; `wf/research/x34v2/analysis.py:243-258` (estimates and intervals are written even under "gate failed: descriptive only").

What is wrong:
- After a time-guard stop, the readout runs and `metrics.json` contains T2, T3, DN0 and T3a estimates with intervals for the incomplete models.
- The documented next step is a resubmission (`X34V2_RESUBMIT=1`) followed by another readout.
- Whether to resubmit, or for which model, can then depend on the estimates.

Why it matters: T2 is confirmatory, and the research principles forbid outcome-based selection.

Fix: one of the following.
- Have the readout withhold test estimates (write only completeness, gates and the status of `done`/`partial`) unless every planned model and run has `done.json`, or a `--final` flag is given after the deadline.
- Fix in writing, before data, a rule that every stopped job is resubmitted until done or until the deadline, and make the readout before that point "status only".

**P7 — major — any `ValueError` is recorded as a "nonfinite" skip; a systematic failure is marked done and cannot be rescored.**

Location: `wf/research/x34v2/score.py:445-449`, `:468-472`, `:411-415`.

What is wrong:
- `score_one_token_pair` raises `ValueError("not single tokens ...")` for a tokenization problem, and any other `ValueError` (from `P.readout` or template code) is caught the same way.
- Each key is appended to `skipped.jsonl` as `nonfinite`.
- Once every key is "scored or skipped", `done.json` is written. A model whose R2 always fails would finish in seconds and be marked done.
- The early "already done" branch then refuses to rescore it. That branch compares only `items_sha256` and `model`, not plan, readouts, variant or commit.

Why it matters: a model is silently lost (it fails G-complete) with no alarm.

Fix:
- Catch only the non-finite case (a dedicated exception class, or matching the message).
- Abort the run (exit nonzero, no `done.json`) if non-finite skips exceed a small fraction, for example 1% or 20 in a row.
- In the "already done" check, compare plan, readouts, variant and commit.

**P8 — minor — the smoke gate and tokenization-check files are not written once; failed smoke rows are never retried.**

Location: `wf/research/x34v2/score.py:650` (smoke gate overwritten), `:320, 325` (tokenization file rewritten); `pace/x34v2_smoke.sbatch:45`; `score.py:579-581, 603-604`.

What is wrong: design §9 says "gate files are written once", but a resubmitted smoke or tokenization job overwrites its gate file. A smoke row stored with an error counts as done, so a rerun never retries it and the smoke gate keeps failing.

Fix: refuse to overwrite an existing gate file whose pass is true, or keep the old one as `.prev`. Exclude error rows from the smoke's done keys.

**P9 — minor — the dry smoke set has zero margin against Gate B, and N0 is thin.**

Location: `pace/x34v2_config.sh:13-14`; `wf/research/x34v2/build_gate.py:99`.

What is wrong: I ran `python -m wf.research.x34v2.items <dir> --per-class 12 --tag dry` (deterministic; about 1 minute). It gives exactly 40 items (U 12, I0 12, I1 12, N0 4) against `SMOKE_N_DRY=40`. Any change of one item fails Gate B and, through P2, blocks everything. The smoke also measures N0 on only 4 items.

Fix: set `DRY_PER_CLASS=20` (or `SMOKE_N_DRY=36`), and do not make the dry count part of the evaluation gate.

**P10 — minor — the readout aborts entirely on one run's problem and overwrites `analysis/` in place.**

Location: `wf/research/x34v2/readout.py:88-93` and `:229` (SystemExit), `:271`, `:281-282`.

What is wrong:
- A single run whose file or run metadata no longer matches its SHA kills the whole readout, for example after an accidental rebuild that overwrote an items file; the builders do not refuse existing outputs.
- Each readout overwrites `${R2}/analysis/`. Stale per-run files from an earlier readout remain and are included in `SHA256SUMS`.

Fix: wrap each run in try/except and record the error. Write to `analysis/<SLURM_JOB_ID>/` and refuse an existing folder. Make the builders refuse to overwrite outputs that already exist.

**P11 — minor — scored populations the readout never reads.**

Location: `wf/research/x34v2/readout.py:242-245`; `score.py:53` (plan `v1`).

What is wrong:
- The crossed construction's W items (about 1,200 per model, all six arms, R1 using two passes) are scored, but the readout reads only X items. The sensitivities that `x34_constructions_2026-12-12.md` §3(2) pre-specifies for them are not implemented: within-history competence, within-stratum C2, and the exploratory W-item C1. That is about 10,800 passes per model.
- X3's plain twins are scored under every arm, and the readout computes nothing from them; the decoy flag reads only the neutral R2 of the decoy twins.

Fix: implement the pre-specified W analyses and a descriptive plain-twin summary, or state in §9 that they are scored for a later readout.

**P12 — minor — the source of T1's label (v1's BabyAI matrix column) is not the claim-set reading, and the design does not say which.**

Location: `wf/research/x34v2/readout.py:154-163`; `wf/research/x34/analysis.py` `matrix_cells`; `wf/research/x1.py` (per-model Holm over primary-set models × readouts).

What is wrong: X1's per-model labels are Holm-adjusted across all primary-set models. The matrix column's family (models passing BabyAI's own gates; this includes OLMo) differs from the claim set's (models passing every readable environment; OLMo is never in it). The same model can therefore get a different C1 label.

Fix: name the matrix column explicitly in §6.1 and §9 step 8 as T1's source, or read T1 from the claim-set analysis.

**P13 — minor — jobs do not check they run at the commit they were submitted and gated at.**

Location: `pace/x34v2_common.sh:11-15`; `score.py:657-688`.

What is wrong: a job accepts any `research-X34v2-design-frozen-*` tag. If the checkout moves to a new freeze tag between prep and scoring, jobs at the new commit use gates and manifests from the old one. Manifest identity guards the prompts, but not analysis or scorer changes.

Fix: pass `X34V2_EXPECT_COMMIT` from `sub()` and compare it in `x34v2_common.sh`. In `gates_ok`, compare `build_gate.json["commit"]` and the smoke gate's commit with HEAD, or record a deviation.

**P14 — minor — the `extra` registration can shadow a built run; there is no path to a tokenization check for a new prompt variant.**

Location: `pace/x34v2_submit.sh:118-136`; `readout.py:102-104` (an extra overrides the build-gate entry); `x34v2_common.sh:27-30` (the build gate wins there).

What is wrong:
- `extra v2 <file>` is allowed. The readout would then read `v2` from the extra file while scoring used the gate's file, and the readout dies with a SHA mismatch.
- Once the robustness variant exists, the only way to submit its tokenization check on existing runs is `prep`, which is refused or fails on the written-once gate. The design needs a variant tokenization check before scoring that variant.

Fix: refuse names in `RUN_KIND` or already registered. Add a stage `tokcheck RUN [VARIANT]`.

**P15 — minor — the costing helper counts a missing rate as zero hours and adds model load once per run.**

Location: `wf/research/x34v2/cost.py:68` and `:82` (`gpu_h or 0.0`).

What is wrong: when a rate is missing, the per-model job total silently adds 0 hours, which would undersize `X34V2_SCORE_TIME`. Load time is added for every run row, which slightly overestimates.

Fix: propagate None as an error in `per_model_job_hours_default_plans`, and add the load once per model.

**P16 — minor — OLMo's over-context skips can be class-selective inside G-complete's 5% allowance.**

Location: `score.py:440-443`; `analysis.py:208` (G-complete at 95%).

What is wrong: v1's context rule is model-level ("every prompt must fit"). v2 tolerates up to 5% skipped per class, and I0 and I1 logs are about twice as long as U and N0, so attrition could fall on I0 and I1 (G-gap's population) only.

Fix: report over-context skips per class in G-complete's output and state the rule. Alternatively, apply v1's model-level rule: any over-context prompt in a required arm excludes the model from that test.

**P17 — minor — smaller robustness gaps.**

- `cmd_eval` does not call `gates_ok` itself (`score.py:504-546`), so the gates are enforced only by `score.sbatch`. Call it when not in mock mode.
- `cmd_smoke` does not check the dry manifest's `items_sha256` (`score.py:571`). It also loads the model even when nothing is left to do, and it has no GPU or over-context check.
- The skipped rows' `item_hash` is not checked on resume (`score.py:419-421`).
- `X34V2_GATE_RUNS` reaches the gate through `--export=ALL` without being logged, and the tokenization loop always uses `RUNS_ALL` (`submit.sh:67`, `cpu.sbatch:40`). Log it, or derive both from one list.
- `score()` parses `X34V2_SCORE_TIME` only as H:MM:SS (`submit.sh:102-103`); `1-00:00:00` gives a wrong fallback limit.
- `score_predictions` drops the §2.2 cells of models with no scores instead of scoring them as G (`readout.py:59-60`).
- `--nice=0` is hard-coded (`submit.sh:29`); check it against the current ICE queue-tier convention.
