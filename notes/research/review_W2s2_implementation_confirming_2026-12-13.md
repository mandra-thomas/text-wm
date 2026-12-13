# Confirming implementation review of W2s2 (commit 1ad85e6)

## What I did and what this review asks

This review checks whether commit 1ad85e6 fixes the 17 findings of the first implementation review (which read commit f503fe4), and whether the fixes introduced new bugs. I worked read-only on the worktree `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-W2s2`. All scratch scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/w2s2_confirm/`.

**What I read:**
- the full diff `git diff f503fe4 1ad85e6`;
- design sections 4.3, 4.4, 6, 7, 8, 9, 10, 10.1 and 12.1, and the run record;
- every W2s2 file: `wf/research/w2s2/{coding,config,run}.py`, `scripts/research/W2s2_{check,calib_gate,analysis,power}.py`, `pace/W2s2_*` and `tests/test_w2s2.py`;
- the frozen code that W2s2 calls: `wf/research/w2s/modify.py`, `wf/research/w2s/run.py`, `wf/research/w2/{run,data,lines}.py`, `wf/research/train_wm.py:cell` and `scripts/research/W2s_analysis.py:read/reading`.

**The frozen code is unchanged.** `git diff research-W2s-deviation-2026-12-12 1ad85e6 -- wf/research/w2s wf/research/w2 scripts/research/W2s_analysis.py wf/research/wmformat.py wf/research/eval_wm.py wf/research/arms.py` is empty.

**What I ran:**
- **The unit tests.** `python -m pytest -q tests/test_w2s2.py tests/test_w2s.py` gave 15 passed and 2 skipped. The two skips need torch, which is not installed locally.
- **The analysis self-test.** `scripts/research/W2s2_analysis.py --planted` passed all 20 planted cases. These include the two new small-gap cases, the decisiveness case where R1 is not interpreted, R2 reached through "reduced …", R3 reached through "less than two thirds …", and the gate reports.
- **The calibration-gate self-test.** `scripts/research/W2s2_calib_gate.py --planted` passed all 8 cases. These include the three timing-gate cases.
- **`swap.py`, the mention-set swap on real data.** It takes 4,416 P-policy trajectories from 12 shards of A's pool and draws a 2,500-trajectory subsample at seeds 16, 20 and 31. On each it compares coding before the construction with coding after it, compares the mention profiles, and repeats both with the swap deliberately removed. It also scans the vocabulary case-insensitively and tries adversarial leak forms.
- **`badocc.py`.** It tests the rewritten clean-occurrence regex on 13 strings and scans the vocabulary of every coded item file.
- **`gap0.py`.** It runs planted studies whose sham gaps are zero or below zero, to reach the branch where the gap-normalized values cannot be computed.
- **`stoprule.py`.** It simulates the main job's per-run stop rule against the timing condition for both plans.
- **`sub_test.sh`.** It reproduces what `submit.sh` does when an `sbatch` call fails.

**Overall verdict.**
- Both FATAL findings (F1, F2) and both SERIOUS findings (S1, S2) of the first review are resolved.
- Of its 13 minor findings, 12 are resolved and M2 is partly resolved.
- The mention-set swap is sound. On the real data I could not construct a case where the swap changes the construction while the checks pass.
- I found **two new SERIOUS problems**, both in the job logic around timing and resubmission, and **nine minor ones**. Neither serious problem affects the coding or the statistics. Both can turn an engineering event into an uninterpretable or outcome-dependent study. I recommend fixing both before the freeze. Each fix is a few lines.

---

## Status of every earlier finding

| Earlier finding | Status | Evidence |
|---|---|---|
| F1: the relative margin was dropped when a gap was below 1 nat | **Resolved** | See the F1 section below |
| F2: an infrastructure failure wrote a permanent failed gate | **Resolved**, with a new edge case (new M1) | See the F2 section below |
| S1: R1 and R2 were printed when the decisiveness condition failed | **Resolved** | See the S1 section below |
| S2: development settings could leak into frozen jobs | **Resolved** | See the S2 section below |
| M1: a vacuous regex branch | **Resolved** | `badocc.py`: " gebib1", "gebib1", " gebibs", " gebib_", "(gebib" and a code after a newline are flagged; " gebib 1", " gebib's" and " gebib-1" are not. A code preceded by a digit or letter is not flagged, but coding cannot produce one, because `\b` never falls between two word characters |
| M2: the W2s metrics hash was never checked | **Partly resolved** (new M4) | The analysis compares the metrics with `data/check.json` (`W2s2_analysis.py:658-661`). It never checks `check.json` against the `check_sha256` stored in the write-once `data_gate.json` |
| M3: two checks were weaker than their labels | **Resolved** | `W2s2_check.py:157-160` applies `names_left` to the validation trajectories. `:170-171` asserts that the coded, natural and W2s target counts are equal |
| M4: W2s's round-trip check was missing | **Resolved** | `W2s2_check.py:199` |
| M5: the relative clause read a band instead of the upper bound | **Resolved** | `W2s2_analysis.py:95` tests `rel["ci"][1] >= REL_MARGIN` only |
| M6: a stale "11%" and missing calibration criteria in the report | **Resolved** | The report says 6.5% (`:428-429`), and `calib_lines()` is appended to the report (`:671-672`) |
| M7: a silent plan default | **Resolved** | `config.PLAN` has no default; `require_plan()` is called in `run.main` and in the analysis; the analysis compares every `sample.json["plan"]` with the plan (`:662-665`) |
| M8: the analysis crashed after a failed gate | **Resolved** for the gate cases, but two stop states remain unreported (new M8) | `gates_report()` has a planted test |
| M9: the smoke ran after a failed gate | **Resolved** | `W2s2_calib.sbatch:29` |
| M10: no resubmission path, and a base-scoring failure ended the main job | **Resolved**, with side issues (new M6, M7) | The `resubmit` stage exists; `--base` is now followed by `\|\|` (`W2s2_runs.sbatch:24`) |
| M11: the calibration job had no time margin | **Resolved** | `-t 0:25:00`. Two runs at the timing limit plus the smoke plus overhead come to about 930 s, against 1,500 s |
| M12: the planted tests missed several branches | **Resolved** | All four branches are planted; output above |
| M13: the " go" and " to" pieces | **Resolved** | Design line 757 |

### F1 (resolved)

The gap-normalized values are now computed whenever every gap of both versions is positive (`W2s2_analysis.py:203`). If they cannot be computed, `existence()` turns "absent within the margin" into "not determined" (`:89-92`). A new unit test checks that `existence(small)` with no gap-normalized values reads "not determined".

`gap0.py` exercises the branch where a gap is not positive, which the planted test does not reach. In every row below the confidence interval of the sham effect in nats is the same, −0.033 to 0.091. That interval would read "absent" on the absolute margin alone.

| How decisive the planted sham models are (`settle_sham`) | Smallest sham gap | Gap-normalized interval | Existence reading | Row |
|---|---|---|---|---|
| 0.0 | −0.32 | not computed | not determined | R7 |
| 0.3 | 0.28 | −0.164 to 0.204 | not determined | R7 |
| 0.6 | 0.88 | −0.044 to 0.082 | not determined | R7 |

In the first review the 0.6 case read "absent" and printed R6. Now "absent" is impossible without the relative clause.

### F2 (resolved)

The pieces of the fix are in place:
- **Seed list.** It is assigned with `seeds="$(...)"` before the loop (`W2s2_calib.sbatch:20`), so under `set -e` a failure of that command aborts the job.
- **Unfinished runs.** The gate script returns 1 before writing anything if either `DONE.json` is missing (`W2s2_calib_gate.py:171-174`). The sbatch then exits 1 (`:28`).
- **Smoke crash.** It exits 1 before `smoke_gate.json` is written (`:32`). A rerun of the job re-runs the smoke, because the gate file is absent.
- **Order.** The gate files are written once, after the runs.

I traced each failure path:

| Event | Calibration job | Main job (`afterany`) | Analysis |
|---|---|---|---|
| A calibration run crashes | exit 1, no gate | exits 0 at once (no calibration gate) | "calibration did not complete … infrastructure" |
| The competence gate fails | exit 0, no smoke | exits 0 at once | "not learned to the pre-specified level", with the criteria |
| The timing gate fails | the smoke still runs (new M9) | exits 0 at once | "timing condition failed … engineering" |
| The smoke crashes | exit 1, no smoke gate | exits 0 at once | "smoke did not pass or did not complete" |
| Resubmission after a failed scientific gate | the gate script finds the file, exit 0, no smoke | exits 0 at once | the same failed-gate report |

No path that I found lets a failed scientific gate be bypassed or rewritten. No job can hang pending: `afterany` is satisfied by any end state, including a cancellation by `--deadline`. The one edge case left, a non-finite loss, is new M1.

### S1 (resolved)

The analysis sets `row_interpreted = not (row in (R1, R2) and decisiveness not met)` (`:226`). The report then prints "Outcome-table row R1 (not interpreted: decisiveness condition not met)." without the pre-specified text (`:376-379`). The planted test asserts the flag, the phrase, and that the R1 text is absent.

### S2 (resolved)

`sub()` runs `env -u W2S2_DEV -u W2S2_W2S_METRICS -u W2S2_W2_RUNS -u W2_A_IN -u W2_OUT -u W2S2_OUT` and sets `W2S2_ROOT`, `W2S2_CODE`, `W2S2_PLAN` and `W2S2_LIMIT_S` explicitly (`W2s2_submit.sh:22-24`). `env.sh:15-17` refuses `W2S2_DEV` outside `…/W2s2/dev/*`.

I grepped every `os.environ` read under `wf/` and in the scripts. The remaining overrides are not reached by any W2s2 code path:
- `W2_ENGINEERING` is read only in `w2/run.py:run_arm`;
- `W2_A2_IN` is used only for the 7B anchor;
- `W2S_OUT` is imported but never written by W2s2.

---

## The three questions the coordinator asked

### 1. The mention-set swap

**How `modify` reads the set.** `modify` reads `OBJ_SET` only as a module global at call time, in two places:
- `_types_in` (line 70);
- `acted_types` (line 77).

Nothing copies or caches the set. The only `from … import` of a `modify` name in the repository is `_types_in` in `W2s_followup.py`, which no W2s2 job runs.

**Every function that `build` reaches:**
- `select` calls `eligible`;
- `eligible` calls `acted_types` and `_types_in` (both read `OBJ_SET`), and `_take_type`, `split_list` and `item_type` (all three regex-only);
- `apply` calls `acted_types`, `split_list`, `item_type`, `render_list` and `_rng`;
- `target_takes` (from `build_coded`) calls `cue_table`, which calls `_take_type` and `_types_in`.

So `OBJ_SET` enters only through `_types_in` and `acted_types`. The regexes (`ITEM` and `take ([a-z]+) \d+ from`) work the same on codes, because every code is five lowercase letters.

I also checked for a regex that could match natural text but not coded text. `ITEM` (`an? ([a-z]+) (\d+)`) has no left word boundary, so a natural word ending in "a" or "an" could in principle start a match. No code ends in "an" (checked), and no natural name ending in "a" or "an" is ever followed by "word digit". Equality on the real data is checked directly anyway (below).

**Restoration and callers.**
- **Restoration.** `coded_objects()` restores the set in `finally`. There is a unit test for an exception inside the context. The jobs are single-threaded and the contexts are never nested; even nested use would restore correctly.
- **No calls outside the context.** On coded text, `modify` is called only through `build_coded`, `cue_table_coded`, `target_takes_coded` and `mention_profile(…, coded=True)`, and all four enter the context. The public `coding.target_takes` would give a wrong count on coded text outside the context, but it is called only on natural samples (`W2s2_check.py:171`) or inside the context.
- **Other code that reads names.** The runner's other functions do not depend on entity names. `D.encode_arm` weights steps by `cell(s) = action_type|context_determined` (uncoded fields), `strip_task_line` depends only on format, and `sample_summary` only counts.

**Whether the checks test what they claim, and whether they would catch a broken swap.** The decisive check is the commutation check (`W2s2_check.py:172-174`). It compares, by exact deep equality of every trajectory and the modification record, coding W2s's natural construction with building on the coded sample, at all eleven seeds the jobs use. The runner builds through the same function on the same sample, `C.build_coded(code(A.sample(pool, "P", seed, B_STEPS)), seed)`, so any difference in the construction would fail that check.

`swap.py` confirms both directions on real data:

| Seed (2,500-trajectory subsample) | Takes selected | With the swap: commutation / mention profile | Swap removed: commutation / mention profile |
|---|---|---|---|
| 16 | 1,532 | True / True | **False / False** |
| 20 | 1,565 | True / True | **False / False** |
| 31 | 1,509 | True / True | **False / False** |

One detail of that run matters. With the swap removed, the modification record (`n_takes`, `n_traj`) was **identical** to the natural one. A check on the record alone would have missed the broken swap; the full equality and the mention profile both catch it.

`mention_profile` compares, per trajectory, the sorted type sets for:
- the room line;
- the acted types;
- each action;
- each observation.

It does so under the decoding map, for the unmodified, broken and sham versions. That is what the label says, with one nuance: it compares the *sets of types per field*, not occurrence counts. "Mentions" in the log is the sum of set sizes (new M11). Cue-table equality is a separate check (`:212-213`).

**Attempted counterexample.** I could not build a case where the swap gives a different construction and the checks still pass, because commutation is an exact equality on the exact inputs the jobs use. The remaining blind spot is in leak detection, not in the construction:
- `names_left` is case-sensitive and whole-word only, so "Mug 1", "mugs" or "mug-holder" would survive coding and pass every check (new M5);
- such forms change neither the construction nor the mention profile, because `[a-z]+` gives "ug" or "mugs", which are outside both mention sets;
- a glued form such as "mug1" *would* change the profile (the natural profile sees "mug" and the coded one sees nothing), so the profile check catches it.

On the real data no such form exists. The case-insensitive vocabulary of the coded trajectories in my sample, and of every coded item field, is a subset of the frame words plus the codes. The first review found the same on the full pool.

### 2. The timing condition and the stop rules

**What is correct:**
- **Limits.** `-t` and `W2S2_LIMIT_S` agree: 2:00:00 is 7,200 s and 3:00:00 is 10,800 s (`submit.sh:16`).
- **Main job.** It refuses to start without `timing_gate.json` (`runs.sbatch:20-22`).
- **Bash semantics.** I checked each construct under `set -euo pipefail`:
  - `[[ -f … ]] && { …; continue; }` is safe;
  - `(( … ))` is used only inside `if`;
  - `order="$(…)"` aborts the job on failure;
  - `IFS=: read` on a here-string returns 0;
  - `rc` accumulates failures without stopping the loop.
- **Calibration limit.** 0:25 is ample.

**What is wrong: the timing threshold of 1.14 does not match the stop rule (new S1).** The timing gate admits any slowdown factor $f$ up to 1.14, measured on the calibration runs. Before the last broken run of a plan with $n$ pairs, the stop rule needs a condition that is much tighter than "the job fits in `-t`":

$$o + 180 f + (2n-2)\cdot 510 f + 2.3 \cdot 510 f \;\le\; L - 120$$

Here:
- $o$ is the start-up time (module check, `nvidia-smi`, gate checks), about 20 s;
- 180 s is the coded-backbone scoring;
- 510 s is one main run;
- $L$ is the job's limit in seconds.

Solving for $f$:
- **Minimal plan** ($n = 6$, $L = 7200$): $f \le 7060 / 6453 \approx 1.094$, that is, calibration runs of at most about 334 s.
- **Full plan** ($n = 9$, $L = 10800$): $f \le 10660 / 9513 \approx 1.121$, that is, calibration runs of at most about 342 s.

`stoprule.py` confirms this. Under the **minimal** plan, any slowdown from 1.10 to 1.14 passes the timing gate (calibration runs of 335.5 to 347.7 s). The job then stops before the sixth broken run, leaving **five pairs**, and the analysis reports R8, "not interpretable". At $f = 1.10$ the sixth pair would actually have finished at about 6,950 s, inside the 7,200-s limit. The extra 0.3 times the run time and the 120 s reserve are what cut it. Under the **full** plan, a slowdown from 1.13 to 1.14 gives eight pairs, which is still readable.

So the design's statement that the factor 1.14 is "the smaller of the two plans' `-t` margins" is arithmetically true, but it is the wrong quantity. Passing the timing condition does not guarantee that the plan can finish. Details and the fix are under new S1.

**On resume and resubmission:**
- `longest` starts at 0 in every main job, so a run resumed mid-training sets it to a fraction of a real run. The stop rule can then admit a run that cannot finish (new M3).
- The timing gate sums only attempts that *returned*. `run.main` writes `run_time.jsonl` after `run()` returns, so a crashed attempt is never logged, and a resumed attempt times only what was left. The design's "summed over all its attempts, which can only overstate it" (line 369) is false (new M2).

### 3. Gates and failure semantics

The four gate paths, `afterany`, the once-only `resubmit` stage and the gate report behave as intended (see the F2 trace table above). The plan check is effective. It also blocks a resubmission under a different plan, because the calibration runs and the earlier main runs carry the earlier plan in `sample.json`.

The gaps are:
- **A crash inside the main job yields a full interpretable report before the resubmission decision.** This is new S2.
- **A diverged calibration run is classified as infrastructure and re-run.** This is new M1.
- **The hash link between `check.json` and `data_gate.json` is still unverified.** This is new M4.
- **Submission-time bookkeeping.** This is new M6.

---

## New findings

### SERIOUS

#### S1. The timing condition (calibration run of at most 305 s × 1.14) does not guarantee that the stop rule lets the plan finish; under the minimal plan it admits slowdowns that predictably end at five pairs (R8)

**Where:**
- `wf/research/w2s2/config.py:46-50`;
- `scripts/research/W2s2_calib_gate.py:190-202`;
- `pace/W2s2_runs.sbatch:30-31`;
- design section 6 (lines 364-372) and section 10 (lines 700-708).

**What is wrong.** The timing gate derives its factor from the `-t` margins (7,200 / 6,300 and 10,800 / 9,360). The main job, however, starts a pair only if 2.3 times the longest run plus 120 s fits. That condition is stricter than "the job fits" by about 0.3 of a run plus 120 s. The slowdown the stop rule tolerates is about 1.094 for the minimal plan and about 1.121 for the full plan (derivation in question 2), not 1.14.

**Evidence.** `stoprule.py` simulates the sbatch logic with base scoring of 180 s and runs of 510 s, both scaled by $f$, plus 20 s of start-up:

| Plan | Slowdown | Calibration run it implies | Timing gate | Pairs completed |
|---|---|---|---|---|
| minimal | 1.09 | 332.5 s | pass | 6 |
| minimal | 1.10 to 1.14 | 335.5 to 347.7 s | pass | **5: stops before the 6th broken run, R8** |
| full | 1.12 | 341.6 s | pass | 9 |
| full | 1.13 to 1.14 | 344.6 to 347.7 s | pass | 8 |

With more start-up time, for example 60 s of cold imports, the thresholds fall a little further.

**Why it matters.** Under the minimal plan, a GPU 10 to 14% slower than the H100 measurement passes the coordinator's engineering condition and then produces an uninterpretable study: an engineering cause reported as outcome row R8. It is also unclear whether the one resubmission may be used to complete the sixth pair, because a stop-rule stop is not an "infrastructure failure" as section 10 lists them. That ambiguity feeds into S2.

**Fix.** Use one of the following, then state the derivation in section 6 and add the stop-rule simulation as a planted test of `timing()`:
- Make the threshold plan-specific and derive it from the stop rule itself. Use the inequality from question 2, solved for $f$ with $n$ and $L$ of the chosen plan and a stated start-up allowance. That gives about 1.09 (minimal) and 1.12 (full).
- Or relax the stop rule for the last pair the plan needs, so that the timing gate's guarantee holds. For example, before the pair that would complete the plan, require only 2.0 times the longest run plus 60 s.
- Or raise the minimal plan's `-t`, for example to 2:10 with a 7,800-s limit. That would tolerate about 1.19, but it changes the ledger reservation.

#### S2. After an infrastructure failure inside the main job, the `afterany` analysis writes a full interpretable report from the surviving pairs before anyone decides on the resubmission; the design forbids adding seeds after scores exist but allows that resubmission

**Where:**
- `pace/W2s2_submit.sh:33` (the analysis is `afterany` on the main job);
- `scripts/research/W2s2_analysis.py:653-673`;
- design section 10, lines 706-716.

**What is wrong.** Suppose the main job dies after six to eight complete pairs, or one run crashes and its pair is incomplete. Examples are a node failure, preemption or an out-of-memory error. Then:
1. The analysis runs at once. It sees all four gates passed and reads the complete pairs. Six or more pairs are "interpretable", so the report gives a primary reading, an outcome row and the secondary test, with nothing marking it as provisional.
2. The coordinator then decides whether to use the one resubmission. That resubmission completes the missing planned seeds and re-runs the analysis.

So the choice to add seeds is made with the result visible. That is an outcome-dependent stopping point, against the project's rule of no outcome-based selection. It also contradicts design line 708, "No seed is ever added after any coded score exists". The same holds for a stop-rule stop (S1): the design does not say whether a resubmission may complete pairs that the stop rule skipped.

**Fix:**
- **Main job.** Write a final status file as the last step of `W2s2_runs.sbatch`, for example `gates/runs_end.json` with `{"complete": [...], "failed": [...], "stopped_by_rule": bool, "rc": rc}`. A missing file means the job was killed.
- **Analysis.** If the file is missing, or lists failed runs, and no resubmission has yet been made (one `W2s2_calib.sbatch` line in `jobs.txt`), write a "main job incomplete (infrastructure); resubmission pending; no reading" report and exit 0, without computing readings.
- **Design.** Make the resubmission **mandatory** whenever planned runs are missing for an infrastructure reason, so it is a rule rather than a choice. State whether a stop-rule stop is final or is also completed by the mandatory resubmission. Change line 708 to "no seed outside `RUN_ORDER` is ever added".

### MINOR

**M1. A calibration run with a non-finite loss is reported as an infrastructure failure, and the resubmission re-runs that scientific criterion.**
- **What happens.** `R.train` raises `SystemExit("non-finite loss …")` before writing the bad step (`wf/research/w2/run.py`, in `train`). The calibration run therefore never writes `DONE.json`, and the gate script exits 1 with "infrastructure; may be resubmitted" (`W2s2_calib_gate.py:171-174`).
- **What follows.**
  - The design's criterion "finished with finite training losses" can never come out as False for a finished run, so `finite_losses` in `criteria()` is dead code.
  - The divergence is reported as "calibration did not complete", not as "not learned".
  - The resubmission re-trains the same seed from scratch. Calibration runs have no checkpoints, so there is no saved training state. If GPU nondeterminism avoids the divergence the second time, a scientific gate has been passed on a retry.
- **How likely.** Low, since W2's recipe has not diverged at 1B.
- **Fix.** Have `wf/research/w2s2/run.py` catch the non-finite-loss exit for calibration runs and write `DIVERGED.json`. `criteria()` should then treat a run with `DIVERGED.json` as finished and failing ("finite losses: False"), and the gate script should write the gate.

**M2. The timing gate can understate; design line 369 ("can only overstate") is false.**
- **What happens.**
  - `run.main` appends to `run_time.jsonl` only after `run()` returns (`wf/research/w2s2/run.py:179-184`), so a crashed attempt is never recorded.
  - A resumed attempt times only the work that was left. If a calibration run crashed during final scoring, the second attempt records model loading plus rescoring, about 60 to 100 s, and the gate passes whatever the GPU's speed.
- **Fix.** Write the timing record in a `try/finally` with `rc` set to "exception", so every attempt is counted. Alternatively, have `timing()` refuse to pass unless the run finished in one attempt, and send any other case to the coordinator. Correct the design sentence.

**M3. After a resume, the stop rule's `longest` underestimates the run time.** Every main job starts with `longest=0` (`W2s2_runs.sbatch:26`). If the first run executed is a resumed one, its short `dt` sets `longest`, and the next run can be started with too little time and be killed by Slurm. That leaves an incomplete pair and wasted GPU time, contrary to "a cut job leaves complete pairs". Fix: initialize `longest` from the single-attempt `seconds` of runs already finished, or from the timing gate's measured ratio times 510 s.

**M4 (remainder of earlier M2). The link from `check.json` to the data gate is still unverified.** The analysis trusts `data/check.json`, but `W2s2_check.py` rewrites that file on every execution, while `data_gate.json` (write-once) stores its `check_sha256`. Running the check script by hand after W2s's metrics changed would silently re-pin the hash. Fix: in the analysis, require `sha256(check.json) == data_gate["check_sha256"]` before comparing the metrics hash.

**M5. The data gate's leak check is narrower than "no entity name left".** `names_left` is case-sensitive and whole-word only. Capitalized, plural and hyphenated forms would pass every check, and they do not change the construction or the mention profile (demonstrated in `swap.py`). The real data contain none of these forms, by my case-insensitive vocabulary scan and the first review's full scan. Fix: add the scan to the data gate as a check, for example "every `[A-Za-z]+` token of every coded text, lower-cased, is a frame word or a code", at every seed and for the items.

**M6. Submission bookkeeping in `submit.sh`.** Three problems:
- **A failed submission is still logged.** `sub()` logs to `jobs.txt` even when `sbatch` fails: inside `c=$(sub …)` bash clears `-e`, so `id=$(sbatch …)` failing does not stop the function (reproduced in `sub_test.sh`). A transient `sbatch` error on the calibration job therefore uses up `chain`, and the only remaining path is the single `resubmit`.
- **A partial chain leaves an orphan.** If the calibration job is accepted and the main job's submission fails, the calibration job is left with no main job behind it.
- **Resubmission does not wait for earlier jobs.** `resubmit` does not check that earlier W2s2 jobs have ended. Two calibration jobs could write the same `runs/olmo2-1b_calib_X_s3x` directories at once.

Fix: log only numeric ids, and have `resubmit` refuse while any id in `jobs.txt` is still in `squeue`.

**M7. The design and the code disagree on how many resubmissions there are.** Section 10 lists "Calibration job: one resubmission" and "Main job: one resubmission" (lines 711-714), which reads as one each. `submit.sh resubmit` allows one chain resubmission in total (line 715 and `submit.sh:41`). If the calibration job uses it, a later failure of the main job has none. Fix: align the text with the code, or count resubmissions per stage.

**M8. Two stop states still give no report.**
- **Timing gate missing.** `gates_report()` has no branch for "calibration gate passed, timing gate missing". This occurs if the gate script dies between the two writes; that is recoverable by resubmission, but the report would then have no headline.
- **Main job never ran.** If all four gates passed but the main job never ran (for example, cancelled by `--deadline`) or base scoring failed, the analysis crashes with a missing-file error instead of writing a report.

Fix: add the branch, and with S2's status file report "main job did not run or did not complete".

**M9. The smoke runs when the timing gate has failed.** That spends about 150 GPU-seconds for a main job that cannot start (`W2s2_calib.sbatch:29-30`). Fix: condition the smoke on both gates.

**M10. Two run-record tables are broken in rendering.** In `notes/research/W2s2_runs.md`, a blank line separates the 7722043 row from its table, so that row renders as stray text with no header. Fix: remove the blank line.

**M11. One label overstates what is counted.** The data-gate label and the log say "mention counts" and "618,874 … mentions". `mention_profile` compares sets of types per field and sums the set sizes, not occurrences. The comparison is the right one for the construction, which uses only membership; only the wording should change.

---

## Design text against the code

- **Section 7.1.** It matches `existence()`, including "any run's gap missing or not positive" across both versions.
- **Section 7.2, item 3, and the 7.4 default rule.** They match the `row_interpreted` logic.
- **Section 8.** "The power simulation uses the absolute existence margin only" matches `W2s2_power.py:53`, `primary_reading(num, den, relative=False)`. The existence table therefore gives an upper bound on the chance of "absent" under the real rule, as the text says.
- **Mismatches to correct.** These are listed above:
  - line 369, "can only overstate" (M2);
  - lines 366-367, the factor 1.14 as the relevant margin (S1);
  - lines 706-708, "a cut job leaves complete pairs" and "no seed is ever added …" (S2, M3);
  - lines 711-715, resubmission counts (M7);
  - section 12.1's M2 row, which says the analysis checks "the hash recorded by the data gate", although the hash is in `check.json` and that file's own link to the gate is unverified (M4).

## Recommendation

Fix S1 and S2 before the freeze. S1 is a change to a threshold or to the stop rule's last-pair condition, plus a planted test. S2 is a status file, one analysis branch, and two sentences of design. M1, M2 and M4 are small and close the remaining paths where a scientific gate could be re-run or a pinned input re-pinned; I recommend them too. The rest can be fixed or logged at the freeze. A further full review is not needed if the fixes are limited to these items and each is covered by a planted or unit test.
