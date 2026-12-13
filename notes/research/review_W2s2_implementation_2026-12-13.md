# Implementation review of W2s2 (commit f503fe4)

**Scope.** I read the design note in full, the run record, the design-time measurement, every new W2s2 file, and the frozen predecessor code that W2s2 calls. I worked read-only on the worktree. All scratch work is in `/private/tmp/claude-501/s/713173697456/scratchpad/w2s2_implrev/`.

**What I ran:**
- the unit tests (`tests/test_w2s2.py`): 10 passed, 2 skipped because torch is not installed locally;
- `W2s2_analysis.py --planted`: every case passed;
- a full scan of the coded P pool (21,790 trajectories) and of the coded items, against the real archived data;
- a recomputation of the natural reference values from the archived `W2s_metrics.json`;
- targeted demonstrations of each finding below.

The frozen predecessor code is byte-identical to its tags. `git diff research-W2s-deviation-2026-12-12 f503fe4` and `git diff research-W2-design-frozen-2026-12-11 f503fe4` show no change under `wf/research/w2s`, `wf/research/w2`, `wmformat.py`, `eval_wm.py`, `arms.py`, `train_wm.py`, `wmscore.py` or `scripts/research/W2s_analysis.py`.

**Overall verdict.** The coding transform, the coded construction and the runner are sound. I found no leak of natural names and no mixing of coded and natural text in any training, validation or scoring path. The problems are in the gate and job logic and in one branch of the primary existence rule:
- two findings should block the freeze;
- two are serious;
- the rest are minor.

---

## FATAL

### F1. The relative margin of "absent within the margin" is silently dropped whenever any run's gap is below 1 nat

**Where:** `scripts/research/W2s2_analysis.py:194-197` and `:85-89`.

**What is wrong.** `block()` computes the gap-normalized values only when every run of both versions has a competence gap of at least 1.0 nat (`gn_ok`). This threshold is W2's `effect_over_gap` convention; design section 7 does not contain it.

When `gn_ok` is false, `gden` is `None`, and `existence(den, None)` skips the relative clause entirely. "Absent within the margin" is then declared on the absolute 0.25-nat bound alone.

Design 7.1 makes "absent" require both clauses. The relative clause exists for exactly this case: a coded model that is less decisive. So a less decisive model gets the more permissive rule.

The trigger is any single run, broken or sham. The broken version is expected to be the less decisive one, and one broken run with a small gap removes the guard on the sham existence reading. The gap-normalized co-reading (7.2, item 2) then also reads "not computed". The R6 text, "small relative to the coded models' decisiveness", is printed although that comparison was never made.

**Evidence.** `w2s2_implrev/gapdemo.py` uses the module's own `plant()` with identical sham effects and only the sham models' decisiveness changed:

| How decisive the planted sham models are | Smallest sham gap | Existence reading | Gap-normalized clause | Row |
|---|---|---|---|---|
| settle 1.0 | 1.68 | not determined | upper bound 0.047, above the relative margin | R7 |
| settle 0.6 | 0.88 | **absent within the margin** | skipped | **R6** |
| settle 0.45 | 0.58 | **absent within the margin** | skipped | **R6** |

In all three cases the confidence interval in nats is the same, −0.033 to 0.091. The existing planted test passes only because its sham gap happens to be 1.68, just above 1.

**Fix:**
- Compute the gap-normalized values whenever every gap is positive, and drop the ≥ 1 filter, which is not in the design.
- If any gap is missing or not positive, treat the relative clause as not met: in `existence()`, `if den_gapnorm is None and out["reading"] == "absent within the margin": out["reading"] = "not determined"`.
- Add a planted case with `settle_sham=0.6` that must read "not determined".

### F2. An infrastructure failure of a calibration run or of the smoke writes a permanent failed gate, which blocks the one resubmission the design allows

**Where:** `pace/W2s2_calib.sbatch:18-25` and `:26-42`; `scripts/research/W2s2_calib_gate.py:38-41`.

**The calibration path.** A calibration run that crashes for a reason outside the study is caught by `|| echo "FAILED calib ${s}"`. Examples are a CUDA or out-of-memory error, a Hugging Face cache read error, or a full disk.

The gate script then runs anyway. `criteria()` returns `pass: False` for a run without `DONE.json`, and `calib_gate.json` is written as a failure. The file is written once: the gate script returns early if it exists, and the sbatch skips the whole calibration block if it exists.

The design's one infrastructure resubmission (sections 6 and 10) therefore does nothing. Under the frozen rules the study would be reported as "the coded world was not learned to the pre-specified level", which is a false scientific conclusion drawn from a crash.

A second path leads to the same place. The seed list comes from `for s in $("${PY}" -c ...)`, and under `set -e` a failed command substitution in a `for` list is ignored. I checked this: `bash -c 'set -euo pipefail; for s in $(nonexistent); do :; done; echo reached'` prints "reached". So if that one-liner fails, the loop runs zero times and the gate is written as a failure with both runs missing.

**The smoke path.** The smoke behaves the same way. `smoke_gate.json` is written with `"pass": false` whether the smoke failed a check or the process crashed, and it is never re-run. The main job then never starts.

The design has no recovery rule for a smoke failure. Re-running the smoke would be harmless, since it is engineering only and its scores are never read, but the rule "a gate file, once written, is never rewritten" forbids it.

**Fix:**
- In the calibration sbatch, compute `seeds=$("${PY}" -c ...)` as an assignment first, so a failure aborts under `set -e`.
- After the loop, if either `runs/olmo2-1b_calib_X_s{31,32}/DONE.json` is missing, `exit 1` without running the gate script. Only completed runs may produce a gate of record.
- For the smoke, write `smoke_gate.json` only if the smoke process exited 0, so that the check result, pass or fail, is the gate. On a crash, exit 1 without a gate file.
- State in design section 6 or 10 that an engineering smoke may be re-run after an infrastructure failure or after a logged deviation, because its scores are never read.

---

## SERIOUS

### S1. When the decisiveness condition is not met, the report still prints the R1 or R2 interpretation

**Where:** `scripts/research/W2s2_analysis.py:215`, `:227-229` and `:362-365`.

**What is wrong.** Design sections 7.2 (item 3) and 7.4 say that if the decisiveness condition is not met, "R1 and R2 are reported with its qualifier and **not interpreted**".

The code sets `prim["qualifier"]`, but `interpret()` still returns R1 or R2. The report then prints the qualifier bullet and immediately afterwards the full pre-specified R1 text as "Outcome-table row R1: In the coded world the effect depends on the take-listing contingency …".

**Evidence.** `w2s2_implrev/qual.py` uses the planted case of a "removed" result with `settle_broken=1.0`. Its output shows the qualifier line followed by "**Outcome-table row R1:** In the coded world the effect depends on…". The planted test checks only that the qualifier is not `None`.

**Fix.** When the qualifier is set and the row is R1 or R2, print the row label with "(not interpreted: decisiveness condition not met)" instead of the `ROWS` text. Record a flag such as `row_interpreted: false` in the metrics, and add a planted assertion for it.

### S2. `--export=ALL` lets development settings from the login shell reach the frozen jobs, bypassing the tag check and the gates of record

**Where:** `pace/W2s2_submit.sh:17` and `pace/W2s2_env.sh:4-5`, `:15-18`.

**What is wrong.** The data gate's development run used `W2S2_DEV=1` with outputs under `research/W2s2/dev/out`, according to the run record. `sub()` passes the whole login-shell environment. `W2s2_env.sh` respects existing values of `W2S2_ROOT` and `W2S2_CODE`, and it skips the tag and dirty checks when `W2S2_DEV` is set.

If any of these is still exported in the coordinator's shell:
- the frozen jobs could run the development code tree;
- they could read the development data gate, which passed, rather than the gate of record;
- they could write their runs and gates into `dev/out`.

Meanwhile `submit.sh` checks `ROOT=/storage/.../W2s2/gates`, so the two would disagree without any warning. `W2S2_W2S_METRICS`, `W2S2_W2_RUNS` and `W2_A_IN` could leak the same way. The A inputs are hash-checked, but the W2s metrics are not checked at analysis time (see M2).

**Fix:**
- In `sub()`, run `env -u W2S2_DEV -u W2S2_W2S_METRICS -u W2S2_W2_RUNS -u W2_A_IN W2S2_ROOT="${ROOT}" W2S2_CODE="${ROOT}/code" W2S2_PLAN=… W2S2_LIMIT_S=… sbatch --export=ALL …`.
- In `env.sh`, refuse `W2S2_DEV` unless `W2S2_ROOT` lies under `…/W2s2/dev`.

---

## MINOR

**M1. One branch of the data gate's clean-occurrence regex can never match.** The second alternative of `_BAD_OCC` (`W2s2_check.py:47`), `\b(code)\b(?=[A-Za-z])`, is vacuous: a word boundary cannot sit between two letters. As a result:
- the check "followed by a non-letter" cannot fail;
- a code glued to a digit (`gebib1`) is not detected either.

`w2s2_implrev/badocc.py` shows branch 2 false on every input. In practice this does not matter. My vocabulary scan of the coded pool and items found only `FRAME_WORDS` and codes, so no glued forms exist. Fix: drop the branch, or replace it with `(?<![A-Za-z0-9])(code)(?=[A-Za-z0-9_])` without word boundaries.

**M2. The data gate's hash link is never verified, and the analysis does not check the W2s metrics hash.** `data/check.json` is rewritten on every execution, but `gates/data_gate.json`, which stores its `check_sha256`, is written once. Nothing verifies that hash, and the analysis does not compare `W2s_metrics.json`'s hash with the one recorded in `check.json`. If W2s's analysis were re-run, the natural reference used in the secondary test would change without notice. Fix: the analysis should read `data/check.json` and refuse a mismatch of `w2s_metrics_sha256`.

**M3. Two checks are weaker than their labels.**
- The coded validation trajectories are checked only by round-trip decoding, and `names_left` is never applied to them (`W2s2_check.py:153-156`). Decoding cannot detect a leak, because uncoded text decodes to itself. My full pool scan, which includes the validation games, found nothing left, so this is not an actual leak. Fix: add the `names_left` check.
- The "target count equals W2s's" check (`:166`) compares the copied formula with W2s's on natural data only. Equality of the coded and natural target counts is implied by the commutation check but never stated as a check. Fix: add `C.target_takes_coded(coded) == target_takes(orig)`.

**M4. The invariants loop is not quite W2s's loop.** It is described as "W2s_check.py's loop", but it drops W2s's round-trip check `M.render_list(po[0], po[1]) == so["obs"]` (`W2s_check.py:77`). Fix: restore it.

**M5. The relative clause reads a band, where the design reads only an upper bound.** `existence()` uses the band reading of the gap-normalized values. If their lower bound is above 0 while their upper bound is below the relative margin (a tiny but present normalized effect), "absent" becomes "not determined". Design 7.1 requires only the upper bound. This edge is conservative. Fix: test `rel["ci"][1] < REL_MARGIN` directly.

**M6. The report has a stale figure and is missing one pre-specified exploratory item.** It says coded runs take "about 11% more steps" (`W2s2_analysis.py:415`); the design says 6.5% (sections 4.5 and 7.5). Design 7.5 also lists "each calibration run's criteria beside the main runs' values", but the analysis never reads `calib_gate.json`.

**M7. The plan has a silent default.** `config.PLAN` defaults to "full" (`config.py:20`), so a manual re-run of the analysis without `W2S2_PLAN` mislabels a minimal-plan study and lists seeds 22 to 24 as missing. The analysis also never checks that every run's `sample.json["plan"]` matches. Fix: give no default, and assert that the plans are consistent.

**M8. A failed calibration gate produces a crashed analysis instead of the pre-specified report.** If the calibration gate fails, the runs job exits before scoring the backbone, and the analysis job (`afterany`) then crashes on the missing `runs/olmo2-1b_base_coded/eval/items.jsonl`. No automatic report gives the pre-specified wording "the coded world was not learned…" with both runs' criteria. Fix: if `calib_gate.json` says fail, write that report and exit 0.

**M9. The calibration job spends GPU time on the smoke even after its gate fails.** The smoke runs when `calib_gate.json` failed, at about 150 GPU-seconds for nothing. Fix: run the smoke only if the calibration gate passed.

**M10. The allowed resubmissions have no submission path.**
- `submit.sh chain` refuses if `W2s2_calib.sbatch` already appears in `jobs.txt`, and there is no stage for the one allowed calibration or main-job resubmission. A hand-written `sbatch` risks a wrong `-t` against `W2S2_LIMIT_S`. Fix: add `resubmit-calib` and `resubmit-runs` stages that log to `jobs.txt`.
- `runs.sbatch:21` runs `--base` without `||`, so under `set -e` a transient failure there ends the whole main job.

**M11. The calibration job's time limit has no guard of its own.** Its limit is 0:20, against roughly 820 s of expected work (2 × about 320 s plus about 150 s of smoke). There is no stopping logic. If the calibration runs take about 25% longer, the job is cut during the smoke and no smoke gate is written. With the F2 fix this becomes a recoverable resubmission. Consider 0:30.

**M12. The planted tests miss several branches.** They do not cover:
- R2 reached through "reduced by at least a third, size not determined";
- R3 reached through "less than two thirds removed, size not determined";
- the gap < 1 branch (F1);
- the suppression of R1 and R2 when decisiveness is not met (S1).

`interpret()` is nevertheless correct for every combination. `w2s2_implrev/interp.py` tabulates all reading × existence × manipulation-check combinations, and they match table 7.4.

**M13 (design note, not a code bug). Some codes begin with a token that is also a word of the transcript.** The codebook rule rejects English pieces of three or more letters, so two-letter pieces pass. Two of them are frame-text tokens of the transcript itself:
- `gozek` (diningtable) is `' go'+'zek'`, so "go to gozek 1" contains the token `' go'` twice;
- `tosem` (fork) is `' to'+'sem'`.

The literal follows the stated rules exactly. Design section 11 names " mom", " mis" and " tak" but not these. Worth one sentence in section 11.

---

## What I checked and found correct

**Coding coverage (question 1).**
- `code_traj` codes `first_obs`, `task_line`, `goal_object`, `target` and every step's `action`, `obs` and `informed_action`.
- `code_item` codes `history_text`, `history_pairs`, `action`, both candidates, both task lines, `goal_object`, `swapped_goal_object` and `true_obs`.
- My scan of all 2,637 item records found no string field that contains an entity name and is left uncoded. `scene_locations` and `scene_receptacles` are uncoded, but no scoring or analysis path reads them.
- On the real data, the vocabulary after coding is exactly `FRAME_WORDS` plus the codes. This holds for the whole P pool and for every item field and evaluation line: aligned, swapped, both mention lines and neutral.
- The scan found no case-insensitive leftovers, no plural or glued forms, and no "word k" type outside the codebook (`w2s2_implrev/scan.py`, `scan_items.py`).

**The coding function.** `code_text` is a single whole-word pass. Overlapping names are handled correctly: pen/pencil, sink/sinkbasin, desk/desklamp, towel/towelholder/handtowel/handtowelholder, toilet/toiletpaper/toiletpaperhanger, bathtub/bathtubbasin. Codes are unique, are not frame words, contain no name and no other code, and are not contained in any. Decoding therefore inverts coding on these texts.

**The codebook literal.** It matches its generator's rules:
- 96 names;
- 22 of W2's codes kept;
- every code is two pieces whose concatenation is the code;
- no two codes share a first piece;
- no piece of three or more letters is in the system word list, whose SHA-256 `be41ad97…` matches the literal's header (`w2s2_implrev/cb.py`).

**The mention-set swap (question 2).** `coded_objects` swaps `modify.OBJ_SET`, which `modify` reads only at call time, never at import. It restores the set in `finally`, is not nested, and runs single-threaded, so it is safe. `coded_versions` equals coding W2s's `versions()`:
- the sample is the same;
- the selection and sham random draws are keyed by seed and by trajectory `id`, and `id` is not coded;
- lists keep their order.

The data gate's commutation check (`[code(e) for e in nb] == cb`, `info == cinfo`) is a strong empirical test at every seed. `target_takes` is a verbatim copy of W2s's.

**The runner (question 3).**

| Mode | What I verified |
|---|---|
| Calibration | Trains on the coded unmodified sample. The step plan comes from that sample's natural-arm encoding. Seeds 31 and 32 drive the sample, the LoRA initialization and the step order. No checkpoints, no `on_ckpt`, no intermediate adapters, only the final adapter. Only `CALIB_PLAN` is scored: the neutral line on the failures and the successes. |
| Smoke | Broken version at seed 16, `groups[:3]`, checkpoints at steps 1, 2 and 3 with checkpoint scoring, the full final plan, output under `smoke/`. |
| Base | The untrained backbone in eval mode on the coded sets with `final_plan("X")`. |
| Main | The step plan comes from the coded sham version, so both versions share it. The validation set is coded. `ckpt_fail` is built on the natural items and then coded; its membership is unchanged. The "You" successes are computed on the coded items. |

Resume behaviour matches W2s: `DONE.json` causes a skip, `final` causes rescoring, and `train_state.pt` causes a resume. Output paths match what `calib_gate`, `runs.sbatch`, the smoke check and the analysis regex read.

**The data gate (question 4).** The remaining checks test what they claim:
- code format and stability in every listed context;
- decoding and no name left in the items and samples;
- "object already named" sets unchanged under both W2's analysis rule and the runner's checkpoint rule;
- every reply's first token and the "You" successes unchanged;
- the 4,096-token limit for training sequences and for scoring jobs under all three plans;
- the matched-pair invariants, cue tolerances and token totals;
- the recomputed natural gap-normalized reference: my recomputation from the archived metrics gives 0.059768, against the pinned 0.0598.

The data gate file is written once.

**The calibration gate (question 5).** I recomputed the populations from the real items: 414 primary items, of which 30 have their object named earlier, against 133 take successes whose reply opens "You". In all 414 primary items the action's object is the goal object. C1 to C3 and C2′ are computed on the right sets. Blindness is enforced by refusing any condition other than neutral. The gate exits 0 except on a refusal or a crash, consistent with the sbatch.

**The analysis (question 6).**
- The primary is computed as design 7.1 specifies: each run's effect minus the coded backbone, a Fieller interval with the seed as unit, and W2s's frozen readings, which the code reuses.
- The manipulation check is the sham mention effect minus the backbone's.
- The decisiveness condition is the broken version's mean C2′ and C3.
- `interpret()` matches table 7.4 in every combination.
- The W2s-D1 governing rule is applied to every reading.
- The delta-method variance and the Welch–Satterthwaite degrees of freedom match design 7.3.
- The fields read from `W2s_metrics.json` are correct: `primary.num` and `primary.den` cover seeds 7 to 15 and are the sham effects minus the natural backbone exactly; `r_n` is 0.4916, and its Fieller interval is 0.318 to 0.662.

**The job scripts (question 7).**
- `afterany` chain: calibration, then the main runs, then the analysis.
- The main job checks all three gates.
- Stopping rule: 1,200 s before any run has finished, otherwise 2.3 times the longest run; it requires 120 s left before `W2S2_LIMIT_S`. `W2S2_LIMIT_S` is 7,200 or 10,800 s, matching `-t` 2:00 or 3:00. With 510-s runs, all six or all nine pairs fit.
- `(( dt > longest )) && longest=…` as the last command of the loop body does not trip `set -e` (tested).
- Variables are passed as `VAR=… sbatch --export=ALL`, never inside `--export`.
- `--deadline` and `--no-requeue` are set.
- `W2S2_PLAN` reaches all four jobs.
- The tag and dirty-tree checks are present, and `.pytest_cache` is ignored by git, so the check job's pytest run does not make the tree dirty.
- Log directories are created before submission, and the smoke clean-up deletes the adapters.
