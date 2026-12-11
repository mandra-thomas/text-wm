<!-- Independent implementation review of F1 at commit 7f2a0dd (2026-12-11), by a fresh reviewer agent; saved verbatim. Responses: f1_coherence_design.md, section 14. -->

# Implementation review of F1 (coherence control), commit 7f2a0dd, 2026-12-11

**Verdict: ready after the listed fixes.** The item logic, the prompts, the confirmatory arithmetic and the fail-closed behaviour of the gate are correct. Two things must be fixed before the freeze: the GPU type and time limit in the job script (B1), and tests that would pass with the confirmatory contrast wrong (B2). The background item build is also likely to abort because it will fall just short of 600 worlds (S1).

I ran the fast tests (10 passed, 2 skipped), a script over the 225 built worlds that existed when I checked, an edge-case run of the analysis and report, a mock resume test, and a mutation run of the full test file. I did not log in to ICE, run the TextWorld builder tests, or check real tokenizers. Statements about Slurm come from the repository's own scripts and records.

## BLOCKERS

### B1. The GPU constraint and the 1:40 limit can stop the study, or let it time out, while nobody is watching
**Where:** `pace/f1_gpu.sbatch` line 10; `score.py` line 117; design section 12.

There are four separate problems:

1. **Speed.** The design's rates are L40S rates, but the script accepts an A40. `notes/lexsem_design.md` (lines 344 and 369) records A40 runs at about twice the L40S time.
   - On an L40S, I project at most 1.28 h per two-model job by the gate's own formula. Per model that is about 20 s load, about 2 min tokenization, at most 34 min scoring, and the gate's 2 min allowance. The gate's threshold is 0.8 × 1.667 = 1.33 h, so there is almost no headroom.
   - If the smoke lands on an A40, the cost rule fails and the whole study ends.
   - If the smoke lands on an L40S and a main job on an A40, the gate passes and the main job times out.
2. **The one allowed retry can be refused.** `x1._run_meta` refuses to resume on a different GPU. I reproduced this: `resumed with a different gpu`. A retry that lands on the other card does nothing for a model that was already started.
3. **Constraint syntax.** The script uses `gpu-l40s|gpu-a40` without brackets. Every other multi-GPU script here uses brackets, for example `rq2_score.sbatch` lines 12–13: "brackets because ICE appends &cuda13 to the constraint".
4. **Numerics.** `notes/posttraining_results.md` line 101 records an A40 rescoring that moved a standardized full-score effect by 0.046. That is almost half of F1's 0.10 margin. X1 and X2 were L40S only, and F1 says it uses X2's stack.

**Fix:** set `#SBATCH --constraint=gpu-l40s`, drop "A40" from `score.py` line 117, set the main limit to 2:00:00 and `F1_JOB_LIMIT_H=2.0`. The worst case becomes 0.5 + 2 × 2.0 = 4.5 GPU-h, under the 5 GPU-h cap. Update section 12.

### B2. The tests pass with the confirmatory contrast, the manipulation check, the competence mapping and the sign-change direction all wrong
**Where:** `tests/test_f1c.py`, `planted_scores` (lines 48–74) and `SCENARIOS`.

I put four bugs into one copy of `analysis.py` and ran the whole file. The result was **19 passed, 2 skipped**. The bugs were:

1. The naming effect G is computed from the **skip** history instead of the examine history. The planted model gives both the same naming effect, so nothing notices. This also corrupts ΔN.
2. The manipulation check reads the B line in the take history alone (`B_line_take_dz`), without subtracting the examine history. The only scenario for "not perceived" sets the mention effect to zero as well, so a check that fires on mention alone still passes.
3. The competence mapping swaps the neutral line and the action-object line. Planted gate items ignore the line.
4. Sign changes "toward success" and "toward failure" are swapped. No test reads them.

By inspection, two more would pass. Yes/no and full score have the same planted distribution, so reading one for the other goes unnoticed. No test checks the Holm step or the per-model labels.

The production code is correct on all of these points, as I checked by reading. But these tests are what the design offers as its check, and they do not protect a later edit.

**Fix:**
- Add a deterministic unit test of `contrasts()` with a different hand-set number in each of the 15 cells, asserting every quantity.
- Plant a skip-history naming effect different from the examine one.
- Add a "not perceived" scenario that keeps mention at 0.5.
- Make gate items line-dependent: competent under neutral, degenerate under the other lines.
- Give yes/no and full score different planted effects.
- Assert the two sign-change directions on a hand-made case, and one Holm-adjusted label that differs from the unadjusted one.

## SHOULD-FIX

### S1. The 950-world build will probably stop short of 600
**Where:** `build.py` lines 312–314. At 362 worlds, 225 had built (62.2%), which projects to about 590 of 950. The script then exits with "only N worlds built". The statuses were 95 `fewer_than_two_unseen_objects`, 40 `no_decision_point` and 2 `no_object_two_rooms_away`, with no errors.
**Fix:** rerun with `--n-worlds 1100`. It resumes, and taking the first 600 in seed order is unaffected. Record the yield in section 11.

### S2. The "decision at start room" stratum is wrong
**Where:** `analysis.py` lines 454–455. It tests `decision_step == 0`, but `decision_step` is the index of the leaving action and counts containers opened first. World 5002 opens two containers in the start room and then leaves, so its value is 2. Of 225 built worlds, 79 are labelled "start room" although 201 truly decide there; **122 of the 146 in "decision_later" are misclassified**. This contradicts section 13.
**Fix:** use `not any(a.startswith("go ") for a in prefix_actions[:-1])` on the skip item, or store `decision_room_is_start` at build time. Only 24 of 225 worlds are truly "later", so expect about 64 of 600.

### S3. A crash in the smoke strands the chain instead of producing a failed gate
**Where:** design section 12, jobs 2–4. `f1_gpu.sbatch` exits 1 if any model fails, and the gate is `afterok` on the smoke. The gate then never runs, no `gate.json` is written, and its checks for "no run_meta", "missing records" and "tokenization gate failed" cannot be reached for that failure. The gate, the mains and the analysis then wait with unsatisfiable dependencies, using queue slots. `x2_runs.md` (2026-12-09) records this trap. The outcome is safe but silent.
**Fix:** make the gate `afterany` on the smoke, because the gate already fails closed. Keep the mains `afterok` on the gate, and submit the gate, mains and analysis with `--kill-on-invalid-dep=yes`. Cancelled mains then release the `afterany` analysis, which sees the failed gate and exits cleanly. Delete any old `gates/smoke_gate.json` at the start of gate mode.

### S4. One model's low yes-plus-no mass ends the whole study
**Where:** `gate.py` lines 70–74. The mass rule includes the new task-inference prompt, which no model has seen. For outcome yes/no, X2's medians were 0.997 or higher for all four models, so that part is safe. But if one model answers the task-inference prompt with something like "The…", all four models are blocked with no one to consult. Section 5 says models are dropped only by the competence gate, per readout, so this rule is harsher than the design's own logic.
**Fix:** decide before the freeze. I suggest a low task-inference mass be recorded and make that model's manipulation check read "not usable", without failing the gate. If the rule stays, say in section 12 that one model can stop all four.

### S5. The full-score readout has no negative control, but the report prints one
**Where:** `score.py` line 28; `analysis.py` line 443. Section 6 says the D-minus-C control runs "on the outcome readouts". The D and neutral lines are never scored in full on failure items. The report then says "not determined" for all three R1 controls, which reads as a failed control rather than one never run, and prints "nan to nan" for two neutral-line history effects.
**Fix:** label missing quantities "not scored on this readout" and correct section 6. Alternatively add `full_ld`, which costs 1,800 two-pass records (about 3.5 min) per model.

### S6. A model that was never scored disappears from the report
**Where:** `report.py` line 38; `analysis.py` lines 507–510. The "Who was read" table lists only models with files. I ran it with one of four models present, and the other three were not mentioned. The design promises that an incomplete model is reported.
**Fix:** loop over `models_expected`, printing "not scored" when absent and the missing-record count when incomplete.

### S7. The analysis does not check where its scores came from
**Where:** `analysis.py` lines 507–517. It checks the items SHA and item hashes only. I ran it on mock scores and it exited 0, with no "synthetic" flag in `metrics.json`. It also ignores the commit, model revision and GPU.
**Fix:** refuse `synthetic: true`. Require the commit to be the freeze commit or a notes-only descendant. Copy each model's revision, GPU, job IDs and package versions from `run_meta.json` into `metrics.json`.

### S8. The item hash does not cover F1's task lines
**Where:** `build.py` line 269. `wf.runs._item_hash` hashes `action`, `history_text`, `task_line`, `swapped_task_line` and `candidates`. F1 stores its lines in `task_lines`, so they are not hashed. I changed two of them and the hash did not move. The "saved scores belong to other items" check therefore cannot see a redrawn C or D. The items SHA-256 in `run_meta.json` still protects resume and analysis, so this is a lost second layer, not a live error.
**Fix:** also write X1-style fields in `common`: `task_line` as the X line, and `swapped_task_line` as a JSON string of all five lines. Alternatively document that only the file SHA protects the lines. This needs a rebuild or a deterministic rewrite, so do it before the freeze.

### S9. X2's environment activation was dropped
**Where:** both sbatch files call the `serve2` python directly. X2 sourced `_common.sh` and called `activate_serve`, which puts the pip-bundled CUDA libraries first on `LD_LIBRARY_PATH` because of a recorded "nvJitLink clash". With `--export=ALL`, a CUDA module loaded at submission could break `import torch`. The script's torch assertion would catch it, but the smoke's queue wait would be lost.
**Fix:** submit from a shell with no modules loaded and test `import torch` with that python on ICE first, or `unset LD_LIBRARY_PATH` in the script.

### S10. The note still has placeholders
`POWER_TABLE`, `BUILD_REPORT`, the response table and the tag date are unfilled. The author's partial power output gives the "naming, not coherence" reading only about **49%** power when it is true, because the two equivalence labels hold 62–66% of the time each. Section 10 should say this. The docstring of `f1_power.py` is also wrong: after mixing in the per-model component, the simulated between-model error correlation is 0.3 × (1 − rho), not 0.3.

## MINOR

- **M1. Cue check misses commas** (`analysis.py` lines 378–380). It looks for the object followed by a space or full stop, so "you see a lemon, a sock and a watch" does not count (worlds 5057 and 5065). The reported AUC is 0.987 where it should be 1.0, which understates the leak. Use a word-boundary pattern.
- **M2. Missing files and folders.** `build.py` never writes `items_f1.sha256`, which both scripts read and which must hold only the hash (`sha256sum` output would be refused). `logs/` must exist in the submission directory before `sbatch`. Add both to the run record.
- **M3. Invalid JSON.** `_strip` does not go into lists, so `metrics.json` contains literal `NaN` (60–380 occurrences in my runs). Handle lists.
- **M4. Wrong seed recorded.** `**x1.provenance()` adds `"seed": 20261205` (X1's) to F1's `metrics.json` and `run_meta.json`. `bootstrap_seed` is right. Override it.
- **M5. Misleading one-model values.** The between-model SD prints 0.00, and that model is reported as "dominant". Print "n/a (one model)".
- **M6. Build errors are permanent on resume.** A world with status `error:...` is never retried, so a transient failure would silently move the "first 600". None has occurred so far. Refuse to write the item file if an error world lies below the last kept seed, or retry errors. The raw file also records no code version.
- **M7. Sign-change shares count missing cells as "not positive"** (`analysis.py` lines 121–128). This affects only incomplete models, whose values still go into `per_model`.
- **M8. Retry and commits.** `_run_meta` refuses a resume at a different commit, so do not pull a notes commit into the ICE checkout between a main job and its retry.
- **M9. Wording.** "The same length" for examine and take holds in steps, not tokens, and take names B's receptacle twice more. The line contrasts are unaffected. The code comment at `build.py` line 221 says C and D are not in B's receptacle, but the code does not test this directly; it follows from the never-named rule.

## What I checked and found correct

**Items (225 real worlds).** The decision-point indexing has no off-by-one: facts and history are taken before action k, and the destination from the state after it. Removing the inserted lines from the examine and take histories reproduces the skip history exactly. Arrival text is identical. X, C and D are never named. B is named once in skip and three times in the others. Every success reply is "You take the X from the H." The examine reply is always one line naming B once. Twins and mention-matched failures are built on the skip history, and `check2` runs on all five items with the right meaning. Draws of B, C and D depend only on a per-world string seed and sorted pools, so worker order does not matter. Every stored hash matches.

**Prompts and scoring.** Exactly one whole task line is replaced, and the yes/no question is X2's. The task-inference prompt contains no task line before its question. All four models use the native system role, so `fold_system` is not involved. Arm names parse consistently in scoring, gate and analysis. Resume does not double count.

**Analysis.** G, N_T, ΔN and C use the right cells. The Holm families, margins, alphas, equivalence p-values and account table match sections 7 and 8, and the table's order matches the note. Bootstrap draws are aligned across models, with missing draws dropped from quantiles. Per-model Holm is right: raw p-values do not depend on the earlier adjustment. The competence mapping and pair order (failure, twin) match `x1.competence`. Completeness counts what `score.py` writes. The analysis and report did not crash with no scores, an empty model, a nearly empty model, a half-finished model, or no task-inference records.

**Gate and scripts.** Both scripts pass `bash -n`. By reading, the gate catches missing, duplicate, partial, non-finite and mock records, a wrong commit or items SHA, a missing or failed tokenization record, low mass and excess cost. Any exception exits non-zero, so `afterok` holds. Main jobs check pass, items SHA, commit and model list themselves. No value with a comma goes through `--export`.

## Verdict

**Ready after the listed fixes.** Fix B1 and B2, complete the build (S1), and settle S2–S8 and S10 before tagging, because several change frozen code or the item file. S9 is a pre-submission check. I found no error that would bias a confirmatory number, so a full second review is not needed. A short confirming look at the job-script change and the new `contrasts()` unit test is enough.

