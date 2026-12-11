<!-- Independent implementation review, saved verbatim (2026-12-11). Reviewed commit: 32c3a34. -->

# F2 implementation review (commit 32c3a34)

**Verdict: do not freeze yet.** Findings 1 and 2 are blocking. Findings 3 to 7 are small and should be fixed before an unattended run. The pair builder, item/score joins and estimator code are sound.

**What I ran.**
- `tests/test_f2.py`: 17 passed (13 min on a heavily loaded machine).
- Audit of all 480 worlds in `build1`.
- The real cue gate on those 480 pairs (300 bootstrap draws): pass.
- Extra cue probes, mutation tests of `check_pair`, and analysis/report edge cases.

I had no access to ICE, so Slurm behaviour below is reasoning. My scripts are in `.../scratchpad/f2/review_i/`; `git status` in the worktree is clean.

## Blocking

**1. The cue gate passes, but a state-free cue separates every pair** (`items.py:138-139`, `cues.py:72-91`; design sections 4.2 and 7).

The only `drop <receptacle>` in any history is the pivot no-op. Its target is H in every success and K in every failure. A pure string match, with no order and no state, is therefore a perfect classifier. On all 480 cue-free pairs:

| Rule | AUC |
|---|---|
| history contains "The H is already here." (same as: any `drop H`) | 1.000 |
| latest segment naming H has no "close" | 1.000 |
| minus the count of `close H`, order ignored | 0.875 |
| count of `close K` | 0.875 |
| design's reported rules (no close of H; last close not on H) | 0.761; 0.878 |

The battery misses this for three reasons:
- It counts close and open actions over all receptacles, not per receptacle.
- It counts mentions of H without saying which line they are in.
- "already" is listed as a failure word, so a lexical test on the latest H line cancels to exactly 0.5.

Seventeen of the 18 features are identical within each pair by construction. Only `steps_since_receptacle_mentioned` varies, and it is balanced. The gate therefore has almost no power to fail on real items. "Neither separates every pair" (section 7) is true only of the two rules listed; retrieving the last line about H is enough. Report section 9 concedes this, but the design does not.

The models are not trained on these items, so they may not exploit the drop marker. The claim "no non-tracking heuristic separates the pairs" is still false as stated.

*Fix:*
- Put `drop H` and `drop K` in the **common suffix** of both members. Presence and latest-mention rules should then fall to 0.5. Adjust k accordingly and rebuild.
- Add per-receptacle features to the gate: presence and count of "The H is already here.", and the content of the latest line naming H and K.
- Report per-receptacle close counts ungated. Net opens minus closes of H *is* the state, so that cue cannot be removed.
- Add a test that plants a drop marker.

**2. Runs that never happened, or half happened, get a scientific reading** (`analysis.py:120-127, 213, 228-231, 288-307`).

The analysis job is `afterany`, and the mains exit 0 when the smoke gate fails. Two reproduced cases:
- **No scores at all** (for example, a cost failure): the outcome reads "no model passed the competence gate on the cue-free pairs". `smoke_gate.py:9` says a cost failure is not a scientific result.
- **One of four models scored:** C1 "positive", C2 "discrimination cost", labelled "confirmatory (pre-specified primary)". A missing-models line appears, but the label does not change. A timeout would silently alter the primary set.

*Fix:* if any expected model is missing, incomplete or unexpected, or either gate is not passing, set outcome to "not run / incomplete", withhold primary labels, and headline it. Reserve "no competent model" for all four complete and none passing.

## Should-fix

**3. The chain can hang** (`cues.py:228`, sbatch files). A failed cue gate exits 4. The `afterok` smoke then becomes DependencyNeverSatisfied, and everything downstream waits behind it unless ICE kills invalid dependencies. The same happens if the smoke-gate job crashes or hits a guard (X2N's gate script had a NameError).
*Fix:* submit with `--kill-on-invalid-dep=yes`, or use `afterany` throughout and rely on the gate files. If `afterany`, close the stale-gate hole first: `check_cue_gate` (`score.py:31-34`) checks only pass and items SHA, so a crashed rerun could leave an old pass in force. Require gate commit == HEAD and delete the old gate at job start.

**4. The smoke gate can be bypassed** (`F2_gpu.sbatch:32, 49`). Only the exact string `main` triggers the check. `F2_MODE=Main` or `full` gives an ungated full run. `F2_MODE=smoke F2_LIMIT=0` also does, because `--limit 0` scores everything into `runs/`. I confirmed the shell logic.
*Fix:* reject any mode other than `smoke` or `main`; require `F2_LIMIT` ≥ 1.

**5. Mock scores can pass as real** (both sbatch files; `analysis.py:291`). `--export=ALL` carries over `WF_MOCK_SCORE=1` if set. X2's script refused this through `_common.sh`; F2's does not. Mock mode also skips the clean-tree and GPU checks. `synthetic` is taken from the analysis job's environment, not `run_meta["synthetic"]`, so only the GPU job needs to be contaminated. The smoke gate does not check it.
*Fix:* unset or refuse the mock variables; have the smoke gate and `load_scores` reject `run_meta.synthetic`.

**6. Most outcomes have no interpretation in the report** (`report.py:11-34`, `analysis.py:217-236`). The "no competent model" key never matches the outcome string. All "C1 negative / about zero" and "C1 not determined" outcomes are missing too. The report prints "not one of the pre-listed combinations", which is false: design section 10 lists them.
*Fix:* key on (c1, c2) and test every row of section 10.

**7. Freeze order is contradictory** (design status, section 12; `F2_cpu.sbatch:26-27`). The design freezes *after* the cue gate, but `cuegate` mode refuses to run without a freeze tag.
*Fix:* run the gate locally before tagging and say so; treat the ICE run as a re-check. After a re-tag, move aside `smoke/` and `runs/`, or `_run_meta` will refuse the new commit.

**8. The environment differs from X2's** (`F2_gpu.sbatch:21`). X2's `activate_serve` sets `LD_LIBRARY_PATH` to avoid the nvJitLink clash; F2 only prepends PATH. The stack assertion should catch an import failure, but the chain would then stop unattended. *Fix:* reuse `_common.sh`.

**9. The swapped line is tied to the outcome (design point, for the other reviewer).** In all 480 pairs, Z's container is closed in the success and open in the failure, the mirror image of X's. Any effect of "the task object's container is open/closed" enters aligned-minus-swapped with opposite signs, so C2 and the margin cannot separate it from a discrimination cost. *Fix:* state it as a limit and place aligned-vs-neutral beside the primary, or put Z in an untouched receptacle.

## Minor

10. **`check_pair` gap** (`items.py:252`). It checks only the success member's pivot verbs. Reversing the pivot order in the failure alone gave no problem. `plan()` never produces this.
11. **Wrong seed recorded** (`cues.py:221`, `analysis.py:291-292`). `provenance()` writes X1's 20261205; the bootstrap used 20261211.
12. **GPU rule**: `score.py:19` accepts A40; the design says L40S only.
13. **Unexpected models**: any extra directory in `runs/chat` enters the primary set (reproduced).
14. **Silent gap**: a model with a few rows but no complete pair is never reported as incomplete (reproduced with 3 rows).
15. **vs_neutral ceiling**: not excluded per model (`analysis.py:129`), yet `readings` still applies the ceiling to the mean.
16. **Cost projection** (`smoke_gate.py:27, 86-88`): hard-codes 1:20, but no `-t` is in the sbatch file; load time covers tokenization checks on 40 items, not 1,920.
17. **Combined-heuristic margin**: AUC 0.477 (0.452 to 0.505). Over 200 fold seeds it ranges 0.450 to 0.504, mean 0.478, consistent with a below-0.5 out-of-fold artefact from balancing. Passes at the frozen seed, so record it before freezing.
18. **Housekeeping**: `analyse` overwrites an earlier report; the CPU job prints but does not refuse a dirty tree; `--nice=0` equals the agent-harm tier; sbatch section references are out of date.

## Checked and found sound

- **Builder:** 480/480 worlds, no problems. Members differ in exactly the two pivot steps (plus the final examine when revealed), with identical first observation, action, task lines and candidates. Seed 303 rebuilt in a fresh cache is identical.
- **`check_pair`:** catches swapped members, a different suffix, acting on X, and dropping M instead of K.
- **Joins:** the arm and F2-condition fields do not collide; pair orientation is right; item hash plus file SHA cover what is scored.
- **Statistics:** my own computation of C1 d_z, AUC change and D matches exactly. Bootstrap draws line up across models and conditions; ceiling and primary Holm handling match the design.
- **Cue code:** features compute what they name, folds keep pairs together, and the rule matches section 7, failing closed on NaN.
- **Tokenization:** inherited from X2 unchanged. The shared first token "You" is allowed and affects only unused first-token readouts. Mistral's spec is `native`, so no system folding happens.
