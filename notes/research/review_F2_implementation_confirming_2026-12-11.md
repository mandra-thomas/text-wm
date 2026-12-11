<!-- Saved verbatim (2026-12-11). Reviewed commit: 4e24c03. -->

# F2 confirming implementation check

(Same report I sent by SendMessage to ac081e6ec1dff2739; repeated here because the harness requires a handback.)

**Which commit.** You asked about 53dce43, but the branch moved to 4e24c03 while I was reviewing. This verdict is for **4e24c03**. The worktree is clean and I edited nothing in it.

**Verdict: no blocking code bug. Ready to freeze once finding 1 is filled in.** Findings 2 to 4 are cheap and worth doing before the tag. The rest are minor.

**What I ran:**
- an audit of all 1,920 trial items;
- `analysis.main` and the report on 13 run states, with planted scores;
- `F2_submit.sh` with a stub `sbatch`;
- the CPU and GPU scripts in a scratch clone with a test tag.

**Not run:** the test suite (as asked), the cue gate on the new items, a GPU scoring run, and anything on ICE. I have not tested real Slurm dependency behaviour.

## Findings

**1. Must fix before the freeze: the precision section is blank.** Design line 371 still reads `@@PRECISION@@`, and `F2_power_sim.json` is not in `notes/research/`. The section must use the restored C2 rule; numbers from the excess-AUC version do not apply.

**2. Should-fix: the builder can silently reuse items from another commit** (`items.py` main; `F2_build.sbatch`). It skips any seed already in `f2_raw.jsonl` and never checks which commit wrote it. The build script does not require the tag either. If `F2/items/` holds an earlier build, the "rebuild at the freeze commit" does nothing, yet the report records the new commit. I read this from the code and did not reproduce it.
*Fix:* build into an empty folder, or store the commit per record and refuse a mismatch. Check that the SHA-256 equals the trial build's (`791ec828...`) if no builder logic changed.

**3. Should-fix: `pace.env` can override the Python environment** (`F2_gpu.sbatch:23-25`, `F2_cpu.sbatch:19-21`). `SERVE_ENV` is set *before* sourcing `_common.sh`, which loads `pace/pace.env` if present; the example file sets `SERVE_ENV`. X2 sets it afterwards. With such a file in my clone, the CPU job died with exit code 1. The file is untracked, so a fresh checkout is safe.
*Fix:* set `SERVE_ENV` after the `source` line.

**4. Should-fix (wording): the new limit on scale compression is too strong** (report section 9, design section 6). "The AUC change does not" move is true only without noise. In a stand-alone simulation (one model, 480 pairs), compressing the aligned line to 0.8x with noise on both lines gave "cost" under X1's rule in 2 of 20 runs, because the same noise matters more on a smaller scale. I have not shown this in the pooled, Holm-adjusted reading.
*Fix:* say "a pure compression leaves the AUC unchanged; with noise it can lower it slightly".

**Minor**

5. **Incomplete runs still print primary statistics.** Labels are gone, but section 4 still lists Holm p-values (for example `c2_cost 0.000`) and could print the bold "AUC falls without failures moving more" line. Suppress both.
6. **A model with no usable scores reads "None (AUC below 0.70)"** (`report._why`: a missing AUC is treated as 0). Print "no scores".
7. **Failed smoke gate still starts two GPU jobs.** The gate job exits 0, so both mains get an L40S and then stop. Exiting non-zero when the gate fails would cancel them, and the analysis should still run (`afterany`).
8. **`F2_submit.sh` has no guard against a second run.** Two chains would write the same score files. Refuse if F2 jobs are queued, or if `gates/` or `runs/` is non-empty without an explicit resume flag. The one allowed retry should resubmit only the failed stage onward.
9. **Retag instructions conflict.** The response to my finding 7 says to move `smoke/` and `runs/` aside if the tag moves. For an analysis-only fix that would discard the scores the new commit rule preserves. Limit it to scoring or item changes.
10. **Wall-time check is not tied to the submission.** `--main-wall-h 1.33333` is compared with the same constant; the real `--time` is in `F2_submit.sh`. They agree today.

## My original findings

| # | Status | Evidence |
|---|---|---|
| 1 state-free cue | Resolved | Suffix no-ops name both containers in both members; retrieval and count rules are now reported, and design section 1 limits the claim |
| 2 readings from incomplete runs | Resolved | No scores, one of four, three rows, failed cue or cost gate, stale gate and mixed commits all give "incomplete run" with no label left |
| 3 chain hangs | Resolved in code | `--kill-on-invalid-dep` on all six jobs; gates are deleted and tied to the commit |
| 4 gate bypass | Resolved | `Main` and `F2_LIMIT=0` refused; a main run without a passing gate does no work; the scorer's own check read in code |
| 5 mock scores | Resolved | Mock variable refused; smoke gate and analysis check `run_meta` |
| 6 missing interpretations | Resolved | Keyed per label; every label the code can produce has an entry |
| 7 freeze order | Resolved | But see finding 9 above |
| 8 environment | Mostly | See finding 3 above |
| 9 swapped line | Resolved | M's state is identical in both members in every pair |
| 10, 11, 12, 15, 18 | Resolved | Read in code |
| 13, 14 extra or partial models | Resolved | Both reproduced: extra ignored, partial makes the run incomplete |
| 16 cost projection | Accepted | See finding 10 above; X2's loads were 11 to 22 s, so 20 minutes for the smoke looks enough |
| 17 combined heuristic | Resolved by design | Your recorded value is 0.500; I did not rerun it |

## Points you asked about

- **Excess AUC:** you were right to demote it. Independently, at 53dce43, `al = 0.8*sw + 0.5` left the AUC identical (0.829 and 0.829) but read "discrimination cost" (excess -0.043, D +1.34); `1.2*sw + 0.5` read "favours successes". Noise on both lines biased it upward (+0.019 at SD 0.6). At 4e24c03 no label uses it.
- **Submit chain:** dependencies are as designed (cuegate, then `afterok` smoke, `afterany` smokegate, `afterok` both mains, `afterany` analysis). Modes, model lists and limits reach each job intact, with no comma problem.
- **Sourcing `_common.sh`:** works from `F2/code`, apart from finding 3.
- **Gate commits:** an analysis-only retag stays complete; stale gates and mixed scoring commits are caught.
- **Items:** 960 of 960 pairs pass my own audit. Hashes and ids are valid, 24 cells have 20 pairs each, and the deciding close is 4 to 10 steps back.
