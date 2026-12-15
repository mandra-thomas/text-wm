# IV2 deviation r3: confirming review (single-sequence edits)

*Saved verbatim from a fresh independent reviewer's report (2026-12-15), reviewing commit b41748a against 2766c4c.
Responses: section 13 (r3) of `interp_v2_design.md`.*

**Verdict: ready.** The four findings below are all minor and can go in with the r3 smoke commit. None of them blocks the smoke or the main run.

## Answers to the six questions

**(1) Is the diagnosis supported?** Yes. In `smoke()` the r2 batch had three rows: clean, clean, and a self-patch. The two clean rows read exactly alike (`rows_identical` 0.0). The clean row of that batch differed from an unbatched capture by 0.53 and 0.94 nats (`batched_vs_single`). That pattern means the computation is deterministic for a fixed configuration but depends on it. The self-patch check (0.17 and 0.16 nats) compares two rows of the same hooked 3-row batch. They differ only because row 2's "own" residual came from a batch-1 pass, which isolates batch size as the cause. A uniform hook fault would have hit rows 0 and 2 equally. All rows in a pass have the same length, so padding cannot be the cause. One caveat is in finding 1. I also reread `HookSet.edit`, `_apply` and `_replace`. A `put` stores and writes back the float32 copy of a bf16 value, so the round trip is exact.

**(2) Does the fix reach everywhere it matters?** Yes. Every forward pass in IV2 now goes through `EN.capture` or `EN.edited`, both at batch size 1 with no padding. I grepped for other forward calls and for leftover `chunk` references and found none. Each stage is covered:
- **Stage 1 localization:** the sources come from `capture`, and every patched row is a single pass.
- **Stage 2 pairs:** the `keep` source is captured on row 0, which is clean and single, and then used by the `full` and `proj:` rows. Clean, ablation, steering and injection rows are all single passes.
- **Controls:** the `ctrl`, `ctrl_fca` and `ctrl_fc` jobs are all single passes.
- **Smoke checks:** single passes as well.

Stage 2 is now on the stage-0 numerical path. Both use `_last_hidden` on `[ids]`. A clean row registers no hook, and the `keep` read hook returns `h` unchanged. The ablation means come from stage-0 captures, which were already single passes.

**(3) Does the new test separate the two engines?** Yes. I ran only that test, with `-k`, on `git archive` copies in a scratch directory. With the r3 engine it passes (1 passed). With the r2 `engine.py` swapped in, it fails at the first assertion: `0.3237 == 0.0`. See finding 3 for the second assertion.

**(4) Was any tolerance, estimand, gate or prediction changed?** No. In `frozen.json` only the `engine_py_sha256` and `stages_py_sha256` hashes change, and `predictions_sha256` is unchanged. The diff does not touch `plan.py`, `analysis.py` or `directions.py`. The pass rules in `stages.py` (lines 971–975: 0.02 for the exact checks, 0.5 for batched against single, 0.5 for answer mass) are outside the diff. The row counts are the same.

**(5) Is the cost re-estimate reasonable?** Yes. Using the r2 single-pass timings in the note (0.062 s per LS row, 0.088 s per SB row), stage 2 comes to about 0.60 h for LS (63 × 557 rows) plus 1.06 h for SB (1,200 × 36 rows), roughly 1.66 h. That matches the table's 1.65. The localization row is stale (finding 2), but the 3.3 total is right once it is corrected. The upper estimate is 1.5 × 3.3 ≈ 4.9 h. The suggested limit is 1.5 × 4.9 ≈ 7.4 h, so the 8 h default is adequate, and `project_cost` recomputes it from the r3 smoke anyway.

**(6) Anything else?** Nothing I found would make the next smoke fail for a reason other than a real fault, and nothing would bias the main run.

## Findings

1. **(minor) The r2 batched-against-single number confounds two causes, so the r3 smoke's self-patch check is the real test of the diagnosis.** In r2, row 2's `put` registered a layer-16 edit hook on the whole 3-row batch. So the 0.53/0.94 compares "batch of 3 with an edit hook" against "batch of 1 without one". In r3, `self_patch` compares a single pass with no hook against a single pass carrying an identity edit hook. That directly tests the hook path. **Fix:** add one sentence to section 13 r3: "If the r3 smoke's self-patch exceeds 0.02, the diagnosis is wrong; stop and investigate the edit hook."

2. **(minor) Some text no longer describes the code.**
   - Design-note line 206 still says "makes two batched passes, one per prompt". The very next sentence says every row is its own pass.
   - The localization row of the cost table still reads 0.36 h. At single-pass rates it is about 0.47 h: 13,920 LS rows × 0.062 s plus 9,280 SB rows × 0.088 s. The stated total of 3.3 h only adds up with 0.47.
   - In the smoke, `batched_vs_single_abs` now compares a single unhooked edited pass with a plain capture, which is the same computation as `capture_vs_plain`, so the check is vacuous. `rows_identical` now tests determinism across separate passes rather than within a batch.

   **Fix:** reword line 206, update the localization row, and note in the smoke description (around lines 515–518) what these two checks now measure. No rule change is needed.

3. **(minor) Under r2 the test never reaches its self-patch assertion.** It stops at the first assertion (0.32), so the note's r2 self-patch figure of 3.5e-4 is not shown by the test as written. **Fix (optional):** compute all three differences first, then assert them, or note that the 3.5e-4 came from a separate run.

4. **(minor, operational) The time limit is tight against the deadline.** Both jobs carry `--deadline=2026-12-16T21:00`. With an 8 h GPU job plus a 2 h `afterok` analysis job, the GPU job has to start by about 11:00 on 12-16, or Slurm will not schedule the analysis in time. **Fix:** set `IV2_TIME` to the r3 smoke's `suggested_time_limit_h` (about 7.4 h) and submit promptly.

**Observation (no action for this fix).** A batch-size difference moving the readout by 0.5–0.9 nats shows how large configuration-dependent bf16 noise is on this hardware. The aligned and swapped prompts in 307 pairs differ in length, so comparisons between them carry this kind of noise. That adds variance, not bias, and stage 0 always had it. Comparisons within one prompt (clean against edited rows, placebos, controls) now run on identical kernels, which is what the estimands need.

## What I checked

- Read the full diff `2766c4c..b41748a`, all of `engine.py`, `HookSet` in `wf/interp/hooks.py`, and in `stages.py`: `stage_loc`, `run_s2_job`, `proj_ops`, `sub_ops`, `smoke`, `project_cost` and the pass rules.
- Grepped for other forward passes and for `chunk` in the IV2 code, the submit script and the tests.
- Checked the cost arithmetic against the plan's counts.
- Ran `test_edits_are_single_sequences_so_batch_numerics_cannot_enter` alone, under r3 (passes) and under r2's engine (fails at 0.3237).
