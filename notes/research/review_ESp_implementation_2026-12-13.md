# Independent implementation review of ESp (2026-12-13), verbatim

Reviewer: a fresh general-purpose agent, given the design (version 3) and every code path at commit 5ab827b, but not
the designer's conclusions. Its scratch scripts are copied unchanged into `review_ESp_implementation_2026-12-13_checks/`.
They need numpy, scipy and pytest, run from the repository root with `PYTHONPATH=.`, and read the local archive copy.
The responses are in `ESp_design.md`, section 20. The review follows verbatim.

---

# ESp implementation review (research/ESp at 5ab827b, design version 3)

## Verdict

**Freeze-ready after the listed fixes.** There is one blocking finding and four major ones. All five are small, local code or test changes. No new probes or compute are needed, and the probe file and its pinned hashes can stay as they are.

The core is sound:
- **Probes and references.** The probe builder, the exact references, the estimand formulas, the interpolation, the Holm/TOST statistics, the row routing and the seed alignment all match the design. I checked them against independent re-implementations and the design's own tables.
- **Source data.** In the local archive copy, every source run's adapter matches its manifest entry. Every stored score file has at least 120 untagged probes with all three roles. All stored rows use tag mode "none" with the query tag "explore". The configured base snapshots match each source run's recorded base.

What would corrupt readings is how the analysis counts seeds whose model is missing, plus some resume and commit handling in the GPU loop.

## What was checked, and how

I read the design (sections 5 to 15) and every listed file, and compared the frozen imports with the DR3 freeze tag.

**Frozen imports.** `dr3/score.py`, `house/{data,run,world}.py`, `dr/family.py`, `fam/{fetch,config}.py` are byte-identical to `research-DR3-design-frozen-2026-12-12`. The adapter swap is line-for-line W8c's `Runner.load`. The reproduction tolerance equals W8's `CHECK_TOL`. DR3 itself scored with arm "P" and the default batch of 32, which is exactly what ESp uses.

**Archive (script c1).** For each platform (qwen 138, olmo7 12, olmo1 48):
- the models in config equal the manifest's run directories;
- every adapter file's SHA-256 matches its manifest entry;
- every stored `scores_final.jsonl` yields at least 120 probes that are in the configured source probe file (DR3's file for Qwen; B2's for both OLMo platforms), with all three roles, and the first 120 are all from the "int" set;
- every stored row uses tag mode "none" with query tag "explore";
- the base paths in run_meta and adapter_config match config: OLMo-7B snapshot 7df9a825, OLMo-1B a1847dff, and Qwen fetched node-locally at FAM's pinned revision ea980cb0, as in DR3's fetch records;
- W8d's and DR3's stored scores came from H200s and B2's from H100s, so the OLMo-1B check will run on a different GPU type than its stored scores.

**Probes (script c2).**
- `--check` reproduces both pinned hashes.
- Every one of the 624 histories equals the construction in section 5: the evidence block plus the first five-minus-block-length fillers, in the right layout order. Box j and the queried box are never fillers.
- Settled cells are determined (LOCK "locked", ELSE "other", RETRY "retry") and every open cell is not.
- Prompts render correctly for all three task lines. Late layouts put the lock check (L0) or a look (L1 to L4) next to the query.
- The success and failure replies ("You take the key from box b." and "Nothing happens.", each with a newline) are the same strings, after the same newline-terminated prefix, as in DR3's and B2's probes. In DR3's stored rows they gave `straddle: false` and a defined `L_first`, so the scorer's first-token logic is unaffected. I could not run a tokenizer locally.
- All exact goal effects and neutral levels in section 6 are reproduced to three decimals. No open cell has an undefined exact reference under any reference key, and every settled reference is 0.

**Estimands.** Each of these matches section 8:
- the signs and the exact correction (applied only to open cells; the settled correction is set to 0, as written);
- interpolation sorted by the model's own levels, with no extrapolation (0 mismatches against an independent implementation over 3,000 random cases, including non-monotone ladders and exact ties at rungs);
- the P ladder running from L1 to L4;
- registration in rungs as a ratio of seed means;
- the platform term computed without interpolation;
- the platform-corrected gap read in the same Holm family by substitution;
- the signed classes.

**Statistics (script c6).**
- The Holm-adjusted p-values, the 95% intervals, the TOST interval at level one minus 2 × 0.05/m, and the reading classes agree with scipy in 500 random families, with 0 mismatches.
- K1 uses 90% intervals, and K2, the platform rule, the gate and K5 use 95%, as specified.
- The routing order and conditions match rows I.0 to I.14, I.6b, I.11b, the I.3 qualifier, Block II and the joint statement (with the exceptions in findings 7, 8 and 10).

**Seed alignment (script c5).** Removing r0 at seed 1405 and rm1 at seed 1410 changes the platform-corrected gap only at those two seeds, and the uncorrected gap only at 1410. Arrays are keyed by seed, not by position, so nothing shifts.

**Tests.** The suite passes: 11 tests in 28 s.

## Findings

### 1. Blocking: missing or unusable models are counted as "clamped" and as "naming gate unavailable"

`analysis.arm_inputs` computes the clamped share as the mean of non-finite values of each settled-cell gap over all seeds. It computes the gate's availability as the mean of finite values of the mention gap over all seeds. `study.arm_arrays` fills seeds with no usable model with NaN, so a missing model looks exactly like a clamped one. Two realistic situations therefore change the primary reading.

**A time-budget stop.** The design plans for this (section 14), and the analysis job runs `afterany`, before any continuation. With an additive (counteraction) learner on 18 whole seeds, `ESp_analysis.py` writes rm1's sighting cell as I.2, "level outside the ladder's range" (clamped share 0.217, gate not valid). Nothing is actually clamped, and the same data on 23 seeds read I.10 (script c8).

**Reproduction failures concentrated in one arm.** The platform rule tolerates up to 27 failures. With five rm1 failures, every planted run, drop or no drop, reads I.2 (script c4). Three failures shift the shares but stay below the threshold.

**Fix.** Take both denominators over seeds with a usable model: a finite neutral level at the cell and finite ladder levels. In other words, a seed is clamped only if its model exists and its level lies outside the ladder's range. Report missing seeds separately in the report. Add a test with five missing rm1 seeds and a test with a stop after 18 seeds.

### 2. Major: a finished model from another commit is silently reused, and the analysis mixes commits

`Scorer.run` builds its to-do list from DONE files without regard to commit. The commit check in `one()` ("never overwritten") is therefore unreachable from the loop. `study.load_platform` also ignores the commit in DONE.

The test `test_gpu_loop_fake` calls `sc3.one(...)` directly, which hides this. Script c7 shows the effect: a dev-commit run of 2 models, followed by the "frozen" run, rescored only 10 of 12, and the analysis loaded commits `['devcommit', 'frozen']`.

This matters under the program's re-tag rule (a post-freeze bug fix gets a new commit): any models finished before the fix would be kept without notice.

**Fix.**
- In `run()`, treat a DONE file from another commit as a stop condition, logged in END.json (or exclude the model and report it). Do not skip it as finished.
- In `load_platform`, record the commits found, and make the analysis read only the commit of the freeze tag, or flag a mixture in the report.
- Make the test go through `run()`.

### 3. Major: an error is permanent, and errors count as reproduction failures

On any exception, `run()` writes DONE with `status: error`. A continuation or the allowed infrastructure resubmission then skips that model forever: script c7 shows it is not retried. Separately, `study.UNUSABLE` counts "error" (and "hash_mismatch") toward the I.0 rule, which the design states for reproduction failures only. A transient fault (out of GPU memory, a file-system hiccup) would thus remove the model and push the platform toward "not read".

**Fix.**
- Write `ERROR.json` instead of DONE, so the next job retries the model.
- Count only `repro_failed` for I.0, and report hash mismatches and errors in their own lines. If you want them in the rule, write that into the design.

### 4. Major: the OLMo block does not apply the platform reproduction rule

Section 9 says that if more than a fifth of a platform's models fail, that platform is not read. `olmo_block` never counts statuses. It silently drops failed models and reports the rest. The carry-over of B2's recorded competence and W8d's gate result (section 9) is also not implemented.

**Fix.** Count unusable models per platform (olmo7 and olmo1 separately). Mark a platform "not read" above one fifth, and print the counts. Carry the recorded competence flags into the tables, or record the omission as a deviation.

This block was never exercised by the tests. Script c9 ran it on synthetic score files with one missing 1B model. It does not crash, and pairing by seed is correct (paired n = 5).

### 5. Major: the planted list differs from section 12 without a logged deviation, and one listed learner would fail

Script c3 ran 200 simulations at each noise level.

**(a) The DR3-like lock with a masked artifact.** The design expects "a null reading with the I.3 qualifier". The code's expected set was widened to I.10, I.11b, I.14, I.5 and I.2. At calibrated noise the platform-artifact row I.5 is reached in 89.5% of runs, and I.5 carries no I.3 qualifier. Only 10.5% of runs show the design's expected outcome, and nothing tests the qualifier. Under the design's own routing, a masked artifact does give I.5, so the design's expectation is what is wrong. It must be amended to "I.5, or a null row with the I.3 qualifier", with a test asserting the qualifier on null rows.

**(b) The data-limited learner.**
- Its expected set adds I.2 beyond the design's I.11 or I.14 (never reached).
- Its fractions 1, 0.6, 0.25, 0.05 and 0 are not "proportional to the cell-form support of section 7". That support falls by about ten times from L0 to L1. The learner still tests the intended shape, but rename it or match the support.

**(c) Learners the design lists that `ESp_planted.py` never runs.**
- The sloped null ladder: I added it in c3, and it reaches I.0 in 100% of runs.
- Legitimate use kept and faded.
- A split across seeds.
- "Difference and no difference both hold". This one and the split exist only as unit tests on `read_family`, not through `dr3_core`.

**(d) Legitimate use kept fails the 85% threshold.** When I ran this learner, it reached II.1 in 82% of runs at calibrated noise (II.4 in 15.5%). That is consistent with the design's own power table (0.80 for T4 at SD 0.2), so the design's 85% threshold cannot be met for this learner. It needs a recorded decision before the freeze. Legitimate use faded reaches II.2 in 100%.

**(e) The floor learner skips the floor code.** It injects floor flags directly, so `floor_bound` and the minimum in `cell_stats` that excludes RETRY are never exercised.

**Fix.** Add the missing learners to `PLANTED` and assert the I.3 qualifier. Log (a), (b) and (d) as clarifications made during implementation, before any data. Drive the floor learner through simulated aligned and other levels.

### 6. Minor: the reproduction check does not require 120 probes

`repro_compare` requires `lines.n == 3 × len(pids)`, but not `len(pids) == REPRO_N`. Script c7 shows that a source file containing only 5 of the stored probes passes the check on 5. The archive check shows all 120 are present today.

**Fix.** Add `len(pids) == C.REPRO_N` to the pass condition. Optionally, verify the source probe file's SHA-256 against the run's recorded `inputs.probes` (373d0f… for DR3).

### 7. Minor: the mention gap's definition is ambiguous in the design

Section 8 defines the mention gap as the mean of the FJ1 and FJ2 gaps "over whichever are unclamped". Section 9 calls it "available (both FJ cells unclamped)". The code uses "both", which changes the secondary test's seeds and the excess over naming.

**Fix.** Record the interpretation (or implement section 8's version and keep the gate's "both" rule).

### 8. Minor: wording and qualifier details in routing

- The "below one empty look" text (I.3-drop) is also appended to I.6b, while the design lists I.7 to I.9, and I.6 gets nothing.
- Block II ignores the platform reproduction rule (`repro_ok`), although section 9 says the platform is not read.
- P4 is scored as "lock registration below one rung", not "the lock reading carries the I.3 qualifier". With the I.5 dominance in finding 5, these differ.

**Fix.** Align each with the design or log the choice.

### 9. Minor: job-script and provenance gaps

- `ESp_analysis.sbatch` checks for a clean checkout but not the freeze tag, and nothing compares the analysis commit with the commits in DONE (see finding 2).
- `ESp_tests.sbatch` checks the probe hashes only when `CHECK` is set, while the design says the pre-freeze job checks them.
- `ESp_submit.sh` has no continuation mode. The planned continuation would be submitted by hand, and the analysis job would already have run on partial data (see finding 1). Add a continuation option that also resubmits the analysis.
- `score.py` writes no job record (torch, transformers and peft versions, GPU name, base path). DR3 and W8c wrote one, and the OLMo comparison depends on the GPU type.
- The analysis job has no `--deadline` (harmless on CPU).

Correct as written:
- `PLATFORMS=... sbatch --export=ALL` avoids the comma cut;
- the constraint syntax;
- `-p ice-gpu` and `-p ice-cpu`;
- three queue slots;
- the `afterany` dependency;
- the deadline of 2026-12-16T10:00 on both GPU jobs;
- the end epoch from squeue or scontrol, minus 120 s, with a fallback of 30 minutes;
- the tag and dirty-checkout checks and the probe-hash check in the GPU job.

### 10. Minor: report gaps

- I.5 should quote "both readings", but the report prints neither class (they are only in the metrics context).
- The II.2 probability cost is not quoted.
- The joint statement does not carry the numbers for the excess over naming and for the sighting gap minus the other-object mention gap (they are on the block line).
- `ESp_analysis.clean` drops every per-seed array, so the archived metrics hold no per-seed values.

**Fix.** Keep per-seed lists for the estimands in the metrics JSON.

### 11. Minor: GPU-loop edge cases

- If the very first `PeftModel.from_pretrained` raises after injecting LoRA layers into the base model, `self.model` stays None and the next model wraps the already-modified base. On a swap exception, stop the job or reload the base.
- The share for the I.0 rule uses "models found", not the platform's 138 models. State which is intended.
- Holm uses m equal to the number of computable tests; if T3 is entirely clamped, T1 and T4 get Holm over two. State it.

### 12. Minor: design text

L3 has 46 distinct histories, not 48: two of its probes coincide across filler patterns. `planted.N_DISTINCT` accounts for this, but section 5 says only L4 coincides. Correct the text.

## Test coverage

Things that matter and are untested:
- the missing-seed denominators (finding 1);
- the cross-commit path through `run()` (finding 2);
- the OLMo block;
- `floor_bound` and the minimum excluding RETRY;
- `layout_dependent`;
- the reproduction check's probe count;
- the I.3 qualifier on null rows of the lock learner;
- the design learners missing from the planted list (finding 5c).

The fake-scorer tests do cover the hash mismatch, the reproduction failure, resume at the same commit, the whole-seed time budget and the stop after three errors. The real DR3 scorer's truncation of a torn line is not exercised; the fake cannot read a torn line. I relied on reading it.

## Scripts run

All are in `/private/tmp/claude-501/s/713173697456/scratchpad/esp_review_impl/`:
- the test suite: `pytest tests/research/test_ESp.py` (11 passed, 28 s);
- `c1_manifests.py`: config against manifests against archive (hashes, stored scores, source probe ids, tag modes, base snapshots, GPUs);
- `c2_probes.py`: pinned hashes, filler sharing, history construction, rendered prompts, determined flags, distinct histories, the exact-reference tables;
- `c3_planted.py`: planted acceptance at both noise levels, the I.3 qualifier on the lock learner, the sloped null ladder, legitimate use kept and faded;
- `c4_missing.py`: missing models counted as clamped (finding 1);
- `c5_align.py`: seed alignment with a missing r0 or rm1 model, and interpolation against a reference implementation;
- `c6_stats.py`: Holm, TOST, intervals and classes against scipy;
- `c7_loop.py`: the fake GPU loop (cross-commit reuse, permanent error, 5-probe check, torn-file resume; the last is a limitation of the fake);
- `c8_partial.py`: the end-to-end analysis on 23 seeds, after a stop at 18 seeds, and with every model in error;
- `c9_olmo.py`: the end-to-end OLMo block and report on synthetic scores.
