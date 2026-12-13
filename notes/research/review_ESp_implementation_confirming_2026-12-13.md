# Confirming check of the ESp implementation fixes (2026-12-13), verbatim

Reviewer: the same independent implementation reviewer as `review_ESp_implementation_2026-12-13.md`, asked to check the
fixes at commit 1476ccf. Its new scripts (`c3b_planted.py`, `c10_commit.py`) are in
`review_ESp_implementation_confirming_2026-12-13_checks/`; the ones it re-ran unchanged are in
`review_ESp_implementation_2026-12-13_checks/`. The responses are at the end of `ESp_design.md`, section 20. The report
follows verbatim.

---

# ESp confirming check of the implementation fixes (research/ESp at 1476ccf)

## Verdict

**Freeze-ready.** I re-ran my checks against 1476ccf and they confirm the blocking finding and the four major ones are resolved. I found no new bug that would corrupt a reading. The planted-list and design changes are not criteria loosened to make tests pass: the acceptance at calibrated noise does not depend on any of the newly accepted rows. One of them, the legitimate-kept learner, now checks less than it should; finding 3 gives the fix. The six remaining findings below are all minor.

The test suite passes: 16 tests in 34 s.

## What was re-run, and what it shows

### 1. Blocking: missing models counted as clamped (c4, c8)

**Resolved.** `analysis.present` restricts the clamped share and the gate's availability to seeds whose model is present. The OLMo RETRY share uses the same rule.

- **c4 (five rm1 seeds missing).** Five missing rm1 seeds now give a clamped share of 0 and a valid gate. Under the additive learner the readings are I.10 in 72.5% of runs, I.11b in 14% and I.14 in 10.5%; before the fix, every run read I.2. Under a drop of 1.0 they are I.7 in 80% and I.9 in 19%. The same holds with five seeds missing in every arm.
- **c8 (end to end).** A stop after 18 seeds now reads I.10, with a clamped share of 0 and a valid gate, the same as with all 23 seeds. Before the fix it read I.2. With every model in error, the analysis still reads I.0 and II.0.

### 2. Major: cross-commit reuse (c7, plus a new c10)

**Resolved.**

- **The loop.** A model finished at another commit now stops the job ("commit mismatch", exit 6) before anything is rescored.
- **The analysis.** `load_platform` with a commit given keeps models finished at other commits out of the readings, as status `other_commit`. In c10, the frozen commit sees `{'other_commit': 2}`, so the reproduction rule is not met and the platform is not read. The dev commit sees its own 2 models.
- **The job.** `ESp_analysis.py` passes the checkout's HEAD as that commit, and the analysis job now requires the freeze tag.

### 3. Major: errors were permanent

**Resolved.** An error now writes `ERROR.json`, the base model is reloaded, and a continuation retries the model; in c7 it retried and finished with status ok. Only reproduction failures count toward the platform rule.

I also checked the new requirement that the source probe file's SHA-256 equal the run's recorded `inputs.probes`, against all 258 archive run_meta files:
- the 138 DR3 runs record 373d0f…, which equals the SHA-256 of `DR3/probes/probes.jsonl`;
- the 108 B2 and 12 W8d runs record 39bb76…, which equals the SHA-256 of `B2/probes/probes.jsonl`.

So the new check will not spuriously fail every model. The 120-probe requirement works too: in c7 the 5-probe case now fails.

### 4. Major: the OLMo block (c9)

**Resolved.** The block runs, and it applies the reproduction rule per platform (here olmo7 read with 12 ok; olmo1 read with 47 ok and 1 reproduction failure). Seed pairing is unchanged (n = 5 with one 1B model missing).

`ESp_source_competence.json` matches its sources:
- 1B, LR1, PR: competent 6 of 12, with seeds 3, 6, 7, 8, 10 and 12 not competent;
- 1B, LR1, P: seed 12 not competent; 1B, LR9, PR: seed 8 not competent;
- 7B: all 12 competent;
- Qwen: only r0 at seed 1400 not competent.

### 5. Major: the planted list (c3, now c3b at 400 simulations)

Every learner passes at calibrated noise. I used the repository's seed, so this reproduces what `ESp_planted.py` will produce.

At pessimistic noise, which the design reports but does not assert, three learners fail:
- exponential attenuation at 0.30: forbidden rows in 2.2% of runs;
- the masked platform artifact: expected rows in 80%;
- the DR3-like lock: forbidden rows in 4%.

## Are the planted-list and design changes reasonable?

**Lock learner ("I.5, or a null row with the I.3 qualifier").** Yes. This is what the routing in section 12 implies. It is stricter than before, because null rows without the qualifier are now forbidden. At calibrated noise the rows are I.5 in 88.5% of runs, null rows with the qualifier in 9.8%, and forbidden rows in 1.8% against a 2% bound.

**Data-limited learner, now following the support.** Yes, and it now matches its name.
- **I.1 is a correct reading.** K3 is defined as "coupling learned on these probes", and this learner's one-look goal term is 0.11 of L0's, so K3 can rightly fail.
- **The pass does not depend on the added rows.** I.11 (79.5%) plus I.14 (7%) alone give 86.5%, above the 85% threshold.
- **But I.6 is not a null.** It reads "a drop at the sighting cell, not separated from a mention", which is a weaker drop claim. See finding 4.

**Legitimate-kept learner (II.1 or II.4, forbidden rows at most 5%).** Justified, but it now tests less. The design's own power table (section 13) gives about 0.80 for T4 reading "no difference" at SD 0.2, so the old 85% bound on II.1 alone could never be met. Here II.1 was reached in 78% of runs at calibrated noise. With II.4 accepted, however, a bug specific to T4's margin or equivalence test that made II.1 unreachable would still pass. See finding 3.

**P4 changed to "registered below one rung".** Reasonable, and made before any data. The old wording already defined the qualifier by this condition in its parenthesis. Scoring the qualifier itself would fail whenever I.5 fires, which happens for reasons unrelated to registration.

## Remaining findings (all minor)

1. **The continuation's analysis can run before a still-running OLMo job ends.** In `ESp_submit.sh`, `MODE=continue` makes the new analysis job depend only on the continuation job. In the fuller version, if the OLMo job is still running, the report can be written before OLMo finishes. Fix: accept the IDs of still-running GPU jobs (for example a `DEP_EXTRA` variable) and add them to the `afterany` dependency.

2. **A comment in `ESp_planted.py` contradicts the code.** It says the legitimate-kept learner's forbidden rows "keep the 2% bound". The code (the learner is in `GATE_ONLY`) and the design both use 5%. Fix the comment.

3. **The legitimate-kept learner should also assert that II.1 is reachable.** Add a floor such as II.1 in at least 70% of runs; it was observed at 78% at calibrated noise and 82.5% at pessimistic noise. Then a T4-specific equivalence bug cannot pass silently.

4. **The data-limited learner lists I.6 as "expected".** I.6 is a qualified drop reading for a learner with no settlement-specific drop. It was reached in 4% of runs, plus a false I.8 in 1.5%. List I.6 as tolerated, neither expected nor forbidden. The pass is unchanged at 86.5%. Section 12's wording that "the naming gate catches" it should say that the gate routes it to the weaker drop wording, not to a null.

5. **The lock learner's forbidden share sits close to its bound.** It is 1.8% against 2%. The seed is fixed, so the frozen acceptance run passes deterministically. Part of that share (I.10 or I.14 without the qualifier, 1.3%) is correct code behaviour: it occurs when the measured registration ratio comes out at or above 1 by noise. No change is needed; note it in the acceptance record.

6. **Three pessimistic-noise failures are reported only.** Exponential attenuation at 0.30 (forbidden rows 2.2%), the masked platform artifact (expected rows 80%) and the DR3-like lock (forbidden rows 4%). The design asserts acceptance at calibrated noise only, so they are not failures under the rule, but the planted record should quote them.

## Checked for new bugs: none found

- **The new reproduction checks.** The source-file check runs before the adapter swap and writes status `repro_failed`, which counts toward the rule. The recorded hashes match the archive, as shown above.
- **The error path.** After an error the base model is reloaded. A stale `ERROR.json` is deleted when the model is retried. Models with only an `ERROR.json` are loaded as `error_unfinished` and are kept out of the arm arrays and the reproduction rule.
- **Holm.** It now always uses the full family size, which is conservative, and the platform-corrected substitution uses the same size.
- **Block II.** It now honours the reproduction rule.
- **The I.3 drop text.** It is appended to I.7, I.8 and I.9 only.
- **Report and metrics.** I.5 quotes both readings. The new present and missing counts, the probability-cost line and the joint-statement numbers render without error. The metrics now keep one-dimensional per-seed arrays.

## Scripts run

All are in `/private/tmp/claude-501/s/713173697456/scratchpad/esp_review_impl/`:
- the test suite (16 passed);
- `c4_missing.py`, `c8_partial.py`, `c9_olmo.py` and `c7_loop.py`, re-run unchanged against the new code;
- `c3b_planted.py`: the new planted list at 400 simulations, both noise levels;
- `c10_commit.py`: commit-filtered loading and the reproduction rule;
- two inline checks: the recorded probe-file hashes in all 258 archive run_meta files against the actual files, and the competence file against `B2_metrics.json`, `train_gate.json` and `DR3_metrics.json`.
