# Confirming review of DR, 2026-12-12

The same reviewer as `review_DR_method_code_2026-12-12.md`, asked to check findings 1 to 8 only, on commit ee553ae (HEAD
f1f9389 added only `DR_runs.md`). Saved verbatim below. Responses are in `DR_design.md`, section 14.

---

## Confirming review of DR findings 1 to 8 (fixes at ee553ae; HEAD f1f9389 adds only `DR_runs.md`)

Fixes 2 to 8 are adequate. Fix 1 adds the right second reference, but **the two new decision rules it introduces both give wrong labels in scenarios I planted**. There is also one new problem in the provenance check.

**What I ran (CPU only):**
- The test suite: 35 passed, 1 skipped (it needs torch).
- Planted per-seed values, 30 seeds, passed through the real `secondary_readings` for the two new rules.
- A read of every changed function and job script.

### Findings 1 to 8

1. **Partly adequate.**
   - **Done:** the text corrections, the "second channel" with its tested odds factors, and the goal-take-only reference (excess exactly $\pm\beta$ on every unsettled probe).
   - **Not done:** the two new rules that decide between accounts are wrong. See new findings N1 and N2.
2. **Adequate.** The wording now says "specific to the OLMo setup", and the T3 readings and accounts are printed side by side. Leaving out W6's word rendering is reasonably justified and listed as a limit.
3. **Adequate.**
   - The labels are relabelled correctly.
   - The within-arm exposure ratios come from `DR_datastats.json`.
   - The slopes per unit of log exposure ratio are reported, and T5 is named as the exposure-robust test.
   - Two small gaps remain; see N5.
4. **Adequate.**
   - "Incomplete" now writes only a `.incomplete` file and exits with code 2. Both job scripts then end as failed.
   - The analysis treats only status "competence failed" as a stopped study.
   - The test covers both paths. I checked the `[[ ... ]] && {…; exit 1;}` construct under `set -e` and it is safe.
   - A W6-side gap remains; see N4.
5. **Adequate.**
   - Decisions flipped on unsettled probes (each direction) are now computed.
   - All flip shares are summarised.
   - The report now has $d_z$ and probability-scale columns.
6. **Adequate.** The rule in design section 9 is: 6 GPU-hours minus the elapsed time from `sacct`, rounded down, with no resubmission below 1 h 10 min. A time-limit kill is not counted as infrastructure.
7. **Adequate.**
   - The section 10 table matches `joint_reading`, including the account assigned from T3.
   - Small wording point: "A1; uncoupled arm difference" does not give the sign of the difference. The `uncoupled_arm` field does give it.
8. **Adequate.** The "reversal smaller than the margin" class exists and is tested, and `DR_power.py` now counts "reversed" the same way.

### New issues introduced by the fixes

**N1 (MAJOR): the two-reference rule (`secondary_readings`, "two_sides"; design section 6) cannot separate a constant offset from a weakly learned negative side.**
- **What is wrong.** An additive offset toward the named object pushes both asymmetries above 0 and both fraction differences above 0.
- **Verified.** I planted both sides learning 0.65 of the exact excess with the same history dependence, plus a pure 0.3-nat offset (pure A2). The rule returned "the negative side is learned less (both references agree)".
- **Why it matters.** The section 10 row "A2 or A3 with an offset" says this rule decides between A2 and A3. It cannot.
- **Fix.** Subtract the uncoupled arm's excess per seed before computing the asymmetries and fractions, using $E_{a,s}-E_{\text{r0},s}$ for $a\in\{\text{rp1},\text{rm1}\}$. Read "learned less" only from these offset-corrected values. When T3 is positive, also print the label as "A2" or "A3", not "learned less".

**N2 (MAJOR): the history-dependence rule is passed by a constant-offset learner (A4′) whose accuracy falls on longer histories, if its two sides differ.**
- **What is wrong.**
  - Any general fall-off on longer histories gives a positive length slope within rp1. B reported such a fall-off.
  - When the model's excess is larger in magnitude on rp1 than on rm1, the fall-off also makes the rp1 gradient plus the rm1 gradient positive.
  - The design's argument that general fall-off "would shrink both sides alike" holds only if the two sides have equal magnitude.
- **Verified.** I planted a constant task-line offset learner with fractions 0.65 (rp1) and 0.30 (rm1) and 6% fall-off per step. The rule returned "the model tracks the history-dependent conditional (A1 rather than a constant offset)".
- **Fix.** Use a statistic that ignores a fall-off common to both sides and a different learned fraction on each side. Take the offset-corrected excess per length band, $\tilde E_k=E_{\cdot,k}-E_{\text{r0},k}$. Test whether the log magnitude ratio
  $$\log\frac{|\tilde E_{\text{rp1},k}|}{|\tilde E_{\text{rm1},k}|}$$
  falls with history length $k$. Its exact value goes from 0 at length 0 to about −0.42 at length 5. Equivalently, compare relative gradients (gradient divided by the length-0 excess): exactly 0.34 for rp1 against 0.10 for rm1.
  - Read "not separated" when the rm1 excess is near 0.
  - Call A4′ only when the overall rp1 excess is clearly positive. Today a model that learned nothing on rp1 is labelled a constant offset.

**N3 (MAJOR): the provenance check compares each run's commit with the HEAD of the analysis checkout.**
- **What is wrong.**
  - `DR_analysis.sbatch`, unlike the GPU and W6 scripts, checks neither for a freeze tag nor for a clean tree.
  - If `$R/code` moves before the 16 December run, every run is removed as "provenance: commit". This could happen through a logged post-freeze fix with a re-tag, which the re-tag rule allows, or through a pull of later notes.
  - The report then reads "not computed" everywhere and writes `SHA256SUMS`, which blocks any automatic rerun. With the owner away this would go unnoticed.
- **Fix.**
  - Have `DR_submit.sh` record the commit at submission, for example in `$R/COMMIT`, and check runs against that commit or against the set of `research-DR-design-frozen-*` tag commits.
  - Make the analysis job check that it is at a DR freeze tag with a clean tree.
  - Refuse, and write no report, if the provenance check removes every run.

**N4 (MINOR): a failed W6 job leaves the scratch platform without an analysis.**
- **What is wrong.** `DR_w6.sbatch` writes `RUNS_DIR` only at its end. A W6 job that exits 1 on an incomplete gate, or hits its 8-hour limit, leaves no `RUNS_DIR`, so the final analysis silently skips the scratch platform. The resubmission rule covers only the GPU job.
- **Fix.** Write `RUNS_DIR` at the start of the job, and allow one W6 resubmission (CPU, no cap issue) for infrastructure failures.

**N5 (MINOR): two cases in `exposure_discriminator` still fall through to "not separated".**
- A positive carried slope alone, with the retry interval including 0, is already evidence of spread on carried probes.
- A negative retry slope with the carried interval including 0 is also informative.
- **Fix.** Give both cases their own labels.

**N6 (MINOR): the locked slope per log exposure ratio is unstable.** The log ratios for locked probes span only about 0.19 across the arms, so this slope will be noisy and large. It is descriptive, and locked probes are not interpreted, but say so in the report.

**N7 (MINOR): after an "incomplete" GPU gate and a resubmission, nothing triggers the analysis.** The original afterany analysis job has already refused and queued the 16 December final run. Results then arrive only at 19:30 on 16 December, or when the coordinator runs `FINAL=1` by hand. Say this in `DR_runs.md`, or have the resubmission also submit a fresh afterany analysis job (it fits within 3 queue slots).

fix first: N1, N2, N3

---

## Short check of the fixes for N1 to N3 (same reviewer, commit 785c407), saved verbatim

DR short check of the fixes for N1 to N3 at 785c407: all three are fixed; two minor notes; verdict "freeze".

What I ran (CPU only): the test suite gives 37 passed and 1 skipped (torch). The worktree is clean at 785c407. I re-ran my planted scenarios through the real secondary_readings, with 30 seeds unless stated:

| Planted scenario | Two-sides rule | History rule |
|---|---|---|
| pure 0.3-nat offset, both sides learn 0.65 of the exact excess (N1 case) | not separated | tracks the history-dependent conditional |
| constant-offset learner, side fractions 0.65 and 0.30, 6% fall-off per step (N2 case) | A3 (correct: the sides really differ) | constant task-line offset (A4′); log-ratio slope +0.002 |
| true A1 with the same fall-off and unequal sides | A3 | tracks; slope −0.075 against exact −0.080 |
| true A3, no offset | A3 | tracks |
| A1 at 8 seeds, SD 0.15 | not separated | tracks |
| constant offset at 8 seeds, SD 0.15 | not separated | not separated |

N1 (MAJOR before): fixed. Subtracting the uncoupled arm's excess seed by seed removes the offset. A pure offset no longer reads as "the negative side learned less". The A2/A3 labels now depend on T3 as the design says.

N2 (MAJOR before): fixed. A fall-off over history length that both sides share cancels in the slope of the log ratio of the offset-corrected sides. So does a different learned fraction on each side. Measured against the exact value of −0.080 per step, the rule recovers A1 and A4′ correctly in the planted cases, and says "not separated" at OLMo-like noise when the evidence is weak.

N3 (MAJOR before): fixed.
- Accepted commits now come from $R/COMMIT, which DR_submit.sh writes at submission; a logged re-tag appends its commit.
- The analysis job checks that it sits at a DR freeze tag with a clean tree.
- If every finished run fails provenance, it exits 4 without writing a report, so SHA256SUMS cannot lock in an empty report.
- The W6 job now writes RUNS_DIR first, which also closes my earlier N4.

New issues:

1. MINOR. In the planted pure-offset case with both sides learned alike, the two-sides rule reads "not separated", not "A2: … alike". The two references differ by 0.35 nats, so an offset-corrected learner of 0.65 of the exact excess sits at −0.23 against β. That is near the ±0.25 margin, and noise pushes the interval past it. The rule is conservative, not wrong. Section 14 says the test checks for "A2: … alike", so either that test plants an easier case or the expected reading should be "not separated or A2". Align the wording.

2. MINOR. The history rule keeps or drops each seed's length bands by that seed's own excess (it needs more than +0.05 on rp1 and below −0.05 on rm1, and at least four bands). This is symmetric and outcome-neutral in sign. But bands with a small excess make the log ratio noisy, and the rule is underpowered when rm1's corrected excess is small. Note it in the design. No change needed before freezing.

Verdict: freeze.
