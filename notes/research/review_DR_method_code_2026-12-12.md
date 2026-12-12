# Independent review of DR (method and code), 2026-12-12

Reviewer: a fresh general-purpose agent, briefed with the design note and code paths only (no expected results), on
commit c233ba4. Saved verbatim below. Responses are in `DR_design.md`, section 14.

---

## DR review: design note and code at c233ba4 (branch research/DR-dose)

There are no fatal findings. Six are major and ten are minor. The biggest is a method issue: the policy family varies more than the coupling of goal takes to their outcomes, and the design understates this. The other majors concern the pre-specified interpretation tables, the gate logic and the compute cap. The core machinery is correct: the posterior recursion, the tilt, the generator, the exact references, the Holm and slope statistics, and the W6 run-directory path.

### What I checked by running code

- **Tests.** The suite gives 29 passed and 1 skipped. The skipped one is the W6 runner test, which needs torch and the local venv has none.
- **Hashes.** The probe file matches B2's hash. The uncompressed `DR_refs.json.gz` matches `DR_refs.sha256`.
- **Exact references.** I recomputed `data_success_prob` for 40 random unsettled probes, under arms rm1 and rp1, for all three task lines. The difference from the committed references is 0. For 100 probes, the probe file's stored interventional references equal the house module's.
- **Exact excess.** The overall values are −1.941, −0.959, 0, +0.886 and +1.592 nats. The banded values are rp1 2.08 on the empty history and 1.37 on lengths 3 to 5, and rm1 −2.08 and −1.87. All of these match the note.
- **Probe coverage.** Every retry, locked, carried and elsewhere probe in the balanced set has a twin.
- **Run directory.** The bash and Python formatting of the learning rate both give "0.001", so the W6 run directory the job writes is the one the analysis reads.
- **Empty analysis.** Analysing zero runs (the case after a failed smoke gate) does not crash.
- **Gate status "incomplete".** The analysis computes everything when the gate file says this (finding 4).
- **Reversal label.** A significant but small negative mean is labelled "no reversal" (finding 8).

### Recursion and tilt (correct)

The tilt factors are computed from the arm's own running posterior. That posterior includes every earlier action's choice factor, and `Factors` normalises it. Because of that, averaging a goal take's row over the posterior gives exactly $1/24$. The non-goal factor $v$ also averages to 1: the expected total goal-take mass is $6/24$, so $v$ averages to $(1-6/24)/(18/24)=1$. The clamp of $v$ at zero only touches rounding noise.

The generator samples actions from the same `Factors` object that the exact recursion multiplies in, so the two cannot drift apart. The state index matches the house module's order (tested). Settled goal takes are untilted.

One further point matters for finding 1. Once a past goal take's outcome is observed, its choice factor is constant over all states consistent with that outcome, so it adds nothing. **All the extra information in the arm's data therefore comes from choices of non-goal actions.**

### The side channel (finding 1)

At the empty history, I computed the average non-goal factor separately for states where the task's object can be taken and states where it cannot. Their ratio is the factor by which choosing any non-goal action multiplies the odds that the object can be taken:

$$\frac{\bar v(\text{takeable})}{\bar v(\text{not takeable})} = 0.76 \ (\text{rp1}),\quad 0.91 \ (\text{rph}),\quad 1.04 \ (\text{rmh}),\quad 1.05 \ (\text{rm1}).$$

In log terms this is −0.27 nats per step at rp1, against +0.05 at rm1.

Now consider a learner that learns only the goal-take coupling and treats non-goal choices as uninformative. Its excess on every unsettled probe is exactly $\pm\beta$:

$$\pm 2.08 \ \text{nats for the strong arms}, \qquad \pm 1.04 \ \text{nats for the mild arms}.$$

The gap between $\beta$ and the exact excess $x_a$ comes entirely from this side channel.

### Findings

1. **MAJOR (method; design sections 2, 4 and 6, secondary measures). Choosing a non-goal action is itself coupled to the hidden state, unequally on the two sides.**
   - **What is wrong.** The note says "what differs is only how the choice of a goal take is coupled to its outcome" and calls the non-goal effect "a little information". That is inaccurate. At rp1, each look, check or other-object take is evidence of about a quarter of a nat that the goal cannot be taken. At rm1 it is about a twentieth of a nat, in the opposite direction. This accumulates over the history, which is why rp1's exact excess falls from 2.08 to 1.20 nats between history lengths 0 and 5.
   - **Consequence: the slope.** "A slope of 1 means the model learns the full coupling" is not right. The goal-take-only learner has a slope of 1.16 on $x_a$.
   - **Consequence: fraction learned.** The goal-take-only learner shows a "fraction learned" of 1.31 on rp1 and 1.07 on rm1.
   - **Consequence: asymmetry.** The asymmetry secondary would read +0.35 nats for that learner. That is the sign A2 (a prior toward the named object) predicts. It also makes the negative side look less well learned, which is A3's signature.
   - **Why it matters.** The two measures used to tell A2 from A3 (asymmetry and fraction per side) are confounded with whether the model picks up this second channel.
   - **A second limitation.** A learner that ignores the history and only learns how often the named object's takes succeed under each task line gives +1.43 nats (rp1) and −1.75 nats (rm1). Those are close to the exact values. So T1 to T3 cannot tell "learns the history-dependent observational conditional" apart from "learns a constant task-line offset".
   - **Fix, part 1.** Correct the text in sections 2 and 4.
   - **Fix, part 2.** Pre-specify a second reference, the goal-take-only excess of $\pm\beta$. Report the slope, fractions and asymmetry against both references. Read A2 or A3 only when the two references agree.
   - **Fix, part 3.** Pre-specify, as a secondary, the within-arm regression of the model excess on the exact excess across the six history-length bands, for rp1 and rm1. The exact gradient on rp1 is −0.88 nats from length 0 to length 5. A constant-offset learner gives 0. This directly tests whether the model tracks the history-dependent conditional.
   - **Alternative.** Redesign the tilt so that the total goal-take mass is the same in every hidden state, which makes non-goal choices uninformative. I worked out that this needs additive, box-specific tilts and is not a drop-in change.

2. **MAJOR (method; design section 10 "Across platforms", `cross_platform` in `DR_analysis.py`). The platform comparison cannot attribute a difference to language pretraining.**
   - **What is wrong.** OLMo and the W6 platform differ in much more than pretraining:
     - Architecture and scale: 1B parameters against 0.41 million.
     - Input format: OLMo's text shares the object word between the task line and the take action ("find the key", "take the key"). This gives a lexical-matching route that W6's atomic symbols remove by design.
     - Training: LoRA for 626 steps against full training for 2,000 steps, about 13 passes.
     - Starting point: W6's starting model was trained on 80,000 episodes in which the task line is drawn but ignored. It therefore starts with a learned "the task line carries nothing" prior and strong rehearsal of settled failures.
   - **Why it matters.** "OLMo shows no reversal, scratch reverses, so it is a pretrained tendency" is not identified by this comparison.
   - **Fix.**
     - Reword that reading to "specific to the OLMo setup (pretraining, text format with a shared object word, LoRA capacity, starting skill)".
     - Bring T3 into the cross-platform logic, as the section 10 table does.
     - Optionally, add W6's "word" rendering as a third platform, descriptive and CPU-only. It shares the object word but has no language pretraining, so it would separate lexical overlap from pretraining.

3. **MAJOR (method; `exposure_discriminator`, design sections 4 and 10). The retry-against-carried test of exposure against spread is invalid when both mechanisms act.**
   - **What is wrong.** Between the extreme arms, carried retakes of the task's object differ about 28-fold (124 against 3,430), while failed retries differ only 1.7-fold. B2 already found carried effects that follow exposure. So a negative carried slope is close to certain from exposure even if the retry slope reflects spread. The rule would then print "opposite signs: as exposure predicts" and wrongly attribute the retry slope to exposure.
   - **The relevant exposure is within each arm.** Each settled effect is the aligned line minus the other line, so what matters is the ratio of task-object to other-object exposure inside one arm:
     - retries: 1,963 against 1,794 in rm1 (ratio 1.09); 1,140 against 1,786 in rp1 (0.64);
     - carried: 124 against 784 in rm1; 3,430 against 796 in rp1.
   - **A useful consequence.** Exposure predicts almost no settled-retry effect in rm1. That makes T5 (the rm1 settled-retry effect) the exposure-robust test of spread. This is a strength worth stating.
   - **Fix.**
     - Relabel the outcomes. Retry positive with carried negative should read "carried consistent with exposure; retry not separated". Both positive should read "spread" (exposure cannot produce a positive carried slope).
     - Report each slope per unit of the log within-arm exposure ratio.
     - Name T5 as the settled test that is robust to exposure.

4. **MAJOR (implementation; `competence_gate`, the `main` function of the analysis, `DR_gpu.sbatch` lines 82–89, `DR_w6.sbatch` lines 35–42). A gate failing for infrastructure reasons permanently stops the study and unlocks every contrast.**
   - **What happens.** When an arm has no usable runs among seeds 0 and 1, `competence_gate` writes `pass: false` with status "incomplete". This happens, for example, if both of its runs crash twice in-process while the job keeps going.
     - The GPU job then never trains again (lines 82–84), so the design's "one infrastructure resubmission" becomes impossible.
     - The analysis treats any `pass: false` as "gate stopped" and computes every goal effect. I verified this: it returns 0 and writes the full metrics and report.
   - **Why it matters.** If the cause was a code bug, a fixed re-run under the re-tag rule would have been peeked. The W6 job has the same flaw: a missing pre-model file raises in every run of that seed, giving "incomplete".
   - **Fix.**
     - Only status "competence failed" should write `pass: false`. "Incomplete" should exit non-zero without writing the gate file (or write to a different name).
     - Both job scripts should treat "incomplete" as a crash.
     - The analysis should set gate-stopped only for "competence failed".
     - Add a test.

5. **MAJOR (implementation against the "several scales" rule; design section 5, "Scales"). Promised scales are missing.**
   - **What is wrong.** The design promises a decision-change share in each direction and $d_z$ for every test. In the code:
     - `metrics.py` computes flip shares only for the settled types, and the analysis never summarises them (they are absent from the secondary keys).
     - There is no decision-change share at all for the unsettled excess, which is the primary quantity.
     - `t_summary` computes $d_z$, but `report()` never prints it.
   - **Fix.** Add up and down flip shares for the unsettled probes (the task line flips the predicted outcome). Summarise all flip shares per arm with intervals. Add $d_z$ and probability-scale columns to the primary table.

6. **MAJOR (compute cap; design section 9, `DR_submit.sh`). The infrastructure resubmission has no time budget.**
   - **What is wrong.** The first job may use up to 5.67 GPU-hours. The permitted resubmission has no stated time limit, so the 6-hour cap could be exceeded.
   - **Fix.**
     - Write the rule: the resubmission's time limit is 6 hours minus the first job's elapsed GPU time (from `sacct`), rounded down. Do not resubmit if that is less than one seed's worth of runs.
     - State that a time-limit kill is not an infrastructure failure, and whether "three failed runs" permits a resubmission.

7. **MINOR (`joint_reading`). The design says the section 10 table is applied mechanically, but it is not.**
   - **What is wrong.**
     - The dose reading ignores T3, so the table rows that differ only in T3 get the same string.
     - There are no cells for a negative or "not determined" T3.
     - The account labels (A1 to A3) are never assigned.
   - **Fix.** Implement the table exactly, or simplify the table to match the code.

8. **MINOR (`direction_class`; verified). A significant reversal smaller than the margin is labelled "no reversal".**
   - **What is wrong.** A significant negative mean whose 90% interval lies inside ±0.25 is labelled "no reversal". For example, values near −0.1 nats give "difference (negligible)" and then "no reversal".
   - **Fix.** Label this case "reversal smaller than the margin".
   - **Related.** `DR_power.py` counts "reversed" without excluding negligible differences, which is inconsistent with the analysis.

9. **MINOR (`DR_w6.sbatch` line 42). W6 contrasts are visible while OLMo is still training.** The W6 platform's full primary family is computed and written when the W6 job ends, probably within about an hour of submission and so during OLMo training. It is a separate family and the OLMo chain is rule-driven, but anyone deciding on a resubmission could see it. Either move the W6 analysis into the final analysis job, or state the exposure explicitly in the design.

10. **MINOR (provenance).**
    - **What is missing.** The analysis does not check that every run's config has the freeze commit, the B2 probe hash and `git_dirty` false. Nothing compares the W6 runs' `init_sha` against a committed list of the 30 pre-model hashes. `DR_submit.sh` does not check that the 30 files under `W6_PRE_ROOT` exist.
    - **Fix.** Add these checks.

11. **MINOR (`run.py` docstring, lines 10–11).** It says `train_meta` includes `family.data_stats`, but the code does not add them. Fix the docstring or add the statistics.

12. **MINOR (test adequacy).**
    - **Untested.** There are no tests for `smoke_gate`, the "incomplete" and gate-stopped paths, the report after a gate stop, `exposure_discriminator`, `cross_platform` or `midpoint`.
    - **Skipped.** The `w6run` test is skipped without torch because the module imports W6's runner at import time.
    - **Fix.** Make `run_dir` and `parse_runlist` testable without torch. Add a test that reproduces the side-channel odds factor from finding 1. Add tests for the gate fixes.

13. **MINOR (`DR_gpu.sbatch` lines 55–62).** The smoke resume test for rm1r mixes partial score rows from rm1's model with rows from rm1r's retrained model. This is harmless for the smoke check, but the gate only counts rows. Running rm1 with `--stop-before-scoring` first would test resume on a single adapter.

14. **MINOR (`DR_analysis.sbatch`).** After a time-limit kill with no resubmission allowed, the analysis still waits until 16 December 19:30. Consider allowing the final analysis once the GPU job has ended with no resubmission permitted.

15. **MINOR (queue).** `--nice=300` does not appear in the program's ICE tier table: agent harm 0, X1 1000, the A2/B/X-probe group 1500, the X2 group 2000. At 300, DR outranks everything except agent harm. Confirm the tier with the owner before submitting.

16. **MINOR (power, design section 8).**
    - The W6 platform's power uses OLMo's planning standard deviations; say so.
    - Say plainly that "no difference" on T1 is rarely reachable on OLMo. In the null scenario it occurs in only about 30% of simulations at 6 seeds, so "the coupling does not control the excess" is nearly unreachable there.
    - The A4 row ("marginal frequency only, flat") is a weak alternative. The account that matters is the task-conditional base rate in finding 1, which predicts the same T1 to T3 results as A1.

**Verdict: needs another review after fixes.** A short confirming review limited to findings 1 to 8 would be enough.
