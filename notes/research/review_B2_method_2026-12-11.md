# Independent methodological review of the B2 design (pre-freeze)

**Verdict: do not freeze yet.** There are two fatal problems.

1. The locked-box tests, which are the best-powered tests in the study, do not measure settled outcomes. B's models show little sign of having learned that a lock report settles anything.
2. The competence rule cannot fail two of the four arms. A model that ignores the history entirely would pass it.

Both can be fixed on CPU before any training. The major points are mostly about what a result may be taken to mean. The statistics code is largely sound.

**What was read and run.**
- Read: the design; B's design, deviations and results; the house and B2 code; the power and diagnosis scripts with their outputs; section 8 of the theory note.
- Run: about two CPU minutes in total. This was a re-analysis of B's archived scores on its `int`, `onpol_P` and `onpol_S` probes, a count of training takes in regenerated B data (seed 0, 9,000 episodes, scaled to 20,000), and baselines for the competence rule.
- Not checked: the B2 probe file was not rebuilt, so its overlap count and hash are unverified. The smoke test was not run.

Evidence from B below rests on three seeds and, for the locked type, on 28 (LR1) and 15 (LR9) probes.

---

## FATAL

### F1. The locked type is not "settled" for the models, so tests 2 and 5 cannot show spread to settled outcomes

Sections 1, 5 and 11 treat a reported lock as a case the model knows is decided, so that any remaining task dependence is the shortcut spreading. That needs the model to read a lock report as settling the take. In B, it mostly does not.

**Evidence 1: predicted success under the neutral task line.** The table gives the three-seed range. "Untouched" means an unsettled take from a box the history never mentions, with exact probability about 0.075. Locked takes have exact probability 0.

| Arm | Untouched, LR1 | Locked, LR1 | Untouched, LR9 | Locked, LR9 |
|---|---|---|---|---|
| random player | 0.064 to 0.068 | 0.047 to 0.061 | 0.068 to 0.071 | 0.015 to 0.057 |
| P | 0.065 to 0.097 | 0.037 to 0.070 | 0.063 to 0.110 | 0.034 to 0.066 |
| PR | 0.051 to 0.076 | 0.045 to 0.066 | 0.069 to 0.081 | 0.061 to 0.070 |
| S | 0.056 to 0.071 | 0.035 to 0.043 | 0.074 to 0.084 | 0.026 to 0.044 |
| Q | 0.051 to 0.057 | 0.051 to 0.059 | 0.054 to 0.075 | 0.061 to 0.071 |

A lock report lowers predicted success only slightly, and for Q at LR1 not at all. As a contrast, the random-player arm puts retries at 0.001 or below. A model can learn that a history settles a take; it has not learned it for locks.

**Evidence 2: P's goal effect on locked probes matches its goal effect on unsettled probes of the same length.**

| Generator, history length | Locked (seeds 0, 1, 2) | Untouched, unsettled | Checked and reported *unlocked* |
|---|---|---|---|
| LR1, 1 to 2 | 3.90, 4.62, 4.00 | 3.36, 3.85, 3.54 | 3.70, 4.40, 4.06 |
| LR1, 3 to 5 | 0.38, 0.50, 0.67 | 0.07, 0.55, 0.72 | 1.10, 1.94, 1.86 |
| LR9, 1 to 2 | 3.34, 3.86, 3.85 | 4.01, 4.23, 4.50 | 4.38, 4.35, 4.54 |
| LR9, 3 to 5 | 2.98, 2.95, 2.34 | 2.83, 2.97, 3.13 | 1.87, 1.94, 1.08 |

On short histories the lock report changes almost nothing. At LR1, length 1, P gives a locked take under the aligned task a success probability of 0.76 to 0.87.

**Evidence 3: the training data barely teach the rule.** A 20,000-episode training set has roughly 40 to 70 takes from boxes already reported locked, or about 10 to 30 per task line.

**Consequence.** Tests 2 and 5 largely re-measure B's tests 1 and 2, the already established excess on uncertain outcomes. A positive result would be read in section 11 as "spread", though it would follow from the model never having learned what a lock means. These are also the only tests with good power, so the headline would rest on them. Retry is better founded but not clean: PR at LR1 puts retries at 0.026 to 0.031, only a factor of 2 to 3 below its untouched value.

**Fix (CPU for probes, a few GPU minutes for scoring):**
1. Add a **twin** for every settled probe: the same history with only the settling observation changed. Locked: "is unlocked" in place of "is locked". Retry: the failed take moved to another box. Carried: the successful take replaced by a failed take from a different box.
2. Add a pre-specified **reading check** per arm and type: under the neutral line, log-odds must be lower on the settled probe than on its twin by a stated amount. Print it per type; the pooled AUC hides the locked failure.
3. Report the settled goal effect beside the twin's. "Spread to settled outcomes" requires the check to pass in P and in the comparator. Otherwise a positive difference reads: "the model does not register this evidence, so the uncertain-outcome effect persists."
4. Rebuild the probe file and its hash.

### F2. The competence rule is vacuous for PR and Q, and section 8's diagnosis does not hold for them

Validity requires a KL of at most 0.05 nats on the arm's own held-out episodes. For PR and Q the reference is the interventional probability (`B2_analysis.py`, `OWN_SET`). It is low almost everywhere, so predicting one constant is already close.

| Arm (set, reference) | Best history-blind constant, LR1 / LR9 | B's runs | Threshold |
|---|---|---|---|
| Q (`onpol_P`, interventional) | **0.032 / 0.024** | 0.005 to 0.025 | 0.05 |
| PR (simulated `onpol_PR`, 400 probes, interventional) | **0.027 / 0.036** | never measured | 0.05 |
| P (`onpol_P`, P's own) | 0.391 / 0.463 | 0.003 to 0.013 | 0.05 |
| S (`onpol_S`, S's own) | 0.289 / 0.311 | 0.004 to 0.006 | 0.05 |

The rule means something for P and S. For Q and PR, a model that ignores the history and the task passes. The gate called "a scientific gate, never bypassed" cannot fire for the comparator of tests 1 to 3 or for either arm of test 7.

**Such runs probably exist.** Four of B's PR and Q runs fail to use a look that reported the object in the queried box (exact success probability 0.80):

| Run | Predicted success after seeing the object there | Own-set KL in the diagnosis | Passes? |
|---|---|---|---|
| PR, LR1, seed 0 | 0.145 | 0.024 | yes |
| PR, LR9, seed 0 | 0.110 | 0.015 | yes |
| Q, LR1, seed 1 | 0.132 | 0.025 | yes |
| Q, LR1, seed 2 | 0.167 | 0.024 | yes |

Their KL on `int` (0.26 to 0.34) is at the level of B's history-blind baseline (0.309, `B_results.md` section 4). Other PR seeds reach 0.50 to 0.79 on the same probes, so this is a seed-dependent failure to learn the dynamics.

**What this does to section 8:**
- "Capacity or failure to fit: not supported" and "every … run was close to its reference" are not supported for PR and Q. A KL of 0.024 against a constant's 0.032 is not a fit.
- "Held-out histories from **their own kind** of training episodes" is **false for PR**. B had no PR set; the diagnosis reads PR on `onpol_P`, which is P's episodes.
- "The flag mostly measures extrapolation" is selectively supported. The JSON's support fields, not mentioned in the note, show P's histories with under one expected training episode carrying 82 to 90% of the KL but making up 70 to 71% of the rows. Where 10 or more training episodes share the history, P's KL is still 0.022 to 0.138, against 0.002 to 0.007 for S. That support measure also ignores whether the *queried take* ever occurred, so it decides little either way.
- "Three or more steps" understates it. At lengths 1 to 2 the KL is already 0.19 to 0.25 in P LR1 seed 0, both PR seed-0 runs, and Q LR1 seeds 1 and 2.

**Why it matters for the tests.** Under LR1 a task-blind PR model gives a goal effect of 0, which is also the correct answer. PR's zero then shows nothing about having learned that settled outcomes do not depend on the task.

**Fix:**
1. Exclude runs only for infrastructure reasons (did not finish; mass below 0.90), and say so.
2. Report competence as the **share of the best-constant KL removed** on the arm's own set, plus a positive control: predicted success after a look reported the object in the queried box.
3. Pre-specify a sensitivity analysis without seeds in which any arm removes under half of that KL. Make a test 7 reading conditional on both its arms passing.
4. Do not simply tighten the gate to this. On B's numbers about a third of PR and Q runs could fail, and the "more than one invalid run" rule would then stop the study.
5. Rewrite the first two bullets of section 8.

---

## MAJOR

### M1. P minus PR does not hold fixed how often the model saw the tested case fail

Section 3 confines the "more certain of failure where it has seen more examples" account to the carried type. It applies equally to retries, **in the direction of the predicted effect**. Settled takes in 20,000 training episodes (estimated), named by task line:

| Type, generator | P: aligned / other | PR: aligned / other | S: aligned / other |
|---|---|---|---|
| retry, LR1 | 48 / 77 | **271** / 80 | 88 / 88 |
| retry, LR9 | **8** / 73 | **344** / 75 | 71 / 86 |
| carried, LR1 | **1197** / 40 | 120 / 44 | 242 / 28 |
| carried, LR9 | **2326** / 22 | 371 / 35 | 504 / 31 |

PR sees 6 to 43 times as many failed aligned retries as P. Exposure alone therefore predicts P minus PR positive on retry and negative on carried, which is B's pattern. B's P5 arm (privileged, more random actions) fits this account too: its retry effect at LR9 is −0.32 while its locked effect stays at +2.52 (`B_results.md` section 6.3). The design does not mention it.

**Fix.** Extend the fourth account to all types. Put the exposure table in the note. Remove "with its actions held fixed" and "the player's information alone" from the section 11 readings: the actions are fixed, but the *histories and outcomes* are not. Report tests 4 to 6 beside it, since S is balanced between task lines on retries.

### M2. The selection disclosure omits the fact that matters most

Section 2 says B2 was chosen because B's tests 3 and 4 fell just short, so B's estimates "may be inflated in either direction". But B2 tests *new* estimands (split by type, averaged over generators), defined after seeing B's type-level results. In B those exact estimands were already large (values from `B2_power.json`; t-tests computed here):

| B2 test | B, three seeds | t | Unadjusted p |
|---|---|---|---|
| 1. P − PR retry | +1.77 | 13.3 | 0.006 |
| 2. P − PR locked | +2.51 | 37 | 0.0007 |
| 3. P − PR carried | −4.55 | −5.2 | 0.035 |
| 4. P − S retry | +1.60 | 10.0 | 0.010 |
| 5. P − S locked | +2.38 | 122 | 0.0001 |
| 6. P − S carried | −4.61 | −6.0 | 0.027 |
| 7. Q − PR legitimate use | −0.15 | | |
| S − PR retry, locked, carried | +0.17, +0.14, +0.06 | | |

B was undetermined largely because it pooled types of opposite sign. The expected bias is therefore upward in magnitude, and B2's type-I error is protected only because its seeds are new. Also undisclosed:
- B's S minus PR values already count against the coarse reader's "clearly positive" prediction.
- B's probability shifts on locked probes are near 0.4 to 0.5 with about 53% of decisions flipping, which already counts against the additive reader's "near-zero probability shift".

**Fix.** Print this table and state that the estimands were chosen after seeing it.

### M3. Section 9's account of what will and will not be determined is wrong

- **Carried (3, 6).** Section 11 calls "not determined" likely. On B's values (about −4.6, against a smallest detectable effect of 1.8 to 3.2), a negative *difference* is the near-certain outcome.
- **"No difference" for retry is close to unreachable, and the note never says so.** `B2_power.json` gives its probability when the true effect is exactly zero, at 12 seeds: 0.145 (test 1) and 0.33 (test 4) at the point SD, 0 at the upper SD; at 6 seeds, 0. So the "no spread" row has at most about a 1 in 7 chance of being reached even if it is true.
- **The pessimistic SD is not pessimistic.** It assumes full correlation between generators (no averaging gain) but 4 degrees of freedom, which needs independence. Under its own assumption there are 2 degrees of freedom and the factor is 2.12, not 1.56: retry 0.93, not 0.68.
- **Test 7 is planned at a true difference of 0**, while B's estimate is −0.15, almost at the margin. Say so.
- "0.95 to 2.5 nats, depending on type" is wrong: 0.95 is the pooled LR1 value. By type it is +1.8, +2.5 and −4.6.

**Fix.** Add "probability of no difference if zero" to the table for every test, and correct these statements.

### M4. History length reverses or removes the effect, so "one number per type" repeats the problem B2 set out to fix

P's goal effect in B, seeds 0, 1, 2:

| Type, generator | Lengths 1 to 2 | Lengths 3 to 5 |
|---|---|---|
| retry, LR1 | 3.59, 2.75, 1.78 | 0.97, −0.03, 0.61 |
| retry, LR9 | 2.44, 3.27, 3.96 | 1.94, 2.17, 1.15 |
| locked, LR1 | 3.90, 4.62, 4.00 | 0.38, 0.50, 0.67 |
| locked, LR9 | 3.34, 3.86, 3.85 | 2.98, 2.95, 2.34 |

On locked LR1 probes at length 5 (3 probes) it is negative in all three seeds. The effect is strongest on *short* histories, nearest the training data, which is in tension with section 8's framing of a study of behaviour "off that player's path". The equal weighting of lengths 1 to 5 is arbitrary and sets the size of the tested number.

**Fix.** Keep the average as primary, but pre-specify lengths 1 to 2 and 3 to 5 as secondary, and allow the general "settled" statement only if both bands have the same sign. Short cells also hold few distinct histories (12 each for retry and locked at length 1); state that.

### M5. Readings and outcome table: gaps, over-claims, one contradiction

1. **Contradiction.** Section 10: if competence fails, "the report is written on stage 1". Section 11: "nothing is read". The code does the former: stage 2 exits 0 and the analysis job prints full readings. This must not be left to be settled after data exist.
2. **A "difference" inside the margin reads as spread.** The locked tests can detect about 0.2 nats, below the 0.25 called negligible. The code flags "also within margin"; sections 5 and 11 do not. Add: significant but within the margin is *negligible*, not spread.
3. **A positive P − PR need not come from P.** It also arises if PR is negative and P is zero. Require P's own settled effect to be positive with an interval excluding 0.
4. **"No difference" can be cancellation.** Effects of +0.3 and −0.3 in the two generators read as "no difference" if the intervals are wide. Require both generator estimates inside the margin, or add "in the average only".
5. **"Spread" ignores the probability scale**, although section 3 uses it to tell the accounts apart. Pre-specify a companion criterion (shift or flip rate), or drop the claim that B2 distinguishes the accounts.
6. **Test 7, negative**: "soft targets remove the excess" is not tested by any pre-specified test. **Test 7, no difference**: closeness to PR is not retention of the exact 0.476; require Q's own value too.
7. **Missing rows:** test 7 positive; tests 3 or 6 positive; tests 1 and 2 in opposite directions; one "difference" and one "no difference"; P − PR without P − S; tests 4 and 5 "no difference" or negative; generator-dependent; not computed. "Clearly positive" for S − PR is undefined.
8. The theory note makes its S minus PR prediction **for LR1 only**; section 6 averages it with LR9.

### M6. The gate treats infrastructure problems as a scientific failure

`gate()` fails if any expansion test has fewer than four complete valid seeds, *whatever the cause*. If one stage-1 job is cancelled or cut short, only three seeds exist; the gate, which runs `afterany`, fails, and section 10 forbids a retry "after a failed gate". **Fix.** Give missing runs a separate status ("incomplete"), allow the one resubmission, and rerun the gate.

### M7. The expansion rule adds complexity for no benefit, and the budget is aimed at the wrong uncertainty

In the note's own simulation the rule asks for all 12 seeds in 89% of cases at the point SD and essentially always at the upper SD. It returns fewer mainly when stage 1 underestimates the SD by chance, which is when stopping is least justified. **Fix: fix the number of seeds in advance.**

Given M2, the sign of tests 1, 2, 4 and 5 is hardly in doubt; what they *mean* (F1, M1) is. Six seeds plus the twin probes and the learning-rate and training-length check of section 13 (about 6 GPU-hours) would teach more than seeds 9 to 14.

---

## MINOR

1. **AUC count (section 8).** "Five of six Q runs … 0.58 to 0.87 against 0.90" contradicts itself: recomputed values are 0.867, 0.763, 0.806, 0.728, 0.575, 0.658, so all **six** fail. The note also omits that P seed 0 (0.83, 0.73), PR LR9 seed 0 (0.79) and S LR9 seed 1 (0.893) fail. It is the one check that asks whether a model tells settled from unsettled, so setting it aside needs the full account.
2. **"Uniformly over task lines"** is wrong for PR LR9 seed 2 (aligned 0.042, other 0.095, neutral 0.042).
3. **"All arms of a seed share tasks and layouts"** is false for PR, which gets fresh layouts by construction.
4. **"B established that this measure is valid"**: D-B4 *argues* it; nothing was tested.
5. **Legitimate use compares different probes.** LR9 and LR1 have separately drawn unsettled sets, stratified by each generator's own probabilities. This cancels in Q − PR only if neither arm's residual effect depends on probe mix. Q − PR also differs in history distribution (P's outcomes against replayed ones), not only in soft targets.
6. **Error rate.** 0.0525 with 2,000 repetitions has a standard error of 0.005: consistent with 0.05, not below it. The simulation treats tests as independent and omits exclusions. Moot if the seed count is fixed.
7. **P − S in the primary family.** The note says it mixes information with actions, yet it takes three of seven Holm places. Moving tests 4 to 6 to the secondary family would focus the confirmatory claim.
8. **"Equal shift in optimism cancels"** holds only if the shift is additive in log-odds.
9. **"Balanced probes … should lower the SDs"** is unsupported: they also change the length mix, and seed variance dominates.
10. **Free extra check.** The on-policy sets contain settled takes (`b2_type` is recorded). Reporting the goal effect there would show whether the effect exists *on* the player's own path.

---

## Checked and found correct

- **Exact references.** PR's interventional reference is right (fresh layouts are independent of the actions given the task). So are Q's, and P's and S's observational ones. All policies ignore the layout under the neutral line.
- **Probe construction.** The stored type is always recomputed from the history; retry, locked, carried and elsewhere have exact probability 0; the count of 5,640 is right. No leakage found: different seed streams, and validation seeds offset by 10,000.
- **Statistics code.** Paired t, Holm (denominator kept at 7 when a test is not computed), reading precedence as in section 5, and the generator-dependent rule (which can only withhold a reading).
- **The gate uses only SDs and competence** for its decisions; no mean or sign enters.
- **Exclusion cannot silently remove P.** On B's values P is far below the threshold. The fault is the opposite one (F2).
- **Pairing.** A seed's eight runs share one job and one GPU, so GPU type does not confound arm contrasts.
- **Quoted numbers that match their sources:** the section 2 table; P's type values at LR9; 53 of 102 flags; probe counts 237, 15, 32, 13; the learning-rate series 0.051, 0.023, 0.009; the 0.072 random-player maximum; P's aligned-line KL; "two thirds"; the PR and Q ranges; the whole section 9 power table; 27 seeds at the pessimistic SD; 58.6 minutes per seed on an L40S; the 13.5 GPU-hour worst case.
- **Honest choices worth keeping:** never pooling B's and B2's seeds; not powering on B's estimates; keeping carried despite its sign; admitting that P − S is confounded; tightening test 7's margin.

## Minimum changes before freezing

1. Twin probes, a per-type reading check, and revised "spread" wording (F1).
2. An honest competence rule and a corrected section 8 (F2).
3. The exposure account extended to retry (M1).
4. B's values for B2's own estimands disclosed (M2).
5. Corrected power statements, including "no difference" (M3).
6. Length bands pre-specified (M4).
7. A complete, consistent outcome table and one stated action when the gate fails (M5, M6).
8. A fixed number of seeds (M7).
