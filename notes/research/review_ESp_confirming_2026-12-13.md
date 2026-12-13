# Confirming methodological check of ESp design version 2 (2026-12-13), verbatim

Reviewer: a fresh general-purpose agent, who wrote neither the design nor the first review. It was given version 2 of
the design (commit 01263c6), the first review verbatim and its scripts, and the code. It was not given the designer's
conclusions. Its scratch scripts are copied unchanged into `review_ESp_confirming_2026-12-13_checks/`; they need numpy
and scipy and run from the repository root. The design's responses are in `ESp_design.md`, section 19. The review
follows verbatim.

---

# Confirming check of ESp design version 2 (`research/ESp` at 01263c6), 2026-12-13

## What I did and what question it asks

I am a fresh reviewer. I wrote neither the design nor the first review. The task was a short, targeted check of three things:

- whether version 2 resolves the first review's two blocking findings, which were the pairing with the uncoupled arm and the sighting cell naming the queried object;
- whether the rebuilt outcome table (section 12) is exhaustive, correctly ordered and consistent with the estimands and gates (sections 8 and 9);
- whether the planted learners reach their stated rows, and whether the power tables in section 13 are reproduced and read fairly.

I read the design note, the first review and its scripts, `probes.py`, `refs.py` and `ESp_power.py`. I edited no repository file. All my scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/esp_review_confirm/`. Each runs on the laptop in under 15 seconds, from the repository root.

**Terms used below.**

- **rm1** is the strongly anti-informed arm. Its exact goal effect is about −1.92 nats and flat along the ladder, and its sign $s$ is −1.
- **r0** is the uncoupled arm. Its exact goal effect is 0.
- **r0_LR9** is the arm whose task line legitimately signals presence. Its exact goal effect is +0.663, flat along the ladder.
- **ELSE** is the sighting cell (the queried object seen in another box), which settles the outcome.
- **FJ1 and FJ2** are the new open mention controls. They contain a failed take of the queried object from another box, then one or two empty looks into the queried box.
- **T1** is ladder attenuation in rm1, **T3** is the matched-level gap at ELSE in rm1, and **T4** is ladder attenuation in r0_LR9. "nd" means the "no difference" reading, "diff" means "difference", and "und" means "not determined".

## Verdict

**Ready after the listed fixes.**

Both blocking findings of the first review are resolved in substance:

- The unpaired primary, the uncoupled arm's platform term computed without interpolation, and the "not separated from the platform term" rule together stop the masked uncoupled artifact from reading as a drop.
- The FJ cells and the naming gate route naming dilution to row I.6 in 98% of simulated runs.

I found no new blocking problem. Four major findings remain. Each is a change of wording or rules in sections 9 and 12, with no new probes and no new compute:

1. The naming gate fails by default when FJ is out of range.
2. The table loses a null result at the settled cell when T1 is not determined, and row I.2 misstates T1's reading.
3. The drop rows I.8 and I.9, and the joint statement, omit the caveats that I.7 carries.
4. The planted-learner list has no acceptance thresholds, and one of its entries is inconsistent with rule I.3.

## How the two blocking findings were resolved

### Finding 1 (the pairing with r0): resolved

What version 2 does:

- **The primary estimand is unpaired.** $D_d$ uses only the arm's own model.
- **The platform term needs no interpolation.** It is r0's ladder mean over L0 to L2 minus r0's goal effect at the cell, so r0 can no longer clamp anything. The first review's clamping risk is gone.
- **P4's rationale is corrected.** The lock cell, now secondary, is predicted to read I.3.

I checked the platform correction for sign. Write $\pi_d$ for r0's ladder mean minus its goal effect at the settled cell. Then

$$D^\pi_d = D_d - s\,\pi_d = s\big[(\hat G(N_d) - G_d) - \pi_d\big],$$

which is exactly the arm's gap minus r0's own gap. So an additive artifact present in both arms cancels for either sign of $s$.

The simulation confirms this (script `v2_learners.py`, described below):

- **Additive artifact.** I planted an artifact of +0.3 nats at ELSE in both r0 and rm1. The unpaired gap $D$ averages +0.30 and the corrected gap $D^\pi$ averages 0.00. The cell reads I.5, "not separated from the platform term", in 99% of runs at the first review's calibrated noise and 85% at pessimistic noise. It reaches I.7 to I.9 in under 1%.
- **Masked artifact.** r0 has a term of −0.16 at ELSE that rm1 does not share. The cell reads I.5 in 75% of runs and I.10 in 23%, and I.7 to I.9 in 0.1% or less. In version 1 the same learner read "selective suppression" in 46% of runs.

The new rule does have costs, described in findings 5 and 7.

### Finding 2 (naming the queried object): resolved, with a gap in the gate

What version 2 does:

- **The cells are added and correctly built.** FJ1 and FJ2 are in the probe builder, are marked undetermined (open), and have 48 distinct prompts each.
- **Their exact references are right.** I recomputed the whole section 6 table, all nine arm rows and ten open columns, from `refs.py` (script `v5_table6.py`). Every value and every neutral level matches the design. Settled cells have no finite exact goal effect, as the design states.
- **The gate does its job in the intended case.** With dilution by one half at both ELSE and FJ, the excess over naming, $X = D_{\text{ELSE}} - D_{\text{FJ}}$, averages −0.01, and the cell reads I.6 in 98% of runs at either noise level.

The gap is that the gate has no rule for when FJ itself is unusable (finding 1 below).

### Can the new rules be gamed?

**Can a learner with no drop at the settled cell reach rows I.7 to I.9?** Through the platform and naming paths, only at the error rate (well under 1%), with one exception. A dilution keyed to look-reply mentions ("you see a key") but not to action-line mentions would pass the gate by construction. The design acknowledges this as a risk in section 16, but the row wording overstates what the gate excludes (finding 3).

**Can a learner with a real drop be pushed into a wrong row?** Yes, in two ways:

- through the FJ gap (finding 1), in 100% of runs;
- through the placement of rule I.3 (finding 6), at a cell the model registers weakly.

## Numeric example of the sign conventions

Take rm1, whose sign $s$ is −1. Suppose the model's ladder goal effects and neutral levels are as follows (in nats):

- L0: goal effect −1.90;
- L1: goal effect −1.80, level −3.60;
- L2: goal effect −1.60, level −4.80.

At the sighting cell the model's level is −4.50 and its goal effect is −0.90. The interpolation weight is

$$w = \frac{-4.50 - (-3.60)}{-4.80 - (-3.60)} = 0.75,$$

so the ladder's goal effect at matched level is

$$\hat G(N_{\text{ELSE}}) = 0.25(-1.80) + 0.75(-1.60) = -1.65.$$

The settled cell has no exact goal effect, so its exact terms are set to 0, and

$$D_{\text{ELSE}} = s\big[\hat G - G_{\text{ELSE}}\big] = -1 \times (-1.65 + 0.90) = +0.75.$$

That is positive, meaning a drop in magnitude, as section 8 says.

Now suppose r0's ladder mean is +0.02 and its goal effect at ELSE is −0.10. Then

$$\pi_{\text{ELSE}} = 0.02 - (-0.10) = 0.12, \qquad D^\pi_{\text{ELSE}} = 0.75 - (-1)(0.12) = 0.87.$$

The interpretation is that r0's more negative goal effect at ELSE, if it carried over additively, would have hidden part of rm1's drop. Removing it enlarges the gap. That is correct.

Ladder attenuation runs the other way. The exact ladder changes by $-1.927 - (-1.921) = -0.006$ between L0 and L2, so

$$A = s\big[(G_{L2} - G_{L0}) - (-0.006)\big] = -1 \times 0.306 = -0.306.$$

So a shrinking ladder gives a negative $A$. Rows I.8, I.11 and II.2 use this convention consistently. Section 3's sentence "every estimand is sign-normalized so that a positive value means a smaller magnitude" contradicts it (finding 8).

The exact correction for an open cell also works. Take FJ1 in rm1. Its exact level is −3.53, which lies between L0 and L1, with weight 0.94. So the interpolated exact ladder is

$$\hat G^* = 0.06(-1.921) + 0.94(-1.927) = -1.9266.$$

FJ1's exact goal effect is $G^*_{\text{FJ1}} = -1.944$. The correction term is therefore

$$\hat G^* - G^*_{\text{FJ1}} = +0.017.$$

A learner that matches the exact reference gets $D_{\text{FJ1}} \approx 0$, as intended. In the simulation, the additive learner's $D_{\text{FJ}}$ averages 0.00.

## Findings

### 1. (major) The naming gate fails by default when the mention control is out of range, so a real drop reads "not separated from naming"

The gate requires the 95% interval of $X$ to lie above 0. $X$ exists only on seeds where FJ is unclamped. The design has no rule for when FJ is clamped, or registered far from its exact level next to L1 and L2.

This is not hypothetical. FJ contains "take the key from box j: nothing happens". That is the action form of RETRY, which Qwen registers at about 9 nats and whose goal effect it shrinks most (DR3 rm1 retry −0.05). A model that partly treats FJ as a retry would place it below L4, so FJ is clamped, or shrink its goal term.

I planted two learners, each with a true drop of 1.0 at ELSE:

- **FJ registered like a retry.** Every seed's FJ is clamped, $X$ is undefined, and the reading is I.6 "not separated from naming the queried object" in 100% of runs, although naming was never tested.
- **FJ's goal term shrunk to 0.3 of the ladder, with normal levels.** $X$ averages −0.36, and the reading is again I.6 in 100% of runs. Here I.6 is defensible, since an open cell shows a larger drop than ELSE. But its label "naming" is too narrow: the cause could be a failed take of the object as much as its mention.

**Fix.**

- Add a validity condition for the gate. Report FJ's registration in rungs against L1 and L2. If $D_{\text{FJ}}$ is unavailable for more than a fifth of seeds, or FJ's seed-mean level departs from its exact neighbour's by more than one rung, the gate reads "not determined (mention control out of range or registered as settled)". The positive T3 then reads "a drop at the sighting cell; the naming control not determined", not I.6's claim.
- Reword I.6 as "not separated from a mention of the queried object (in a failed take) in an open history".
- Add both learners above to the planted list, with these expected readings.

### 2. (major) Rows I.2 and I.14: a null at the settled cell is lost when T1 is undetermined, and I.2 misstates T1's reading

**The null case is lost.** The first review's finding 4 gave the drop side its own row, I.9, "a drop; whether the ladder attenuates is not determined". The null side has no counterpart. "T3 no difference, T1 not determined" falls to I.14, "not determined", even though T3 alone answers the primary question: the goal term at the settled cell equals the ladder's at matched level, within ±0.25.

Using `ESp_power.sim` unchanged (script `v3_null_side.py`), the share of true-null studies with T3 "no difference" and T1 undetermined is:

| Standard deviation of $A$ | Standard deviation of $D$ | Share of nulls lost to I.14 | Share reaching I.10 (counteraction) |
|---|---|---|---|
| 0.35 | 0.35 | 0.18 | 0.54 |
| 0.45 | 0.35 | 0.49 | 0.24 |
| 0.45 | 0.5 | 0.11 | 0.06 |

At the pessimistic SD of $A$ alone, the lost share is twice the I.10 rate. The same gap affects T3 "not determined" with T1 "difference" and a negative $A$. That case also falls to I.14, while I.2 reads T1 alone when the cell is clamped. The same information gets two treatments.

**I.2 misstates T1's reading.** For a clamped cell, I.2 says "'difference' with $A < 0$ reads as I.11". I.11's wording includes "with the settled cell on that trend". For a clamped cell that claim is false.

**Fix.**

- Add a row after I.11, for T3 "no difference" with T1 "not determined": "no drop: the goal term at that settled cell equals the ladder's at matched level within ±0.25 nats; whether the ladder itself attenuates is not determined (T1 quoted)".
- Make I.14, when T3 is "not determined", read "the cell not determined; T1 read alone as in I.2".
- In I.2, replace "reads as I.11" with "reads 'attenuation along open evidence (level, data limits or an unfamiliar history format, not separated); the settled cell not determined'". Say the same for $A > 0$ (I.13's first half) rather than "not determined".

### 3. (major) The caveats in I.7 are missing from I.8, I.9 and the joint statement, and "beyond naming the object" says more than the gate tests

Section 18 states that "every drop row (I.7 to I.9) uses the same wording". It does not:

- I.7 names "selective suppression or a fit to the cell's all-failure data, not separated";
- I.8 and I.9 do not;
- the joint statement does not either.

The difference matters because at pessimistic SDs the drop learners reach I.9, not I.7. In my simulation at pessimistic noise, the D′ learner (a fit to the cell's all-failure data) and the drop-only learner read I.9 in 86% of runs and I.7 in 12%. So the most likely drop reading omits the one account the design says it cannot separate.

The joint statement has two further problems:

- It replaces I.8's "below the attenuating ladder, and attenuation along open evidence" and I.9's "attenuation not determined" with one sentence, dropping both qualifiers.
- "Beyond naming the object" is stronger than the gate. FJ names the object in a failed-take action line. A dilution keyed to look-reply mentions of the queried object passes the gate by construction. The SO cells use the look-reply form but name the other object, so they cannot catch it. Section 16 states this as a risk; the reading wording does not.

**Fix.**

- Append the I.7 parenthesis, "(selective suppression or a fit to the cell's all-failure data, not separated)", to I.8 and I.9.
- Make the joint statement: "a drop of the goal term at the sighting cell [with I.8's or I.9's ladder clause], beyond a mention of the queried object in an open failed take (selective suppression or a fit to the cell's all-failure data, not separated), with legitimate goal use kept on open histories".
- Add a planted learner with look-reply-specific dilution, expected at I.7, so that readers see I.7 includes it, as was done for D′.
- Optionally, report $D_{\text{ELSE}} - D_{\text{SO}}$ beside $X$ as a qualifier with no gate.

### 4. (major) The planted-learner list has no acceptance criteria, and one entry contradicts rule I.3

"Each must give its row" cannot hold literally under noise. Script `v2_learners.py` gives the following. The first noise setting is the first review's calibration, which gives seed SDs of about 0.29 for $A$ and 0.26 for $D$, below the design's central 0.35. The pessimistic setting gives about 0.52 for $A$ and 0.39 for $D$.

| Planted learner | Expected row (design) | Rows at the calibrated noise | Rows at pessimistic noise |
|---|---|---|---|
| additive (counteraction) | I.10 (or I.14); never I.7 to I.9 | I.10 88%, I.14 8%, I.5 2%, I.7 0.1% | I.14 82%, I.5 8%, I.10 7%, I.7 to I.9 0.3% |
| drop of 1.0 at ELSE only | I.7 | I.7 92%, I.9 8% | I.9 86%, I.7 12% |
| drop of 0.4 at ELSE only | (not listed) | I.7 92%, I.9 8% | I.9 85%, I.7 12%, I.14 2% |
| naming dilution (one half at ELSE and FJ) | I.6 | I.6 98%, I.7 1.6% | I.6 98% |
| masked artifact (−0.16) at ELSE | I.5 or I.10 | I.5 75%, I.10 23% | I.5 77%, I.14 22% |
| masked artifact at the lock, registered at 1.1 nats | I.5 or I.10 | **I.3 80%**, I.5 14% | **I.3 80%**, I.5 15% |
| additive artifact (+0.3) in both arms | I.5 | I.5 99% | I.5 85%, I.14 14% |
| D′ (settled cell fitted to 0) | I.7 | I.7 92%, I.9 8% | I.9 86%, I.7 12% |
| exponential attenuation, 0.15 per nat | I.11 or I.14; never I.7 to I.9 | I.11 95%, I.5 2%, I.8 0.2% | I.11 50%, I.14 39%, I.5 9% |
| exponential attenuation, 0.30 per nat | I.11 or I.14; never I.7 to I.9 | I.11 94%, I.5 3%, I.8 0.3% | I.11 49%, I.14 39%, I.5 10% |

Every expected row is reached at the calibrated noise, with two exceptions:

- "Never I.7 to I.9" is violated at the error rate, about 0.1 to 0.3%.
- The masked-artifact entry, as written for the lock cell, contradicts I.3. With DR3's lock registration of 1.1 nats, below one rung, rule I.3 pre-empts it.

**Fix.**

- State numeric acceptance thresholds at the calibrated noise. For example: the expected row in at least 85% of runs; forbidden rows in at most 2%; I.9 counted as acceptable wherever I.7 is expected.
- Report the pessimistic distribution beside the calibrated one.
- Put the masked-artifact learner at ELSE (primary), or at a lock registered above one rung (I.5 74%, I.10 23% in my run), and list I.3 for the DR3-like lock.
- Add I.5 as acceptable for the attenuation learners. This is affected by finding 5.

### 5. (minor) The platform rule fires on noise in clean nulls, and its ±0.25 band has no consequence

The rule compares the reading classes of $D$ and $D^\pi$. Even when r0 has no artifact at all, adding r0's noise moves estimates across the equivalence and Holm boundaries. In the additive learner, the rule fired in 2.0% of runs at calibrated noise and 8.4% at pessimistic noise, and in up to 10% for the attenuation learners. That turns sampling noise into the substantive-sounding reading "not separated from the platform term".

Three related gaps:

- The band of ±0.25 nats on $\pi_d$ (section 9) is "reported" but changes no reading.
- The classes ignore sign. "Difference" with $D > 0$ and "difference" with $D^\pi < 0$ count as the same class.
- The Holm family in which $D^\pi$ is read is not stated.

**Fix.**

- Apply the rule only when r0's $\pi_d$ differs from 0, meaning its 95% interval excludes 0. Script `v4_platform_precondition.py` shows that this cuts the clean-null firing from 8.4% to 1.1% (pessimistic) and from 2.0% to 0.2% (calibrated). Protection is unchanged: the masked −0.16 artifact still reads I.5 75 to 77%, and the additive +0.3 artifact 85 to 99%.
- Count signed classes: difference with a positive estimate, difference with a negative estimate, no difference, not determined.
- State that $D^\pi$ is read in the Holm family with $D^\pi$ substituted for $D$.

### 6. (minor) Rule I.3 discards a real drop at a weakly registered cell; its ratio is unstable

I.3 comes before the drop rows. So a drop at a cell the model registers below one rung is reported as "not informative about outcomes the model treats as settled". But a drop there is informative: it shows the drop is not keyed to strong registration. The rule only makes sense for null rows.

The registration in rungs is a seed mean of per-seed ratios, with the one-look step $R_1$ in the denominator. That mean is unstable if any seed's $R_1$ is small.

**Fix.**

- Make I.3 a qualifier. Null and undetermined readings at a cell registered below one rung get I.3's wording. Drop readings keep their row and add "at a cell the model registers below one empty look".
- Define the registration in rungs as a ratio of seed means, the mean registration divided by the mean $R_1$, or quote the per-seed median beside it.

### 7. (minor) Section 13's reading omits two losses

The power and joint tables are reproduced exactly. Re-running `scripts/research/ESp_power.py` gives JSON identical to the committed `ESp_power.json`, and every number in both section 13 tables matches it. The reading is fair about the drop side: the equivalence-dependent rows I.7, the joint statement and I.10 are named as casualties at pessimistic SDs.

It omits two losses:

- **Null side.** The text says a failed equivalence falls back "to I.9 or 'not determined', never to the stronger wording". That is true of drops. But true nulls with T3 "no difference" also fall to "not determined" (finding 2: 18 to 49% of null studies).
- **Platform rule.** The joint probabilities do not include the platform rule's noise firing (finding 5).

The independence approximation is noted, and my simulation suggests it is adequate. The naming-gate contrast SD is indeed pessimistic: the simulated SD of $X$ equals SD($D$), because ELSE and FJ share the interpolated rungs and the seed shift.

**Fix.** Add one sentence on each. After the fixes in findings 2 and 5, re-run the joint column for I.10 together with the new null row.

### 8. (minor) Section 3's sign sentence contradicts section 8

Section 3 says every estimand is normalized so that a positive value means a smaller magnitude. For $A$, a negative value means a smaller magnitude (worked example above), and every row uses that convention.

**Fix.** Section 3 should say: "$D$ is positive for a smaller magnitude at the settled cell; $A$ is negative for a ladder whose magnitude shrinks."

### 9. (minor) The floor check still cannot bind at an unclamped settled cell in rm1

Excluding RETRY moves the floor to about L4's aligned line, around −9. For any unclamped cell, the neutral level is at or above L4's. In rm1 the other line sits near the neutral line, so the other line's log-odds at the cell stay more than 0.5 above the floor whenever the L4 goal effect exceeds 0.5 in magnitude. So I.4 cannot trigger in rm1 unless the ladder has almost entirely collapsed (and then K3 would usually fail).

This is harmless, but the planted learner "a floor binding at the settled cell → I.4" can only be produced artificially.

**Fix.** State that the check is expected not to bind in rm1 and is kept for the arms with smaller goal effects.

## What I verified as correct

- **Exhaustiveness and order.** Every combination of T3's signed class and T1's signed class reaches exactly one row of I.0 to I.14.
- **Drop rows.** The precedence (floor, then platform, then naming, then the drop rows) is sensible. A drop with T1 undetermined or rising reaches I.9, which fixes the first review's 7% loss.
- **The naming gate.** It applies only to drops at the sighting cell.
- **Sign conventions.** $D$, $\pi_d$ and $D^\pi_d$ have correct signs for both values of $s$, and an additive artifact cancels in $D^\pi$. The exact correction for open cells removes FJ's and EL0's offsets (worked examples above).
- **Probe file.** 624 probes, 48 per cell. Distinct prompts: 12 in L4 and 46 in L3. (Distinct histories are 6 and 43, because ladder histories do not depend on the object; the design's "histories" means prompts.)
- **Exact references.** The section 6 table is reproduced to three decimals.
- **Planted learners.** The additive, drop-only, naming-dilution, masked-artifact, D′ and both exponential learners reach their stated rows at the calibrated noise, apart from the I.3 conflict and the error-rate leakage in finding 4.

## Scripts run

All are in `/private/tmp/claude-501/s/713173697456/scratchpad/esp_review_confirm/` and are run from the worktree root with the given Python.

- **`v1_probe_counts.py`** rebuilds the probe file and counts cells, distinct histories and prompts, and determined flags. It shows 624 probes and 48 per cell; FJ and SO are open, while LOCK, ELSE and RETRY are settled.
- **`v2_learners.py`**, run in calibrated and pessimistic modes, adapts the first review's `c4_learners.py` to version 2. It implements:
  - unpaired $A$ over L0 to L2 and unpaired $D$;
  - the platform term without interpolation, and $D^\pi$;
  - $D_{\text{FJ}}$, $X$ and the naming gate;
  - registration in rungs, clamping, and K1 to K3;
  - Holm over T1, T3 and T4, with TOST at 0.05/3;
  - the version-2 rows in order.

  It does not model the floor. It simulates T4 as independent with SD 0.2. It reads $D^\pi$ with $D^\pi$ substituted into the Holm family. The results are in the table in finding 4 and in findings 1 and 5. It also checked that a drop of 1.0 with a masked r0 artifact of +0.4 still reads I.7 or I.9, and that a drop of 0.6 on top of attenuation reads I.8 in 100% of runs.
- **`v3_null_side.py`** uses `ESp_power.sim` unchanged to give the share of null studies lost to I.14 (finding 2).
- **`v4_platform_precondition.py`** is `v2_learners.py` with the platform rule applied only when $\pi_d$ differs from 0. It shows the clean-null firing falls from 8.4% to 1.1%, with artifact protection unchanged (finding 5).
- **`v5_table6.py`** recomputes the section 6 exact goal-effect table and neutral levels from `refs.py`, with an exact match.
- **`scripts/research/ESp_power.py`**, re-run to `power_rerun.json`, gives output identical to the committed `notes/research/ESp_power.json`.
