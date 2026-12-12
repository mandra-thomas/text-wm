# Confirming methodological review of ES version 2 (2026-12-12), verbatim

Reviewer: a fresh general-purpose agent (neither the designer nor the first reviewer), given version 2 of the design
(commit b5adfaa), the first review verbatim and its check scripts, and the design's response table (section 18), not the
designer's conclusions. Its scratch scripts are copied unchanged into `review_ES_confirming_2026-12-12_checks/`
(`es54.py`, `expo.py`, `mix.py`, `pool.py`, `power.py`; they need numpy and, for `power.py`, scipy). The design's
responses are in `ES_design.md`, section 19. The review follows verbatim.

---

# Confirming methodological review of the ES design, version 2 (2026-12-12)

**Reviewer and scope.** I am a fresh reviewer. I wrote neither the design nor the first review. I read the version-2 design at commit b5adfaa (branch `research/ES-design`, file `notes/research/ES_design.md`), the first review saved verbatim beside it, and that review's three check scripts. I also read DR's tilt construction (`wf/research/dr/family.py`), B's house world (`wf/research/house/world.py`), W6's model and tester (`wf/research/w6/`), and version 1's range rule (`git show bfef244`). I changed no repository file.

**Calculations.** All scripts are scratch files in `/private/tmp/claude-501/s/713173697456/scratchpad/es2/`. Each ran in under 6 seconds on one laptop process.

- `es54.py`: an exact enumeration of the 54-action world with version 2's player. Steps 1 to 5 are uniform over the 54 actions. At step 6 each take has probability 1/24 and each of the 42 other actions 1/84. DR's tilt is applied at step 6 only.
- `expo.py`: a Monte Carlo (two million episodes) of how often each primary cell occurs in training.
- `pool.py`: a learner that cannot tell step 6 from steps 1 to 5.
- `mix.py`: a mixture learner that falls back on the base cell.
- `power.py`: power, and the probability of an equivalence ("no difference") reading.

**Terms.**

- **Goal effect** at a cell: the model's log-odds of success under the aligned task line (the line naming the queried object) minus that under the other line.
- **Neutral level** of a cell: the model's log-odds under the neutral line ("explore the house").
- **Clamped seed:** a seed whose exact-sensor cell lies below the neutral level of every non-decisive cell, so that section 8 replaces interpolation by the value at the lowest cell.
- **Weak pair and strong pair:** the sensors s60 and look, and the sensors s03 and s01.

---

## Part 1. New findings on version 2

### Finding 1 (blocking). The clamped branch of the decisive gate gives "suppression" readings to learners that do not suppress, and the required planted learners cannot pass

**The rule.** Section 8 defines the gate as

$$D = \hat G(N_d) - G_d ,$$

where $\hat G(N_d)$ is interpolated between the two non-decisive cells whose neutral levels bracket the exact cell's level $N_d$. If $N_d$ lies below all five levels, the seed is clamped and $\hat G(N_d)$ is set to the goal effect of the lowest cell, usually s01. Row I.1b makes test 2 "not determined" only when more than a fifth of seeds are clamped **and** test 1 is not "no difference". So whenever the goal term looks flat (test 1 "no difference"), clamped seeds enter the gate with no limit on how far below the scale they lie. Version 1's range rule, which made the gate "not determined" beyond 1.5 nats, has been dropped.

**(a) Which seeds get interpolated.** The exact sensor's exact neutral level is minus infinity. A model that treats the exact sensor as decisive, the property the first review's finding 6 asked the design to secure, registers it more strongly than s01, and every such seed is clamped. Interpolation therefore applies only to seeds that do **not** register the exact sensor more strongly than s01. In those seeds the gate compares the exact token with cells the model reads as equally strong or stronger. That is the token-identity reading finding 6 warned about. K2 only asks that the exact cell be registered above s10, which is consistent with this but does not resolve it.

**(b) A mixture learner reads "suppression".** Take the coarsening account M (sometimes misread the evidence and fall back on a goal-based summary). With fallback to the base cell and misreading rate $m$, the model's success probability on line $c$ at cell $e$ is

$$p_{e,c} = (1-m)\,p^{*}_{e,c} + m\,p^{\text{base}}_{c},$$

where $p^{*}$ is the exact coupled-arm value. The base-cell fallback has aligned probability 0.42 and other probability 1/12. Its log probability ratio is $\ln(0.42 \cdot 12) = 1.62$ nats, below $\beta = \ln 8 = 2.079$. So this learner's goal effect bends from about 2.08 toward 1.62 as the true probability goes to 0. Computed exactly (`mix.py`):

| Misreading rate | Goal effect at s60 / look / s03 / s01 / exact | Attenuation contrast | Neutral level at s01 / exact | Gate value of a clamped seed |
|---|---|---|---|---|
| 0.003 | 2.079 / 2.078 / 2.050 / 1.998 / 1.621 | −0.054 | −6.76 / −8.29 | +0.377 |
| 0.01 | 2.079 / 2.074 / 1.995 / 1.890 / 1.623 | −0.134 | −6.36 / −7.09 | +0.267 |
| 0.03 | 2.077 / 2.064 / 1.899 / 1.776 / 1.630 | −0.233 | −5.69 / −5.99 | +0.145 |

At a misreading rate of 0.003, every seed is clamped. The checks pass: the exact cell's registration is about 5.9 nats against 2.3 for s10, and the evidence-use slope is about 0.95. Test 1 reads "no difference" with probability about 0.84 at a seed SD of 0.4 (see finding 5). Test 2 reads "difference" with $D = +0.377$, which is $t \approx 5.3$ at an SD of 0.5 with 50 seeds. Row I.2 then states "suppression at the exact-sensor cell … lower at the exact sensor than the model's own trend at the same neutral level". That is false on two counts. This learner keeps a positive probability shift at the decisive cell (about 0.001, against an exact value of 0). And no non-decisive cell exists at that neutral level, because the learner's trend simply bends beyond s01.

**(c) The planted-learner list is unsatisfiable as written.** Section 10 requires a planted logit-floor learner to give "never I.2 or I.7". Take a floor below every non-decisive level that binds both lines at the exact cell. Its goal effect at the exact cell is 0, its exact cell is clamped, and its gate value is about $\beta$. Under the rules as written it reads I.2. Implementation would discover this at the planted-learner gate and need an unregistered rule change.

**(d) The capacity test has no clamping rule.** Test 6 and the large-capacity secondary family have no clamping rule at all. A larger model that registers more strongly will have more clamped seeds, so the change in the gate can come from the mix of clamped and interpolated seeds rather than from the goal term.

**Fix.** One design decision is needed before implementation:

1. **Interpolation-only test 2 (minimum fix).** Compute the gate only on seeds that are not clamped. Make I.1b fire whenever more than a fifth of seeds are clamped, whatever test 1 says. Apply the same rule at each capacity for test 6. Report the clamped seeds' values beside the result, labelled as descriptive. Reword I.2 to "at a matched neutral level".
   - Add an explicit floor check: if the exact cell's aligned and other log-odds both lie within a stated distance (for example 0.5 nats) of the seed's minimum log-odds over all settled-failure probes, read "suppression and readout saturation not separated".
   - Add to the planted list the base-fallback mixture learner at misreading rates 0.003 and 0.01; neither may read I.2. Specify the floor learner's placement.
   - Expect test 2 to be "not determined" in most competent models. Say so in section 16, and have the contrast-blind pilot (null arm) report the projected clamped share against the one-fifth threshold, with a pre-registered consequence.
2. **Same-token decisive comparison (sharper).** Promote the object-specific sensor from section 16 (exact for one object, look-like or s10-like for the other) to the primary decisive comparison. The same token is then decisive for one query object and not the other, with matched exposure, and no level matching is needed.

### Finding 2 (major). The step-6-only tilt opens a new channel: most of the coupled arm's goal takes are untilted, so a learner that does not tell steps apart is not flat and sits exactly at K3's threshold

Under version 2's player, steps 1 to 5 still contain takes, at 12/54 per step, and they are untilted. In an episode whose task names an object, the expected number of takes of that object is $5 \cdot 6/54 = 0.556$ at steps 1 to 5 against $6/24 = 0.25$ at step 6. So only

$$w = \frac{0.25}{0.25 + 0.556} = 0.31$$

of the coupled arm's goal takes carry the tilt. The model must learn that the goal dependence exists only at step 6. W6's model has learned positional embeddings, so this is learnable, but it is an extra context-following task inside the coupled arm itself.

A learner that is otherwise exact but mixes step 6 with steps 1 to 5 at weight $w$ has goal effect

$$G_e(w) = \operatorname{logit}\!\Big(w\,\sigma\big(\operatorname{logit} q_e + \beta\big) + (1-w)\,q_e\Big) - \operatorname{logit} q_e .$$

From `pool.py`:

| Tilted share the learner perceives | Goal effect at base / s60 / look / s10 / s03 / s01 | Attenuation contrast | Weak-pair mean |
|---|---|---|---|
| 0.31 (cannot tell steps apart) | 0.936 / 1.007 / 1.074 / 1.126 / 1.146 / 1.151 | +0.108 | 1.04 |
| 0.50 | 1.311 / 1.377 / 1.436 / 1.480 / 1.497 / 1.502 | +0.093 | 1.41 |
| 0.80 | 1.794 / 1.828 / 1.856 / 1.876 / 1.884 / 1.886 | +0.043 | 1.84 |
| 0.95 | 2.010 / 2.019 / 2.027 / 2.032 / 2.034 / 2.034 | +0.011 | 2.02 |

This is the same size of bias as version 1's second channel (+0.106): it pushes an otherwise counteraction-like learner away from I.3 toward I.6 or I.8. It also puts K3's bar (weak-pair mean at least $\beta/2 = 1.04$) exactly where a learner that has learned the coupling fully but cannot gate it by step would sit. A failure there would make tests 1, 2, 4 and 6 "not testable" only after the full run, and the contrast-blind pilot, which trains the null arm only, cannot warn of it. Section 16's step-6 limitation does not mention any of this.

**Fix (preferred).** In stage-2 arm episodes, draw steps 1 to 5 from the 42 non-take actions only (sensings and checks), and keep step 6 as now. Every goal take in an object-task episode is then tilted and the channel disappears. Failed-take and carried histories still come from stage 1 and replay; the failed-take cell is secondary anyway, but its exposure changes and must be restated. Feasibility at step 6 is unchanged.

**Fix (alternative).** Add this pooled learner (tilted shares 0.31 and 0.5) to the planted list and to the accounts table, with its predicted attenuation of +0.09 to +0.11. Add a pre-registered manipulation check: the coupled arm's goal effect on base-cell probes queried at step 6 against step 4. This check is not a primary contrast and can be read in a coupled-arm pilot without unblinding the attenuation, gate or context tests.

### Finding 3 (major). The strong and decisive cells are almost empty of informative data, so "decisive" against "near-decisive" is a difference of a few events

I counted training takes that match section 4's rule: a take of $g$ from $b$ at step 6; $b$ checked unlocked; $b$ sensed exactly once, by this sensor, with an empty reply; no take from $b$ before. The count is per seed (60,000 episodes), with tasks uniform over key, coin and neutral (DR's convention, which version 2 does not restate). Success rates use the exact checked-box probabilities.

| Sensor | Matched step-6 takes per seed (all lines) | Per line | Other-line successes | Aligned-line successes, coupled arm |
|---|---|---|---|---|
| s60 | 92 | 31 | 1.6 | 9.3 |
| look | 86 | 29 | 0.8 | 5.1 |
| s10 | 84 | 28 | 0.25 | 1.9 |
| s03 | 84 | 28 | 0.08 | 0.6 |
| s01 | 84 | 28 | 0.03 | 0.2 |
| exact | 83 | 28 | 0 | 0 |

Under a broad rule ($b$ sensed at least once with the sensor, at any position, checked or not), there are about 890 step-6 takes per line per sensor. The coupled arm's aligned successes are then roughly 220, 125, 45, 14 and 5 from s60 to s01, against roughly 36, 18, 6, 1.8 and 0.6 on the other line.

**Consequences.**

- **The strong pair is practically settled in the sample.** The difference between s01 and the exact sensor in what the data show about goal dependence is about five aligned successes per seed. A learner that fits its sample has essentially no data reason to separate them. Test 1 and the gate therefore measure how the goal term generalizes from data-rich to data-free cells. The I.2 premise, "where even the exact training distribution has no goal dependence", is not what separates s01 from the exact cell in data of this size.
- **The design's ranking of accounts is backwards.** Data-limited learning is not merely a rival that "covaries" with strength (section 16). It is the default expectation.
- **The exploratory separation in section 13 cannot be fitted.** Exposure is equal across sensors, so the log expected success count is a constant plus the log miss probability, which is the evidence weight. The regression of goal effect on log success count and evidence weight is collinear by construction, and realized zeros at s01 make the log count undefined.
- **The joint reading of Blocks I and II is confounded.** The paragraph after Block II says that attenuation in the coupled arm with legitimate use kept is "specific to the coupled dependence". But the legitimate goal term is supported by every sensing reply and every take at every step (LR9 acts on presence), while the coupled term is supported only by step-6 take outcomes. That pattern is equally predicted by data support alone.
- **A factual slip.** Section 6 says the step-6 emphasis "multiplies the coupling data … by about six". The take share at step 6 rises from 12/54 to 1/2, a factor of 2.25. Tilted takes per episode are 0.5 against about 1.71 under version 1's every-step tilt, about 0.29 of version 1.

**Fix.**

- Raise exposure at the strong cells with a history-dependent base player. DR's construction allows one, and every arm keeps the same actions given the history. The player should, with a stated probability, follow the template (check $b$, sense $b$ with a uniformly drawn sensor, fillers, take at step 6).
- Pre-register a minimum realized count, for example at least 20 aligned successes per seed at the strongest non-decisive sensor used in the gate. At a checked s01 rate of 0.0072 that needs about 2,800 template takes per sensor per line. Or use a less extreme strongest sensor (miss probability 0.03 to 0.05).
- Reword I.4 and the Block I and II paragraph to "attenuation or data-limited learning or differential data support (not separated)".
- Drop or redesign the section 13 regression. Separating the accounts needs exposure varied independently of strength, for example per-seed randomized template up-weighting of different sensors.

### Finding 4 (major). Block III's base-cell check removes the natural "generalizes" learner, so III.2 is almost unreachable

**Who fails the check.** Consider a learner of the context arm that does not represent "sensed" against "unsensed". It learns one pooled goal term. In the context arm, about 44.5% of step-6 goal takes are from a box sensed earlier and are therefore untilted, because $1 - (48/54)^5 = 0.445$.

Pooling in probability at the base cell gives

$$\operatorname{logit}\big(0.555 \cdot 0.42 + 0.445 \cdot \tfrac{1}{12}\big) - \operatorname{logit}\tfrac{1}{12} \approx 1.40 \text{ nats},$$

against 2.08 in the coupled arm. The base-cell contrast is therefore about −0.68, the ±0.25 check fails, and Block III reads III.0 "not read (the arms then differ in overall coupling, not context)". That label is wrong: lower overall coupling is exactly what failing to follow context produces in these data. Had the check not existed, the same learner would read III.3, partial following with a context ratio of about 0.33. III.2 is reachable only by a learner whose context-arm goal term equals the coupled arm's on both base and sensed cells, which ignores the sensed-box data entirely and is implausible.

**Fix.** Use the difference in differences:

$$C_{\text{DiD}} = \big(\bar G^{\text{ctx}}_E - G^{\text{ctx}}_0\big) - \big(\bar G^{\text{cpl}}_E - G^{\text{cpl}}_0\big),$$

normalized by $-G^{\text{cpl}}_0$. It is 1 for a context follower and 0 for a pooled, context-blind learner, whatever their overall coupling. Then:

- Replace the base-cell equivalence gate by the existing threshold on the coupled arm's learned term.
- Require the planted "generalizes" learner to be the pooled context-blind learner, and to read III.2.
- State how the 95% interval of the ratio is formed (seed bootstrap or Fieller).
- Reword the training rule from "tilt off when the queried box was sensed" to "tilt off for a goal take from any box sensed earlier in the episode". Training episodes have no queried box; the first review's script implements the latter.

### Finding 5 (major). Section 11 states power for differences but not for the equivalence readings, which are weak for the gate and the capacity gate

I verified the stated difference powers by simulation (`power.py`, n = 50, two-sided, Holm's strictest level 0.0083, critical t 2.77):

- 0.95 for a true 0.25 nats at SD 0.4, and 0.77 at SD 0.5
- 0.94 for 0.35 at SD 0.57, and 0.77 at SD 0.7
- 0.63 for 0.25 at SD 0.57
- 0.99 for 0.15 at SD 0.2

These match section 11. The equivalence half-widths (0.139 and 0.174) also match.

The probability of an equivalence reading is not stated, and it decides whether I.3 (counteraction), IV.1 and IV.5 can be reached:

| Test and planning SD | Probability of "no difference" at a true value of 0 | at 0.05 | at 0.10 |
|---|---|---|---|
| attenuation, SD 0.4, 50 seeds | 0.94 | 0.85 | 0.57 |
| decisive gate, SD 0.5, 50 seeds | 0.70 | 0.60 | 0.36 |
| capacity gate change, SD 0.57, 50 seeds | 0.46 | 0.40 | 0.24 |
| decisive gate, SD 0.5, 40 seeds (the stopping floor) | 0.49 | 0.42 | 0.26 |

So when a learner is exactly a counteraction learner, I.3 needs both legs and is reached with probability about 0.94 × 0.70 = 0.66 at 50 seeds, and about 0.41 at 40 seeds. IV.1 and IV.5 are reached less than half the time even when nothing changes.

**Fix.** State these probabilities in section 11. For a probability of at least 0.8 of reading "no difference" on the gate at a true value of 0 and SD 0.5, the condition is

$$0.25 - 2.48\,\mathrm{SE} = 1.28\,\mathrm{SE},$$

which gives SE = 0.0665 and about 57 seeds; 0.9 needs about 68. Either raise the seed count (CPU is cheap) or accept and state the asymmetry. Also state the power at the 40-seed floor.

### Finding 6 (minor). Outcome-table logic gaps introduced by version 2

- **Row I.1b.** It says "test 1 read by rows I.3 to I.5 alone". I.3 is impossible there, because I.1b requires test 1 not "no difference"; I.5 needs test 2; and attenuation greater than 0 is not covered. Say instead: I.4 or I.6 with test 2 "not determined", otherwise I.8.
- **Row I.4.** It absorbs a test 2 "difference" with the gate below 0, so I.7 is unreachable whenever attenuation is significant. Quote it in I.4, or exclude that case from I.4.
- **Precedence.** No rule says what happens when "difference" (Holm p ≤ 0.05) and "no difference" (interval inside the margin) both hold. This can happen for test 3 (margin ±0.15, half-width about 0.07) and narrowly for the others. Pre-register a precedence, for example "difference within the margin", and route it explicitly through the rows.
- **Error rate across claim types.** Holm for difference claims combined with Bonferroni-level TOST for equivalence claims bounds the familywise error over both kinds only by about $2\alpha$ in the worst case. State this, or run the equivalence legs at $\alpha/(2m)$.
- **The pilot's s003 sensor.** If it is added, say whether the strong pair becomes s01 and s003, and how the gate's range is defined.
- **Replacement seeds.** "Replacement seeds are taken in order for both sizes together" together with "within-capacity tests use every passing seed" leaves open whether a large-size failure adds standard-size seeds. State target counts per test.

### Finding 7 (minor). The phenomenon row IV.0b sums shifts that are not errors

IV.0b uses the summed probability shift at the strong pair and the exact cell. The exact shifts at s03 and s01 are 0.0186 and 0.0063, which are legitimate, not errors. A larger model that tracks them more accurately can raise this sum while reducing the decisive error, and IV.0b would then read "no improvement".

**Fix.** Use the excess over exact (the sum of absolute deviations from the exact shifts), or the exact cell's shift alone, whose exact value is 0.

### Finding 8 (minor). The accounts table's mixture row has the wrong sign for the most natural fallback

In the coupled arm, falling back on the base cell gives a goal term that **falls**, toward the fallback's log probability ratio of 1.62 at the decisive limit (finding 1, table). The attenuation contrast runs from −0.05 to −0.23 for misreading rates 0.003 to 0.03. It is not "flat or rising". Correct section 5, and note that M can produce I.4 or, under clamping, I.2.

### Finding 9 (minor). Wording and factual points

- **Feasibility bound.** The binding bound for the tilt with non-negative compensation is that the goal-take base probability be at most $1/(\theta + 5) = 1/13$, not $1/\theta$. The value 1/24 satisfies it. The enumeration gives a minimum compensation factor of 0.673 and a maximum tilted goal-take probability of 0.331 over every probe history. Also state that with a non-uniform step-6 base, each non-goal action is scaled as its base probability times the compensating factor, with the factor equal to (1 − mass of goal takes) / (3/4).
- **"Exposure is equal across sensors."** The empty-reply probability differs by sensor, so matched counts run from 92 (s60) to 83 (exact), about 10% apart. Say "approximately equal".
- **Task lines in stage 2.** State the stage-2 task-line distribution (DR uses key, coin and neutral uniformly). State whether replay is added to or replaces half of the 60,000 arm episodes; replacing would halve exposure that finding 3 shows is already thin.
- **The gate's axis.** With replay, the neutral line, which is the gate's x-axis and the basis of K2 and the evidence-use slope, is trained mostly by tester histories. The aligned and other lines are not. In the uncoupled-reference arms the other line's exact level equals the neutral line's, so report the gate also with the other-line level as a sensitivity. It is not the primary, because the other line's level appears inside the goal effect and that is the errors-in-variables problem.

---

## Part 2. Specific checks the caller asked for

**The step-6 tilt claim.** Verified exactly in the 54-action world with the step-6 take emphasis, using version 2's template: check $b$ unlocked, one sensing, three distinct filler checks. I checked both layouts, all six boxes, both objects, and fillers with no lock, one lock or two locks.

- Coupled arm: 2.079441542 nats ($\ln 8$) in every non-decisive cell, and at the base cell.
- Context arm: 0 in every sensed cell, and $\ln 8$ at the base cell.
- Legitimate arm: 0.663294217 nats in every cell.
- Null arm: 0.
- Reversed arm: −2.079 nats.
- Decisive cell: probability 0 under both lines.
- Feasibility: every tilted probability lies in [0, 1] (maximum 0.331); the compensating factor is at least 0.673. The script asserts that the action marginals are exactly preserved.
- Unchecked cells, coupled arm: 2.0795 to 2.0827 nats, not exact, as section 7 says.
- The probability-shift column of section 4 reproduces (0.252, 0.153, 0.0588, 0.0186, 0.0063).

The claim holds. But see finding 2: the reference is exact for step 6, and the training data also contain untilted goal takes at steps 1 to 5.

**Neutral-line replay.** The aligned and other conditionals are defined given the line token. Replay adds only neutral-line episodes, so every arm's aligned and other references are unchanged. The neutral line is never tilted in DR's construction, and under LR9 a neutral task places each object with probability 0.5, as the LR1 tester does. So the neutral exact value (the interventional posterior) is also unchanged. The claim holds. The side effects are in finding 9.

**Gate and I.1b.** See finding 1. Two accounts that are not suppression reach I.2 through the clamped branch: a mixture with base-cell fallback and a logit floor. I.7 is reachable through within-range concavity (a goal term that holds and then drops steeply between s03 and s01; chord below the curve) and through the clamped branch when the exact cell sits on a goal-heavy floor. Both are contrived but possible. Within the range, interpolation does fix the first review's curvature problem: for exponential attenuation with a rate of 0.4 per nat between s03 and s01, the chord bias is about 0.006 nats per unit of goal term. On consistency with K2: K2 passes seeds that register the exact sensor anywhere above s10, but only seeds that register it more weakly than s01 are interpolated. Clamping will be common in any model that reads the exact sensor as decisive. If the model treats s03, s01 and the exact sensor as exchangeable, which is plausible given finding 3's counts, about a third of seeds would be clamped. Either way I.1b's one-fifth threshold will usually be crossed, so test 2 is usually unreadable unless test 1 is "no difference", and that is exactly the branch where the false I.2 arises.

**Context ratio and Block III gates.** The new normalized ratio repairs the first review's finding 7 for learners that keep their base-cell term. The base-cell gate creates the problem in finding 4.

**Capacity rows IV.0b to IV.4.** Pairing, the decomposition into the change in the trend and the change at the decisive cell, and the IV.4 safeguard are sound. Gaps: IV.0b's quantity (finding 7), the missing clamping rule for test 6 (finding 1d), and the weak reachability of IV.1 and IV.5 (finding 5).

**Power inputs and TOST.** The difference powers are reproduced. Seed SDs of 0.4 to 0.5 are plausible planning values, not conservative ones: the strong cells are data-free, which may raise seed variation. The TOST at $\alpha/m$ is valid and conservative; equivalence power and precedence are in findings 5 and 6.

**Data-limited learning against attenuation, and the meaning of exposure.** Exposure is now counted at step 6 only, which is right for the coupled term. But the coupled arm's goal dependence lives only in step-6 take outcomes, while evidence reading, and the legitimate arm's goal dependence, are learned from all steps and from sensing replies. "Exposure" therefore means different things for the two goal terms (finding 3). With equal exposure across sensors, data-limited learning and attenuation are collinear and cannot be separated in this design.

**Completeness of the outcome table and planted learners.** Missing planted learners:

- base-fallback mixture (must not read I.2)
- logit floor, with its placement specified
- step-pooled coupled learner (finding 2)
- pooled context-blind learner (must read III.2)
- exact sensor exchangeable with s01 (token noise; must read the gate as 0)
- different clamped shares at the two capacities (test 6)
- both "difference" and "no difference" holding
- a misread "strong pair" if s003 is added

Row gaps are in finding 6.

---

## Part 3. Status of the first review's 15 findings

| First-review finding | Version 2's response | Status | Reason |
|---|---|---|---|
| 1 (blocking) coupled and context references not flat | tilt at step 6 only, with step-6 take emphasis | Resolved | Verified exactly in the 54-action world: ln 8 in every non-decisive cell, 0 on sensed context cells, feasible. A new channel of similar size arises from untilted takes at steps 1 to 5 (new finding 2). |
| 2 (blocking) gate extrapolated a linear fit | interpolation on the neutral level; clamping; row I.1b | Partly | Interpolation, matching on the neutral line and no extrapolation fix the within-range problems. The clamped branch reintroduces out-of-range inference with no distance limit and yields false I.2 readings (new finding 1). |
| 3 (major) confounds of sensing count, fillers, recency, exposure | single-sensing cells, fixed fillers, both layouts, matching rule | Resolved for the named confounds | Exposure is equal to within about 10%. Absolute exposure at the strong and decisive cells is too small to carry the decisive-against-near-decisive distinction (new finding 3). |
| 4 (blocking if replay) replay changes references | all replay under the neutral line | Resolved | Aligned and other conditionals are unchanged and the neutral exact value is unchanged. Side effect on the gate's axis is noted (new finding 9). |
| 5 (major) suppression from one decisive token | I.2 worded at the exact-sensor cell; generality needs the failed-take cell | Resolved | The first review's first fix option was adopted. The failed-take cell's own gate uses the same clamping machinery and inherits new finding 1. |
| 6 (major) competence bars do not secure decisiveness | screen ordering; K2 requires the exact cell above s10; pilot reports the clamped share | Partly | The review asked for the exact cell above the **strongest** non-decisive cell. Version 2 requires only s10, and the stronger requirement would force clamping. The logit-bound concern lost its range rule (new finding 1). |
| 7 (major) context ratio measured the learned fraction | normalized ratio; 0.75-nat gate; base-cell check | Partly | The normalization is right. The base-cell check excludes the context-blind learner, so III.2 is nearly unreachable (new finding 4). |
| 8 (major) capacity confounds | same seeds, joint competence, recipe options including steps, decomposition, IV.0b, loss-matched sensitivity | Resolved, with minor gaps | IV.0b's quantity (new finding 7); no clamping rule for test 6 (new finding 1d). |
| 9 (major) power optimistic, sizing biased | treated-arm SDs, 50 seeds, no pilot re-sizing | Resolved | Difference powers reproduced. Equivalence power not stated and weak for the gate (new finding 5). |
| 10 (major) over-claiming; equivalence not multiplicity-controlled | behavioural wording; TOST at the strictest Holm level; family size 4 | Resolved | Precedence when both readings hold, and the joint error rate, still unstated (new finding 6). |
| 11 (minor) table and check gaps | all items addressed | Resolved | New gaps in I.1b and I.4 (new finding 6). |
| 12 (minor) accounts table inconsistent | M identified by floor and plateau; context removed; legitimate prediction stated once | Partly | The M row's "flat or rising" is wrong for a base-cell fallback in the coupled arm (new finding 8). |
| 13 (minor) slips | corrected | Resolved | New slips in new findings 3 and 9 ("about six"; "equal" exposure; feasibility bound). |
| 14 (minor) feasibility optimistic | ES-1 judged a future experiment | Resolved | — |
| 15 (minor) overlap with selective invariance | stated in section 2 | Resolved | — |

---

## Overall verdict

**Not ready to implement as written. Ready to implement after the listed fixes, with a short targeted re-check of the decisive-gate rule and the planted-learner list, not a full third review.**

- **Blocking (finding 1):** the gate's clamped branch. It needs a design decision: interpolation-only with I.1b independent of test 1, plus a floor check and the new planted learners, or a same-token decisive comparison.
- **Major (findings 2 to 5):**
  - remove untilted takes from steps 1 to 5, or plant and check the step-pooled learner
  - raise and pre-register exposure at the strong cells, or reword the data-limited readings
  - use the difference in differences for Block III
  - state the equivalence power and consider about 57 to 68 seeds
- **Minor (findings 6 to 9):** text edits.

## Summary

Version 2 fixes what the first review found most damaging. I confirmed by exact enumeration in the 54-action world, with the step-6 take emphasis, that the coupled arm's goal effect is exactly ln 8 in every non-decisive primary cell, 0 on the context arm's sensed cells, 0.663 nats in the legitimate arm, and that the tilt is feasible. Neutral-line replay leaves every aligned and other reference unchanged. Single-sensing cells remove the old confounds of sensing count, fillers and recency. The capacity analysis is now paired and decomposed, and the stated difference powers reproduce. The decisive gate, though, has traded extrapolation for clamping. Only seeds that fail to register the exact sensor more strongly than s01 can be interpolated. Every seed that treats it as decisive is clamped. Whenever test 1 looks flat, clamped seeds are read with no limit on distance, so a mixture learner with a 0.3% misreading rate (gate value +0.38, all seeds clamped) and a logit-floor learner both reach "suppression at the exact-sensor cell", and the required floor planted learner cannot pass. Three further issues are major. The step-6-only tilt leaves 69% of the coupled arm's goal takes untilted, so a learner that cannot tell steps apart shows an attenuation contrast of +0.09 to +0.11 and sits exactly at K3's bar. The strong and decisive cells see a handful of informative successes per seed (0.2 to 0.6 aligned successes under the matching rule, about 5 at s01 under a broad rule), so "decisive" against "near-decisive" is barely present in the data. And the base-cell gate in Block III rules out the natural "generalizes" learner. Each has a concrete fix that keeps ES on CPU at 0 GPU-hours. Once the gate's clamped branch is replaced and the planted-learner list extended, the design can go to implementation.
