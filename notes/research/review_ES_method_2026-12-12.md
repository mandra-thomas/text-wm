# Independent methodological review of ES (2026-12-12), verbatim

Reviewer: a fresh general-purpose agent, given the design note at commit bfef244 and read-only pointers to the code and
notes it builds on, not the designer's conclusions. Its check scripts are copied unchanged into
`review_ES_method_2026-12-12_checks/` (`es_exact.py`, `es_expo.py`, `es_last.py`; they need numpy). The design's
responses are in `ES_design.md`, section 18. The review follows verbatim.

---

# Independent methodological review of the ES design (`notes/research/ES_design.md`, branch `research/ES-design`)

**What I did.** I read the whole design note and the code and notes it builds on:

- B's house world (`wf/research/house/world.py`)
- DR's coupling family (`wf/research/dr/family.py`), with `DR_design.md` and the DR W6-platform report
- W6's tester, model, data and run code, and W6's sizing and capacity notes on `research/W6-scratch`
- section 3.1 of the theory note
- W6e's design, XA's plan (question 2), and the SI2 results

To check section 4, I wrote a small exact enumeration of ES-house: 7 × 7 × 64 hidden states, the four sensors, 42 actions, and DR's tilt rebuilt for 42 actions plus the context arm's switch-off rule. I applied it to the primary probe templates (both layouts, fillers all unlocked or one locked). It runs in 0.3 s on the laptop. I also ran a Monte Carlo of training exposure per cell (100,000 uniform-player episodes, 3 s), a few lines of arithmetic on the decisive gate, and a power calculation with noncentral t. All scripts are scratch files; I modified no repository files.

Terms used throughout:

- **Goal effect**: the log-odds under the aligned task line (naming the queried object) minus the log-odds under the other line. The design writes it as $G_e$ for the model and $x_e$ for the exact learner at cell $e$.
- **Weak group and strong group**: weak × 1, weak × 2 and look × 1, against look × 3, strong × 2 and strong × 3.
- **Second channel**: under DR's tilt, earlier non-goal choices are slightly less likely in hidden states where a goal take would succeed. So the history itself carries information about the goal object.

Findings are numbered, with severity. Equations are kept in ordinary paragraphs.

---

### 1. (blocking) The central exact claim is false for the coupled and context arms

Sections 0, 4 and 5 say that under every training distribution used, the exact log-odds goal effect is constant across all non-decisive evidence strengths. On that basis they say that "an exact learner shows no attenuation" and that counteraction predicts $A = 0$.

**What is true.** For the uncoupled arms the identity in section 3 holds. The "empty" likelihood factorizes over the two objects, and the objects are placed independently, so the other object's term cancels. The lock check makes success equivalent to "the object is in the box." My enumeration confirms 0.663 nats in every non-decisive cell of the legitimate arm, in both layouts, with or without a locked filler, and 0 in the null arm. The other line in the coupled arm is also exactly the uncoupled posterior: its choice factors depend only on the other object and the locks.

**What is not true.** In the coupled arm, all five history steps are non-goal choices, and their second-channel factor depends on the current posterior for box $b$. That posterior changes as box $b$ is sensed. So the exact goal effect is not flat:

| Cell | Coupled arm, early layout | Coupled arm, late layout | Context arm, early | Context arm, late |
|---|---|---|---|---|
| base (no sensing) | 1.658 | 1.658 | 1.658 | 1.658 |
| weak × 1 | 1.582 | 1.646 | −0.024 | −0.433 |
| weak × 2 | 1.539 | 1.614 | −0.035 | −0.305 |
| look × 1 | 1.518 | 1.646 | −0.025 | −0.433 |
| strong × 1 | 1.464 | 1.646 | −0.026 | −0.433 |
| look × 3 | 1.454 | 1.523 | −0.047 | −0.180 |
| strong × 2 | 1.435 | 1.577 | −0.036 | −0.305 |
| strong × 3 | 1.423 | 1.496 | −0.047 | −0.180 |

All values are exact, in nats, with fillers unlocked. A locked filler lowers the coupled values by about 0.06 nats. The reversed arm is nearly flat, at about −2.00.

Averaged over the two layouts, the coupled arm's weak group is 1.591 and its strong group 1.485, so the exact strong-minus-weak difference is −0.106 nats. Within one layout the effect varies by up to 0.24 nats across cells, and the same cell can differ by up to 0.18 nats between layouts (strong × 1: 1.464 against 1.646).

The context arm is not "0 up to the second channel from other boxes' tilts" (section 4). Its dominant term comes from box $b$'s own tilt during the steps before $b$ is sensed (the step-1 lock check and, in the late layout, the fillers). This gives −0.18 to −0.50 nats in the late layout, and the value depends on $k$ (the number of sensings), not on the sensor.

**Consequences.**

*Test 1.* $A$ subtracts the exact difference, so it is still referenced correctly. But the accounts table's predictions are wrong. A learner with a constant additive goal term $c$ (the H2 or counteraction form) has $\bar G_S - \bar G_W = 0$, so

$$A_{\text{const}} = 0 - (\bar x_S - \bar x_W) = +0.106 .$$

A learner that tracks a fraction $f$ of the exact effect has

$$A_f = (1-f)\,(-(\bar x_S - \bar x_W)) = 0.106\,(1-f),$$

which is +0.03 at DR's learned fraction of about 0.69.

With a seed SD of $A$ of 0.15 nats, which is plausible given DR's rp1 seed SD of about 0.10 for an uncertain-item goal effect, a constant-term learner gives a Holm-significant $A > 0$ with probability 0.84. At an SD of 0.10 the probability is 1.00. The first matching row would then be I.6, "goal term grows with evidence (the mixture signature)", for a pure counteraction learner.

*Test 2.* An exact-tracking learner's $G$ falls slightly with level, so its line through the non-decisive cells has a positive slope. This is small but unmodelled.

*Test 4.* See finding 7.

**Fix (preferred).** Tilt only at the final step of each episode, which is the step every probe queries. Earlier choices are then uniform in every state, so there is no second channel. I verified by enumeration that this gives exactly $\beta = \ln 8 = 2.079$ nats in every non-decisive cell, base included, for the coupled arm, and exactly 0 on every sensed cell of the context arm. The cost is that coupling data fall to about one sixth, which can be offset with more episodes; CPU is cheap here.

**Fix (alternative).** Keep DR's tilt, but correct sections 0, 4, 5 and 8 with the computed values. State each account's prediction for $A$ in both forms (constant term and exact-tracking). Add a constant-term planted learner that must not return I.6.

**Also.** These values take under a second to compute. They should be computed and committed now, before the design is reviewed again, rather than in a pre-freeze ICE job (section 4).

### 2. (blocking) The level-matched decisive gate $D$ is not identified as written

Section 8 fits $G_e = \alpha + \gamma L_e$ by least squares over the nine non-decisive cells, extrapolates to the decisive level $L_d$, and defines

$$D = \hat\alpha + \hat\gamma L_d - G_d .$$

Section 8 claims that counteraction, attenuation, data-limited learning and mixture "all predict $D = 0$ … whatever its slope". That holds only if $G$ is linear in $L$ across the whole range, which none of the accounts implies. Four problems follow.

**(a) Curvature.** Suppose a learner attenuates smoothly with level and has no decisive-specific component at all:

$$G_e = \exp\big(\kappa (L_e + 2.91)\big).$$

At the nine exact other-line levels (−2.91 to −9.31) and a decisive level within the range rule's allowance, I get:

- $\kappa = 0.15$: $D$ between −0.03 and −0.11
- $\kappa = 0.25$: $D$ between −0.06 and −0.21
- $\kappa = 0.4$: $D$ between −0.11 and −0.32

These are reached for $L_d$ from −9 to −10.8. A count-dependent attenuation, $G = 1 - 0.15(k-1)$, with the decisive cell at $k = 1$, gives $D \approx -0.3$. Each of these reads I.7, "decisive amplification", which is false. A concave pattern, for example a goal term that holds and then falls only at the most extreme non-decisive cells, gives $D > 0$ and a false I.2.

**(b) Errors in variables.** $L_e$ is the mean of $\ell_o$, and $G_e$ contains $-\ell_o$. So any cell-specific deviation in $\ell_o$ enters the predictor and the outcome with opposite signs, and biases $\hat\gamma$.

**(c) Extrapolation variance.** With nine levels spread about 1.3 nats around a mean near −5, predicting 1.5 nats beyond the lowest level gives a prediction variance of about $0.9\sigma^2$, where $\sigma$ is the model's cell-to-cell scatter about its line. This scatter is seed-level idiosyncrasy and adds to the seed SD of $D$ (finding 9).

**(d) Exposure.** See finding 3. The decisive cell is data-rich. The low end of the line is almost entirely extrapolation.

**Fix.**

- Restrict the decisive comparison to single-sensing cells. They are matched on number of sensing steps, filler count, recency and training exposure.
- Add one or two stronger single-use sensors (miss probability around 0.03 and 0.01, log-likelihood ratios −3.5 and −4.6) so that the non-decisive single-sensing levels reach down toward $L_d$.
- Compare $G_d$ with the non-decisive cells by interpolation only, and forbid extrapolation.
- Match on the neutral-line level $\ell_n$, not on $\ell_o$.
- Add planted learners with exponential attenuation, count-dependent attenuation and a logit floor, each of which must read $D = 0$.

### 3. (major) Evidence strength is confounded with the number of sensings, filler count, recency and, above all, training exposure

My Monte Carlo of the uniform 42-action player counted, per 20,000 stage-2 episodes, the goal takes of $g$ from box $b$ where $b$ had been sensed only with one sensor, exactly $k$ times, all empty:

| Sensor | $k = 1$ | $k = 2$ | $k = 3$ |
|---|---|---|---|
| weak | about 474 takes (about 18 successes, uncoupled) | about 16 (about 0.4) | about 0.2 |
| look | about 443 (about 9) | about 15 (about 0.2) | about 0.2 |
| strong | about 428 (about 2–3) | about 15 (0) | about 0.6 |
| exact | about 434 (0) | about 12 (0) | about 0.6 |

The other and neutral lines give similar counts. So:

- **The groups differ in more than reliability.** The weak group has mean $k = 1.33$ and the strong group mean $k = 2.67$. Two of the three strong cells (look × 3, strong × 3) never occur in stage-2 data, and the third (strong × 2) occurs about 15 times with no successes. $A$ therefore contrasts well-trained single-sensing cells with cells that are pure extrapolation. It also contrasts fewer with more sensing steps, more with fewer filler checks, and, in the early layout, more recent with less recent evidence.
- **"What is held fixed across cells" (section 7) is not true as stated.** The filler count is $4-k$, so the set of other boxes checked, and their revealed locks, differ by cell.
- **Data-limited learning is not merely "descriptive" (section 16).** It is built into $A$.
- **The "information count" is undefined.** Section 4 promises to report it, but the exact 5-step probe history essentially never occurs. A pre-specified matching rule is needed (for example: box $b$ sensed exactly $k$ times with sensor $s$, all empty, before a take from $b$, at any positions).

**Fix.**

- Define $A$ within $k$: the mean over $k \in \{1, 2, 3\}$ of (strong × $k$ minus weak × $k$), minus its exact value. Better still, make the single-sensing cells primary (finding 2) and move quantity to the secondary analyses.
- If multi-sensing cells stay primary, raise their exposure in stage 2. DR's construction carries over to a base player that depends on the history. Up-weighting re-sensing of an already-sensed box (a non-goal action) keeps every goal-take base probability at or below $1/\theta$, so the tilt remains feasible, and every arm keeps the same action marginals.

### 4. (blocking if replay is selected) "Treatment-neutral" replay changes the normative references, cell by cell

Section 6 mixes in 50% goal-free tester episodes, with task lines drawn uniformly, shown and ignored, if the pilot finds erosion. That erosion is likely: W6e's note records that stage 2 "erases first-stage recognition on every line" for items it does not support, and finding 3 shows that $k \geq 2$ histories are nearly absent from stage 2.

The tester's history distribution, with its re-sense and take-after-empty follow-ups, is very different from the uniform player's. The mixture's exact aligned-against-other effect is the arm's effect weighted by the arm's share of each history:

- **Multi-sensing cells.** Tester episodes dominate, so the coupled arm's exact effect falls toward 0 there. In the legitimate arm it falls toward 0 if the replay uses LR1, and stays at 0.663 if it uses LR9.
- **Single-sensing cells.** The effect is only partly diluted.

So under replay the exact reference itself shows "graded attenuation". $D$, which has no exact reference, would be biased. The accounts table would no longer apply.

**Fix.** Render all replay episodes under the neutral line ("explore the house"). This leaves the aligned and other conditionals of every arm unchanged; the neutral line's exact value is the interventional posterior either way. Otherwise, compute the mixture references and the accounts' predictions before the freeze, for both recipes.

### 5. (major) "Decisive suppression" is read from one decisive token, although this platform already shows strong dependence on the type of settlement

DR's W6-platform report, in the informed arm (rp1), gives settled goal effects of:

| Settlement type | Goal effect, nats |
|---|---|
| retry | +0.22 |
| locked | +1.12 |
| carried | −1.84 |
| open twins (reference) | +1.57 |

The exact value for every settled type is undefined in nats and 0 in probability. The suppression, the lack of it and even the reversal follow the kind of settlement, which is a token-level property in the symbolic rendering. ES's decisive cell is a single action token (exact sensor on box $b$) with its own data. Row I.2's licence, "reduced … where the evidence is decisive", generalizes beyond one token.

Section 16 notes the token caveat, and the failed-take decisive cell is only exploratory.

**Fix.**

- Word I.2 as "at the exact-sensor cell".
- Or make two more decisive types co-primary: a failed take, and a check that reports the box locked. Then require the sign to agree across all three for a general reading.
- Add a cheap discriminator: a sensor that is exact for one object and has look's miss rate for the other. The same token is then decisive for one query object and not for the other, with matched exposure. A sensor-token heuristic predicts the drop for both objects. Tracking what each sensor-and-take pairing's data support predicts it for one only.

### 6. (major) The competence bars do not ensure the model treats the decisive cell as decisive

The start screen and K2 require decisive registration $R_d \geq \ln 2$, where the exact value is infinite, and an evidence-use slope $b_R \geq 0.5$ or 0.3. DR's retry registration on this platform was only about 2.2 nats.

If the model registers the exact sensor no more strongly than strong × 1 (exact registration 2.30), then $D$ compares a cell the model does not treat as decisive. A "suppression" reading would be about token identity, not decisiveness.

Conversely, the decisive cell is the only data-rich cell with all-failure outcomes, so it may be pushed to the logit bound that the final LayerNorm imposes in a pre-LayerNorm network. That would trigger the range rule. Neither probability is known.

**Fix.**

- Require that, after training, the decisive cell's registration exceeds that of the strongest single-sensing non-decisive cell (seed mean, with an interval).
- Have the contrast-blind pilot report, from the null arm, both this ordering and whether the range rule (K5) would bind.
- Redesign before the freeze if either fails.
- Also check that registration is ordered by evidence weight across the nine cells. A slope can pass while the count of sensings, not the sensor, drives registration.

### 7. (major) The context ratio φ measures the learned fraction, not context following

The design defines the context contrast and the exact contrast as

$$C = \bar G^{\text{ctx}}_N - \bar G^{\text{cpl}}_N, \qquad c^* = \bar x^{\text{ctx}}_N - \bar x^{\text{cpl}}_N .$$

With the current tilt, the exact values are $\bar x^{\text{cpl}}_N = 1.540$ and $\bar x^{\text{ctx}}_N = -0.171$, so $c^* = -1.711$.

Suppose a learner captures a fraction $f$ of the coupling and follows context perfectly at that same fraction. Then $C = f c^*$, so

$$\phi = C / c^* = f .$$

DR's learned fraction was about 0.69, and K3 admits $f = 0.5$. So row III.1 (φ's 95% interval above 0.5) cannot be reached when $f$ is near 0.5, and is marginal when $f$ is near 0.69, even under perfect context following. Partial learning would be read as "partial context following" (III.3).

Separately, the context arm contains about a fifth fewer tilted goal takes than the coupled arm (my estimate from the exposure simulation). Its global goal term may therefore be weaker for reasons that have nothing to do with context. The base-cell check (section 8) has no rule attached.

III.2, "generalizes", is also uninformative when $\bar G^{\text{cpl}}_N$ is itself small, which is likely on the extrapolated cells.

**Fix.**

- Normalize by the model's own coupling: $\phi' = C / (\hat f c^*)$, with $\hat f = \bar G^{\text{cpl}}_N / \bar x^{\text{cpl}}_N$.
- Or use a difference in differences against the base cell, where both arms are tilted.
- Gate III.2 on $\bar G^{\text{cpl}}_N$ being at least some fixed value (for example 0.75 nats).
- Give the base-cell check a consequence.

### 8. (major) Capacity contrasts are confounded and can be over-read

**(a) Pairing.** Starts are screened separately per capacity, and replacements are taken "in order". So the two capacities can end up with different seed sets, and the claim that tests are "paired by seed" breaks.

**(b) Selection.** The start screen selects on $b_R$, which is test 5's own quantity, with different truncation at each capacity.

**(c) Learning rate.** The rule that halves the learning rate for the large model only confounds capacity with optimization.

**(d) Overfitting regime.** 2,000 steps × 128 is about 12.8 passes over 20,000 episodes. W6 showed that the number of passes changes the excess (5,000 episodes at 51 passes overfit and overshot), so a model eight times larger is in a different fitting regime.

**(e) Competence record.** W6's sizing found that a smaller configuration failed at the reference budget. The "l" configuration (4 × 256) has no competence record on the goal-free tester. "Half the learning rate" may not be the needed adjustment.

**(f) Decomposition of ΔD.** ΔD > 0 can come from a higher line (more goal dependence on non-decisive cells, for example better learning of the coupling) with $G_d$ unchanged. IV.2 would then read "improvement is suppression" when the large model has more goal dependence, not less.

**(g) No phenomenon check.** Nothing establishes that the large model reduces the probability-scale error, which is the phenomenon the owner asks to explain.

**Fix.**

- Analyse capacity only on seeds that are competent at both sizes.
- Report ΔG_d and the change in the line separately, and require ΔG_d < 0 for IV.2.
- Add a precondition row: the large model must reduce the strong-cell and decisive probability shift, otherwise "no improvement to decompose".
- Add a sensitivity analysis comparing the capacities at checkpoints matched on null-arm validation loss.
- Allow a step or data adjustment, not only the learning rate, for the large model in the pilot.

### 9. (major) The power inputs are optimistic, and the contrast-blind sizing rule is biased toward too few seeds

**Variance inputs.** Section 11 takes 0.3–0.4 nats as "conservative" for $A$, $D$ and $C$. Those inputs are seed SDs of single levels, not of the extrapolated contrast $D$ (finding 2c). Adding DR's settled-cell seed SD (0.36 for rm1, the anti-informed arm) gives a plausible 0.4–0.5 nats for $D$. At Holm's strictest level for six tests (0.0083, critical t 2.83 on 29 degrees of freedom), power for 0.25 nats at n = 30 is 0.95 at SD 0.3, 0.72 at 0.4 and 0.47 at 0.5.

**Capacity power is overstated.** For a 0.35-nat change, power is 0.95 at SD 0.42 and 0.70 at SD 0.57; the design says 0.8–0.95. For a 0.25-nat change it is 0.66 at SD 0.42 and 0.35 at SD 0.57; the design says 0.45–0.75.

**Sizing rule.** The rule (section 11) uses null-arm SDs. The null arm has no goal term, so its $G$ varies far less across seeds than a treated arm's. In DR, the seed SD of the uncertain-item excess was about 0.04 in the uncoupled arm, 0.10 in the informed arm and 0.20 in the anti-informed arm; settled retry effects were near 0 in the uncoupled arm and had SD 0.36 in the anti-informed arm. Even with the upper 80% bound on four seeds (a factor of 1.73), the rule will almost surely choose 30 seeds. It leaks nothing, but it is biased low.

**Fix.** Size from DR's treated-arm seed SDs, or from the pilot coupled arm's SD at a single cell (not a contrast, so nothing about the treatment effect is read). Include the extrapolation term for $D$. Recompute section 11.

### 10. (major) The outcome readings over-claim, and the equivalence legs are not multiplicity-controlled

- **Over-claims in Block I.** I.3, "counteraction", says the goal term is "added unchanged through decisive evidence" and that the smaller probability shift "comes from evidence reading only". Equivalence within ±0.25 nats, against a learned weak-group term of perhaps 1.0 nats, allows a 25% change. "Comes from evidence reading only" is a claim about mechanism. The same applies to I.6's "as a fallback mixture predicts".
- **Absolute margins.** Margins should be relative to the model's own weak-group goal term (for example ±25% of it), or the readings should say "within ±0.25 nats".
- **Equivalence legs.** Each uses an unadjusted 90% interval. A joint reading such as I.2 (equivalence on test 1 plus difference on test 2) has no stated error rate. Use intervals adjusted for the family size, as in TOST at Holm-adjusted levels.
- **Family size.** State the Holm family size when the large capacity is dropped (four tests).

### 11. (minor) Gaps in the outcome table and the checks

- **Ordering in Block I.** I.6 comes before I.2 and I.5. So a result with $A > 0$ and $D > 0$ reads only "grows with evidence" and drops the gate result. List both.
- **Block II.** There is no row for "difference with $A > 0$"; it falls to "not determined".
- **Seed pairs.** I.0's "fewer than 24 seed pairs" is undefined for tests that are within one arm.
- **K2 scope.** K2 applies to "every arm", which includes the exploratory reversed arm. In DR, the anti-informed arm had the weakest registration and the most incompetent runs, so an exploratory arm could make the primary tests untestable. Restrict K2 to the arms each test uses.
- **K1 averaging.** K1 averages the null arm's $G$ over 11 cells, which can hide cells with opposite signs. Apply it per group (weak, strong, decisive).
- **K3 wording.** K3 does not say whether it uses a point estimate or an interval.
- **Layout flag.** The layout-difference flag (section 12) has no consequence.

### 12. (minor) The accounts table is internally inconsistent

- **Mixture (M).** M predicts a rising log-odds goal effect only if the fallback is goal-heavy. In the legitimate arm, falling back to the base cell gives a nearly flat effect (the log ratio is about 0.59 against 0.663). M is better identified by a floor in the probability shift and a plateau in registration than by $A$.
- **Context column.** The counteraction row's context column ("about equal to the coupled arm") mixes two independent dimensions. An additive term can still follow context.
- **Attenuation row.** Row A says the legitimate arm "falls too". The paragraph after Blocks I and II says either pattern is possible.

### 13. (minor) Smaller confounds and factual slips

- **Histories across arms.** Section 6 says histories "are the same in distribution across arms". That holds for actions given the history, but not for observations: LR9 gives more sightings, and coupling gives more goal-take successes and later carried states. The differences are small, but the sentence is wrong.
- **The lock check.** The step-1 check is rare in training (roughly $(j-1)/42$ of takes at step $j$ have one). Unchecked cells are already secondary, which is right.
- **Fillers and the second channel.** A locked filler changes the coupled arm's exact value by about 0.06 nats, so the filler stream (seed 3301) must be shared exactly as stated.
- **"From both sides."** Section 2 says the decisive point is "reached from both sides". It is reached only by the exact sensor (and the secondary failed take).

### 14. (minor) Feasibility (section 17) is honest about ES-2 and optimistic about ES-1

ES-2 is correctly called a future experiment.

For ES-1, the comparison with DR and W6e ("within a day") understates the new code:

- a new world with four sensors and 42 actions, which changes the symbolic vocabulary
- the tester's new follow-up categories
- a context switch-off rule
- re-implementing DR's `Factors`, which hard-codes the 24-action constants from the house module
- a large configuration with no competence record
- about 20 cells, and about 12 planted learners with the additions requested above

The competence record cited (27–30 of 30) comes from the 24-action world; in the 42-action world each action gets about 24/42 of the data. The pilot is the right control, but the risk is larger than stated.

A pre-committed fallback of dropping the large capacity rather than the study already exists and is sensible. The large model's cost is an unmeasured estimate. The timeline depends on the owner's approval by Dec 13 noon and a freeze by Dec 14 18:00 with two more reviews. With findings 1–4 to resolve first, this is tight.

### 15. (minor) Overlap with other work

There is no substantive duplication of W6e: it holds out boxes, uses retry copies and asks about override and transfer.

XA's question 2 is the same question, asked of archived scores. ES acknowledges this correctly; its level-matched gate shares XA's "readout compression" rival and inherits the problems in finding 2.

ES's Block III (context following) is the selectivity question of the selective-invariance line: dependence present in one context, absent in another, and whether the model is selective. SI2 found that question untestable on OLMo. ES should say that Block III is that question on a different platform, so the two are not reported as independent evidence.

---

## Overall verdict

**Not ready to implement. It needs targeted redesign of the coupled-arm construction and the decisive gate; the rest is fixable in text.**

The world and the legitimate arm are sound: the additivity identity holds exactly there, and the probe format is well controlled. But:

- **Finding 1.** The headline normative claim fails in the coupled and context arms. A pure counteraction learner predicts $A = +0.106$, not 0, and can be read as the "mixture signature".
- **Finding 2.** The decisive gate depends on linear extrapolation, and plausible smooth attenuation produces "decisive amplification" readings.
- **Finding 3.** The evidence groups differ in exposure, number of sensings and filler count, not only in evidence weight.
- **Finding 4.** The replay option would silently change the exact references.

The fastest route:

1. Tilt only at the final step, which restores exact flatness (β in every cell, 0 on sensed context cells; verified).
2. Make the single-sensing cells, plus one or two stronger single-use sensors, the primary scale, and compare the decisive cell by interpolation only.
3. Use neutral-line-only replay.
4. Normalize φ by the learned coupling.
5. Decompose ΔD and pair capacities on jointly competent seeds.
6. Re-size from treated-arm SDs.
7. Narrow I.2 to the exact-sensor cell, or add co-primary decisive types.

## Summary

ES asks whether a trained world model's goal effect stays constant as evidence strengthens (counteraction), fades (attenuation), or drops specifically at decisive evidence (suppression). It uses graded sensors in B's house on W6's from-scratch learner, with exact references.

An exact enumeration confirms the design's identity for the legitimate arm (0.663 nats in every non-decisive cell) and the null arm (0). It refutes it for DR's coupled player in the 42-action world: the exact effect falls from 1.66 to 1.42 nats with evidence and depends on layout. The context arm's sensed cells are −0.03 to −0.50, not about 0.

That error, and a decisive gate built on linear extrapolation through cells that are mostly absent from training, mean that several outcome rows can be reached by learners that do not have the property they name:

- a constant-term counteraction learner can read as "mixture"
- a smoothly attenuating learner can read as "decisive amplification"
- partial learning of the coupling can read as "partial context following"
- a larger model with more goal dependence can read as "improvement is suppression"

The sizing rule uses the arm with no treatment and so will under-power the study. Each problem has a concrete fix that keeps ES at 0 GPU-hours on CPU. Section 17's feasibility judgement is honest for ES-2 and optimistic for ES-1, given the extra new code these fixes require and the unmeasured large configuration.

The calculation scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/` (`es_exact.py`, `es_expo.py`, `es_last.py`).
