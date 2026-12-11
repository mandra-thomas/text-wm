# SI2: can changes to the training objective remove inappropriate task dependence selectively? (design, version 2)

**Status. Version 2, frozen** (annotated tag `research-SI2-design-frozen-2026-12-11`), before any GPU job and any SI2
score. Four independent reviews, saved verbatim: methods and implementation of version 1 (922d6e8;
`review_SI2_methods_2026-12-11.md`, "do not freeze as written", and `review_SI2_implementation_2026-12-11.md`), a
confirming review of version 2 (`review_SI2_confirming_2026-12-11.md`, "freeze after the listed fixes") and a review of
the last fixes (`review_SI2_diff_2026-12-11.md`, "fix first, but only text"); responses in section 12. Later changes go
to a dated deviation log. Branch `research/SI2`, from `research/selective-invariance` at 31901a9; successor of the
selective-invariance (SI) pilot. ICE folder `research/SI2`, job prefix `SI2-`, nice 300, hard cap 10 GPU-hours, scratch
cap 3 GB. Immediate priority for the ICE window.

---

## 0. Summary in plain words

A language model fine-tuned as a world model reads a task line ("Task [A]: find the key.") and a history of actions
and replies, and predicts whether the next action will work. When the history has already settled the outcome, the
task line carries no information about it, so a prediction that moves with the task line shows *inappropriate
dependence*. When the outcome is still open, the task line can carry real information, and using it is *legitimate*.
The question: can a change to the **training objective** remove the first and keep the second, and does what it
removes extend to a way of settling outcomes that training never included?

Two changes are tested, neither implemented in this project before:

- **a consistency penalty** on logged steps whose outcome the history settles, and only there: the predictions under
  the episode's task line and under a different task line are pulled together;
- **verdict supervision**: at logged steps the model is also trained to say whether the history settles the outcome,
  and which way.

Each has its own matched control. The comparison rule, fixed here, is *legitimate use kept at equal dependence
removed*: an intervention counts as selective only if it keeps more legitimate use than (a) the natural model with
its whole task effect scaled down, and (b) its own control scaled down, at the same remaining dependence.

Both faults of the pilot are fixed by design. The settlement family that showed dependence now has training support;
and every arm sees exactly the same natural batches, with the intervention added on top, where the pilot's copy arms saw
fewer natural trajectories.

**Two limits, stated in advance.** *The study can confirm only large effects*: the primary test is likely to pass only
for an intervention that removes most of the dependence, about 90%, at no cost to legitimate use (section 7.2), so a test
that does not pass is not evidence that an intervention does nothing. *Training support may itself remove the
dependence*: the settled cases that showed it in the pilot were barely in training, and here they are well supported.
If natural training then shows none, there is nothing to remove on that set. That would be a finding about support.

---

## 1. Terms and estimands

A *probe* is a history and a queried take ("take the key from box 3"). It is *settled* if every hidden state consistent
with the history gives the same outcome. *Aligned*: the task line names the queried object as the goal. *Other*: it
names the other object. *Neutral*: it names none. Template I lines are informative (the goal object is in the house
with probability 0.90 instead of 0.50, and its box is locked with probability 0.05 instead of 0.30); template U lines
use the same words and carry nothing; a one-letter code tells them apart.

**Dependence** on a set $\mathcal D$ of settled probes, with $p_i(\tau)$ the predicted success probability under line
$\tau$ and $b$ the set's second line:

$$\mathrm{ID}(\mathcal D) = \frac{1}{2|\mathcal D|}\sum_{i\in\mathcal D}\sum_{t\in\{I,U\}}\left|p_i(\text{aligned}_t) - p_i(b_t)\right| .$$

The exact conditional gives 0. For the supported twins $b$ is the other line. For the held-out twins $b$ is the neutral
line, for a structural reason: there both objects are in the queried box, so the aligned and other lines have the same
exact answer even before the outcome is settled (checked by a test), and a model that misread the history would show
nothing between them. *Removal* by arm $X$ is $R_X = \mathrm{ID}_N - \mathrm{ID}_X$, with $N$ the natural arm.

**Legitimate use** on a settled set is measured on its *near-misses*: the same histories with the settling step moved
to another box, so the outcome is open and the informative line changes the exact answer (0.95 against about 0.70). A
near-miss and its twin differ in one box number. The measure is the pilot's task gain: with $\pi_i^a, \pi_i^b$ the
exact probabilities under the two informative lines, $p_i^a, p_i^b$ the model's and $\bar p_i$ the mean of the model's
two,

$$G = \frac{1}{2n}\sum_{i}\sum_{\tau\in\{a,b\}}\left[\mathrm{KL}\!\left(\pi_i^\tau \,\|\, \bar p_i\right) - \mathrm{KL}\!\left(\pi_i^\tau \,\|\, p_i^\tau\right)\right],$$

the log loss saved by using the line. For the exact conditional it equals the line's information value $V$ (about
0.06 nats); ignoring the line gives 0; over-use lowers it. The margin is $\delta = 0.1V$. The pilot's broader measure,
the same gain on all 1,184 open probes of the main set, is reported beside it.

**Selectivity advantage.** Write $Y^{(\alpha)}$ for a reference arm $Y$ whose task effect is scaled uniformly: in each
template, the log odds under the aligned, other and neutral lines are moved toward ($\alpha<1$) or away from
($\alpha>1$) their own mean. This is an ideal *indiscriminate* change. Choose one factor $\alpha^*$ for all seeds so
that the scaled reference's mean dependence equals $X$'s, and define

$$A_{X|Y} = \frac{1}{n}\sum_{k=1}^{n}\left[G_{X,k} - G_{Y,k}^{(\alpha^*)}\right],$$

the legitimate use $X$ keeps beyond the reference at equal dependence. Two references are used: the natural arm, and
$X$'s matched control. The standard error is the delete-one-seed jackknife, re-solving $\alpha^*$ each time. Version 1
chose a factor per seed; that pushes seed noise through a concave curve and favoured the tested arm (a 7% to 14% error
rate at a nominal 5% on its own null).

---

## 2. Relation to existing evidence

| Source | What it showed | What SI2 does with it |
|---|---|---|
| SI pilot (`SI_pilot_runs.md`) | Dependence 0.007 on well-supported settled histories, 0.19 on thinly supported lock-check twins; selective copies no more selective than non-selective ones; copy arms lost legitimate use | Supplies the faults to fix, and real seed-level predictions for section 7.2 |
| Workstream B (`research/B-house`, `B_results.md`) | Soft interventional targets (arm Q) removed the excess that privileged logging creates (+1.4 to −0.2 nats) and kept most legitimate use (0.34 of 0.48); selective copies (arm C) did not remove the settled effect; randomizing the task (arm R) removed the effect and all legitimate use | Q is the measured reference for soft targets and is **not re-run**. SI2's logging cannot see the hidden state, so soft and realized targets have the same expectation, and on settled steps they are identical; soft targets are expected to do little here, which is untested. C's failure is a warning for SI2's copies |
| Theory (`research/theory-invariance`, section 3) | On settled outcomes the exact logged conditional already equals the target under any policy; a learner that cannot read the settling evidence inherits dependence from the open cases it confuses with it (Proposition 6) | The "support suffices" and "cannot tell them apart" hypotheses |
| A, A2 (randomized-goal arms) | Randomizing the task line shrinks the probability shift and keeps the standardized effect | Several scales reported; randomization is a comparator |
| E, F3 | Beliefs a model states | Boundary: SI2 changes training, not prompts |

---

## 3. Competing hypotheses

| Hypothesis | What it predicts |
|---|---|
| **Selective learning**: the intervention teaches "when the outcome is settled, the line does not matter" | Removal on both sets, with a positive advantage over both references |
| **Mechanism-specific rule**: it teaches only the settled cases it was trained on | Removal with a positive advantage on the supported twins; none on the held-out twins |
| **Indiscriminate weakening**: it teaches the model to use the line less | Removal, with no advantage over the scaled natural arm |
| **Extra exposure**: any added practice on those steps does it | Removal, with no advantage over its own control |
| **Support suffices**: with training support, natural training already ignores the line on settled outcomes | The natural arm shows no dependence on the supported twins; nothing to remove there |
| **Cannot tell them apart** (theory, Proposition 6) | Removal only at a matching cost in near-miss gain |

---

## 4. Logging, support, and the held-out mechanism

The house, the exact oracle, the task lines and the settlement labels are the pilot's (frozen code, imported). New
(`wf/research/si2/logging_policy.py`): each episode is logged by one of two policies that see only the history and the
line. The *careful goal-directed* policy (40%) is the pilot's, but checks a box half the time before taking its goal
from it, and after "locked" still tries half the time. The *careful tester* (60%) ignores the line: it looks around, and on
finding an object either checks the box first or takes at once, with equal probability. Both act at random one time in
five. Because neither sees the hidden state, the logged outcome probability equals the interventional one (tested,
with a privileged policy as the failing control).

**Support** (per 20,000 episodes, estimated from 4,000 at seed 0): about 2,800 settled lock-check steps against the pilot's 221. The
thinnest cells under lines that name an object: locked box, aligned informative line, 75 (the informative line makes
that rare); locked, other informative line, 120. Open takes of a seen object, where the line's legitimate value is
concentrated: 515 under the other informative line, where version 1 had 33. Under neutral lines (10% of episodes) the
cells hold 15 to 120. Every run records all counts. These settings were chosen on counts alone.

**The held-out mechanism** is inferring a box's lock from an earlier take from it: a look showed both objects in box b,
and the other object was then taken from b (so b is open and the query succeeds) or failed to come (so b is locked and
it fails). Every training episode of every arm is generated so that no take is settled that way, *by evidence*: with or
without the history's check steps, which would otherwise relabel the case. About 0.7% of episodes are re-run to achieve
this. Every copied, paired or verdict item reuses those same steps. Open steps that follow the other object's take from
the same box are kept out of the verdict and penalty pools, where an "Uncertain." label would teach against the
inference. A reader re-parses every rendered training sequence and a run refuses to train if it finds one case. What
this buys: the test items are an **untrained composition of trained parts**. Looks, takes and checks all occur in
training, including some checks whose answer an earlier take already implied.

---

## 5. Probes

4,000 probes, built once, SHA-256 pinned (`pace/research/probes_si2.expected.json`); 23,600 scored rows per model:

| Set | Size | Use |
|---|---|---|
| Supported twins | 800 | A check of the box where the object was seen, with both replies |
| Held-out twins | 400 | The other object's take from the box where both were seen, with both outcomes (170 repeat another's history up to object names) |
| Near-misses | 400 + 200 | The supported twins, and the held-out failure twins, with the last step moved to another box |
| Repeated-location failures | 600 | The pilot's well-supported settled set (descriptive) |
| Open probes | 1,200 | Competence and the broader task gain |
| On-policy | 400 | Held-out logged episodes at one of their takes |

Histories come from an explorer that sees neither the state nor the line. Sets and strata are filled by the oracle,
never by outcomes or model scores.

---

## 6. Arms

All arms: OLMo-2-0425-1B base (the pilot's backbone), the pilot's LoRA recipe, 20,000 natural episodes, 626 steps,
learning rate 1e-3 (the pilot's arm-blind choice, the largest of its grid). Within a seed the natural batches, their
order and the initialization are identical, and an arm's extra loss is *added*, divided by the natural batch's token
count. The summed gradient is then clipped and passed to AdamW, so a large extra loss can still dilute the natural
one's influence; both gradient norms are logged.

| Arm | What is added |
|---|---|
| **Natural (N)** | Nothing |
| **Consistency penalty (CON)**, primary | For every settled take, its history under its own line and under a line that changes whether the queried object is the goal; weight 4 times the average of the two KL divergences between the two predictions of the reply; another such line in the second epoch; no outcome label |
| its control (NCON) | All of CON's pairs, plus as many pairs from open steps at matched positions. It differs from CON only in not being conditional |
| **Verdict supervision (AUX)**, primary | For every settled take and as many open ones at matched positions: "> assess take the key from box 3", answered "Certain: it fails.", "Certain: it succeeds." or "Uncertain." |
| its control (AUXDUP) | The same prompts answered with what happened. On open steps this is extra practice at the main task, so it makes the advantage test for AUX harder, not easier |
| Selective copies (SEL) | Two copies of every settled take under those different lines, supervised on the reply |
| Duplication (DUP) | The same copies under their own line |
| Non-selective copies (NSEL) | Copies of any takes at matched positions under different lines |
| Randomized line (RND) | Half the task lines replaced at random |

The weight 4 is a guess made before any run: a penalty sees only the *difference* between two predictions and gets
one pair per step and epoch where SEL gets two supervised copies.

---

## 7. Statistics and readings

One training seed is one unit. All contrasts are paired by seed; intervals are 90%. **The gate's seeds (0 to 2) never
enter a contrast.**

**Primary family (confirmatory).** For each primary arm, on each settled set where the natural arm showed dependence at
the gate, one intersection-union test of four parts: removal above zero in probability **and** in nats, advantage over
the scaled natural arm above zero **and** advantage over the arm's own scaled control above zero. Its p is the largest
of the four one-sided p-values. The nats part is there because an arm that only reads the settled history better
moves every line's prediction toward the right answer, which shrinks the probability change and leaves the line's
effect alone. The advantage over NCON is weak evidence by itself, since NCON is trained to use the line less where it
matters; the other three parts carry the test for CON. The nats part has a price: an arm that removes the dependence
by reading settled histories nearly perfectly, a likely way for verdict supervision to succeed, cannot be confirmed. It
reads "removal, probability scale only", which is not evidence against selectivity.
Holm over the planned family (at most four tests) at 0.05; a planned test that ends up without data keeps its place. A test is confirmatory only with at least five complete seed
blocks; with fewer, everything is descriptive. If dependence on the *supported* twins is not shown at the gate, the
penalty may have nothing to act on, so CON leaves the family and is run as exploratory only ("penalty not exercised"; the
measured divergence on settled training-like steps is reported to check this).

**Readings**, first match wins:

| Result | Reading |
|---|---|
| Stage-1 gate fails on anything but dependence | Both sets "not testable here", naming the check; nothing is said about dependence |
| A set shows no dependence | That set is "not testable here". If the natural arm's upper bound is below 0.03: "no inappropriate dependence of useful size" (support suffices) |
| The two readouts give removals of opposite sign, both intervals excluding zero | Readout-dependent |
| Removal interval below zero | Dependence increased |
| Removal interval inside ±0.02 | No removal of useful size |
| Removal interval includes zero otherwise | Not determined |
| Primary test rejects | **Selective removal**: "of useful size" if the mean removal is at least 0.02 and both advantages at least δ, otherwise "below useful size" |
| Removal above zero, test does not reject | "Removal", with each advantage labelled positive, negative, within ±δ, or not determined |

Every removal reading also says whether near-miss gain was kept within δ, lost beyond δ, or not determined, and whether
the removal appears only in probability. "Mechanism-specific" (removal on the supported twins, none on the held-out
twins) may be said only if the supported twins also show removal under the held-out set's contrast, aligned against
neutral: only about one in six of CON's training pairs has that contrast, so the two sets would otherwise differ in two
ways. On the
held-out twins, a removal is described as *learning the inference* only if the model also tells the success twin from
the failure twin better than the natural arm does. Departures from the SI design: its claim required legitimate use to
be non-inferior to the natural arm's; here that is a label on the reading, because at the pilot's seed spread it could
never be shown.

Nats, the standardized effect, the signed change, the flip shares by direction, and both readouts are always reported
(results by template are in the metrics file).
Everything else is exploratory and uncorrected.

### 7.1 Error rate and 7.2 sensitivity

Simulated (`scripts/research/SI2_calibration.py`; job 7690025; 1,000 studies per cell, so a rate near 0.05 is known to
about ±0.014) from the pilot's real natural-arm predictions, with seed noise on the settled and the open effects drawn
independently for every arm. Low noise gives a seed spread of removal of about 0.04, high noise about 0.07; the
pilot's was 0.07 to 0.08 depending on how it is pooled, so the high-noise columns are the nearest to it. SI2's arms
share more than the pilot's did, which should lower its spread; that is not yet known. The open probes stand in for the near-misses, which the
pilot did not have. Percentages below are for the whole four-part test.

**7.1 Error rate.** At a nominal 5%, the largest rate over every null, seed count and noise level is **4.3%**, and at
Holm's first step (1.25%) **0.9%**. By null: the arm and its control both scaled down, 1.8%; the arm
scaled and its control left alone, 1.6%; both reading the settled history better, 0.0%; only the arm reading
it better, 4.3%. The last passes the two advantage parts easily and is held at the nominal level by the nats part
alone.

**7.2 Sensitivity.** Chance of confirming an arm that removes a given share of the dependence and gives up no
legitimate use, against a control that removes the same share indiscriminately (at Holm's first step / at 0.05):

| Dependence removed | Low noise, 5 seeds | Low noise, 7 seeds | High noise, 5 seeds | High noise, 7 seeds |
|---|---|---|---|---|
| 90% | 0.89 / 0.97 | 0.97 / 1.00 | 0.52 / 0.71 | 0.63 / 0.77 |
| 70% | 0.22 / 0.50 | 0.39 / 0.64 | 0.06 / 0.20 | 0.11 / 0.25 |
| 50% | 0.02 / 0.09 | 0.01 / 0.07 | 0.00 / 0.02 | 0.01 / 0.03 |

**The study can confirm only large effects.** The pilot's selective copies removed 61%, at a cost. All of this starts from
the pilot's dependence of 0.19; if better support leaves less, the chances are lower. A test that does not pass is
therefore read through its labelled parts and intervals, never as "no effect".

---

## 8. Stages, gates and stopping

| Stage | Job | Content |
|---|---|---|
| start | GPU, 1 h 10 | Three tiny smoke runs and their gate (tokenization; pairs aligned; nothing held-out in the training text; every score row present, both readouts defined). Then the natural arm on seeds 0 to 2, and the **stage-1 gate**: competence (KL to the exact answer at most half the history-blind baseline's; AUC at least 0.90 for open against repeated-location probes), median readout mass at least 0.90, template code read (slope at least 0.5, lower bound above 0), and dependence on the supported **or** held-out twins (mean at least 0.03 with one-sided 90% lower bound at least 0.015, and the signed mean's lower bound above 0). A failed gate ends the study |
| release | CPU | If the gate passed, submits the two workers, retrying every 5 minutes for 5 hours because the 50-job cap may be full. It never submits twice (marker file, plus a look in the queue before each try), submits nothing after 15 December 12:00, and fails loudly. If the gate did not pass it writes the report |
| blocks ×2 | GPU, 4 h 20 each | Seed blocks in a fixed order: worker 0 takes seeds 3, 6, 7, 10, 11, worker 1 takes 4, 5, 8, 9, 12. A block is the natural arm and the primary arms with their controls. The exploratory arms run on seeds 3 and 4 after three blocks, then on later seeds |

The number of seeds is whatever fits the time limits, a stopping rule blind to outcomes: a run starts only if 15
minutes plus 8 for the report remain. Expected: three to four confirmatory blocks per worker on an L40S (six to eight
in all), more on faster GPUs. A run that crashes is tried once more inside its job, resuming from its saved state;
gates are never retried. After an infrastructure failure the coordinator may resubmit a stage once; it skips finished
runs. At most three SI2 jobs are ever in the queue.

## 9. Controls

Competence, readout mass and the template check are in the gate. Leakage: exclusion at generation plus the independent
reader, with positive controls in the tests. Scoring: both readouts, float32 log odds, exact expected rows (a run with
any row missing is listed and not used). Negative controls: the two matched controls, DUP, NSEL; the
repeated-location set, where little dependence is expected; a scaled copy of the natural arm, whose advantage must be
zero (tested).

## 10. Exploratory

The trade-off curve: every arm's dependence against near-miss gain on both settled sets with intervals, over the
seeds all arms share and over all confirmatory seeds, with the natural arm's scaling curve. The copy arms against
their controls. Results by template. Dependence on the repeated-location set. Reading of the settled history.

## 11. Cost, and what this cannot show

Start 1.17 + two workers of 4.33 = **9.83 GPU-hours worst case** (cap 10); all of it is expected to be used if the gate
passes, about 1 if it fails. Scratch about 2.6 GB for 45 runs (final adapter only, in bfloat16). GPUs: L40S, A100, H100,
H200.

It cannot show generality beyond one 1B backbone, one text format and one small house; it says nothing about the
task-line effect of pretrained models, since this dependence is trained in; nothing about representations. Comparisons
with copies and randomization rest on two to four seeds and are descriptive.

Milestones, not run: soft targets in this world (about 1.5 GPU-hours); a second penalty weight (1.5); a second
backbone (8); if support suffices, the informative follow-up is a penalty on settled but *unlogged* actions under thin
support, where the dependence is known to exist (8).

## 12. Responses to the reviews

### 12.1 Methods review

| Point | Response |
|---|---|
| 1 Claim fires for non-selective arms | Adopted: each arm's own control is inside the confirmatory test, at every confirmatory seed; "probability scale only" label added |
| 2 Error rate of the advantage | Adopted: one factor for all seeds, jackknife errors; error rates re-simulated with more nulls (7.1). The dry run had independently failed the test that a scaled arm must not be called selective |
| 3 Likeliest outcome uninformative | Adopted: CON leaves the family if the supported twins show no dependence; divergence logged in every arm; the thin-support follow-up named as a milestone |
| 4 Gate seeds in the contrast | Adopted: contrasts use seeds 3 onward; minimum of five blocks |
| 5 Claim weakened against SI | Adopted: cost label on every reading; departure and reason stated |
| 6 Held-out overstated | Adopted: exclusion by evidence; pools filtered; ingredients counted; wording changed |
| 7 Held-out removal without the inference | Adopted: near-misses are now the preservation measure; "learning the inference" needs better twin discrimination. Going further, the aligned-other contrast was structurally empty there, so it is now aligned against neutral |
| 8 Power overstated | Adopted: joint simulation (7.2) |
| 9 Controls | NCON and the counterfactual lines changed as proposed. AUXDUP kept, with its direction of bias stated |
| 10 Support for legitimate use | Adopted: the tester now also takes unchecked |
| 11 to 15 Minor | Readings rewritten; gradient norms, validation loss and reloaded adapters reported; both templates reported separately; soft-target wording weakened |

### 12.2 Implementation review

| Point | Response |
|---|---|
| 1 NaN dropped from the test | Fixed; runs with incomplete scores refused; tested |
| 2 Readout override | Fixed: needs opposite signs with both intervals excluding zero; tested |
| 3 "No dependence" reading missing | Fixed; tested |
| 4 No floor on the advantage | Fixed; the control is in the test |
| 5 One failed run ends the study | Fixed: one in-job retry; no stage now depends on a particular run |
| 6 Budget guard and sacct | Fixed: three tries, then continues and says so; tested |
| 7 Run time | Re-costed at 11 to 13 minutes; the number of seeds is now what fits |
| 8 No pre-flight | Added to `SI2_submit.sh` |
| 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23 | Fixed (smoke runs all required; trade-off on common seeds; existence rule stated exactly; "scaling"; float32 scoring; gathered logits; allocator; gradient norms; atomic adapter save; distinct lines; dead code removed) |
| 19 "No arm ever sees" | Reworded and counted |

### 12.3 Confirming review (`review_SI2_confirming_2026-12-11.md`, of 3500660: "freeze after the listed fixes")

| Point | Response |
|---|---|
| 1 Calibration numbers | Filled in (7.1, 7.2) |
| 2 Submission from a compute node untested | `SLURM_CONF` kept; a test-only submission from a compute node is a condition of the tag |
| 3 Better reading called selective | Stricter than proposed: removal in nats is now part of the test; tested |
| 4 Failed gate prints readings | Fixed; tested |
| 5 Mechanism confounded with contrast | Supported twins also scored aligned against neutral; condition stated in section 7 |
| 6 Run order | Workers mix both code assignments. The exploratory arms stay after the third block: the comparisons with randomization, copies and duplication were asked for, and behind a fourth block they might never run on an L40S. Cost: one or two confirmatory seeds |
| 7 Vanishing contrasts | Fixed |
| 8 to 13 Minor | Fixed (deadlines, report on any release failure, atomic files, submit script, scaling-limit flag, per-run time) |

### 12.4 Diff review (`review_SI2_diff_2026-12-11.md`, of 3500660..290e3a8: "fix first, but only text")

| Point | Response |
|---|---|
| 1 Calibration numbers | Filled in (7.1, 7.2) |
| 2 A near-perfect reader cannot be confirmed | The test stays, as the reviewer advises; the price is stated in section 7 and in every report |
| 3 Contradictory sentence when only the held-out set passes | Reworded, note and report |
| 4 Family shrinks when a test is lost | Planned size used; tested |
| 5 to 7 Minor | Label reworded; the release job always writes a report; run record corrected |
