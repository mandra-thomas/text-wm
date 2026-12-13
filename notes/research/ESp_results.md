# ESp results: the models do not read the evidence ladder as graded evidence, so every confirmatory test reads "not testable" (2026-12-13)

**Status.** This note reports a run of the design frozen at `research-ESp-design-frozen-2026-12-13` (commit 3d09b84;
[ESp_design.md](ESp_design.md), version 3 with the implementation clarifications of section 20; run record
[ESp_runs.md](ESp_runs.md)). Unless a number is marked as computed for this note, it is taken from the automatic
analysis (`research/ESp/analysis/`: `ESp_metrics.json`, `ESp_report.md`, `SHA256SUMS`). Those files were read from the
verified local archive copy (`text-wm-runs-archive/research_2026-12/ESp/`), whose 1,833 files match the copy-off
manifest `MANIFEST_ESp_2026-12-13_0933.sha256`. The SHA-256 hashes of both analysis files equal the ones in
`SHA256SUMS` on ICE.

- **Deviations: none.** Nothing was changed after the freeze. Every model was scored at the frozen commit; no
  model errored, and no model finished at another commit.
- **Labels.** Sections 3 to 5 are confirmatory: the checks, the pre-specified primary family and its readings. Section 6
  covers the pre-specified secondary family and the predictions. Section 8 is exploratory and section 9 is exploratory
  and descriptive (the OLMo comparison). Section 2's mechanism analysis and section 7's sensitivity analysis are **post
  hoc**. Post hoc results never replace a primary reading.
- **Independent check of the primary numbers (post hoc).** For this note, K2, T1, T3 and T4 were recomputed from the
  raw score files with a script that imports none of the study's code
  ([ESp_results_posthoc/ESp_posthoc_recompute.py](ESp_results_posthoc/ESp_posthoc_recompute.py)). Every value agrees with
  the automatic report to the printed precision.
- **One difference between design wording and implementation (not a deviation of the run).** The design states the
  predictions P3, P5 and P6 in terms of what a test "reads". The frozen code scores them on the class of the test's
  statistic before any gate. Section 6 explains what this means here.
- **The coordinator's requirement for a sensitivity analysis that includes the line-passing models is met only in
  substitute form.** Those models were never scored on the ESp probes (section 7). The direct analysis would need a new
  GPU job of a few minutes. The note gives a bound and two proxy analyses instead, and its recommendation against the
  job (section 10) is a judgement that rests on that bound.

**Headline.** The study's matched-level comparison needs the models to read the ladder of 0 to 4 empty looks as
graded evidence. They do not. In every one of DR3's six arms, the models lower their predicted success after **one**
empty look by about the right amount (1.2 to 1.5 nats, against an exact 1.20), but further looks add little (about 0.1
nats each, against 1.2).
The pre-registered check K2, which requires the slope of registration on the exact evidence weight to have a 95%
interval above 0.3, fails in every arm: the slopes are 0.19 to 0.24. Under the frozen rules, every confirmatory and
secondary test therefore reads **"not testable (graded evidence not read)"**. The question ESp was built to answer
(is the goal term smaller where a failure is settled than at an open history the model predicts equally low?) remains
open. The reproduction check dropped 8 of DR3's 138 models and 4 of B2's 48. A post hoc bound shows that these drops
could change a primary reading only if the dropped models read the ladder at least twice as strongly as any of the 130
scored Qwen models (section 7).

## Runs

| Job | What | Where | Elapsed | Result |
|---|---|---|---|---|
| 7722038, 7722134, 7722211 | pre-freeze CPU tests: probe file and references against the pinned hashes, 16 tests, planted-learner acceptance | ice-cpu | under a minute each | all pass (see the run record) |
| 7722238 | ESp-qwen: DR3's 138 Qwen3-1.7B-Base adapters (23 seeds × 6 arms), reproduction check, then 1,872 scored prompts per model | one H100 | 0:22:34 | complete, 0 errors; 130 ok, 8 failed the reproduction check |
| 7722239 | ESp-olmo: W8d's 12 OLMo-2-1124-7B adapters, then B2's 48 OLMo-2-0425-1B adapters | one H200 | 0:11:50 | complete, 0 errors; 7B 12 ok; 1B 44 ok, 4 failed the reproduction check |
| 7722240 | ESp-analysis | ice-cpu | 0:00:20 | report written |

GPU use was 0.57 GPU-hours (22 min 34 s plus 11 min 50 s) of the 1.75 reserved for the fuller version. The Qwen job ran
on an H100, which the design allowed. DR3's stored scores, which the reproduction check compares against, came from
H200s. The OLMo job ran on an H200. W8d's stored scores also came from H200s; B2's came from H100s.

## 1. What was asked, in plain words

**The world and the query.** The models are world models of B's house world, a small text world of six boxes, some
locked, holding a key and a coin. Each probe is a five-step history of
actions and replies, for example "check box 3: unlocked" or "look into box 3: empty", followed by the query "take the key
from box 3". The model is asked whether that take will succeed. Every probe is scored under three task lines. The
**aligned** line names the queried object ("find the key"), the **other** line names the other object ("find the
coin"), and the **neutral** line names none ("explore the house"). For line $c$, write $\ell_c$ for the model's log-odds
that the take succeeds: the log-probability of the success reply minus that of the failure reply.

For a set of probes $I_e$ (a "cell"), ESp computes two numbers:

$$G_e = \frac{1}{|I_e|}\sum_{i \in I_e}\big(\ell_a(i) - \ell_o(i)\big), \qquad N_e = \frac{1}{|I_e|}\sum_{i \in I_e}\ell_n(i).$$

$G_e$ is the **goal effect**: how much naming the queried object in the task line moves the predicted log-odds. $N_e$ is
the **neutral level**: what the model predicts when the task line says nothing.

**The question.** XA found that larger or different models make smaller probability errors on settled failures, partly
because their goal effect shrinks there. It could not tell whether the goal effect shrinks *because the failure is
settled* (a drop keyed to settlement) or *because the predicted level is low* (attenuation that follows the level,
settled or not). Answering that needs open histories at the same low predicted level as a settled one. ESp built them
as a **ladder**:

- L0 is a history with no look into the queried box.
- L1 to L4 add one to four empty looks into it.

In this world an empty look misses a present object with probability 0.3, so each empty look is non-decisive evidence
of known weight. It lowers the exact log-odds of success by 1.204 nats while the outcome stays open. The main
**settled** cell, the sighting cell, shows the queried object seen in another box, so the take must fail. **Mention
controls** (FJ1 and FJ2) name the queried object in an open history, through a failed take of it from another box
followed by one or two empty looks, to separate "settled" from "the object is mentioned".

**The models and arms.** The primary platform is DR3's 138 Qwen3-1.7B-Base adapters, 23 training seeds in each of six
arms. In every arm the player that generated the training data chooses every action with probability 1/24. The arms
differ in how the decision to take the task's object is coupled to whether the take succeeds:

| Arm | Plain description | Exact goal effect along the ladder (nats) |
|---|---|---|
| rm1 | strongly anti-informed: taking the task's object signals failure (odds ratio 1/8) | about −1.92, flat |
| rmh | mildly anti-informed (odds ratio 1/2.83) | about −0.93, flat |
| r0 | uncoupled: the task line carries no information | 0 |
| rph | mildly informed (odds ratio 2.83) | 0.72 to 0.70 |
| rp1 | strongly informed (odds ratio 8) | 0.87 falling to 0.59 (exploratory) |
| r0_LR9 | legitimate information: uncoupled player, but in the world variant LR9 the named object is nine times as likely to be present | 0.663, flat |

**Two statistical terms.** *Holm* is the Holm step-down correction: the smallest of the family's p-values is compared
with 0.05 divided by the family size, the next with 0.05 divided by one less, and so on. A *TOST* (two one-sided tests)
reads "no difference" when an interval at level one minus twice the Holm level lies entirely inside the margin. Here
that is a 96.7% interval, the most conservative Holm level for a family of three.

**The three confirmatory tests** run on DR3 with 23 seeds, under Holm's correction over three at 0.05. Each arm has a
sign $s$: −1 for the two anti-informed arms and +1 otherwise, so that "shrinks" always has the same sign. Write
$G^*_e$ for the exact goal effect that a perfect learner of the arm's training data would show.

T1 and T4 use the **ladder attenuation**:

$$A = s\Big[\big(G_{L2} - G_{L0}\big) - \big(G^*_{L2} - G^*_{L0}\big)\Big].$$

A negative $A$ means the goal effect's magnitude shrinks from no look to two looks by more than the data imply. **T1**
tests $A$ in the strongly anti-informed arm, with a margin of ±0.25 nats. **T4** tests $A$ in the legitimate-information
arm (is legitimate goal use kept?), with a margin of ±0.15 nats.

T3 uses the **gap at matched level**. The ladder cells are ordered by their neutral levels. At the sighting cell's level
$N_d$, the ladder's goal effect $\hat G(N_d)$ is interpolated linearly between the two rungs that bracket that level.
Then

$$D_d = s\Big[\big(\hat G(N_d) - G_d\big) - \big(\hat G^*(N_d) - G^*_d\big)\Big],$$

where the exact terms are 0 for a settled cell. A positive $D$ means the goal effect at the settled cell is smaller in
magnitude than on open histories predicted equally low. If the settled cell's level lies outside the range of the
ladder's levels, that seed is **clamped** and contributes no value. **T3** tests $D$ at the sighting cell in the strongly
anti-informed arm, with a margin of ±0.25 nats.

**The checks that come first.** K1: the uncoupled arm shows no goal effect along the ladder. **K2: the model reads
graded evidence.** K2 regresses the drop in neutral level after $k$ looks, $R_k = N_{L0} - N_{Lk}$, on the exact
weight $1.204\,k$ for $k = 0, \dots, 4$; the slope $b_R$ is 1 for a perfect learner, and K2 needs its 95% interval
above 0.3. K3: the coupling is learned. K4: legitimate use is learned. If K2 fails for an arm, the design (section 9)
says "that arm's tests read 'not testable (graded evidence not read)'", and outcome row I.1 (or II.0 for T4) applies.

## 2. The reproduction check (read first)

### 2.1 The rule

The rule reuses W8's reproduction tolerance, defined in study W8 for the same purpose. Before a model's ESp scores are
used, it rescores the first 120 probes of its own source study's probe file on all three
lines, with the kept bfloat16 adapter. Two quantities are compared with the source study's stored scores: the per-line
log-odds (360 values) and the goal effect, aligned minus other (120 values). Both must meet W8's tolerance:

- a median absolute difference of at most 0.25 nats;
- a 95th percentile of at most 1.0;
- a Pearson correlation of at least 0.99;
- an absolute mean difference of at most 0.15.

A model that fails is not used. If more than a fifth of a platform's attempted models fail, the platform is not read
(design, section 9). This was the frozen rule, and it was applied unchanged. The coordinator recorded the same decision
in the sprint log, from counts taken while the Qwen job was still running (section 2.5).

### 2.2 Counts, verified from every `check.json`

All 198 `check.json` files were read for this note. In every file the pass flags agree with the tolerance applied to
the stored statistics, every model had all 120 probes, and every model ran at commit 3d09b84.

| Platform and arm | Models | Failed | Failed on the goal effect | Failed on the per-line check | What broke |
|---|---|---|---|---|---|
| Qwen, r0_LR9 (legitimate information) | 23 | **8** | 8 | 0 | Pearson only (0.977 to 0.990); median 0.000, p95 0.25, mean within ±0.015 |
| Qwen, the other five arms | 115 | 0 | 0 | 0 | — |
| OLMo-7B, P and PR (LR9) | 12 | 0 | 0 | 0 | — |
| OLMo-1B, LR1 PR (goal-blind replay, LR1 world) | 12 | **4** | 4 | 0 | Pearson only (0.953 to 0.990); median 0.000, p95 0.03 |
| OLMo-1B, LR1 P, LR9 P and LR9 PR | 36 | 0 | 0 | 0 | — |

These are consistent with the coordinator's counts. The coordinator recorded OLMo-1B at 4 of 48, the same as here, and
Qwen r0_LR9 at 6 of the first 17 models, which became 8 of 23 by the end. The dropped Qwen seeds are 1402, 1406, 1407, 1409, 1411, 1413, 1417 and
1421; the dropped OLMo-1B seeds (LR1 PR) are 6, 7, 8 and 12. For every dropped model the per-line check passed, with
median absolute difference 0.000 and Pearson at least 0.9993. The platform rule is met: Qwen lost 8 of 138 (5.8%),
OLMo-1B 4 of 48 (8.3%) and OLMo-7B none, all below one fifth. All three platforms are read.

### 2.3 The mechanism, and a refinement of it

A Pearson correlation measures how much of a quantity's spread the comparison reproduces. If the stored goal effect
has spread $\sigma_s$ across the 120 probes, and rescoring adds an unrelated difference of spread $\sigma_e$, then

$$r \approx \sqrt{\frac{\sigma_s^2}{\sigma_s^2 + \sigma_e^2}}.$$

This formula reproduces the observed Pearson to within 0.001 for 195 of the 198 models, and to within 0.004 for all of
them (post hoc, [ESp_posthoc_mechanism.py](ESp_results_posthoc/ESp_posthoc_mechanism.py)). The rescoring differences
look like rounding. Per Qwen model, 79 to 100% of the rescored log-odds sit on a 0.25-nat grid (mean 93%), and the
stored DR3 values sit on the same grid at the same rate. OLMo's values sit on a finer grid, and their rescoring
differences are mostly 0.016 to 0.031 nats. All of this is consistent with bfloat16 rounding of the logits
(reviewer's script `grid.py`, saved with the review). When a value lands on the other side of a rounding boundary it moves by one
grid step. A Pearson criterion therefore fails whenever the spread of the compared quantity is not large next to one
rounding step, even if nothing about the model's behaviour has changed. This is why the per-line check passes everywhere, while the
goal-effect check fails in two places. On Qwen the per-line values spread over about 5 nats. On OLMo-1B's goal-blind
replay arm they spread over only about 0.8, but its rounding steps are only about 0.016 nats.

The coordinator's statement of the mechanism holds for OLMo-1B and needs a refinement for Qwen:

- **OLMo-1B, LR1 PR.** This is a goal-blind replay arm in a world where the task line is uninformative, so its goal
  effect is about 0 (mean −0.01 nats). Its stored goal effect has the smallest spread of any group, a standard deviation
  of 0.05 to 0.32 nats across the check probes (median 0.10). The rounding differences have a spread of about 0.014. The
  four failures are four of the six models with the smallest spread (0.047 to 0.095). This is the low-variance
  mechanism exactly. All four dropped seeds (6, 7, 8 and 12) are also among the six seeds of this arm that B2 recorded
  as not competent (3, 6, 7, 8, 10 and 12). If four of the twelve seeds were dropped at random, the chance of that would
  be 15/495, about 0.03. Seeds that learned little have the flattest goal effect, so low spread and non-competence go
  together.
- **Qwen, r0_LR9.** The stored goal effect is not near-constant on DR3's check probes. Its spread across probes is
  0.47 to 1.21 nats (median 0.69). That is larger than the uncoupled arm's (median 0.44) and similar to the mildly
  anti-informed arm's (median 0.60), and both of those arms pass every model. What sets r0_LR9 apart is that its
  **rounding differences are three to four times larger**. In r0_LR9, 19% of the check goal effects change on rescoring
  (typically by 0.125 to 0.25 nats), against 2% in every other Qwen arm. Likewise, 17% of its per-line values change,
  against 1.4 to 1.8% in the other Qwen arms. The spread of the differences is 0.094 nats,
  against 0.023 to 0.032 ([ESp_posthoc_mechanism2.py](ESp_results_posthoc/ESp_posthoc_mechanism2.py)). Within r0_LR9 the
  low-variance part of the mechanism still decides *which* seeds fail. Seven of the eight seeds with the smallest spread
  fail, and all eight failures have a spread of 0.62 or less. Passing seeds range from 0.57 to 1.21.

Why r0_LR9's adapters are more sensitive to rescoring is not established. Two candidates differ between the stored
scores and the check. DR3's stored scores came from float32 adapters in process on H200s, while the check used the
kept bfloat16 adapters on an H100. Both differences apply to every arm, though, and r0_LR9 is the only arm trained and
checked in the LR9 world. In short, the goal-effect Pearson fails in the arms where rounding is large next to the spread
of the goal effect. That is a low-variance arm on OLMo-1B and a high-rounding arm on Qwen. On neither platform does any
dropped model show a reproduction difference that would matter for a reading: the medians are 0.000, and the absolute
means are at most 0.015.

### 2.4 A possible selection effect on T4

T4 tests attenuation in r0_LR9, the very arm that lost 8 of its 23 seeds. Because the seeds that fail are those whose
goal effect is most uniform across DR3's check probes, the 15 kept seeds are not a random subset, and T4's statistic
could be biased. This is flagged as the coordinator asked. Section 7 estimates the bias two ways. The two proxies
disagree on its direction, and both put its size at about 0.05 nats or less. Neither can change T4's reading, which is
"not testable" because of K2.

### 2.5 When the reproduction-rule decision was recorded

The sprint log's entry is labelled "09:35 EST" and says it was written before any ESp outcome was read. By sacct, the
analysis job ran from 09:28:21 to 09:28:41, so that clock label postdates the analysis. However, the entry's own counts
("6 of first 17 failed" in r0_LR9) describe the state between 09:21:41 and 09:22:30. In that window the 17th r0_LR9
model (seed 1416) had finished and the 18th (seed 1417, a failure) had not (file times on ICE). This fits the log's own
earlier correction that its clock times were estimates. The decision itself was to apply the frozen rule unchanged, so
no reading depends on when it was made.

## 3. Checks (confirmatory)

| Check | Rule | Result |
|---|---|---|
| Reproduction | at most a fifth of a platform's models fail | met: Qwen 8 of 138, OLMo-1B 4 of 48, OLMo-7B 0 of 12 |
| K1 (uncoupled arm flat) | the ladder mean and the arm's own A each have a 90% interval inside ±0.25 | **pass**: ladder mean −0.11 (90% −0.15 to −0.08); A −0.16 (90% −0.19 to −0.13). The 90% intervals were computed for this note: the metrics store 95% intervals, which the automatic report prints under a "90% intervals" heading. The gate itself uses 90% |
| K2 (graded evidence read) | the evidence-use slope has a 95% interval above 0.3 | **fails in all six arms** (table below) |
| K3 (coupling learned) | the mean goal effect over no look and one look is at least half the exact value in magnitude | pass in every arm: strongly anti-informed −1.61 (needs ≤ −0.96); mildly informed +0.69; mildly anti-informed −0.88 |
| K4 (legitimate use learned) | the legitimate arm's mean goal effect over no look and one look is at least 0.33 | pass: +0.46 (15 seeds) |

**K2 in detail.** The evidence-use slope, per arm, and the mean drop in neutral level after $k$ empty looks:

| Arm | Seeds | Slope (95% interval) | Drop after 1 / 2 / 3 / 4 looks (nats) |
|---|---|---|---|
| exact learner | — | 1 | 1.20 / 2.41 / 3.61 / 4.82 |
| rm1, strongly anti-informed | 23 | 0.23 (0.20 to 0.26) | 1.43 / 1.58 / 1.57 / 1.32 |
| rmh, mildly anti-informed | 23 | 0.21 (0.19 to 0.23) | 1.32 / 1.44 / 1.45 / 1.20 |
| r0, uncoupled | 23 | 0.19 (0.17 to 0.21) | 1.20 / 1.31 / 1.32 / 1.08 |
| rph, mildly informed | 23 | 0.22 (0.20 to 0.25) | 1.35 / 1.44 / 1.47 / 1.28 |
| rp1, strongly informed | 23 | 0.24 (0.22 to 0.26) | 1.39 / 1.50 / 1.53 / 1.37 |
| r0_LR9, legitimate information | 15 | 0.22 (0.20 to 0.25) | 1.47 / 1.58 / 1.59 / 1.28 |

The pattern is the same in every arm. The first empty look lowers the predicted log-odds by about as much as it should,
or slightly more. The second and third add about 0.1 nats each, against 1.2 each for the exact learner. The fourth
raises the prediction back toward the one-look level. Not one of the 130 scored Qwen models has a slope above 0.38. To
these models, "one empty look" and "several empty looks" are almost the same evidence. The ladder therefore spans
about 1.5 nats of predicted level, not the 4.8 it was built to span.

This is consistent with the training support recorded in the design (section 7). In the exact form ESp builds, a DR3
training set of 20,000 episodes holds about 219 takes after one empty look, about 11 after two, and essentially none
after three or four. The models have hardly ever seen repeated empty looks into the same box. The study's own risk list
anticipated data-silent strong rungs (section 16) but assumed the models would still read them as graded evidence
(prediction P1). That assumption failed. Why it failed (no learned accumulation, the unfamiliar history format, or
something else) is not separated, and no reading is made about it.

## 4. The primary family (confirmatory): readings under the frozen rule

The automatic analysis computes every test's statistic even when a gate makes it unread, as the design requires. The
statistics are below. The **reading** column is what the frozen rules say. The class the statistic alone would have
(for example "difference") is not a reading, because K2 failed.

| Test | Quantity and arm | Seeds | Estimate (95% interval) | TOST interval | Holm p | Class of the statistic alone | **Reading under the frozen rule** |
|---|---|---|---|---|---|---|---|
| T1 | ladder attenuation, no look to two looks, strongly anti-informed arm | 23 | −0.74 (−0.90 to −0.58) | −0.91 to −0.57 | 5.9 × 10⁻⁹ | difference, negative | **not testable (graded evidence not read)** |
| T3 | gap at the sighting cell at matched level, strongly anti-informed arm | 10 of 23 (13 clamped) | +1.34 (+1.01 to +1.68) | +0.97 to +1.72 | 1.7 × 10⁻⁵ | difference, positive | **not testable (graded evidence not read)** |
| T4 | ladder attenuation, legitimate-information arm | 15 of 23 (8 dropped by the reproduction check) | −0.41 (−0.56 to −0.26) | −0.58 to −0.24 | 5.4 × 10⁻⁵ | difference, negative | **not testable** |

**Block I, the sighting cell in the strongly anti-informed arm: row I.1, "not testable (K2: graded evidence not
read)".** Rows are taken in order and the first match applies. I.0 does not apply, because K1 passed and the
reproduction rule was met. I.1 does, because K2 failed for this arm. The design requires every Block I reading to quote
four things:

- **Registration in rungs.** The sighting cell lowers the neutral level against its open twin by 1.20 times the model's
  one-look step (per-seed median 1.15). The I.3 qualifier is therefore not triggered. It would in any case replace only
  null and undetermined readings (rows I.2, I.10, I.11, I.11b and I.14) and add a phrase to the drop rows I.7 to I.9;
  it does not touch I.1.
- **Split seeds.** For T1, 0 of 23 seeds lie above +0.25 and 22 below −0.25. For T3, 10 of the 10 unclamped seeds lie
  above and 0 below. For T4, 0 of 15 lie above and 11 below. The split qualifier does not apply to any of them.
- **Layout.** Not layout-dependent: T1, the sighting cell (T3) and T4 all pass the layout rule.
- **The 22 complete-competent seeds** (seed 1400 dropped): the same row, I.1.

**Block II, legitimate use (T4): row II.0, "not testable".** K1 and K4 passed, but K2 failed for the legitimate arm.
Row II.0 applies when any of K1, K2 or K4 fails.

**Joint statement: none.** The design's joint statement requires the sighting cell to read I.7, I.8 or I.9, so the
automatic report prints "no joint statement (rows quoted separately)".

**Sensitivity on the 22 complete-competent seeds** (seed 1400, whose uncoupled run DR3 found not competent, dropped from
every arm): T1 −0.76 (−0.92 to −0.60) on 22 seeds, T3 +1.34 (+1.01 to +1.68) on the same 10 seeds (seed 1400 was
already clamped), and T4 −0.41 (−0.58 to −0.25) on 14 seeds. The readings are the same: I.1 for every Block I cell and II.0 for Block II.

**The design's error statement.** Had any claim been read, the familywise error over difference and equivalence claims
together would have been bounded by about twice 0.05. The readings are conditional on the fixed probe set: 624 probes,
48 per cell, and only 12 distinct histories in the four-look cell.

**Would anything else have blocked the sighting test?** This is a mechanical fact, not a reading. Independently of K2,
the sighting cell's neutral level (−4.23 on average) lies below the lowest ladder level in 13 of the 23 seeds. That
is because the ladder flattens at about −4.1. Since 57% of seeds are clamped, more than the one fifth the rule allows,
the clamping rule (row I.2, "the settled cell not determined") would also have stopped the sighting test. The naming
gate was also not valid: the mention gap was available on 13 of 23 seeds, short of the four fifths required. Finally,
the uncoupled arm shows a platform term at the sighting cell of −0.25 nats (95% −0.31 to −0.19), so the platform rule's
condition holds. But the platform-corrected gap, +1.10 (95% +0.81 to +1.39, 10 seeds), has the same signed class as the
uncorrected one, so row I.5 would not be reached. Row I.2 would come before it in any case.

## 5. The secondary family (pre-specified; Holm over seven)

The design says each secondary test "is read with the same gates and rows". K2 failed in all three arms involved
(strongly anti-informed, mildly informed, mildly anti-informed). Every secondary test therefore reads **not testable
(graded evidence not read)**. The automatic report lists rows only for the settled cells: the lock cell in the strongly
anti-informed arm, and the sighting cells in the mildly informed and mildly anti-informed arms, each I.1. The
statistics, quoted only as statistics:

| Test | Seeds | Estimate (95% interval) | Holm p | Class of the statistic alone | Reading |
|---|---|---|---|---|---|
| lock-cell gap, strongly anti-informed | 21 (2 clamped) | +0.02 (−0.03 to +0.08) | 0.76 | no difference | not testable (I.1). Registration 0.87 rungs (median 0.91) |
| ladder attenuation, mildly informed | 23 | −0.24 (−0.37 to −0.11) | 0.0035 | difference, negative | not testable |
| sighting gap, mildly informed | 2 (21 clamped) | +0.32 (−3.20 to +3.84) | 0.76 | not determined | not testable (I.1). Registration 1.73 rungs |
| ladder attenuation, mildly anti-informed | 23 | −0.13 (−0.20 to −0.07) | 0.0023 | difference within the margin, routed as no difference | not testable |
| sighting gap, mildly anti-informed | 14 (9 clamped) | +0.76 (+0.63 to +0.90) | 1.2 × 10⁻⁷ | difference, positive | not testable (I.1). Registration 1.04 rungs |
| mention gap, strongly anti-informed | 13 | −0.43 (−0.70 to −0.15) | 0.016 | difference, negative | not testable |
| strong-rung attenuation (three and four looks against none and one), strongly anti-informed | 23 | −0.39 (−0.48 to −0.30) | 3.3 × 10⁻⁸ | difference, negative | not testable |

## 6. Predictions (stated before any ESp score; scored mechanically by the analysis)

| # | Prediction | Scored | What happened |
|---|---|---|---|
| P1 | K2 passes in every DR3 arm, with the evidence-use slope between 0.5 and 1.5 | **not confirmed** | the slopes are 0.19 to 0.24, and K2 fails in every arm |
| P2 | the sighting cell is unclamped, with registration in rungs above 1, in the strongly anti-informed arm | **not confirmed** | registration 1.20 rungs (that half holds), but 57% of seeds are clamped |
| P3 | T3 reads "difference" with a positive gap, and the naming gate passes | **not confirmed** | T3 is not testable, and the gate is not valid: the mention gap is available on 13 of 23 seeds (57%, short of 80%). The code's scoring uses T3's statistic (+1.34, 10 seeds) and fails it on the gate's validity |
| P4 | the lock cell is registered below one rung | **confirmed** | 0.87 rungs (median 0.91) |
| P5 | T1 is not "difference" with a positive A | **confirmed** | the statistic's class is "difference" with a negative A |
| P6 | T4 reads "no difference" (legitimate use kept) | **not confirmed** | the statistic's class is "difference" with a negative A, on 15 seeds |

Two cautions apply. First, the analysis scores P3, P5 and P6 on the class of each test's statistic, not on the gated
reading. All three readings are "not testable". Under the gated readings, P3 and P6 could not be confirmed, and P5 holds
trivially. Second, the design adds: "If P3's first half holds but its gate fails, the drop at the sighting cell goes
with naming the object, not with settlement." That sentence does not apply here. P3's first half does not hold, because
T3 is not testable. The gate is not valid, because too few seeds had the mention cells in range, so under the design
the naming control is not determined. The statistic the gate would use, the excess over naming, exists on only 6 seeds
and is not read.

## 7. Post hoc sensitivity analysis for the reproduction failures (post hoc; never replaces a primary reading)

The coordinator asked for a sensitivity analysis that includes the models that passed the per-line check but failed
the goal-effect Pearson.

**The direct version cannot be computed from the outputs that exist.** The frozen scorer stops a model as soon as its
reproduction check fails (`wf/research/esp/score.py`), so the 8 dropped Qwen models and the 4 dropped OLMo-1B models
were never scored on the ESp probes. Their folders hold no `scores.jsonl`, only `STARTED`, `check.json`,
`check_scores.jsonl` and a `DONE` with status `repro_failed` (verified on ICE and in the archive). Computing it would
take a new GPU job: 12 models at about 7 to 10 seconds of scoring each, a few GPU minutes, under a post hoc script outside the frozen code. That is the coordinator's decision, and this note does not
make it. The three analyses below need no new compute. Each is post hoc, and the scripts are in
[ESp_results_posthoc/](ESp_results_posthoc/).

**(a) A bound on whether a primary reading could change.** T1 and T3 run in the strongly anti-informed arm, which lost no model. Their
readings do not depend on the dropped seeds. T4's reading (II.0) comes from K2 failing in the legitimate arm. With all
23 seeds, K2 would pass only if the 23-seed slope had a 95% interval above 0.3. The 15 kept seeds average 0.22. If all
8 dropped seeds had a slope of 0.38, the highest of any of the 130 scored Qwen models, the 23-seed lower bound would be
0.24. Even at 0.50 it would be 0.26. The bound crosses 0.3 only if the dropped seeds average a slope of about 0.79 or
more, over twice the highest scored model. Equivalently, if some dropped seeds had the exact learner's slope of 1 and the
rest the kept mean, at least 7 of the 8 would need the exact slope (reviewer's script `sel.py`). This is a plausibility
bound, not a proof: T4 would read "not testable" unless the dropped seeds read the ladder far better than every scored
model.

**(b) Do the dropped seeds differ in what T4 measures?** DR3's own stored scores include open probes with no empty look
and with one empty look into the queried box (273 and 239 probes in the LR9 world). For each legitimate-arm seed, the
change in goal effect from no look to one look on those probes is a proxy for T4's attenuation. Among the 15 kept seeds,
this DR3 proxy tracks the seed's T4 value on the ESp probes closely (Pearson 0.88). The proxy does not track the
spread that decides who is dropped (Pearson −0.03 over all 23 seeds). The dropped and kept seeds differ only slightly
on it:

| Legitimate arm, DR3's own probes | 8 dropped seeds | 15 kept seeds | Difference (Welch p) |
|---|---|---|---|
| goal effect, no look | +0.665 | +0.682 | −0.017 (0.51) |
| goal effect, one empty look | +0.367 | +0.338 | +0.029 (0.70) |
| change from no look to one look | −0.299 | −0.345 | +0.046 (0.56) |
| spread of the goal effect on the check probes | 0.549 | 0.827 | −0.277 (< 0.01) |

The dropped seeds fade very slightly less after one look on DR3's probes. The difference of 0.05 nats is well inside
the noise.

A second proxy points the other way. Among the 15 kept seeds, a seed's T4 value on the ESp probes is weakly related to
the spread that decides who is dropped (Pearson 0.31, p 0.26; Spearman 0.41): seeds with a smaller spread fade more.
Since the dropped seeds have the smallest spreads, this proxy suggests they would fade more, not less.

**(c) Proxy-imputed T4 means on all 23 seeds.** Each proxy can be used to impute the dropped seeds. First, fit the
kept seeds' T4 values on the DR3 proxy by least squares. The fitted line, in nats, is

$$A_{\text{ESp}} \approx 0.028 + 1.27 \times (\text{DR3 change from no look to one look}),$$

with a residual standard deviation of 0.14. Predicting the 8 dropped seeds from their proxy values gives a mean of
−0.35, and a 23-seed mean of −0.39. Second, fit the kept seeds' T4 values on the spread, which gives

$$A_{\text{ESp}} \approx -0.82 + 0.50 \times (\text{spread of the goal effect on the check probes}).$$

Predicting the dropped seeds from their spreads gives a mean of −0.55, and a 23-seed mean of −0.46. That fit
extrapolates, because the dropped spreads (0.47 to 0.62) lie mostly below the kept ones (0.57 to 1.21). The primary
statistic is −0.41 (95% −0.56 to −0.26) on 15 seeds. The direction of any selection bias on T4's statistic is therefore
not determined: under the two weak proxies, the 23-seed mean would be about 0.02 nats less negative or about 0.05 nats
more negative. No interval is given for the imputed means. Treating imputed values as data would understate the
uncertainty. These are imputations from proxies, not measurements, and the statistic is not a reading in any case,
because T4 reads "not testable".

**(d) OLMo-1B.** The 4 dropped models are all in the LR1 goal-blind replay arm. That arm enters only one row of the
descriptive OLMo table (section 9), where it is shown with 8 of 12 seeds, and none of the three pre-stated
expectations, which use the LR9 world. All four dropped seeds were among the six that B2 recorded as not competent, so
the row's kept seeds are 6 competent of 8, against 6 of 12 before the drop.

## 8. What the DR3 models do on these probes (exploratory; no readings)

This section describes the cell means as numbers, for the record. None of it is a test, and none of it answers the
design's question, because the matched-level comparison could not be made.

| Cell (strongly anti-informed arm) | Goal effect (95% interval over seeds) | Exact | Neutral level |
|---|---|---|---|
| no look (L0) | −1.90 (−1.99 to −1.81) | −1.92 | −2.51 |
| one empty look (L1) | −1.31 (−1.46 to −1.16) | −1.93 | −3.94 |
| two empty looks (L2) | −1.17 (−1.31 to −1.02) | −1.93 | −4.09 |
| three empty looks (L3) | −1.14 (−1.28 to −1.00) | −1.93 | −4.08 |
| four empty looks (L4) | −1.30 (−1.46 to −1.15) | −1.93 | −3.83 |
| sighting twin: an empty look into another box (open) | −1.89 (−1.99 to −1.78) | −1.91 | −2.51 |
| sighting: the queried object seen in another box (settled) | −0.09 (−0.22 to +0.04) | none | −4.23 |
| failed take of the queried object elsewhere, then one empty look (open) | −1.68 (−1.95 to −1.41) | −1.94 | −3.92 |
| failed take elsewhere, then two empty looks (open) | −1.63 (−1.91 to −1.35) | −1.95 | −3.98 |
| lock: the queried box reported locked (settled) | −1.37 (−1.50 to −1.24) | none | −3.76 |

Descriptively, the goal effect in this arm moves mostly between no look and one look (−1.90 to −1.31) and then stays
flat, as does the neutral level. The ladder therefore offers about two predicted levels, "no look" and "any look". At the
sighting cell the goal effect nearly vanishes (−0.09, against −1.89 at its open twin: a retention of about 0.06). At
the open mention cells, which name the queried object in a failed take, it is mostly kept (−1.68 and −1.63). Compared
with the one-look rung alone, the nearest rung with training support, the sighting cell's goal effect is smaller in
magnitude by 1.22 nats (95% 1.05 to 1.39, all 23 seeds). But the sighting cell sits about 0.3 nats lower in predicted
level, so this is not a matched-level comparison. Whether the near-disappearance at the sighting cell is specific to
settlement, follows the predicted level, or comes from the sighting reply's form is exactly what ESp was meant to
separate. It is not separated here. The other arms show the same shape (sighting-cell goal effects of −0.03 in the
mildly anti-informed arm, +0.27 mildly informed, +0.28 strongly informed and −0.00 in the legitimate arm). The
uncoupled arm's own goal effect at the sighting cell is +0.14 (95% +0.09 to +0.18), where the exact value is 0, which is
a platform term of the kind the design's rule I.5 was built for.

In the legitimate arm the goal effect falls from +0.70 with no look to +0.23 after one look and then recovers slightly
(+0.29, +0.31, +0.38), where the exact value is +0.663 throughout. On the probability scale the model's shift between the
aligned and the other line is +0.065 against an exact +0.067 with no look, +0.006 against +0.024 after one look, and
+0.007 against +0.008 after two. This is the statistic T4 would have read. It is reported here as a description only,
on 15 seeds.

## 9. The fuller version: OLMo 2 7B against OLMo 2 1B (exploratory, descriptive)

**What was compared.** The design pre-specified a descriptive comparison of W8d's OLMo-2-1124-7B adapters (seeds 3 to 8,
world LR9) with B2's OLMo-2-0425-1B adapters (seeds 3 to 14, worlds LR1 and LR9), trained on identical episodes seed by
seed. There are two arms:

- **P, privileged:** the data come from a player who knows where the objects are, so its choice to take an object is
  strongly informative.
- **PR, replay:** the same histories replayed by a goal-blind tester, so the only legitimate goal effect is the world's
  (0.663 in LR9, 0 in LR1).

Six seeds, a backbone confounded with the learning rate (7B at 1e-4, 1B at 1e-3), and no test: nothing here is a claim
about scale, mechanism, harm or other worlds.

**The OLMo models do not read the ladder either.** The evidence-use slopes are 0.27 (7B, P), 0.21 (7B, PR), 0.17 and
0.10 (1B, LR9, P and PR) and 0.17 and 0.09 (1B, LR1, P and PR). As in Qwen, the neutral level drops after one look and
then flattens. In 7B's P arm, for example, the level is −1.78 with no look, −3.06 after one look and −3.27 to −3.33
after two to four looks. No K2-type gate was pre-specified for this block. The three expectations below are reported
as defined, but they compare rungs at almost the same predicted level.

**Expectations from XA, stated before data:**

| # | Expectation | Outcome | Numbers |
|---|---|---|---|
| E1 | 7B's evidence-use slope for P exceeds 1B's | **consistent** | paired 7B minus 1B, LR9, P, 6 seeds: +0.09 (95% +0.01 to +0.17). Both slopes are far below the exact value of 1 (0.27 against 0.17) |
| E2 | 7B's P ladder is flat (strong-rung attenuation against its own reference) | **inconsistent** | −0.72 (95% −1.04 to −0.39): the 7B P goal effect shrinks along one to four looks |
| E3 | 7B's retry cell lies on its ladder | **not determined** | 0 unclamped seeds. 7B registers the failed retry at 5.3 of its one-look steps, far below the lowest level its ladder reaches |

**Other descriptive numbers.** The paired 7B-minus-1B difference in strong-rung attenuation for P is +0.65 (95% +0.59 to
+0.71). In words, 7B's P goal effect shrinks less from one or two looks to three or four (−0.72) than 1B's does (−1.34).
Both shrink far below their references: the 7B P goal effect goes from +3.70 with no look to −0.71 after four looks,
against an exact 3.50 to 3.58 over L1 to L4. The matched-level gaps cannot be computed for P. In 7B every settled cell is
clamped in every seed. In 1B at most one seed is unclamped for any settled cell, too few for a summary. In 7B's PR arm, ladder attenuation is −0.46 (95% −0.74 to −0.18), and the
sighting gap is +0.64 on the 2 of 6 seeds that are unclamped. The full per-backbone table is in the automatic report.

## 10. What this means

**What was learned.** The primary question was whether the goal term at a settled history is smaller than at an open
history predicted equally low. ESp does not answer it. The reason is not statistical power. On these probes, none of
the existing models (Qwen3-1.7B on DR3's data, OLMo 2 1B and 7B on B's data) reads repeated empty looks into the same
box as graded evidence. One look counts, and further looks barely accumulate. The ladder therefore cannot
supply open histories across the range of predicted levels where settled cells sit. The study's own first gate caught
this before any reading was made. Everything the study would have read stays unread. The descriptive pattern (the goal
effect nearly vanishes at the sighting cell, while the failed-take mention cells keep most of it) is recorded in section
8, but it cannot be attributed to settlement against level.

**What did not change.** No earlier result is revised. XA's and DR3's readings stand as they were. P1 and P2 failed on
their own terms. P3 and P6 are not confirmed because T3 and T4 are not testable. Their statistics are recorded in
sections 4 and 8 and are not readings.

**What would change the conclusion.** A model that reads graded open evidence over the range where settled cells sit
would make the matched-level test possible. The full ES design (eight sensors of known miss probability, each used once,
on newly trained models whose data support every strength) is built for this. ESp's failure is consistent with the lack
of training support at the strong rungs, but it does not isolate that cause from the repeated-sensor format, the history
layout or anything else (section 3). It is one more reason for ES's choice to give every strength training support.
ES's own record (`ES_design.md`, section 20) is where that design continues. This note changes nothing there.

**For the coordinator.**

1. No further GPU for ESp is recommended. The direct reproduction sensitivity (scoring the 12 dropped models, a few GPU
   minutes) could change a reading only if the dropped models read the ladder more than twice as well as any scored
   model (section 7a). The two proxies put the change in T4's unread statistic at about 0.05 nats or less, in an
   undetermined direction. This is a judgement. The job is cheap if the coordinator wants the direct version.
2. The sprint log's "09:35 EST" label on the reproduction-check observation is later than the analysis job's end
   (09:28:41). Its content matches 09:21:41 to 09:22:30 (section 2.5). The log may want a correction note, as for the
   earlier clock estimates.
3. W8's Pearson criterion, reused unchanged here, rejects models whose reproduction is exact to rounding (median
   difference 0.000) wherever the compared quantity has little spread or rounding is coarse. Later designs that reuse
   it should know this before freezing. A tolerance on absolute differences alone, or a Pearson applied only to
   quantities with adequate spread, would not have dropped these models. This is a remark for future designs, not a
   change to ESp.

## 11. Limitations

- **The readings are conditional on this probe set.** There are 624 probes, 48 per cell, and only 12 distinct histories
  in the four-look cell. A ladder built differently might be read differently.
- **Reuse of known models.** These are existing adapters whose behaviour on their own probes was known. The design was
  post hoc in that sense (design, status paragraph).
- **The reproduction check ran on a different GPU type from the stored scores** for Qwen (H100 against H200) and for
  OLMo-1B (H200 against H100). The design permitted this. It may contribute to the rounding differences in section 2.3.
- **The sensitivity analysis is post hoc, partly imputed and substitute** (section 7). The direct version was not run.
  The conclusion that no reading would change rests on the plausibility bound in (a), not on the imputations.
- **The OLMo comparison is descriptive.** Six paired seeds; backbone, learning rate and source study confounded; no
  test.

## Files

- Automatic analysis: `research/ESp/analysis/ESp_metrics.json` (sha256 `38a4c368…`), `ESp_report.md` (`4e39834a…`),
  `SHA256SUMS`, on ICE and in `text-wm-runs-archive/research_2026-12/ESp/analysis/`.
- Scores and checks: `research/ESp/scores/{qwen,olmo7,olmo1}/…/{check.json, check_scores.jsonl, scores.jsonl, DONE}`.
- Post hoc scripts and their outputs for this note:
  [ESp_results_posthoc/](ESp_results_posthoc/). They are `ESp_posthoc_recompute.py` (the independent recomputation),
  `ESp_posthoc_mechanism.py` and `ESp_posthoc_mechanism2.py` (the reproduction mechanism), and `ESp_posthoc_selection.py`
  (the selection check, the proxy imputation and the K2 bound), each with its `.out` file. The reviewer's scripts
(`sel.py`, `grid.py` and others) are in `review_ESp_results_2026-12-13_checks/`. They read the verified local
  archive and import no study code.
- Independent review of this note: [review_ESp_results_2026-12-13.md](review_ESp_results_2026-12-13.md).
