# W8b: is the task line's cost specific to the privileged-data models?

**Status: post hoc.** Designed on 2026-12-12, after W8's results ([W8_results.md](W8_results.md)) were read, and frozen
before any W8b episode was run. Approved by the coordinator with a cap of 0.6 GPU-h. Changes after the freeze tag go to
`W8_deviations.md`, dated, before the affected results are read.

## 1. Question

In W8, asking B's privileged-data models (P) with the task line, instead of without it, cost the planner 5.6 points of
expected success (95% interval +3.9 to +7.2; test T3). W8 could not say whether that cost comes from training on
privileged data, because no other arm was asked without the task line. W8b asks:

> Is the task line's cost to the planner larger for models trained on the privileged player's episodes (P) than for models
> trained on the same-information player's episodes (S)?

S is the comparator because its training data carry no excess dependence on the task line, and in W8 its models were
competent (cost against the exact planner 1.3 to 1.6 points). The line cost is computed within each arm, on the same
episodes; between P and S, their training data still differ in coverage and actions (below).

**What is already known, and what is open.** W8 measured three of the four inputs:
- P's cost with the line: 7.1 to 8.6 points;
- P's cost without it: 1.9 to 2.3 points;
- S's cost with the line: 1.3 to 1.6 points.

Unless S's planner without the line beats the exact planner, the expected result is a difference of about 4 to 6 points.
This forecast is written here before any W8b run. What is genuinely open:
- S's cost without the line;
- whether P's line cost replicates on fresh episodes;
- the classification of lost episodes (section 4).

**What a difference would and would not show.** P and S differ in what their players knew, and also in which actions the
players took. So P minus S is the combined effect of training on P's data rather than S's (as in B's design), not the
information alone.

## 2. Design

Everything is W8's frozen code and configuration (`research-W8-design-frozen-2026-12-11`), unchanged, with two exceptions:

- **Fresh episodes.** Each training seed $k$ uses episode set $3027 + k$ (W8 used $2027 + k$, and 2026 for its simulation),
  1,000 episodes per seed, shared by every arm and deployment of that seed. A test checks that no episode repeats W8's.
- **Every arm both ways.** All 15 restored models (arms P, S, PR, Q, R; LR9; seeds 0 to 2) are asked with the task line and
  without it ("explore the house"): 30 closed-loop runs.

The planner, prompts, scorer, scoring check, outcome (expected success) and episode construction are W8's. The loop is
W8's `lm_loop`, run through `wf/research/w8b/loop.py`, which only sets the episode seed.

## 3. Estimand and test

For arm $a$, training seed $s$ and episode $i$, let $x_{a,s,i}^{\text{with}}$ and $x_{a,s,i}^{\text{without}}$ be the
expected success with and without the task line. The *line cost* is

$$c_{a,s,i} = x_{a,s,i}^{\text{without}} - x_{a,s,i}^{\text{with}},$$

positive when the line costs. The primary estimand, per seed, is the mean over episodes of

$$d_{s,i} = c_{\text{P},s,i} - c_{\text{S},s,i},$$

paired by episode. The test is a two-sided one-sample t on the three seed means (2 degrees of freedom). It is the only
primary test, so there is no multiplicity correction.

**Readings (fixed now).**

- **Not interpretable:** P's own line cost does not replicate on the fresh episodes (its 95% interval, three seeds, does
  not lie above 0). It is reported first.
- **Comparator not adequate:** S is not competent in every seed, so no other reading is given. *Competent* means that S's
  models asked without the task line cost the planner at most 5 points against the exact planner (95% upper bound), W8's
  control rule.
- **Difference (worse) or (better):** p at most 0.05.
- **No difference:** not a difference, and the unadjusted 90% interval lies within ±2 points (W8's margin).
- **Not determined:** anything else.
- **Not computed:** fewer than three seeds. Never read as no difference.

If the seeds disagree in sign, that is stated first.

**Decomposition.** The interaction equals P's cost minus S's with the line, minus the same gap without it. Both gaps are
reported. A difference is called *attributable to P's training* only if the gap without the line has a 90% interval
within ±2 points. Otherwise it reads "difference, not attributable: P and S also differ without the line", since part of
the interaction would then come from S's planner without the line.

**Precision.** In W8 the per-episode spread of P's line cost was 0.15 to 0.16, and its seeds gave 5.2, 6.4 and 5.2 points. With
1,000 episodes, sampling adds about 0.7 points of error to each seed's interaction. If S's line cost is near 0, a true
5-point interaction gives t well above 4.3; a 3-point one is likely, but not certain, to read as a difference.

**Controls on the same episodes (owner's requirements, 2026-12-12, adopted before the freeze).** Every arm is run with and
without the task line on the same episodes (above). On those episodes the *oracle* planner (exact interventional
predictions with the task line) and the *goal-free* planner (exact predictions without it) are also run, on CPU. In this
world the two choose identically (W8, section 6), so the goal-free control must cost 0. It is a check of that premise,
reported with its share of changed decisions, not a control for the models.

**Classification of lost episodes (descriptive, rule fixed now).** For every model asked with the task line, each episode it
loses (realised failure) is placed in exactly one class:

Every run must be on W8b's own episodes: its episode hashes must equal the reference set's, or it is dropped and listed.

1. **Oracle also fails.** The oracle planner loses the same episode. This is a failure of the planner or the world, not of
   prediction.
2. **Line-mediated.** The oracle wins. At the first step where the two planners' actions differ (their histories are
   identical up to that step), the same model is asked again *without* the task line. If the planner would then have taken
   the oracle's action, the *first* wrong choice followed a prediction moved by the task line.
3. **Line-changed.** The oracle wins; without the line the planner would have taken a third action, neither the one it took
   nor the oracle's.
4. **Not from the line.** The oracle wins; without the line the planner would have taken the same wrong action.

Reported per arm and seed:
- counts, and line-mediated losses per 100 episodes;
- each class's mean shortfall in expected success against the oracle;
- the share of line-mediated episodes that the run without the line actually won;
- where the run without the line reached the same history, how often its action there matches the re-query;
- the two-by-two table of outcomes with and without the line, including episodes the line "rescued".

Limits of the rule:
- "Lost" is a realised failure, so some losses are bad luck.
- Only the first divergence is examined, and it need not be decisive.
- Rounding noise can flip decisions near the threshold. The extra GPU work (one
re-query per lost episode that the oracle wins) runs after all 30 closed-loop runs.

**Secondary (descriptive; no reading of difference).** P's line cost minus PR's, Q's and R's, each with its comparator's
competence beside it (in W8, PR seed 0 and all Q seeds were not competent with the task line). Also, for every arm: its line
cost, its cost with and without the line, and its strict settled-failing takes.

## 4. Outcome to interpretation

| Result | Meaning |
|---|---|
| Difference (worse), attributable | The task line costs the planner more for P's models than for S's, beyond any difference without the line. In this comparison W8's T3 is specific to training on the privileged player's data (information and actions together). One comparator cannot show this for every other kind of training. |
| Difference (worse), not attributable | P's models are worse with the line, but they also differ from S's without it. |
| No difference | The task line costs both about equally (within 2 points): W8's T3 is not specific to privileged training. |
| Difference (better) | The line costs S's models more than P's. |
| Not determined | Three seeds could not tell; the interval is given. |
| Comparator not adequate | S's planner is poor in some seed; no reading. |

**What this cannot show:** the information alone (P and S also differ in actions); anything beyond B's 1B LR9 models, this world
and this planner configuration. Exposure is engineered, as in W8.

## 5. Gate, cost and jobs

**Gate**, as in W8 (`wf/research/w8/gate.py`, unchanged), on W8b's fresh episode sets. Every criterion must hold at the
frozen commit:
- a CPU smoke that swaps adapters (P on 40 episodes, then PR, then P without the line). The prepare job also requires the
  smoke's divergence pass to finish without error and re-query at least one episode;
- scoring checks for P and PR;
- the batched loop matches episodes run one at a time (a code check, on W8's episodes);
- all 15 adapters match the archive's SHA-256;
- availability of at least 50%;
- consequence of at least 10%.

**Jobs:** three queue slots.
1. One CPU job: tests, reference sets, smoke, gate.
2. One GPU job (H100 or H200 only, to fit the limit), time limit 35 minutes, 0.58 GPU-h reserved within the 0.6 cap. It runs only if
   the CPU job succeeds and `gate.json` passes.
3. One CPU analysis job, after both, whatever happened.

**Expected time:** about 15 minutes on an H200, at W8's measured rate (about 870,000 sequences: the same work as W8's job,
whose runs without the prefix cost almost nothing). Order: P's and S's 12 runs, then their divergence pass, then PR, Q and R
and theirs. A time limit therefore costs only the secondary arms. P and S run first, so a time
limit can cost only the secondary arms. **Retries:** one, for infrastructure failure only.

## 6. Review

One independent review before the freeze (`review_W8b_2026-12-12.md`): no blocking finding, six should-fix and eight minor
items, all adopted before the freeze.

| Finding | Response |
|---|---|
| 1 Reading nearly fixed by W8's numbers | The forecast is written in section 1, with what remains open. |
| 2 A difference could come from S without the line | Decomposition reported; "attributable" needs the gap without the line within ±2 points. |
| 3 The divergence pass could be cut on an A100 | H100 or H200 only; P and S, then their divergence pass, run first. |
| 4 The gate never checks the divergence pass | The prepare job requires it to finish and re-query at least one episode, with 40 smoke episodes for P. |
| 5 "Not from the line" partly mislabelled | Split into "line-changed" and "not from the line". |
| 6 The classification read too strongly | "First" instead of "decisive"; shortfall per class, agreement with the run without the line, its outcomes and the two-by-two table added; limits stated. |
| 7 Overclaiming wording | Reworded (section 4). |
| 8 to 14 (minor) | Episode hashes checked against W8b's set; the test restores the seed; the fresh-episode test compares worlds; the lockstep check is described as a code check; goal-free described as a premise check; P's replication reported first and required; the report shows the gate and drops stale error files. |
