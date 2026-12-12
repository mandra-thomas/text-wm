# W8b results: the task line's cost is specific to the privileged-data models

**Status: post hoc.** Designed after W8's results were read. Frozen at `research-W8b-design-frozen-2026-12-12` (commit
67946a8) before any W8b episode was run, after one independent review. Design: [W8b_design.md](W8b_design.md); run record:
[W8_runs.md](W8_runs.md). Every number below is read from the automatic report and its metrics (`W8b_analysis/`, written
by job 7702432 at the frozen commit; SHA-256 sums in `W8b_analysis/SHA256SUMS`).

**Runs.** On ICE, in folder `run_w8b`: the prepare job 7702430 (CPU, 3 min 13 s; tests, reference sets, smoke, gate passed);
the closed loop 7702431 (one H100, 16 min 12 s, about 0.27 GPU-h of the 0.58 reserved); the analysis 7702432. All 30 runs
and all 15 divergence passes finished on W8b's own episodes; none was dropped.

## 1. What was asked

In W8, asking the privileged-data models (P) with the task line, instead of without it, cost the planner 5.6 points of
expected success. W8b asks whether that *line cost* is larger for P's models than for models trained on the
same-information player's episodes (S).

- **Line cost:** expected success without the line minus with it.
- **Expected success:** the summed true success probability of the takes the planner makes.

The planner, world and models are W8's: B's house, generator LR9, B's 1B models, three training seeds each. The episodes
are fresh: seeds 3027 to 3029, 1,000 per training seed. Each episode is shared by every arm and deployment of its seed, so
all comparisons are paired by episode.

## 2. Pre-specified readings

**P's line cost replicated:** +5.5 points (95% interval +4.8 to +6.1; seeds +5.5, +5.7, +5.2). W8 measured +5.6.

**Primary: P's line cost minus S's: +5.3 points** (95% interval +4.4 to +6.3; 90% interval +4.7 to +6.0; p = 0.002).
Every seed is positive: +5.7, +5.4, +4.9. **Reading: difference (worse), attributable to P's training.** The three
conditions held:
- S was competent without the line in every seed (cost against the exact planner 2.0, 0.9 and 1.1 points);
- P's line cost replicated;
- the gap between P and S *without* the line was within the 2-point margin.

The decomposition behind the last condition:
- **With the line,** P's planner cost 6.4 points more than S's (90% interval +5.9 to +6.9).
- **Without the line,** P's cost 1.0 point more (+0.5 to +1.5), inside ±2.
- **S's own line cost** is +0.1 (−0.5 to +0.7): asking S's models with the task line changes almost nothing.

This matches the forecast written in the design before any run (a difference of about 4 to 6 points).

**What this means.** The line cost found in W8 is specific to the models trained on the privileged player's data. S's
models, given the same task line on the same episodes, lose nothing. This is a P-against-S contrast, so it covers the
information and the actions of the two players together, not the information alone.

## 3. Controls and lost episodes (pre-specified rules, descriptive)

**Controls on the same episodes.** The oracle planner (exact predictions with the line) succeeded in 43.1%, 46.0% and 45.2%
of episodes. The goal-free planner (exact predictions without the line) cost exactly 0 and changed 0% of decisions, as this
world requires. This is a check of a premise, not a control for the models.

**Lost episodes.** Each episode the planner lost with the line went into one class. The rule, fixed in advance, looks at
the first step where the run and the oracle planner diverge.

| Arm | Lost with the line, of 1,000 (by seed) | Oracle also fails | Line-mediated | Line-changed (a third action) | Not from the line | Line-mediated per 100 episodes |
|---|---|---|---|---|---|---|
| P | 618, 619, 604 | 470, 442, 448 | 134, 157, 142 | 5, 12, 3 | 9, 8, 11 | 13.4, 15.7, 14.2 |
| S | 582, 553, 567 | 541, 498, 485 | 2, 9, 12 | 1, 23, 20 | 38, 23, 50 | 0.2, 0.9, 1.2 |

- **P.** When P's planner lost an episode that the oracle won, the first wrong choice was almost always one that the same
  model, asked without the line, would not have made. That is 13 to 16 losses per 100 episodes, against 0.2 to 1.2 for S.
- **Cross-check on the re-query.** Where P's run without the line actually reached the same history, its action matched the
  re-query in 95% to 97% of cases.
- **Outcomes of those episodes.** The run without the line actually won 46% to 55% of P's line-mediated episodes. The
  rest are lost later, or by bad luck.
- **Outcomes, with and without the line.** Per 1,000 episodes, P lost with the line but won without it 101 to 115 times,
  and the reverse 58 to 73 times. S's two counts are closer (12 and 5, 62 and 60, 65 and 49).
- **A column not to read.** The report's mean expected shortfall per class is noisy. "Lost" means a realised failure,
  some of them bad luck, so the means range from −12 to +25 points and are not interpreted.

## 4. Secondary comparisons (descriptive only)

P's line cost exceeds PR's by +5.1 points (+2.3 to +8.0), Q's by +4.6 (+1.7 to +7.4) and R's by +5.3 (+3.9 to +6.7). The line
costs PR, Q and R almost nothing (+0.3, +0.9, +0.1). **None of these comparators was competent in every seed**, so these
contrasts carry no reading:
- **PR:** seed 0 cost 10.0 points without the line;
- **Q:** 12 to 23 points, from retrying known failures (0.55 to 0.77 per episode);
- **R:** 4.4 to 8.6 points.

Their lost episodes are mostly "not from the line": errors the models make with or without it.

## 5. Caveats

- **Post hoc.** W8b was designed after W8's results, and three of the four inputs to the primary contrast were already
  roughly known from W8.
- **Narrow scope.** One synthetic world, one planner configuration (three-step prefix, three steps, two takes, threshold
  0.5), B's 1B fine-tuned models at LR9, and three training seeds. Exposure is engineered. Nothing here is about ALFWorld,
  pretrained models or agents with their own policies.
- **P against S is a combined contrast.** The two players differ in what they knew and in which actions they took.
- **Secondary comparisons are descriptive only,** because PR, Q and R failed the competence rule in some seed.
- **The lost-episode classes examine only the first divergence.** That choice need not be the decisive one, and some losses are bad luck.
- **The task line has no legitimate decision value in this world,** so dropping it cannot hurt here. Where the line is
  useful, the balance can differ.
