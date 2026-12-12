# W2s follow-up: what the broken version removed, and whether decisiveness explains it (2026-12-12)

**Status: post hoc and exploratory.** The plan, `W2s_followup_plan.md` (commit 93cac5f), was committed before this
analysis ran. It uses CPU only: job 7703884 on ICE (1 min 49 s) ran `scripts/research/W2s_followup.py` (commit ad8bf2d)
on the per-item scores W2 and W2s had already stored. Nothing was trained or re-scored.

Outputs are in `notes/research/W2s_analysis/`: `W2s_followup.json` and `W2s_followup_tables.md`, with checksums in
`SHA256SUMS_followup`. Every number below is from those files. None of it is a confirmatory finding.

**Background.** W2s trained OLMo-2-1B on two versions of the same ALFWorld transcripts:
- **broken:** "an object type already listed in the transcript is one whose take succeeds" was made untrue;
- **sham:** a matched version in which that stays true.

The absent-arm model (trained without task lines) kept r = 0.49 (0.32 to 0.66) of its goal effect on take failures
decided by the agent's position. That is the *take items* (414). The *non-take items* (418) are the other failures
decided by position.

The *goal effect* is the aligned-minus-swapped change in first-token success log-odds, in nats. The *mention effect* is
the same change when the line only mentions the object: the neutral line plus "There is a mug in this house.".

## 1. The residual object-mention effect (plan Q1)

Absent arm, seed means in nats (95%):

| Version | Items | Goal effect | Mention effect | Goal minus mention |
|---|---|---|---|---|
| sham | take | 0.91 (0.76 to 1.06) | 0.75 (0.54 to 0.96) | 0.16 (0.06 to 0.27) |
| broken | take | 0.44 (0.26 to 0.62) | 0.14 (0.02 to 0.25) | 0.30 (0.22 to 0.39) |
| sham | non-take | 0.73 (0.46 to 1.00) | 0.22 (0.08 to 0.36) | 0.51 (0.34 to 0.69) |
| broken | non-take | 0.86 (0.58 to 1.13) | 0.21 (0.06 to 0.35) | 0.65 (0.46 to 0.84) |

The untrained backbone's mention effect is 0.00 nats on the take items.

- **On take items, most of the sham effect is plain mention.** Naming the object without making it a goal already moves
  the prediction by 0.75 of the goal line's 0.91 nats. W2's absent arm shows the same pattern (1.15 and 0.90).
- **Breaking the take–listing contingency removes most of that mention effect.** Broken over sham, the mention effect
  keeps 0.18 (0.03 to 0.30). The goal effect keeps 0.49.
- **What remains is mostly goal-specific.** In the broken version the goal effect exceeds the mention effect by 0.30
  nats (0.22 to 0.39), at least as much as in the sham (0.16). So the part the contingency carries is the mention part.
  A smaller part that responds to the object being *the goal* survives, and is unaffected.
- **On non-take items nothing changes.** The mention effect is unchanged (r 0.96; 0.61 to 1.45). The goal effect there
  was already mostly goal-specific.

## 2. Where the loss sits (plan Q2)

The absent arm's broken-over-sham ratio by verb and failure type, for cells with at least 40 items (95%):

| Cell | Items | Sham (nats) | Broken | r |
|---|---|---|---|---|
| take, away from receptacle, object never moved | 106 | 2.27 | 0.84 | 0.40 (0.27 to 0.52) |
| take, contents or open state | 332 | 3.61 | 1.59 | 0.42 (0.36 to 0.48) |
| take, away from receptacle | 308 | 0.44 | 0.30 | 0.66 (0.34 to 1.08) |
| take, hands full | 49 | 0.78 | 1.30 | 1.75 (1.35 to 2.34) |
| move, not holding the object | 237 | 4.20 | 5.68 | 1.35 (1.12 to 1.64) |
| move, away from receptacle | 160 | 0.85 | 1.19 | 1.38 (1.02 to 1.91) |
| move, away, never moved | 54 | 1.94 | 1.58 | 0.82 (0.56 to 1.23) |
| clean / cool / heat, not holding | 50 | 4.25 | 6.00 | 1.42 (1.21 to 1.68) |
| clean / cool / heat, away (two cells) | 145 and 59 | 0.30 and 0.37 | 0.45 and 0.30 | unbounded or very wide |

- **The loss is confined to takes.** It is largest where the take item had the largest sham effect: never-moved takes
  and contents takes. Contents failures are no longer settled by the history in the broken version, so that cell is
  not a clean test.
- **Takes with full hands, and moves and appliance actions on objects not held, go up in the broken version** (r 1.35
  to 1.75). The broken data change which object the agent holds at each point, but this pattern was not predicted, and
  it is reported, not explained.

## 3. Lexical and semantic associations (plan Q3)

The absent arm's per-type sham level and broken-minus-sham loss were related to four features: training frequency
(listings and goals in a W2s sample), name length in OLMo tokens, the untrained backbone's own effect on the type's
items, and a fixed coarse category. This was done for the goal object (27 types with at least 5 items) and for the
swapped object (42 types).

- **Neither training frequency nor the backbone's own effect relates to the level or the loss** (|Spearman ρ| ≤ 0.32,
  permutation p ≥ 0.1).
- **Name length is the only feature near significance.** Longer goal names have larger sham effects (ρ = 0.49, p = 0.011
  before correction). This is one of 16 tests, so Bonferroni gives about 0.18: not established.
- **Categories differ little in level** (1.7 to 2.6 nats). They differ more in loss: kitchenware 0.07 (−0.10 to 0.25)
  up to small devices 0.53 (0.12 to 0.93), with overlapping game-clustered intervals.

Nothing here points to a frequency- or category-driven association. Twenty-seven types give little power, so this is
"nothing found", not "nothing there".

## 4. Scale dependence (plan Q4)

On the take items, absent arm (95%):

| Scale | Sham | Broken | r |
|---|---|---|---|
| nats | 0.91 | 0.44 | 0.49 (0.32 to 0.66) |
| nats divided by the run's own success-failure gap | 0.059 | 0.034 | 0.64 (0.49 to 0.80) |
| share of items with a positive effect | 0.79 | 0.70 | 0.73 (0.49 to 0.99), backbone 0.46 subtracted |
| standardized effect ($d_z$) | 0.68 | 0.56 | 0.84 (0.65 to 1.03) |
| probability shift | 0.014 | 0.011 | 0.82 (0.53 to 1.40) |
| net decisions flipped to success | 0.010 | 0.010 | 1.00 (0.41 to 2.07) |

Item-effect quantiles (10th, 25th, 50th, 75th and 90th percentiles):

| Version | Quantiles (nats) |
|---|---|
| sham | −0.11, 0.10, 0.41, 1.18, 2.73 |
| broken | −0.23, −0.01, 0.24, 0.64, 1.37 |

- **The loss is largest in the upper tail.** The 90th percentile halves, the median falls by 40%.
- **$d_z$ removes less because the spread falls with the mean.** It divides the mean by the spread of item effects, and
  that spread shrinks along with the mean.
- **Decision scales cannot show much on these items.** The failures sit deep (the probability shift is about 0.01), so
  the probability shift and net flips move little in either version.
- **So "about half" holds on the log-odds scales** (nats, gap-normalized nats, share positive: 0.49 to 0.73). It does
  not show on the bounded decision scales, which are near their floor here.

## 5. Is it general decisiveness? (plan Q5)

The broken models are less decisive: success-failure gap 12.9 against 15.8 nats, competence AUC 0.93 against 0.99.
Three checks:

1. **Gap-normalized:** r = 0.64 (0.49 to 0.80).
2. **Matched decisiveness along training.** Each sham run's learning curve was read at the broken run's final gap, on
   the 101 take items among the learning-curve failures. Against that, the broken final effect keeps r = 0.53 (0.33 to
   0.80) over nine seeds. Against the sham's final effect on the same items it keeps 0.55 (0.38 to 0.75). Seven of nine
   seeds are lower at matched gap.
3. **Within thirds of item confidence** (each run's own neutral-line log-odds): r = 0.39, 0.43 and 0.57, from the most
   to the least confident third, all with intervals below 1.

At matched decisiveness the broken models still keep only about half. **General decisiveness does not explain the
loss.** It accounts at most for the gap between 0.49 (nats) and 0.64 (gap-normalized).

## 6. Summary

- In W2s, the absent-line arm's effect on take failures is largely a **mention effect**. Naming the object at all moves
  the prediction most of the way, and it does so because the training transcripts tie "listed earlier" to take
  success. Break that tie and the mention effect on takes falls to about a fifth, while the goal effect falls to about
  half.
- **The loss is take-specific**, concentrated in the items with the largest effects, unrelated to training frequency,
  the backbone's own effect or object category, and not explained by lower decisiveness.
- **Two parts remain:**
  - a **goal-specific remainder** (goal minus mention about 0.3 nats on takes, 0.5 to 0.65 on non-takes) that the
    contingency does not touch;
  - the **limit fixed in advance**: a low ratio cannot tell a learned shortcut from a pretrained link that the broken
    data override. The backbone's mention effect on take items is 0.00, so any link was not visible before training.
- **Scope:** one 1B backbone, one scripted player, A's items, post hoc. Competence is only a format check.

## 7. Proposed next step (NOT approved; see `W2s2_coded_world_proposal.md`)

The design limit could be removed by running the same broken/sham pair in a world where every object name is replaced
by a code, in observations, actions and test lines alike. No pretrained link could exist there, so any sham effect, and
its loss in the broken version, would be learned. The proposal is a separate note, not approved, at about 3 GPU-h.
