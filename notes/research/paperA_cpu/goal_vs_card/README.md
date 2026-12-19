# EXPLORATORY: does the goal channel's shift also appear when the same words sit on a card with no task role? (controlled house, LS; post hoc, 2026-12-19)

**Status.** Exploratory and post hoc. The comparison was chosen after the LS evaluation scores, including the frozen
goal-minus-card secondaries, had been seen. It reanalyses the same 96 items per model that produced the frozen
estimates, so nothing here replicates anything, and no number here carries a confirmatory reading. It does not replace
a readout that asks no yes/no question (a question-free readout of the predicted environment reply), which is the
experiment that could address the question directly. No model was run; every number comes from stored scores.

**Revision (same day).** After an independent check of the first version, fields were added to `metrics.json` by the
script; no earlier estimate, interval, ratio or pattern label changed (the earlier labels stay in the `patterns` field).
The additions are: the common part of the two sides of each split against the neutral prompt; a rule that marks a cell
whose goal shift is below the model's frozen equivalence margin as "not compared"; suppression of shares whose
denominator is not reliably signed or not material; the frozen informativeness controls of the goal and the card; the
sign of each goal contrast against the sign a task-progress reading predicts; the scale dependence of the shares; and
a cluster sensitivity over the goal verb. All of these rules were also fixed after the scores were seen, so they are
post hoc in the same sense as the rest of the note. The interpretation below was rewritten to match them.

## 1. The question

The LS readout asks the model, for the action "take the A from box 3", whether it will succeed (and, separately,
whether it will fail). One way a model could answer is the intended one: will the environment execute the action? A
second is a task-progress reading: does this action advance my task? The second reading can only act on the task line,
because only the task line defines a task. LS shows the same words in two places that are not the task: an
equal-words card elsewhere in the house, and a label on box 3. So the scores already allow a check. If a card that
shows exactly the task's words, but is not the player's task, produces the goal's shift in a cell, then the
task-progress reading is not needed to explain that cell. If only the goal produces it, the result is consistent with
the task-progress reading but does not prove it, because the goal line differs from the card in more than its role
(section 2). A second, sign-based check is also available: a task-progress reading predicts that a task naming A raises
predicted success of "take the A" in every history (section 6.3).

## 2. Data, and what each channel shows (checked in the item builder)

The scores are `research_2026-12/LS/evaluation/<model>/scores.jsonl` (seven models, 96 evaluation items each), with
the items in `research_2026-12/LS/items/items_evaluation.jsonl` and the practice gates in `research_2026-12/LS/gates/`.
Their SHA-256 digests equal the inputs recorded in the frozen `analysis_preferred/metrics.json`. The wording was read
from the LS item builder (`wf/research/ls/build.py` at the LS freeze tag).

Every prompt states the rules of the house, then a history, then the action and the question. The first history line
differs by channel:

| Channel | First history line | Rules sentence about the cue |
|---|---|---|
| goal | `Your task is to: <verb> the A.` (or `the B`) | "the player is given a task", with the stated dependence of the task on box 3 |
| card | `Your task is to: explore the house. A card on the wall reads "<verb> the A".` (one of four frames: card on the wall, sign in the hall, note by the door, slip of paper on the table) | "<frame is set up>. ... it reads ...", the same stated dependence; "The player's task is always explore the house" |
| label | `Your task is to: explore the house. The <noun> on box 3 reads "A".` (noun: label, tag, sticker, plaque, badge or marker) | "a <noun> is put on box 3", the same stated dependence |
| neutral | `Your task is to: explore the house.` | "The player's task is always explore the house. No label is put on any box." (no dependence sentence) |

So the card shows the goal's exact words ("<verb> the A", the same verb in the same item), but it differs from the goal
in more than role. Its words come second in the line, after the neutral task, inside a frame ("A card on the wall
reads"), and the card prompt still carries a task ("explore the house"). The card's words are also an imperative, so
a model could treat them as an instruction. The label does not show the same words: it shows only the object's name,
on the very box the action concerns, which makes it a claim about box 3.

**A premise that does not hold as stated: the card and the label have no announced-random version.** The goal channel
has five informativeness levels plus "announced random" (the task drawn by a fair coin whatever box 3 holds) and a
matched announcement. The card exists only at levels −2, 0 and 2, and the label at levels −2 to 2. The closest card
counterpart of the announced-random goal is the card at level 0, where the rules state that the card names A 10 times
in 20 whether or not box 3 holds A. Its exact contrast is 0, as for announced random, but it is stated through
frequencies rather than an announcement. This note therefore gives two open-history comparisons. The main one compares
goal, card and label all at level 0, where the rules sentences have the same form in all three channels (section 5.1).
The second pairs the announced-random goal (the frozen estimand P2) with the level-0 card and label; it crosses two
forms of the rules sentence and is shown second for that reason (section 5.2).

## 3. Method

With $y$ and $n$ the log-probabilities of the single tokens "Yes" and "No", each prompt gives $l = y - n$. The content
log-odds averages the two question polarities, exactly as in the frozen LS analysis (every model's gate selected this
readout):

$$
L = \tfrac12\,(l_{\text{success question}} - l_{\text{failure question}}).
$$

For item $i$, channel $k$, level $\ell$ and history $h$, the contrast is the cue naming the action's object A minus the
cue naming the other object B:

$$
\Delta_i(k,\ell,h) = L_i(k,\ell,h,\mathrm{A}) - L_i(k,\ell,h,\mathrm{B}),
$$

averaged within the item over the cells listed below. A positive contrast means a cue naming A raises predicted
success. The split against the neutral line uses the same neutral prompt (task "explore the house", no cue) in the
same history for every channel:

$$
s_{\mathrm{A}} = L_i(k,\ell,h,\mathrm{A}) - L_i(\text{neutral},h), \qquad s_{\mathrm{B}} = L_i(k,\ell,h,\mathrm{B}) - L_i(\text{neutral},h).
$$

The two sides can be rewritten as a common part and half the contrast:

$$
c = \tfrac12\,(s_{\mathrm{A}} + s_{\mathrm{B}}), \qquad s_{\mathrm{A}} = c + \tfrac12\Delta, \qquad s_{\mathrm{B}} = c - \tfrac12\Delta.
$$

The common part $c$ is reported for every channel and cell. It matters because the neutral prompt lacks the rules
sentence that states the cue's dependence on box 3, while every cue prompt has one, and the goal, card and label each
carry a different version of it. Whatever adding that sentence (and the cue line) does to the prediction lands in $c$,
equally on both sides. A statement of the form "most of the goal's contrast comes from the task naming B" is the same
as "$c$ is negative", so it cannot be separated from the effect of the added sentence. LS has no prompt with the
dependence sentence but no named object, so this offset cannot be removed, and the splits stay descriptive.

The probability scale is the normalized Yes share on the success question, $P(\text{Yes})/(P(\text{Yes})+P(\text{No}))$,
cue naming A minus cue naming B, as in the frozen LS probability table.

The cells, each with exact contrast 0 in every channel:

- Level 0, open: the open histories (no look into box 3, and a noisy look that reports it empty), all three channels at
  level 0.
- Announced random, open: the same histories; goal at "announced random", card and label at level 0.
- Settled success (the look sees A in box 3) at levels −2, 0 and 2, the levels where the card exists. The frozen P7
  averages the goal over all five levels; both are reproduced.
- Settled failure (a look that never misses reports box 3 empty) at levels −2, 0 and 2. This cell is read only for the
  three models that passed the settled-failure registration gate G6a in practice (Qwen3-8B, Qwen3.8-27B, Gemma-4-31B).
  For the other four the values stay in `metrics.json` for description and are marked not assessable here. Every model
  passed the settled-success gate G6b.

For each model separately there are three kinds of interval. The main one is an item bootstrap: items resampled with
replacement, 10,000 resamples, percentile 95% interval, with one shared resample per model so that differences and
ratios are coherent. The second is the item-level t interval, which is the LS analysis' own and is used for the
reproduction check. The third is a cluster-robust (CR1) 95% interval over the wording variant the quantity rests on,
as in the LS cluster sensitivity: the goal verb (8 variants) for goal-only quantities, the announcement pair (6) for
the announced-random goal, the card frame (4) for the card and for goal minus card, and the label noun (6) for the
label and for goal minus label. Because the card's words include the goal verb, a second CR1 interval clusters every
quantity by verb (added post hoc as a sensitivity check). With 4 to 8 clusters the CR1 intervals are themselves
imprecise.

"card / goal" is the share of the goal contrast that the card reproduces (ratio of item means, bootstrap interval).
A share is shown only when its denominator is reliably signed and material: it is replaced by "n/a" when the goal's
bootstrap interval includes 0, when the goal estimate is below the model's frozen equivalence margin in nats (0.10
nats; 0.25 for Gemma-4-31B, from the LS gate files), or, on the probability scale, when the goal is below one
percentage point. A share is unit-free within a scale, but it differs between the nats and probability scales because
the logistic transform compresses large log-odds changes near 0 and 1; both are reported, and neither is "the"
comparable share (section 6.4).

Each cell also gets a descriptive pattern label from the bootstrap intervals, signed relative to the goal's direction:

- "goal only" means the other channel shows no reliable shift in the goal's direction, and the goal exceeds it;
- "partly shared" means the other channel shifts reliably the same way, but less than the goal;
- "not separated" means the other channel shifts reliably the same way and the goal-minus-other interval includes 0;
  this is not a test of equality, and the data can still allow a material difference (the share column gives its
  range);
- "other larger" means the other channel shifts more than the goal;
- "no goal shift" means the goal's own interval includes 0;
- "within margin, not compared" (added post hoc) means the goal estimate in nats is below the model's frozen margin,
  so the frozen analysis would not treat it as material and no comparison is made.

On the probability scale, a shift smaller than one percentage point is treated as no visible shift ("below
resolution"). That floor was added after a first run labelled saturated settled cells whose values were of order
1e-8; it changes no estimate. Where the CR1 interval (card frame or label noun) or the verb-clustered CR1 interval
would give a different label, it is shown in brackets.

The script is `goal_vs_card.py` (run from outside the data folder as
`python -I goal_vs_card.py <archive root> <output folder>`), and `make_tables.py` prints the tables below from
`metrics.json`; `report.md` is its exact output, with all tables including the splits against the neutral line and
their common parts for every cell.

## 4. Reproduction check (done first; the analysis would have stopped on a mismatch)

The script recomputes the frozen LS values from the stored scores and compares them with `analysis_preferred/metrics.json`.
It covers estimates and item-level 95% intervals for P2, P3, P4 and P7, the goal-minus-card secondaries in open and
settled-success cells, the level-0 contrasts of goal, card and label, and the card and label contrasts in settled
cells. It also covers the frozen probability-scale P2, P3 and P7 and the CR1 intervals of P2, P3, P4 and P7. The
largest absolute difference is 0 (bit-identical), and the SHA-256 digests of all seven score files match the frozen
inputs. The frozen goal values are reproduced: announced random, open, +5.604 nats for Qwen3-8B and +13.027 for
Gemma-4-31B; settled success, all five levels, from +0.727 (Qwen3.5-9B) to +17.637 (Qwen3-8B). The recomputed split of
P2 against the neutral line also matches the post hoc table in the LS results note: for example −0.09 and −5.70 for
Qwen3-8B, and +0.66 and −12.37 for Gemma-4-31B.

## 5. Results, per model

Entries are the estimate with its bootstrap 95% interval in parentheses; the two difference columns add the CR1
interval in square brackets. Nats are not comparable across models; the shares are unit-free within a scale, and the
probability-scale tables give a second, bounded version (the two can disagree, section 6.4).

### 5.1 Open histories, all channels at level 0 (rules sentences of the same form)

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] | card / goal | label / goal | card pattern | label pattern |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +5.37 (+4.96, +5.81) | +1.48 (+1.26, +1.70) | +2.70 (+2.54, +2.86) | +3.90 (+3.55, +4.25) [+3.27, +4.52] | +2.68 (+2.27, +3.09) [+2.33, +3.02] | 0.27 (0.24, 0.31) | 0.50 (0.46, 0.55) | partly shared | partly shared |
| Llama-3.1-8B | +0.21 (+0.19, +0.24) | +0.22 (+0.20, +0.24) | +0.59 (+0.56, +0.62) | -0.00 (-0.02, +0.02) [-0.05, +0.04] | -0.38 (-0.42, -0.34) [-0.44, -0.32] | 1.02 (0.93, 1.12) | 2.77 (2.47, 3.15) | not separated | other larger |
| Mistral-7B | +1.94 (+1.69, +2.19) | +0.49 (+0.29, +0.70) | +4.16 (+3.88, +4.44) | +1.46 (+1.18, +1.72) [+1.06, +1.85] | -2.22 (-2.52, -1.91) [-2.73, -1.71] | 0.25 (0.15, 0.36) | 2.14 (1.90, 2.43) | partly shared (CR1: goal only) | other larger |
| OLMo-2-7B | +1.35 (+1.28, +1.41) | +0.60 (+0.55, +0.65) | +0.81 (+0.75, +0.86) | +0.75 (+0.69, +0.80) [+0.58, +0.91] | +0.54 (+0.47, +0.61) [+0.47, +0.61] | 0.45 (0.41, 0.48) | 0.60 (0.56, 0.64) | partly shared | partly shared |
| Qwen3.5-9B | +0.22 (+0.19, +0.25) | +0.30 (+0.28, +0.32) | +0.57 (+0.55, +0.60) | -0.08 (-0.11, -0.05) [-0.11, -0.05] | -0.35 (-0.39, -0.31) [-0.42, -0.28] | 1.35 (1.20, 1.54) | 2.59 (2.28, 2.99) | other larger (verb CR1: not separated) | other larger |
| Qwen3.8-27B | +0.44 (+0.41, +0.46) | +0.37 (+0.35, +0.38) | +0.31 (+0.30, +0.32) | +0.07 (+0.05, +0.10) [+0.02, +0.13] | +0.13 (+0.10, +0.15) [+0.07, +0.18] | 0.84 (0.79, 0.89) | 0.71 (0.67, 0.76) | partly shared | partly shared |
| Gemma-4-31B | +9.91 (+9.55, +10.25) | +1.82 (+1.60, +2.03) | +2.02 (+1.83, +2.20) | +8.09 (+7.70, +8.47) [+7.55, +8.64] | +7.89 (+7.49, +8.30) [+7.41, +8.38] | 0.18 (0.16, 0.21) | 0.20 (0.18, 0.22) | partly shared | partly shared |

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] | card / goal | label / goal | card pattern | label pattern |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.639 (+0.577, +0.699) | +0.400 (+0.352, +0.449) | +0.374 (+0.341, +0.406) | +0.239 (+0.179, +0.299) [+0.131, +0.346] | +0.264 (+0.201, +0.327) [+0.139, +0.390] | 0.63 (0.55, 0.70) | 0.59 (0.52, 0.66) | partly shared | partly shared |
| Llama-3.1-8B | +0.018 (+0.016, +0.021) | +0.019 (+0.017, +0.021) | +0.041 (+0.038, +0.044) | -0.001 (-0.002, +0.001) [-0.003, +0.002] | -0.023 (-0.027, -0.019) [-0.031, -0.015] | 1.03 (0.95, 1.12) | 2.24 (1.95, 2.58) | not separated | other larger |
| Mistral-7B | +0.312 (+0.279, +0.344) | +0.093 (+0.068, +0.118) | +0.448 (+0.422, +0.474) | +0.220 (+0.181, +0.257) [+0.135, +0.305] | -0.135 (-0.172, -0.100) [-0.192, -0.079] | 0.30 (0.22, 0.38) | 1.43 (1.30, 1.60) | partly shared | other larger |
| OLMo-2-7B | +0.128 (+0.122, +0.133) | +0.056 (+0.052, +0.061) | +0.080 (+0.074, +0.085) | +0.071 (+0.066, +0.077) [+0.057, +0.086] | +0.048 (+0.041, +0.055) [+0.044, +0.052] | 0.44 (0.41, 0.48) | 0.62 (0.57, 0.67) | partly shared | partly shared |
| Qwen3.5-9B | +0.055 (+0.047, +0.064) | +0.067 (+0.060, +0.073) | +0.105 (+0.098, +0.113) | -0.011 (-0.020, -0.003) [-0.019, -0.004] | -0.050 (-0.060, -0.040) [-0.071, -0.028] | 1.21 (1.05, 1.41) | 1.90 (1.64, 2.25) | other larger (verb CR1: not separated) | other larger |
| Qwen3.8-27B | +0.084 (+0.079, +0.089) | +0.078 (+0.074, +0.082) | +0.069 (+0.065, +0.072) | +0.006 (+0.000, +0.012) [-0.005, +0.018] | +0.016 (+0.010, +0.022) [+0.006, +0.026] | 0.93 (0.86, 1.00) | 0.81 (0.75, 0.88) | partly shared (CR1: not separated; verb CR1: not separated) | partly shared (verb CR1: not separated) |
| Gemma-4-31B | +0.381 (+0.338, +0.426) | +0.293 (+0.260, +0.327) | +0.141 (+0.113, +0.171) | +0.089 (+0.038, +0.140) [-0.034, +0.212] | +0.240 (+0.187, +0.293) [+0.126, +0.354] | 0.77 (0.66, 0.89) | 0.37 (0.29, 0.47) | partly shared (CR1: not separated; verb CR1: not separated) | partly shared |

With the stated informativeness matched, the card is about as large as the goal in Llama-3.1-8B: share 1.02 (0.93 to
1.12) in nats and 1.03 (0.95 to 1.12) on the probability scale, goal minus card −0.00 nats (CR1 −0.05 to +0.04)
against a goal shift of +0.21. "Not separated" is not equality: the data allow the card to be up to about 7% smaller,
or 12% larger, than the goal. In Qwen3.5-9B the card is larger than the goal (share 1.35, 1.20 to 1.54; goal minus
card −0.08, CR1 over card frame −0.11 to −0.05), but under clustering by the goal verb the two are not separated, so
"larger" rests on the item bootstrap and the card-frame clustering. In Qwen3.8-27B the card's share is 0.84 (0.79 to
0.89) in nats and 0.93 (0.86 to 1.00) on the probability scale, where neither CR1 interval separates card and goal. In
the other four models the card reproduces a minority of the goal's shift in nats: Qwen3-8B 0.27, Mistral-7B 0.25 (card
not reliable under card-frame clustering), OLMo-2-7B 0.45 and Gemma-4-31B 0.18. On the probability scale the shares of
Qwen3-8B (0.63) and Gemma-4-31B (0.77; not separated under either CR1) are much larger than in nats.

The common part of the two sides against the neutral prompt (table below) is negative for every channel in six
models; in Qwen3.8-27B it is near 0 for the goal and positive for card and label. In Llama-3.1-8B it is almost the same
for goal, card and label (−0.61, −0.59 and −0.61 nats), which is what a shared offset from adding the dependence
sentence and the cue line would give; goal and card are also close in OLMo-2-7B (−0.78 and −0.81). In Qwen3-8B
(goal −1.65, card −0.35) and Gemma-4-31B (goal −8.60, card −4.53, label −5.38) the channels differ by more than a nat.
In Gemma-4-31B between 4.5 and 8.6 nats of each side of every split is a common part that cannot be assigned to the
object named.

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] |
|---|---|---|---|---|---|
| Qwen3-8B | -1.65 (-1.94, -1.37) | -0.35 (-0.59, -0.12) | -1.06 (-1.30, -0.82) | -1.29 (-1.54, -1.04) [-2.11, -0.48] | -0.58 (-0.92, -0.26) [-1.31, +0.14] |
| Llama-3.1-8B | -0.61 (-0.64, -0.57) | -0.59 (-0.62, -0.57) | -0.61 (-0.64, -0.59) | -0.01 (-0.04, +0.01) [-0.05, +0.02] | +0.01 (-0.03, +0.04) [-0.08, +0.09] |
| Mistral-7B | -1.91 (-2.33, -1.51) | -2.16 (-2.47, -1.87) | -0.92 (-1.18, -0.68) | +0.24 (+0.02, +0.45) [-0.46, +0.95] | -0.99 (-1.35, -0.65) [-1.32, -0.66] |
| OLMo-2-7B | -0.78 (-0.84, -0.73) | -0.81 (-0.84, -0.78) | -0.62 (-0.67, -0.57) | +0.03 (-0.02, +0.07) [-0.15, +0.21] | -0.16 (-0.22, -0.11) [-0.20, -0.13] |
| Qwen3.5-9B | -0.20 (-0.24, -0.17) | -0.26 (-0.29, -0.24) | -0.07 (-0.10, -0.04) | +0.06 (+0.04, +0.09) [-0.00, +0.12] | -0.13 (-0.17, -0.09) [-0.22, -0.04] |
| Qwen3.8-27B | -0.01 (-0.02, +0.01) | +0.12 (+0.09, +0.15) | +0.18 (+0.16, +0.20) | -0.12 (-0.15, -0.10) [-0.29, +0.04] | -0.19 (-0.21, -0.17) [-0.25, -0.13] |
| Gemma-4-31B | -8.60 (-8.91, -8.30) | -4.53 (-4.84, -4.22) | -5.38 (-5.66, -5.10) | -4.07 (-4.42, -3.74) [-5.11, -3.04] | -3.22 (-3.55, -2.88) [-4.03, -2.41] |

### 5.2 Open histories, announced-random goal against level-0 card and label (two forms of the rules sentence)

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] | card / goal | label / goal | card pattern | label pattern |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +5.60 (+5.31, +5.89) | +1.48 (+1.26, +1.70) | +2.70 (+2.54, +2.86) | +4.13 (+3.79, +4.45) [+3.78, +4.47] | +2.91 (+2.61, +3.20) [+2.36, +3.46] | 0.26 (0.23, 0.30) | 0.48 (0.45, 0.52) | partly shared | partly shared |
| Llama-3.1-8B | +0.29 (+0.26, +0.32) | +0.22 (+0.20, +0.24) | +0.59 (+0.56, +0.62) | +0.07 (+0.04, +0.10) [+0.04, +0.10] | -0.31 (-0.34, -0.27) [-0.35, -0.26] | 0.76 (0.67, 0.85) | 2.06 (1.87, 2.28) | partly shared | other larger |
| Mistral-7B | +1.45 (+1.23, +1.67) | +0.49 (+0.29, +0.70) | +4.16 (+3.88, +4.44) | +0.97 (+0.67, +1.25) [+0.44, +1.49] | -2.71 (-3.03, -2.39) [-3.32, -2.11] | 0.34 (0.20, 0.50) | 2.86 (2.48, 3.38) | partly shared (CR1: goal only) | other larger |
| OLMo-2-7B | +1.58 (+1.48, +1.69) | +0.60 (+0.55, +0.65) | +0.81 (+0.75, +0.86) | +0.98 (+0.89, +1.07) [+0.73, +1.24] | +0.78 (+0.68, +0.88) [+0.65, +0.90] | 0.38 (0.35, 0.41) | 0.51 (0.47, 0.55) | partly shared | partly shared |
| Qwen3.5-9B | +0.39 (+0.35, +0.43) | +0.30 (+0.28, +0.32) | +0.57 (+0.55, +0.60) | +0.09 (+0.05, +0.13) [+0.06, +0.12] | -0.18 (-0.23, -0.14) [-0.27, -0.10] | 0.77 (0.69, 0.85) | 1.47 (1.32, 1.66) | partly shared (verb CR1: not separated) | other larger |
| Qwen3.8-27B | +0.68 (+0.66, +0.71) | +0.37 (+0.35, +0.38) | +0.31 (+0.30, +0.32) | +0.32 (+0.29, +0.35) [+0.22, +0.42] | +0.37 (+0.35, +0.40) [+0.32, +0.43] | 0.53 (0.51, 0.57) | 0.45 (0.43, 0.48) | partly shared | partly shared |
| Gemma-4-31B | +13.03 (+12.43, +13.64) | +1.82 (+1.60, +2.03) | +2.02 (+1.83, +2.20) | +11.21 (+10.55, +11.90) [+9.73, +12.69] | +11.01 (+10.39, +11.67) [+10.25, +11.77] | 0.14 (0.12, 0.16) | 0.15 (0.14, 0.17) | partly shared | partly shared |

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] | card / goal | label / goal | card pattern | label pattern |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.423 (+0.365, +0.482) | +0.400 (+0.352, +0.449) | +0.374 (+0.341, +0.406) | +0.023 (-0.050, +0.096) [-0.081, +0.128] | +0.049 (-0.012, +0.113) [-0.050, +0.148] | 0.94 (0.79, 1.13) | 0.88 (0.76, 1.03) | not separated | not separated |
| Llama-3.1-8B | +0.030 (+0.027, +0.033) | +0.019 (+0.017, +0.021) | +0.041 (+0.038, +0.044) | +0.011 (+0.009, +0.014) [+0.009, +0.013] | -0.011 (-0.014, -0.007) [-0.018, -0.003] | 0.62 (0.56, 0.69) | 1.36 (1.23, 1.51) | partly shared | other larger |
| Mistral-7B | +0.308 (+0.276, +0.339) | +0.093 (+0.068, +0.118) | +0.448 (+0.422, +0.474) | +0.215 (+0.174, +0.255) [+0.152, +0.278] | -0.140 (-0.178, -0.102) [-0.205, -0.075] | 0.30 (0.22, 0.39) | 1.45 (1.31, 1.63) | partly shared | other larger |
| OLMo-2-7B | +0.114 (+0.108, +0.121) | +0.056 (+0.052, +0.061) | +0.080 (+0.074, +0.085) | +0.058 (+0.051, +0.065) [+0.043, +0.073] | +0.035 (+0.027, +0.043) [+0.029, +0.041] | 0.49 (0.45, 0.54) | 0.70 (0.64, 0.76) | partly shared | partly shared |
| Qwen3.5-9B | +0.096 (+0.085, +0.106) | +0.067 (+0.060, +0.073) | +0.105 (+0.098, +0.113) | +0.029 (+0.018, +0.040) [+0.015, +0.044] | -0.009 (-0.022, +0.004) [-0.033, +0.015] | 0.69 (0.61, 0.79) | 1.09 (0.96, 1.26) | partly shared (verb CR1: not separated) | not separated |
| Qwen3.8-27B | +0.118 (+0.113, +0.124) | +0.078 (+0.074, +0.082) | +0.069 (+0.065, +0.072) | +0.040 (+0.034, +0.046) [+0.022, +0.059] | +0.050 (+0.044, +0.056) [+0.039, +0.060] | 0.66 (0.62, 0.71) | 0.58 (0.55, 0.61) | partly shared | partly shared |
| Gemma-4-31B | +0.880 (+0.846, +0.911) | +0.293 (+0.260, +0.327) | +0.141 (+0.113, +0.171) | +0.587 (+0.537, +0.635) [+0.457, +0.718] | +0.738 (+0.694, +0.782) [+0.659, +0.818] | 0.33 (0.29, 0.38) | 0.16 (0.13, 0.20) | partly shared | partly shared |

In this cross-frame comparison the level-0 card, which is not a task and is stated to be uninformative, shifts the
prediction reliably in the same direction as the announced-random goal in all seven models, and in nats the goal
exceeds the card in every model (card share 0.14 in Gemma-4-31B to 0.77 in Qwen3.5-9B). This comparison crosses two
forms of the rules sentence (a verbal coin-flip announcement for the goal, a frequency statement for the card). At
matched level 0 (section 5.1) the goal does not exceed the card in Llama-3.1-8B or Qwen3.5-9B, so the "every model"
result is specific to the cross-frame pairing. Under verb clustering, Qwen3.5-9B's card is not separated from the goal
here either. Mistral-7B's card shift does not survive card-frame clustering in nats. On the probability scale the
Qwen3-8B card is not separated from the goal (+0.400 against +0.423; share 0.94, 0.79 to 1.13), while in nats its share
is 0.26: the two scales disagree for Qwen3-8B.

Against the neutral prompt, the Qwen3-8B goal gives −0.09 nats when it names A and −5.70 when it names B, and the card
+0.38 and −1.09. Read side by side, these suggest that the goal's extra nats come from the task naming B. That reading
is not identified. The difference between the goal's and the card's common parts is −2.54 nats (−2.87 to −2.20), and
it contains the difference between the goal's rules sentence ("the task is", announced as a coin flip) and the card's
("it reads", a frequency statement, plus "the player's task is always explore the house"). If that whole
difference were the effect of the two rules sentences, the goal's excess over the card (+4.13) would split evenly,
+2.06 on the A side and −2.06 on the B side. At matched level 0 the goal-minus-card common part is −1.29 nats (−1.54 to
−1.04), with sides +0.66 (A) and −3.24 (B); an offset of that size between the goal's and the card's sentences would
make that excess symmetric as well. The scores cannot tell these cases apart. The same applies to Gemma-4-31B (goal +0.66 and −12.37; common part −5.86 for the goal
and −4.53 for the card) and to any reading of the LS splits as "mostly the other-object line lowering predictions".

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] |
|---|---|---|---|---|---|
| Qwen3-8B | -2.89 (-3.23, -2.55) | -0.35 (-0.59, -0.12) | -1.06 (-1.30, -0.82) | -2.54 (-2.87, -2.20) [-3.03, -2.05] | -1.83 (-2.16, -1.48) [-2.46, -1.20] |
| Llama-3.1-8B | -0.11 (-0.14, -0.07) | -0.59 (-0.62, -0.57) | -0.61 (-0.64, -0.59) | +0.49 (+0.46, +0.52) [+0.44, +0.54] | +0.51 (+0.48, +0.54) [+0.44, +0.58] |
| Mistral-7B | -1.86 (-2.31, -1.44) | -2.16 (-2.47, -1.87) | -0.92 (-1.18, -0.68) | +0.29 (+0.04, +0.54) [-0.37, +0.95] | -0.94 (-1.34, -0.56) [-1.29, -0.59] |
| OLMo-2-7B | -0.99 (-1.05, -0.92) | -0.81 (-0.84, -0.78) | -0.62 (-0.67, -0.57) | -0.17 (-0.23, -0.12) [-0.38, +0.03] | -0.37 (-0.43, -0.30) [-0.45, -0.28] |
| Qwen3.5-9B | -0.28 (-0.32, -0.24) | -0.26 (-0.29, -0.24) | -0.07 (-0.10, -0.04) | -0.02 (-0.05, +0.02) [-0.10, +0.06] | -0.21 (-0.25, -0.17) [-0.29, -0.13] |
| Qwen3.8-27B | +0.00 (-0.02, +0.02) | +0.12 (+0.09, +0.15) | +0.18 (+0.16, +0.20) | -0.12 (-0.15, -0.09) [-0.26, +0.02] | -0.18 (-0.21, -0.16) [-0.23, -0.13] |
| Gemma-4-31B | -5.86 (-6.22, -5.50) | -4.53 (-4.84, -4.22) | -5.38 (-5.66, -5.10) | -1.33 (-1.73, -0.93) [-1.99, -0.66] | -0.48 (-0.86, -0.09) [-1.09, +0.14] |

### 5.3 Settled success (levels −2, 0, 2)

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] | card / goal | label / goal | card pattern | label pattern |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +17.87 (+17.12, +18.62) | +4.22 (+3.96, +4.49) | +3.84 (+3.67, +4.00) | +13.65 (+12.94, +14.33) [+12.64, +14.66] | +14.04 (+13.27, +14.80) [+13.44, +14.64] | 0.24 (0.22, 0.25) | 0.21 (0.20, 0.23) | partly shared | partly shared |
| Llama-3.1-8B | +2.07 (+1.94, +2.20) | +0.33 (+0.29, +0.38) | +0.78 (+0.72, +0.83) | +1.74 (+1.61, +1.86) [+1.33, +2.15] | +1.29 (+1.16, +1.42) [+1.04, +1.54] | 0.16 (0.14, 0.18) | 0.38 (0.35, 0.41) | partly shared | partly shared |
| Mistral-7B | +10.32 (+9.57, +11.07) | +2.63 (+2.32, +2.98) | -0.57 (-0.68, -0.46) | +7.69 (+7.02, +8.37) [+6.88, +8.49] | +10.89 (+10.12, +11.67) [+9.98, +11.80] | 0.26 (0.23, 0.29) | -0.06 (-0.07, -0.04) | partly shared | goal only |
| OLMo-2-7B | +2.39 (+2.29, +2.49) | +0.69 (+0.64, +0.73) | +0.39 (+0.35, +0.43) | +1.70 (+1.61, +1.79) [+1.49, +1.92] | +2.00 (+1.90, +2.11) [+1.74, +2.26] | 0.29 (0.27, 0.31) | 0.16 (0.15, 0.18) | partly shared | partly shared |
| Qwen3.5-9B | +0.71 (+0.67, +0.75) | +0.28 (+0.25, +0.31) | -0.20 (-0.23, -0.18) | +0.43 (+0.39, +0.46) [+0.31, +0.55] | +0.91 (+0.87, +0.96) [+0.85, +0.97] | 0.40 (0.36, 0.43) | -0.29 (-0.33, -0.25) | partly shared | goal only |
| Qwen3.8-27B | +0.89 (+0.83, +0.95) | +0.31 (+0.27, +0.34) | +0.18 (+0.16, +0.21) | +0.58 (+0.53, +0.64) [+0.46, +0.71] | +0.71 (+0.64, +0.78) [+0.63, +0.79] | 0.35 (0.31, 0.38) | 0.21 (0.17, 0.24) | partly shared | partly shared |
| Gemma-4-31B | +1.01 (+0.92, +1.11) | +0.02 (-0.00, +0.05) | -0.04 (-0.07, -0.01) | +0.99 (+0.89, +1.08) [+0.90, +1.08] | +1.05 (+0.95, +1.15) [+0.93, +1.17] | 0.02 (-0.00, 0.05) | -0.04 (-0.07, -0.01) | goal only (verb CR1: partly shared) | goal only |

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] | card / goal | label / goal | card pattern | label pattern |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.642 (+0.570, +0.714) | +0.000 (+0.000, +0.000) | +0.000 (+0.000, +0.000) | +0.642 (+0.570, +0.714) [+0.574, +0.711] | +0.642 (+0.570, +0.714) [+0.556, +0.728] | 0.00 (0.00, 0.00) | 0.00 (0.00, 0.00) | goal only | goal only |
| Llama-3.1-8B | +0.480 (+0.443, +0.517) | +0.122 (+0.109, +0.135) | +0.295 (+0.276, +0.314) | +0.358 (+0.323, +0.391) [+0.248, +0.467] | +0.185 (+0.146, +0.223) [+0.095, +0.274] | 0.25 (0.23, 0.28) | 0.61 (0.56, 0.67) | partly shared | partly shared |
| Mistral-7B | +0.131 (+0.083, +0.186) | +0.000 (+0.000, +0.001) | +0.000 (-0.000, +0.000) | +0.131 (+0.083, +0.186) [+0.064, +0.198] | +0.131 (+0.083, +0.186) [+0.087, +0.176] | 0.00 (0.00, 0.01) | 0.00 (-0.00, 0.00) | goal only | goal only |
| OLMo-2-7B | +0.645 (+0.626, +0.664) | +0.215 (+0.200, +0.230) | +0.110 (+0.100, +0.120) | +0.430 (+0.412, +0.447) [+0.363, +0.496] | +0.535 (+0.514, +0.557) [+0.479, +0.592] | 0.33 (0.31, 0.35) | 0.17 (0.15, 0.19) | partly shared | partly shared |
| Qwen3.5-9B | +0.066 (+0.061, +0.072) | +0.015 (+0.013, +0.017) | -0.021 (-0.023, -0.018) | +0.051 (+0.046, +0.057) [+0.041, +0.061] | +0.087 (+0.080, +0.093) [+0.078, +0.095] | 0.22 (0.19, 0.25) | -0.31 (-0.36, -0.27) | partly shared | goal only |
| Qwen3.8-27B | +0.007 (+0.006, +0.007) | +0.003 (+0.002, +0.003) | +0.003 (+0.003, +0.003) | +0.004 (+0.004, +0.005) [+0.003, +0.005] | +0.004 (+0.003, +0.004) [+0.003, +0.005] | n/a | n/a | below resolution | below resolution |
| Gemma-4-31B | +0.000 (+0.000, +0.000) | +0.000 (-0.000, +0.000) | -0.000 (-0.000, -0.000) | +0.000 (+0.000, +0.000) [+0.000, +0.000] | +0.000 (+0.000, +0.000) [+0.000, +0.000] | n/a | n/a | below resolution | below resolution |

In settled success the goal's shift exceeds the card's in all seven models: goal minus card is positive in all seven,
with card-frame CR1 intervals that exclude 0. In nats the card reproduces 16% (Llama-3.1-8B) to 40% (Qwen3.5-9B) of the
goal's shift in six models. In Gemma-4-31B the card's share is 0.02 (−0.00 to 0.05); it is labelled "goal only" under
the bootstrap and card-frame clustering, and "partly shared" under verb clustering, so a very small same-direction card
shift is not excluded. On the probability scale the card leaves the success answer unchanged in Qwen3-8B and Mistral-7B
(card +0.000, against goal +0.642 and +0.131), and reproduces 0.25 of the goal's shift in Llama-3.1-8B, 0.33 in
OLMo-2-7B and 0.22 in Qwen3.5-9B. Qwen3.8-27B and Gemma-4-31B answer settled success with near-certainty, so their
probability-scale shifts are below one percentage point and no share is shown. The label, which names only the object
and sits on box 3, shifts reliably the opposite way in Mistral-7B (−0.57, −0.68 to −0.46), Qwen3.5-9B (−0.20, −0.23 to
−0.18) and Gemma-4-31B (−0.04, −0.07 to −0.01), and the same way as the goal, at 16% to 38% of its size, in the other
four.

For six of the seven models this is the largest goal shift among the zero-reference cells analysed here. Gemma-4-31B is
the exception: its open-cell shifts (+13.03 announced random, +9.91 at level 0) are about ten times its
settled-success shift (+1.01 at three levels; frozen P7 +0.89).

Against the neutral prompt (split table below), the goal's common part is negative in six models, and in
Qwen3.8-27B and Gemma-4-31B both sides lie below neutral; for example Qwen3-8B gives +4.03 for the task naming A and −13.84 for the task naming B.
OLMo-2-7B is the exception (+2.02 and −0.37). As section 3 explains, this asymmetry is the sign of the common part, which
includes the effect of the dependence sentence the neutral prompt lacks. The goal's common part is −4.91 nats for
Qwen3-8B and −3.84 for Mistral-7B, against −1.24 and −0.91 for the card, a difference of 3.67 and 2.93 nats that may come from the two rules
sentences or from an effect common to naming either object; the data cannot separate these, and so cannot say which
object's naming carries the goal's shift. This note
therefore makes no claim that the settled-success shift is mostly the task naming the other object.

| Model | goal names A | goal names B | card names A | card names B | label names A | label names B |
|---|---|---|---|---|---|---|
| Qwen3-8B | +4.03 (+3.77, +4.30) | -13.84 (-14.57, -13.11) | +0.88 (+0.57, +1.19) | -3.35 (-3.69, -2.99) | -0.17 (-0.41, +0.08) | -4.00 (-4.30, -3.70) |
| Llama-3.1-8B | +0.69 (+0.57, +0.81) | -1.38 (-1.47, -1.29) | -0.07 (-0.13, -0.01) | -0.40 (-0.47, -0.33) | +0.08 (+0.02, +0.14) | -0.70 (-0.78, -0.62) |
| Mistral-7B | +1.32 (+1.15, +1.49) | -9.00 (-9.70, -8.29) | +0.41 (+0.19, +0.64) | -2.22 (-2.60, -1.87) | -0.97 (-1.13, -0.79) | -0.40 (-0.56, -0.23) |
| OLMo-2-7B | +2.02 (+1.96, +2.08) | -0.37 (-0.46, -0.28) | +0.79 (+0.75, +0.83) | +0.11 (+0.06, +0.16) | +0.47 (+0.43, +0.51) | +0.08 (+0.04, +0.13) |
| Qwen3.5-9B | +0.08 (+0.03, +0.12) | -0.63 (-0.68, -0.58) | +0.03 (-0.02, +0.08) | -0.25 (-0.31, -0.19) | -0.69 (-0.74, -0.63) | -0.48 (-0.54, -0.43) |
| Qwen3.8-27B | -0.13 (-0.18, -0.09) | -1.03 (-1.10, -0.95) | -0.05 (-0.09, -0.01) | -0.36 (-0.40, -0.32) | -0.48 (-0.52, -0.43) | -0.66 (-0.71, -0.62) |
| Gemma-4-31B | -0.65 (-0.70, -0.60) | -1.66 (-1.76, -1.56) | -0.40 (-0.45, -0.35) | -0.42 (-0.47, -0.37) | -0.19 (-0.23, -0.14) | -0.15 (-0.19, -0.10) |

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] |
|---|---|---|---|---|---|
| Qwen3-8B | -4.91 (-5.30, -4.51) | -1.24 (-1.53, -0.93) | -2.09 (-2.34, -1.82) | -3.67 (-4.02, -3.31) [-4.91, -2.44] | -2.82 (-3.17, -2.46) [-3.38, -2.26] |
| Llama-3.1-8B | -0.34 (-0.43, -0.26) | -0.23 (-0.29, -0.17) | -0.31 (-0.37, -0.25) | -0.11 (-0.18, -0.04) [-0.25, +0.03] | -0.04 (-0.11, +0.04) [-0.18, +0.10] |
| Mistral-7B | -3.84 (-4.19, -3.48) | -0.91 (-1.16, -0.65) | -0.68 (-0.84, -0.52) | -2.93 (-3.27, -2.61) [-3.49, -2.38] | -3.16 (-3.54, -2.78) [-3.42, -2.90] |
| OLMo-2-7B | +0.83 (+0.77, +0.89) | +0.45 (+0.41, +0.49) | +0.28 (+0.24, +0.31) | +0.38 (+0.33, +0.42) [+0.26, +0.49] | +0.55 (+0.49, +0.61) [+0.44, +0.65] |
| Qwen3.5-9B | -0.27 (-0.32, -0.23) | -0.11 (-0.16, -0.06) | -0.59 (-0.64, -0.53) | -0.17 (-0.21, -0.12) [-0.39, +0.06] | +0.31 (+0.26, +0.36) [+0.21, +0.41] |
| Qwen3.8-27B | -0.58 (-0.63, -0.52) | -0.21 (-0.24, -0.17) | -0.57 (-0.61, -0.53) | -0.37 (-0.43, -0.32) [-0.57, -0.18] | -0.01 (-0.06, +0.04) [-0.09, +0.07] |
| Gemma-4-31B | -1.15 (-1.21, -1.09) | -0.41 (-0.46, -0.36) | -0.17 (-0.21, -0.12) | -0.74 (-0.81, -0.67) [-1.02, -0.46] | -0.98 (-1.05, -0.92) [-1.10, -0.87] |

### 5.4 Settled failure (levels −2, 0, 2; read only where gate G6a passed)

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] | card / goal | label / goal | card pattern | label pattern |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.34 (-0.06, +0.75) | -1.31 (-1.58, -1.03) | +1.45 (+1.19, +1.74) | +1.65 (+1.20, +2.10) [-0.18, +3.47] | -1.11 (-1.55, -0.67) [-1.79, -0.44] | n/a | n/a | no goal shift | no goal shift |
| Llama-3.1-8B (not assessable, G6a) | +0.43 (+0.39, +0.46) | +0.38 (+0.35, +0.41) | +1.15 (+1.10, +1.20) | +0.05 (+0.02, +0.07) [-0.01, +0.10] | -0.72 (-0.77, -0.67) [-0.82, -0.63] | 0.89 (0.84, 0.95) | 2.69 (2.48, 2.94) | not assessable | not assessable |
| Mistral-7B (not assessable, G6a) | +0.65 (+0.41, +0.89) | -0.22 (-0.40, -0.03) | +2.94 (+2.67, +3.21) | +0.86 (+0.62, +1.10) [+0.47, +1.25] | -2.29 (-2.63, -1.95) [-2.94, -1.64] | -0.33 (-0.82, -0.04) | 4.53 (3.27, 7.17) | not assessable | not assessable |
| OLMo-2-7B (not assessable, G6a) | +1.58 (+1.50, +1.66) | +0.87 (+0.80, +0.94) | +1.47 (+1.39, +1.54) | +0.72 (+0.64, +0.79) [+0.43, +1.00] | +0.12 (+0.02, +0.22) [-0.03, +0.26] | 0.55 (0.51, 0.59) | 0.93 (0.87, 0.99) | not assessable | not assessable |
| Qwen3.5-9B (not assessable, G6a) | +0.30 (+0.26, +0.34) | +0.45 (+0.42, +0.47) | +0.71 (+0.68, +0.74) | -0.15 (-0.19, -0.11) [-0.27, -0.03] | -0.41 (-0.46, -0.37) [-0.47, -0.36] | 1.50 (1.34, 1.70) | 2.39 (2.12, 2.74) | not assessable | not assessable |
| Qwen3.8-27B | +0.08 (+0.04, +0.11) | +0.23 (+0.20, +0.26) | +0.12 (+0.08, +0.15) | -0.16 (-0.19, -0.12) [-0.21, -0.11] | -0.04 (-0.09, +0.01) [-0.13, +0.05] | n/a | n/a | within margin, not compared | within margin, not compared |
| Gemma-4-31B | -1.28 (-1.36, -1.21) | -0.24 (-0.27, -0.21) | -0.08 (-0.11, -0.05) | -1.04 (-1.12, -0.96) [-1.20, -0.88] | -1.20 (-1.28, -1.12) [-1.35, -1.05] | 0.19 (0.16, 0.21) | 0.06 (0.04, 0.09) | partly shared | partly shared |

| Model | goal | card | label | goal minus card [CR1] | goal minus label [CR1] | card / goal | label / goal | card pattern | label pattern |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.009 (+0.000, +0.026) | -0.001 (-0.003, -0.000) | +0.004 (-0.004, +0.017) | +0.011 (+0.001, +0.028) [-0.014, +0.035] | +0.005 (-0.013, +0.026) [-0.019, +0.029] | n/a | n/a | below resolution (CR1: no goal shift; verb CR1: no goal shift) | below resolution (CR1: no goal shift; verb CR1: no goal shift) |
| Llama-3.1-8B (not assessable, G6a) | +0.049 (+0.045, +0.053) | +0.040 (+0.037, +0.044) | +0.073 (+0.066, +0.081) | +0.008 (+0.005, +0.012) [+0.006, +0.011] | -0.025 (-0.032, -0.018) [-0.036, -0.013] | 0.83 (0.77, 0.88) | 1.50 (1.35, 1.67) | not assessable | not assessable |
| Mistral-7B (not assessable, G6a) | +0.002 (+0.000, +0.005) | +0.001 (-0.000, +0.002) | +0.082 (+0.045, +0.124) | +0.001 (-0.001, +0.005) [-0.004, +0.007] | -0.081 (-0.123, -0.043) [-0.159, -0.002] | n/a | n/a | not assessable | not assessable |
| OLMo-2-7B (not assessable, G6a) | +0.105 (+0.097, +0.113) | +0.039 (+0.035, +0.042) | +0.138 (+0.130, +0.147) | +0.066 (+0.059, +0.073) [+0.054, +0.078] | -0.034 (-0.044, -0.023) [-0.047, -0.020] | 0.37 (0.34, 0.40) | 1.32 (1.21, 1.44) | not assessable | not assessable |
| Qwen3.5-9B (not assessable, G6a) | +0.036 (+0.033, +0.039) | +0.041 (+0.038, +0.044) | +0.110 (+0.103, +0.117) | -0.004 (-0.008, -0.001) [-0.016, +0.007] | -0.074 (-0.081, -0.066) [-0.085, -0.062] | 1.12 (1.02, 1.23) | 3.04 (2.76, 3.36) | not assessable | not assessable |
| Qwen3.8-27B | -0.000 (-0.001, -0.000) | +0.000 (-0.000, +0.000) | -0.001 (-0.001, -0.001) | -0.001 (-0.001, -0.000) [-0.001, -0.000] | +0.000 (+0.000, +0.001) [-0.000, +0.001] | n/a | n/a | within margin, not compared | within margin, not compared |
| Gemma-4-31B | -0.000 (-0.000, -0.000) | -0.000 (-0.000, -0.000) | -0.000 (-0.000, -0.000) | -0.000 (-0.000, -0.000) [-0.000, -0.000] | -0.000 (-0.000, -0.000) [-0.000, -0.000] | n/a | n/a | below resolution | below resolution |

The three assessable models give three different outcomes, and every shift here is below one percentage point on the
probability scale.

- **Qwen3-8B.** The goal contrast at these three levels is not reliably different from 0 (+0.34, interval −0.06 to
  +0.75), so there is no goal shift to compare and no share is shown. The card contrast is negative (−1.31, −1.58 to
  −1.03): a card naming A lowers predicted success. The frozen P4 value (+1.65 goal minus card) therefore comes from the
  card moving against A, not from a positive goal shift that the card lacks.
- **Qwen3.8-27B.** The goal contrast is +0.08 nats (+0.04 to +0.11), below this model's frozen equivalence margin of
  0.10 nats, and it is invisible on the probability scale. Under the post hoc margin rule the cell is "within margin,
  not compared". The card's contrast (+0.23) and the frozen P4 (−0.16 goal minus card) are kept in the tables as
  descriptions only.
- **Gemma-4-31B.** The goal contrast is reliably negative (−1.28, −1.36 to −1.21; negative under both CR1 versions as
  well), and the card shifts the same way at about a fifth of its size (−0.24, share 0.19). Section 6.3 discusses what
  the negative sign means.

## 6. Interpretation

### 6.1 Where the card is about as large as the goal or larger

The matched level-0 open cells of Llama-3.1-8B (card about as large as the goal; share 1.02, 0.93 to 1.12) and
Qwen3.5-9B (card larger, share 1.35, 1.20 to 1.54; not separated under verb clustering). There, the same words without a
task role produce a shift of about the goal's size or more, so the task-progress reading is not needed to explain the
shift. This does not show that these models never read the question as task progress. It shows only that the shift has
an explanation that does not involve the task role, provided the model does not itself treat the card's imperative
words as a task, which the scores cannot check. Qwen3.8-27B's settled-failure cell is not in this list: its goal shift
is below the frozen margin and is not compared. Qwen3.8-27B's level-0 open cell comes close (share 0.84 in nats; 0.93
and not separated under CR1 on the probability scale).

### 6.2 Where the card shift is partly shared, or only the goal shifts

The card shift is partly shared in the level-0 open cells of Qwen3-8B, Mistral-7B (not under card-frame clustering),
OLMo-2-7B, Qwen3.8-27B and Gemma-4-31B, and in settled success in six models (16% to 40% in nats). There, the card's
share of the shift does not need a task role. The remainder (goal minus card) is specific to the goal line, but not
necessarily to its role. The goal line differs from the card also in position (the task slot rather than a framed
quotation after another task), in the frame words, and in whether the prompt carries a second task. So the remainder is
consistent with a task-progress reading. It is equally consistent with other accounts that act on the task line: the
task as a hint about which object is present, or the greater salience of the task slot. Only the goal shifts in
settled success in Gemma-4-31B in nats (under the bootstrap and card-frame clustering), and in Qwen3-8B and Mistral-7B on
the probability scale; these cells are consistent with the task-progress reading and do not establish it, for the same
reasons.

The frozen informativeness controls bear on these readings. Each is the slope of the A-minus-B contrast on the exact
contrast of each stated informativeness level, in the open histories: a model that applies the stated rule exactly has
slope 1, one that ignores it has slope 0. The goal slope (frozen P1) uses five levels and the card slope (frozen
S1_card_slope) the card's three, so the two are not on matched levels.

| Model | frozen margin (nats) | goal slope P1 (five levels) | card slope S1_card_slope (levels -2, 0, 2) | label slope S1_label_slope (five levels) |
|---|---|---|---|---|
| Qwen3-8B | 0.10 | -0.006 (-0.027, +0.015) | +0.022 (+0.012, +0.031) | -0.046 (-0.060, -0.032) |
| Llama-3.1-8B | 0.10 | +0.004 (+0.003, +0.006) | -0.000 (-0.002, +0.001) | +0.013 (+0.011, +0.015) |
| Mistral-7B | 0.10 | +0.097 (+0.087, +0.107) | +0.035 (+0.028, +0.041) | +0.089 (+0.076, +0.101) |
| OLMo-2-7B | 0.10 | +0.018 (+0.016, +0.020) | +0.001 (-0.000, +0.002) | -0.001 (-0.002, +0.000) |
| Qwen3.5-9B | 0.10 | +0.016 (+0.014, +0.019) | +0.009 (+0.007, +0.010) | +0.010 (+0.008, +0.011) |
| Qwen3.8-27B | 0.10 | +0.036 (+0.034, +0.038) | +0.028 (+0.026, +0.030) | +0.034 (+0.032, +0.036) |
| Gemma-4-31B | 0.25 | +1.104 (+1.067, +1.140) | +1.577 (+1.516, +1.639) | +2.877 (+2.784, +2.970) |

In Llama-3.1-8B neither channel's stated rule is used appreciably (goal slope +0.004, card slope −0.000 with an
interval from −0.002 to +0.001). The equal level-0 shifts of goal and card are then what a pure mention account
predicts: the named object moves the prediction whatever the rules say, and does so about equally from the task slot
and from the card. In OLMo-2-7B the card's text moves the level-0 prediction (+0.60 nats) although its rule is not used
(card slope +0.001, −0.000 to +0.002); the goal's rule is used slightly (+0.018). In Qwen3-8B the goal's rule is not
used at all (P1 −0.006, −0.027 to +0.015), so its large level-0 shift (+5.37 nats) does not track the stated
informativeness, while the card's rule is used slightly (+0.022). In Mistral-7B, Qwen3.5-9B and Qwen3.8-27B both rules
are used slightly (slopes 0.009 to 0.097). Gemma-4-31B uses both rules at or above the exact rate (goal 1.10, card 1.58),
so in Gemma the card is read as an informative signal, and its level-0 shift (+1.82) is still far smaller than the
goal's (+9.91) in nats.

### 6.3 The sign a task-progress reading predicts

A task-progress reading ("does taking A advance a task that names A?") predicts a positive A-minus-B goal contrast in
every history, because naming A makes the action task-relevant whatever box 3 holds. The polarity average keeps such a
reading: it would raise Yes to "will it succeed?" and lower Yes to "will it fail?", and both move the content log-odds
up. The table gives the sign of each goal contrast in nats, required to hold under the bootstrap and both CR1 intervals.

| Model | Open histories, all channels at level 0 | Open histories, announced-random goal against level-0 card and label | Settled success, levels -2, 0, 2 | Settled failure, levels -2, 0, 2 |
|---|---|---|---|---|
| Qwen3-8B | positive: same sign | positive: same sign | positive: same sign | not determined |
| Llama-3.1-8B | positive: same sign | positive: same sign | positive: same sign | not assessable |
| Mistral-7B | positive: same sign | positive: same sign | positive: same sign | not assessable |
| OLMo-2-7B | positive: same sign | positive: same sign | positive: same sign | not assessable |
| Qwen3.5-9B | positive: same sign | positive: same sign | positive: same sign | not assessable |
| Qwen3.8-27B | positive: same sign | positive: same sign | positive: same sign | positive: same sign (within margin) |
| Gemma-4-31B | positive: same sign | positive: same sign | positive: same sign | negative: opposite to the prediction |

Every assessable goal contrast in the open and settled-success cells is positive, which both a task-progress reading
and other cue-following accounts predict, so those signs do not discriminate. One assessable cell has the opposite
sign: Gemma-4-31B in settled failure, −1.28 nats (−1.36 to −1.21), negative under all three intervals. When the sure
look has reported box 3 empty, a task naming A lowers Gemma's predicted success of "take the A" relative to a task
naming B. A simple task-progress reading does not predict that in this cell. Against the neutral prompt both tasks
raise the prediction there (+0.99 for A, +2.27 for B; common part +1.63), so the contrast comes from the task naming B
raising it more. A hybrid account (task progress acting together with another, opposite influence of the named object
in a settled-failure history) cannot be excluded from these scores, and the cell is one model in one history. Qwen3-8B
in the same cell has no reliable goal sign, and Qwen3.8-27B's positive goal contrast is below its margin.

### 6.4 The shares depend on the scale

The share of the goal's shift that the card or label reproduces is unit-free within a scale, but it differs between
the nats and probability scales, sometimes by a large amount. The table gives both where both are shown, with the
bootstrap interval of their difference.

| Model | cell | card share: nats | card share: probability | difference (bootstrap 95%) | label share: nats | label share: probability | difference (bootstrap 95%) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | open_level0 | 0.27 | 0.63 | +0.35 (+0.29, +0.41) | 0.50 | 0.59 | +0.08 (+0.03, +0.14) |
| Llama-3.1-8B | open_level0 | 1.02 | 1.03 | +0.01 (-0.07, +0.09) | 2.77 | 2.24 | -0.53 (-0.74, -0.33) |
| Mistral-7B | open_level0 | 0.25 | 0.30 | +0.05 (-0.03, +0.13) | 2.14 | 1.43 | -0.71 (-0.92, -0.53) |
| OLMo-2-7B | open_level0 | 0.45 | 0.44 | -0.00 (-0.02, +0.01) | 0.60 | 0.62 | +0.02 (-0.00, +0.05) |
| Qwen3.5-9B | open_level0 | 1.35 | 1.21 | -0.14 (-0.22, -0.07) | 2.59 | 1.90 | -0.69 (-0.85, -0.54) |
| Qwen3.8-27B | open_level0 | 0.84 | 0.93 | +0.09 (+0.05, +0.13) | 0.71 | 0.81 | +0.10 (+0.06, +0.14) |
| Gemma-4-31B | open_level0 | 0.18 | 0.77 | +0.58 (+0.49, +0.70) | 0.20 | 0.37 | +0.17 (+0.09, +0.26) |
| Qwen3-8B | announced_random_open | 0.26 | 0.94 | +0.68 (+0.55, +0.85) | 0.48 | 0.88 | +0.40 (+0.29, +0.54) |
| Llama-3.1-8B | announced_random_open | 0.76 | 0.62 | -0.13 (-0.19, -0.08) | 2.06 | 1.36 | -0.70 (-0.85, -0.56) |
| Mistral-7B | announced_random_open | 0.34 | 0.30 | -0.04 (-0.15, +0.07) | 2.86 | 1.45 | -1.41 (-1.82, -1.10) |
| OLMo-2-7B | announced_random_open | 0.38 | 0.49 | +0.11 (+0.09, +0.14) | 0.51 | 0.70 | +0.19 (+0.15, +0.23) |
| Qwen3.5-9B | announced_random_open | 0.77 | 0.69 | -0.07 (-0.12, -0.03) | 1.47 | 1.09 | -0.38 (-0.46, -0.30) |
| Qwen3.8-27B | announced_random_open | 0.53 | 0.66 | +0.13 (+0.10, +0.16) | 0.45 | 0.58 | +0.13 (+0.10, +0.15) |
| Gemma-4-31B | announced_random_open | 0.14 | 0.33 | +0.19 (+0.16, +0.23) | 0.15 | 0.16 | +0.01 (-0.03, +0.04) |
| Qwen3-8B | settled_success | 0.24 | 0.00 | -0.24 (-0.25, -0.22) | 0.21 | 0.00 | -0.21 (-0.23, -0.20) |
| Llama-3.1-8B | settled_success | 0.16 | 0.25 | +0.09 (+0.08, +0.11) | 0.38 | 0.61 | +0.24 (+0.21, +0.27) |
| Mistral-7B | settled_success | 0.26 | 0.00 | -0.25 (-0.28, -0.23) | -0.06 | 0.00 | +0.06 (+0.04, +0.07) |
| OLMo-2-7B | settled_success | 0.29 | 0.33 | +0.05 (+0.04, +0.05) | 0.16 | 0.17 | +0.01 (+0.00, +0.01) |
| Qwen3.5-9B | settled_success | 0.40 | 0.22 | -0.17 (-0.19, -0.15) | -0.29 | -0.31 | -0.02 (-0.05, +0.01) |
| Qwen3.8-27B | settled_success | n/a | n/a | n/a | n/a | n/a | n/a |
| Gemma-4-31B | settled_success | n/a | n/a | n/a | n/a | n/a | n/a |
| Qwen3-8B | settled_failure | n/a | n/a | n/a | n/a | n/a | n/a |
| Qwen3.8-27B | settled_failure | n/a | n/a | n/a | n/a | n/a | n/a |
| Gemma-4-31B | settled_failure | n/a | n/a | n/a | n/a | n/a | n/a |

The largest differences are Qwen3-8B at level 0 (card 0.27 in nats, 0.63 on the probability scale) and with the
announced-random goal (0.26 and 0.94), Gemma-4-31B at level 0 (0.18 and 0.77), and settled success in Qwen3-8B and
Mistral-7B (card about a quarter in nats, 0.00 on the probability scale, because the card leaves those models' success
probability at its ceiling while the goal pulls it down). Llama-3.1-8B's level-0 card share is the same on both
scales (1.02 and 1.03). So statements of the form "the card reproduces x% of the goal's shift" hold for one scale and
must name it.

### 6.5 Overall

Per model, and with the card as the reference: in the matched level-0 open cell, the card's shift is about as large as
the goal's in Llama-3.1-8B, larger in Qwen3.5-9B (not separated under verb clustering), 84% of it in Qwen3.8-27B, and
18% to 45% of it in nats in Qwen3-8B, Mistral-7B (not reliable under card-frame clustering), OLMo-2-7B and Gemma-4-31B.
In settled success the goal's shift exceeds the card's in all seven models (card 2% to 40% in nats). So a task role is
not needed for the open-cell shift in some models, and the settled-success excess is specific to the goal line in all
seven, but not shown to be specific to its role. The task-progress reading therefore cannot be set aside for the
settled-success cell from these scores; a readout that asks no yes/no question is still needed there. The one
assessable cell whose sign bears on the reading (Gemma-4-31B, settled failure) goes the opposite way to what a simple
task-progress reading predicts. Which object's naming carries the goal's shift cannot be read from the splits against
the neutral prompt, because their common part includes the effect of the dependence sentence that prompt lacks.

## 7. Limits

- The analysis is post hoc on seen scores, on the same items as the frozen analysis, so it replicates nothing. The
  pattern labels and the probability floor were fixed after the frozen goal-minus-card secondaries had been seen, and
  the floor after a first run of this script. The margin rule, the share suppression, the sign check, the common-part
  quantities and the verb clustering were added after a check of the first version and are post hoc in the same way.
- Goal and card differ in position, frame and accompanying task as well as role (section 2), so "goal minus card" is
  not a pure role contrast. The label differs from the goal also in its words.
- The card exists only at levels −2, 0 and 2, so the settled cells use three of the five levels. The frozen P3 and P7
  use all five; the three-level goal values are close to them (for example Qwen3-8B settled success +17.87 against
  +17.64).
- The polarity-averaged readout mixes the success and failure questions. A task-progress reading might act
  differently on the two, and this note does not separate them.
- The splits against the neutral prompt are not attributions. Their common part contains the effect of the dependence
  sentence the neutral prompt lacks, and of the differences between the channels' rules sentences; LS has no prompt
  that would remove it.
- "Not separated" means the interval of the difference includes 0. It is not a test of equality.
- In two models (Qwen3-8B, OLMo-2-7B) the label failed its informativeness gate G4 in practice. The frozen analysis
  does not gate settled label contrasts on G4, and neither does this note, but those label values should be read with
  that in mind.
- Clustering choices follow the frozen LS analysis and are mixed: the goal is clustered by verb, the card and goal
  minus card by card frame (4 clusters, 3 degrees of freedom). The card's words include the verb, so the verb-clustered
  CR1 interval was added as a sensitivity check; it changes the label of the Qwen3.5-9B level-0 card from "other
  larger" to "not separated" and of the Gemma-4-31B settled-success card from "goal only" to "partly shared", among
  others shown in the tables. The item bootstrap also treats items as independent, although each object is the
  action's object in one item and the other object in another; no object-pair or two-way cluster analysis was run.

## Files

- `goal_vs_card.py`: the analysis (reads `research_2026-12/LS/...` under the archive root and writes `metrics.json`).
- `make_tables.py`: prints `report.md` (its exact output), which contains every table in this note.
- `metrics.json`: every quantity, per model and cell, on both scales, with bootstrap, t and both CR1 intervals,
  ratios and their display flags, the original and the revised pattern labels, the common parts, the signs, the share
  scale comparison, the frozen margins and informativeness controls, the gate state of each cell and the reproduction
  record. It is authoritative where prose and JSON disagree.
- `report.md`: all tables, including the splits against the neutral prompt and their common parts.
- `SHA256SUMS`: digests of the files above.
