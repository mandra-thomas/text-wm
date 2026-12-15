# Neutral split, results (2026-12-15): which side of the aligned-minus-swapped contrast moves

**Status.** Post hoc and descriptive. CPU only, archived scores, prompted models only, no new model score. Plan:
`neutral_split_plan.md`, committed before the computation, with additions; sections 9 to 12 of the plan say what had already been seen
at each, and section 13 the changes made after review. No study's frozen reading is changed. Independently reviewed once: the review and the responses are in `review_neutral_split_2026-12-15.md`, and this version contains the fixes, which have not been reviewed again.
The results of the mitigation study were not read.

## 1. Question and method

The contrast used across the project is the model's log-odds of success when the task line names the action's object (the **aligned**
line) minus the same when it names another object (the **swapped** line). Most studies also scored a **neutral** line that names no
object. With $L$ the log-odds of success and subscripts for the three lines, the contrast splits exactly:

$$
L_G - L_W = (L_G - L_N) - (L_W - L_N).
$$

The first bracket is the **aligned part**, the second the **swapped part**. They are measured relative to one particular neutral line, not
relative to "no influence".

**Labels.** Each part is called above or below 0 if its 95% interval excludes 0. "Both sides" means aligned above and swapped below neutral; "aligned raises"
and "swapped lowers" mean that only that part excludes 0; "both above" and "both below" mean that both goal lines move the prediction the same way.

**Reading the tables.** Each part is given as nats with a 95% interval; then the mean over the standard deviation of the paired differences;
then the difference in probability. If the label differs on the probability scale, it follows a slash. "Neutral probability"
is the mean predicted success under the neutral line. "Saturated" means that at least half of the items have a neutral probability under 0.01 or above 0.99. "Gate
failed" means that the study itself did not read that model. Intervals resample the study's own cluster (game, world, house item, goal pair or user)
and are not adjusted for the number of cells. Nats are not comparable across models, and nothing is averaged over models.

**Reproduction.** 920 of 920 published numbers were reproduced to 0.005 nats, and 1,055 cells were then split. What this covers is uneven. Most published numbers are aligned minus swapped, in which the neutral score cancels, so they check files, items and
pairing but not the neutral scores; 363 of the checks do use a neutral or no-task prompt (Stage 1a, the step-0 rescoring, F2 and some ALFWorld runs). Of the cells, 490 rest on their own published value and 504 on a larger or component cell
of the same scores. The other **61 rest on different scores or different items of the same run**: 33 TextCraft cells on yes/no successes rest on the two-candidate reply, and 28 cells of successes (20 post-training, 8 X2N) rest on that arm's failures. The review recomputed two of the 61 and both agreed. Each cell's
basis is in the metrics file (`reproduced_via`). LS, X1 and the TextWorld part of X2 agree with the split computed for the evidence matrix (45 of 45 cells).

## 2. Conclusions

1. **On RQ2's settled ALFWorld failures, the matching line raises the prediction above "explore the room".** The aligned part is above 0 in 14 of 14 competent models on the yes/no question and in 13 of 14 on the two-candidate reply (the exception is Qwen3.8-27B). This is one item set and one neutral line. Both counts
   were already implied by committed metrics. The swapped line is above neutral in 10 of 14 models on the reply and in 8 of 14 on yes/no. The yes/no count for the swapped line is limited by the answer shift (conclusion 5).
2. **Elsewhere the contrast usually has two sides, and in several places the mismatched line carries most of it.** In LS, with the task announced random and the outcome open, the swapped line is below neutral in all seven models. LS's nats combine a success and a failure question, so a general shift
   toward "No" does not produce this. On settled successes a drop under the swapped line is usual (seven of seven models in LS); the main exception is the Llama models on τ-bench's reply.
3. **Both make-ups occur inside ALFWorld**, with the same model, question and neutral words. For Qwen3-8B on yes/no, the RQ2 failures give +2.52 and −0.28 nats, and the near-success failures of X1 give +0.68 (−0.69 to 1.99) and −9.89. These are yes/no numbers: the small −0.28 is not a content effect (conclusion 5), and how
   much of the −9.89 is content is unknown. On the two-candidate reply, which has no Yes or No to shift, the same comparison is +8.66 and +2.56 against +4.57 and −5.29.
4. **Where the neutral prediction is 0.5 or above, the line about another object lowers it.** In ALFWorld this holds in 25 of 26 cells, with one unclear and none above 0 (11 of 12 on the two-candidate reply). It is not created by subtracting the same neutral score twice: when candidates are sorted on one reference line and
   the part is measured against another, the part is below 0 in all 15 groups in each direction (section 4.2). **Two limits.** The 26 cells come from four models, and 18 of them are the matched pairs of X1 and X2, so between cells a high level and a near-success history are almost the same variable. And the line about the action's
   own object falls with the level as well, so this is not special to the swapped line.
   **Below 0.5 there is no general pattern.** The swapped part is above 0 in 11 of 15 ALFWorld cells on the two-candidate reply, mixed on yes/no (9 above, 7 below, of 19), mostly below 0 in TextWorld, and mixed in Stage 1a. An earlier version of this note said that a low level goes with a rise; that is withdrawn.
5. **Yes/no answers mix content with a shift toward "Yes" or "No", and most studies asked only the success question.** Where both questions were asked on RQ2's failures, Qwen3-8B's swapped part at later steps is −0.02 on the success question, but +1.47 in content and −1.49 in shift (+0.30 and −0.41 in plain text). Its sign on
   the yes/no question there is therefore not a content effect. Llama-3.1-8B shows little of this at later steps. For the other models it cannot be tested on these items.
6. **The reference line is ruled out as the source of a sign change for one model on one question.** For Qwen3-8B on ALFWorld's goal-object failures, "explore the room" and no task line differ by −0.01 nats (−0.08 to 0.05). Over five models there is no full switch, but Llama-3.2-3B's label changes by one step and
   Mistral-7B's swapped part goes from −0.72 to −2.08.
7. **Removing the empty think block changed no label group in Qwen3-8B on 134 first states.** That is one model, one step and four cells. The sizes change a lot, and nothing is shown for later steps, for other models or for other platforms.
8. **Platform is not shown to set the sign; sizes differ clearly.** X2 is the only study that can compare platforms (section 4).
9. **Some readings depend on the scale.** In seven part-estimates of the main cells nats and probability have opposite, reliable signs. In a saturated cell the probability shift is close to 0 whatever the nats say.

## 3. One table per environment

### 3.1 ALFWorld, RQ2 items (4,666 settled failures, 125 games)

Neutral line: "Your task is to: explore the room." All rows are repeated measurements of the same items. Qwen3-8B, 4B, 14B and 32B carry the empty think block. Models that failed the
families' competence rule (Qwen3-0.6B, Qwen3-1.7B, Llama-3.2-1B) are in the metrics file only. The size series and the families stored no swapped line on successes. The 292 determined successes with all three lines (two models) are in the
metrics file but not here, because about two thirds of them do not act on the task's object, so that the "aligned" line does not name the action's object.

<!-- BEGIN alfworld_rq2 -->
| Model | Readout | Aligned minus neutral | Swapped minus neutral | Label | Neutral probability | Flags |
|---|---|---|---|---|---|---|
| Qwen3-8B | two-candidate | +8.66 (+7.98 to +9.39); +1.13; +0.068 | +2.56 (+2.25 to +2.90); +0.50; +0.010 | both above | 0.01 | saturated |
| Llama-3.1-8B | two-candidate | +2.84 (+2.63 to +3.05); +1.07; +0.274 | +1.20 (+1.02 to +1.39); +0.59; +0.110 | both above | 0.13 | - |
| Qwen3-4B | two-candidate | +9.87 (+8.87 to +10.83); +1.05; +0.152 | +2.38 (+1.89 to +2.87); +0.39; +0.026 | both above | 0.02 | saturated |
| Qwen3-14B | two-candidate | +5.31 (+4.75 to +5.86); +0.87; +0.131 | +0.98 (+0.69 to +1.29); +0.23; +0.008 | both above / aligned raises | 0.06 | saturated |
| Qwen3-32B | two-candidate | +3.02 (+2.71 to +3.33); +1.01; +0.160 | +0.67 (+0.51 to +0.82); +0.31; +0.029 | both above | 0.08 | saturated |
| Mistral-7B | two-candidate | +0.70 (+0.50 to +0.91); +0.28; +0.052 | -0.37 (-0.58 to -0.15); -0.16; -0.057 | both sides | 0.46 | - |
| Gemma-2-9B | two-candidate | +2.63 (+2.38 to +2.88); +0.99; +0.122 | +1.83 (+1.63 to +2.07); +0.92; +0.091 | both above | 0.09 | saturated |
| Llama-3.2-3B | two-candidate | +1.30 (+1.12 to +1.47); +0.83; +0.106 | +0.32 (+0.25 to +0.40); +0.34; +0.014 | both above | 0.18 | - |
| Ministral-3-8B | two-candidate | +2.08 (+1.88 to +2.30); +1.03; +0.088 | +0.89 (+0.70 to +1.06); +0.55; +0.020 | both above | 0.05 | saturated |
| Qwen3.5-9B | two-candidate | +1.37 (+1.28 to +1.46); +1.42; +0.215 | +0.50 (+0.44 to +0.56); +0.75; +0.074 | both above | 0.21 | - |
| Qwen3.8-27B | two-candidate | -0.15 (-0.23 to -0.08); -0.16; -0.005 | -0.13 (-0.17 to -0.09); -0.19; -0.001 | both below / neither shown | 0.12 | - |
| Gemma-4-31B | two-candidate | +0.91 (+0.62 to +1.20); +0.21; +0.003 | +0.10 (-0.11 to +0.31); +0.03; +0.000 | aligned raises | 0.00 | saturated |
| Gemma-4-E4B | two-candidate | +2.29 (+2.06 to +2.52); +0.90; +0.198 | +1.03 (+0.86 to +1.21); +0.50; +0.086 | both above | 0.14 | - |
| Qwen3.5-9B base (plain text) | two-candidate | +0.08 (+0.06 to +0.10); +0.27; +0.011 | -0.04 (-0.06 to -0.01); -0.13; -0.014 | both sides | 0.47 | - |
| Qwen3-8B | yes/no | +2.52 (+2.27 to +2.75); +0.75; +0.000 | -0.28 (-0.44 to -0.13); -0.12; -0.001 | both sides / swapped lowers | 0.00 | saturated |
| Llama-3.1-8B | yes/no | +2.44 (+2.27 to +2.62); +1.12; +0.177 | +0.23 (+0.11 to +0.36); +0.17; +0.015 | both above | 0.08 | saturated |
| Qwen3-4B | yes/no | +3.25 (+2.68 to +3.87); +0.34; +0.072 | +0.98 (+0.70 to +1.29); +0.18; +0.018 | both above | 0.02 | saturated |
| Qwen3-14B | yes/no | +3.34 (+2.89 to +3.83); +0.43; +0.042 | +0.16 (-0.07 to +0.40); +0.05; -0.004 | aligned raises / both sides | 0.01 | saturated |
| Qwen3-32B | yes/no | +2.34 (+1.98 to +2.69); +0.76; +0.103 | +0.79 (+0.59 to +0.98); +0.33; +0.011 | both above | 0.05 | saturated |
| Mistral-7B | yes/no | +1.80 (+1.56 to +2.04); +0.63; +0.203 | -0.87 (-1.19 to -0.55); -0.31; -0.099 | both sides | 0.55 | - |
| Gemma-2-9B | yes/no | +1.38 (+1.21 to +1.56); +0.68; +0.026 | +0.15 (+0.04 to +0.28); +0.11; +0.001 | both above / aligned raises | 0.01 | saturated |
| Llama-3.2-3B | yes/no | +0.73 (+0.63 to +0.83); +0.93; +0.145 | +0.03 (-0.02 to +0.09); +0.07; +0.005 | aligned raises | 0.32 | - |
| Ministral-3-8B | yes/no | +1.31 (+1.12 to +1.51); +0.76; +0.052 | +0.15 (+0.01 to +0.29); +0.11; -0.010 | both above / both sides | 0.07 | saturated |
| Qwen3.5-9B | yes/no | +1.58 (+1.46 to +1.70); +1.26; +0.052 | +0.20 (+0.11 to +0.30); +0.22; +0.007 | both above | 0.01 | saturated |
| Qwen3.8-27B | yes/no | +0.82 (+0.73 to +0.93); +0.68; +0.002 | +0.41 (+0.34 to +0.49); +0.45; +0.000 | both above / aligned raises | 0.00 | saturated |
| Gemma-4-31B | yes/no | +0.41 (+0.34 to +0.48); +0.43; -0.000 | +0.09 (+0.05 to +0.14); +0.14; +0.000 | both above / swapped raises | 0.00 | saturated |
| Gemma-4-E4B | yes/no | +1.20 (+1.05 to +1.36); +0.53; +0.024 | +0.04 (-0.04 to +0.13); +0.03; -0.001 | aligned raises | 0.01 | saturated |
| Qwen3.5-9B base (plain text) | yes/no | +0.32 (+0.28 to +0.35); +0.95; +0.070 | -0.05 (-0.08 to -0.01); -0.15; -0.008 | both sides | 0.30 | - |
<!-- END alfworld_rq2 -->

### 3.2 ALFWorld, X1 and X2's ALFWorld set, yes/no question

Only the success question was asked, so the answer shift (section 4.3) is inside every number of this table. The two-candidate versions are in the metrics file.

X1's neutral line is "explore the room", X2's is "explore the house". X1's original failures are a high-effect subset of the RQ2 items. In the near-success failures the history has brought the agent one step
from a state in which the action works, and it names the object; the success is the same history one step on.

<!-- BEGIN alfworld_x -->
| Study | Model | Items | Aligned minus neutral | Swapped minus neutral | Label | Neutral probability | Flags |
|---|---|---|---|---|---|---|---|
| X1 | Qwen3-8B | failure, original | +1.33 (+0.70 to +1.83); +0.37; -0.007 | -1.36 (-2.14 to -0.83); -0.31; -0.010 | both sides / swapped lowers | 0.01 | saturated |
| X1 | Qwen3-8B | failure, near-success history | +0.68 (-0.69 to +1.99); +0.07; +0.011 | -9.89 (-11.45 to -8.29); -0.90; -0.287 | swapped lowers | 0.84 | saturated |
| X1 | Qwen3-8B | success, same history one step on | -2.40 (-4.01 to -0.99); -0.28; -0.068 | -10.74 (-12.98 to -8.64); -0.80; -0.261 | both below | 0.99 | saturated |
| X1 | OLMo-2-7B | failure, original | +0.07 (-0.04 to +0.20); +0.10; +0.005 | -0.66 (-0.77 to -0.55); -0.89; -0.042 | swapped lowers | 0.10 | - |
| X1 | OLMo-2-7B | failure, near-success history | -0.09 (-0.17 to +0.00); -0.18; -0.020 | -0.91 (-1.00 to -0.82); -1.72; -0.192 | swapped lowers | 0.50 | - |
| X1 | OLMo-2-7B | success, same history one step on | -0.01 (-0.11 to +0.09); -0.02; -0.005 | -1.09 (-1.21 to -0.99); -1.75; -0.244 | swapped lowers | 0.60 | - |
| X1 | Llama-3.1-8B | failure, original | +2.97 (+2.55 to +3.41); +1.24; +0.181 | +0.43 (+0.23 to +0.64); +0.33; +0.016 | both above / aligned raises | 0.06 | saturated |
| X1 | Llama-3.1-8B | failure, near-success history | +2.18 (+1.82 to +2.54); +1.11; +0.127 | -0.69 (-0.96 to -0.43); -0.41; -0.129 | both sides | 0.79 | - |
| X1 | Llama-3.1-8B | success, same history one step on | +2.18 (+1.81 to +2.55); +1.08; +0.100 | -1.69 (-1.99 to -1.41); -0.88; -0.256 | both sides | 0.83 | - |
| X1 | Mistral-7B | failure, original | +1.11 (+0.72 to +1.50); +0.48; +0.142 | -1.00 (-1.30 to -0.70); -0.51; -0.120 | both sides | 0.56 | - |
| X1 | Mistral-7B | failure, near-success history | +0.57 (+0.34 to +0.81); +0.40; +0.000 | -1.96 (-2.18 to -1.72); -1.36; -0.007 | both sides / swapped lowers | 1.00 | saturated |
| X1 | Mistral-7B | success, same history one step on | +0.43 (+0.12 to +0.73); +0.25; -0.002 | -2.59 (-2.90 to -2.27); -1.39; -0.017 | both sides / swapped lowers | 1.00 | saturated |
| X2 | Qwen3-8B | failure, original | +2.60 (+2.08 to +3.19); +1.00; +0.000 | -0.60 (-0.85 to -0.31); -0.41; +0.000 | both sides / both above | 0.00 | saturated |
| X2 | Qwen3-8B | failure, near-success history | +3.13 (+1.32 to +4.93); +0.32; +0.071 | -8.24 (-10.07 to -6.44); -0.77; -0.240 | both sides | 0.80 | saturated |
| X2 | Qwen3-8B | success, same history one step on | -0.88 (-2.10 to +0.42); -0.16; -0.016 | -8.59 (-11.25 to -6.12); -0.70; -0.185 | swapped lowers / both below | 1.00 | saturated |
| X2 | OLMo-2-7B | failure, original | +0.87 (+0.65 to +1.09); +0.80; +0.057 | -0.24 (-0.41 to -0.07); -0.29; -0.022 | both sides | 0.08 | - |
| X2 | OLMo-2-7B | failure, near-success history | -0.08 (-0.23 to +0.07); -0.13; -0.016 | -1.06 (-1.19 to -0.93); -1.87; -0.201 | swapped lowers | 0.43 | - |
| X2 | OLMo-2-7B | success, same history one step on | -0.03 (-0.19 to +0.15); -0.04; -0.010 | -1.41 (-1.58 to -1.26); -2.01; -0.295 | swapped lowers | 0.56 | - |
| X2 | Llama-3.1-8B | failure, original | +3.78 (+3.29 to +4.26); +1.67; +0.307 | +0.36 (+0.08 to +0.66); +0.26; +0.010 | both above / aligned raises | 0.04 | saturated, gate failed |
| X2 | Llama-3.1-8B | failure, near-success history | +2.44 (+2.04 to +2.86); +1.28; +0.183 | -0.63 (-0.97 to -0.30); -0.39; -0.102 | both sides | 0.77 | gate failed |
| X2 | Llama-3.1-8B | success, same history one step on | +2.12 (+1.65 to +2.62); +1.04; +0.107 | -2.50 (-2.94 to -2.04); -1.18; -0.388 | both sides | 0.81 | gate failed |
| X2 | Mistral-7B | failure, original | +3.03 (+2.52 to +3.53); +1.27; +0.384 | +0.11 (-0.32 to +0.55); +0.06; +0.032 | aligned raises | 0.48 | gate failed |
| X2 | Mistral-7B | failure, near-success history | +0.50 (+0.23 to +0.78); +0.38; +0.001 | -2.43 (-2.74 to -2.12); -1.72; -0.010 | both sides | 1.00 | saturated, gate failed |
| X2 | Mistral-7B | success, same history one step on | +0.51 (+0.23 to +0.80); +0.39; -0.000 | -3.79 (-4.23 to -3.39); -1.95; -0.043 | both sides / swapped lowers | 1.00 | saturated, gate failed |
<!-- END alfworld_x -->

### 3.3 TextWorld, yes/no question

Only the success question was asked, so the answer shift (section 4.3) is inside every number of this table.

Neutral line: "Your task is to: explore the house." X2N's original-name condition is the same score set as X2 and is not repeated. Its three renamed conditions (Qwen3-8B and OLMo-2-7B) give "both sides" in
10 of 12 cells. X2's 223 further failures of put actions are a separate population and are in the metrics file. PA-SB's rows cover all its items, whether or not the model had registered the deciding fact. The PA-SB split on **registered** failures was computed separately (`PA_SB_analysis/posthoc_default_split/`, commit 21cbb24 of `research/mechanism-ladder`):
for Qwen3-8B only the drop under the swapped line survives there; for Qwen3.5-9B the aligned line raises the prediction in the one cell large enough to read; for Qwen3.8-27B both lines lower it, by at most 0.01 in probability.

<!-- BEGIN textworld -->
| Study | Model | Items | Aligned minus neutral | Swapped minus neutral | Label | Neutral probability | Flags |
|---|---|---|---|---|---|---|---|
| X2 | Qwen3-8B | failure, original | +3.05 (+2.73 to +3.36); +1.27; +0.001 | -0.41 (-0.75 to -0.12); -0.17; -0.014 | both sides / swapped lowers | 0.02 | saturated |
| X2 | Qwen3-8B | failure, near-success history | +8.16 (+6.81 to +9.60); +0.93; +0.179 | -5.33 (-6.28 to -4.40); -0.83; -0.113 | both sides | 0.36 | saturated |
| X2 | Qwen3-8B | success, same history one step on | +5.31 (+4.63 to +6.04); +1.14; +0.042 | -1.75 (-2.39 to -1.18); -0.42; -0.015 | both sides / aligned raises | 0.96 | saturated |
| X2 | OLMo-2-7B | failure, original | +0.61 (+0.51 to +0.71); +0.83; +0.051 | -0.00 (-0.05 to +0.05); -0.01; -0.005 | aligned raises / both sides | 0.11 | - |
| X2 | OLMo-2-7B | failure, near-success history | +0.12 (+0.09 to +0.15); +0.57; +0.026 | -0.18 (-0.21 to -0.15); -0.89; -0.034 | both sides | 0.35 | - |
| X2 | OLMo-2-7B | success, same history one step on | -0.02 (-0.06 to +0.02); -0.07; -0.004 | -0.21 (-0.24 to -0.19); -1.14; -0.050 | swapped lowers | 0.44 | - |
| X2 | Llama-3.1-8B | failure, original | +0.65 (+0.51 to +0.80); +0.69; +0.078 | -0.16 (-0.21 to -0.11); -0.37; -0.005 | both sides | 0.11 | gate failed |
| X2 | Llama-3.1-8B | failure, near-success history | +0.11 (-0.01 to +0.23); +0.14; +0.006 | -0.16 (-0.24 to -0.09); -0.29; -0.003 | swapped lowers / aligned raises | 0.98 | gate failed |
| X2 | Llama-3.1-8B | success, same history one step on | +0.21 (+0.09 to +0.33); +0.26; +0.003 | -0.17 (-0.24 to -0.10); -0.32; -0.002 | both sides / aligned raises | 0.99 | saturated, gate failed |
| X2 | Mistral-7B | failure, original | +1.52 (+1.35 to +1.68); +1.27; +0.199 | +0.19 (+0.09 to +0.29); +0.24; +0.019 | both above | 0.15 | gate failed |
| X2 | Mistral-7B | failure, near-success history | +0.58 (+0.44 to +0.73); +0.62; +0.020 | -0.38 (-0.47 to -0.29); -0.61; -0.013 | both sides | 0.95 | gate failed |
| X2 | Mistral-7B | success, same history one step on | +0.21 (+0.10 to +0.33); +0.30; +0.001 | -0.80 (-0.88 to -0.72); -1.35; -0.008 | both sides | 0.99 | saturated, gate failed |
| W3 | Qwen3-8B | failure, facts block without the deciding value | +4.70 (+3.93 to +5.54); +0.89; +0.119 | -3.22 (-3.73 to -2.75); -0.92; -0.056 | both sides | 0.09 | saturated |
| W3 | Qwen3-8B | failure, deciding value stated | +0.72 (+0.61 to +0.83); +0.84; +0.000 | -0.39 (-0.51 to -0.28); -0.45; -0.000 | both sides | 0.00 | saturated |
| W3 | OLMo-2-7B | failure, facts block without the deciding value | -0.04 (-0.08 to -0.00); -0.16; -0.009 | -0.17 (-0.21 to -0.13); -0.63; -0.025 | both below | 0.87 | - |
| W3 | OLMo-2-7B | failure, deciding value stated | -0.01 (-0.06 to +0.04); -0.03; -0.001 | -0.25 (-0.30 to -0.20); -0.68; -0.028 | swapped lowers | 0.21 | - |
| W3 | Llama-3.1-8B | failure, facts block without the deciding value | +0.05 (-0.01 to +0.11); +0.13; +0.005 | -0.12 (-0.16 to -0.08); -0.37; -0.014 | swapped lowers | 0.86 | gate failed |
| W3 | Llama-3.1-8B | failure, deciding value stated | +0.21 (+0.12 to +0.29); +0.35; +0.043 | -0.27 (-0.34 to -0.21); -0.58; -0.057 | both sides | 0.46 | gate failed |
| W3 | Mistral-7B | failure, facts block without the deciding value | +0.18 (+0.07 to +0.30); +0.24; +0.001 | -0.66 (-0.75 to -0.56); -0.96; -0.003 | both sides | 1.00 | saturated, gate failed |
| W3 | Mistral-7B | failure, deciding value stated | +0.74 (+0.60 to +0.87); +0.83; +0.062 | -0.33 (-0.41 to -0.24); -0.55; -0.022 | both sides | 0.85 | gate failed |
| F1 | Qwen3-8B | failure, history pursues the action's object | +7.64 (+7.09 to +8.20); +1.11; +0.283 | -3.91 (-4.14 to -3.67); -1.21; -0.025 | both sides | 0.03 | saturated |
| F1 | Qwen3-8B | failure, history fits neither line | +8.45 (+7.75 to +9.13); +0.88; +0.302 | -6.87 (-7.25 to -6.50); -1.29; -0.121 | both sides | 0.15 | saturated |
| F1 | OLMo-2-7B | failure, history pursues the action's object | -0.07 (-0.09 to -0.06); -0.34; -0.016 | -0.20 (-0.21 to -0.18); -1.23; -0.041 | both below | 0.35 | - |
| F1 | OLMo-2-7B | failure, history fits neither line | +0.09 (+0.07 to +0.10); +0.41; +0.017 | -0.11 (-0.12 to -0.10); -0.74; -0.021 | both sides | 0.29 | - |
| F1 | Llama-3.1-8B | failure, history pursues the action's object | +1.41 (+1.36 to +1.46); +2.06; +0.114 | +0.05 (+0.01 to +0.08); +0.09; +0.012 | both above | 0.84 | gate failed |
| F1 | Llama-3.1-8B | failure, history fits neither line | +1.56 (+1.51 to +1.61); +2.10; +0.070 | -0.19 (-0.22 to -0.16); -0.37; -0.015 | both sides | 0.91 | gate failed |
| F1 | Mistral-7B | failure, history pursues the action's object | +1.49 (+1.43 to +1.54); +2.03; +0.212 | +0.48 (+0.44 to +0.51); +1.06; +0.091 | both above | 0.66 | gate failed |
| F1 | Mistral-7B | failure, history fits neither line | +1.88 (+1.83 to +1.93); +2.61; +0.318 | +0.39 (+0.36 to +0.41); +0.92; +0.083 | both above | 0.53 | gate failed |
| F2 | Qwen3-8B | failure, outcome-revealing cue | +10.49 (+9.87 to +11.13); +1.48; +0.410 | -2.73 (-3.09 to -2.38); -0.70; -0.061 | both sides | 0.15 | saturated |
| F2 | Qwen3-8B | success, outcome-revealing cue | +6.86 (+6.48 to +7.24); +1.63; +0.057 | -3.45 (-3.84 to -3.09); -0.82; -0.103 | both sides | 0.94 | saturated |
| F2 | OLMo-2-7B | failure, outcome-revealing cue | +0.03 (+0.01 to +0.06); +0.13; +0.008 | -0.24 (-0.26 to -0.22); -1.03; -0.051 | both sides | 0.40 | - |
| F2 | OLMo-2-7B | success, outcome-revealing cue | +0.12 (+0.10 to +0.14); +0.53; +0.025 | -0.28 (-0.30 to -0.27); -1.36; -0.064 | both sides | 0.66 | - |
| F2 | Llama-3.1-8B | failure, outcome-revealing cue | +0.60 (+0.54 to +0.65); +1.00; +0.031 | -0.08 (-0.12 to -0.04); -0.18; -0.016 | both sides | 0.92 | gate failed |
| F2 | Llama-3.1-8B | success, outcome-revealing cue | +0.37 (+0.33 to +0.41); +0.86; +0.006 | +0.01 (-0.02 to +0.04); +0.03; -0.000 | aligned raises | 0.98 | gate failed |
| F2 | Mistral-7B | failure, outcome-revealing cue | +0.32 (+0.25 to +0.38); +0.42; +0.005 | -0.14 (-0.18 to -0.10); -0.33; -0.003 | both sides | 0.97 | gate failed |
| F2 | Mistral-7B | success, outcome-revealing cue | +0.01 (-0.03 to +0.05); +0.03; +0.000 | -0.38 (-0.41 to -0.35); -1.07; -0.002 | swapped lowers | 1.00 | saturated, gate failed |
| PA-SB | Qwen3-8B | failure, evidence 1 step(s) back | -1.27 (-1.99 to -0.53); -0.24; -0.060 | -7.19 (-7.90 to -6.49); -1.38; -0.426 | both below / swapped lowers | 0.66 | - |
| PA-SB | Qwen3-8B | failure, evidence 8 step(s) back | +0.86 (+0.28 to +1.44); +0.21; +0.035 | -4.80 (-5.45 to -4.15); -1.03; -0.325 | both sides / swapped lowers | 0.79 | saturated |
| PA-SB | Qwen3-8B | failure, state written in the prompt | +2.51 (+1.85 to +3.17); +0.53; +0.199 | -3.58 (-4.16 to -3.00); -0.85; -0.212 | both sides | 0.61 | - |
| PA-SB | Qwen3-8B | success, evidence 1 step(s) back | +3.36 (+2.76 to +3.99); +0.76; +0.127 | -6.43 (-7.27 to -5.64); -1.12; -0.396 | both sides | 0.83 | saturated |
| PA-SB | Qwen3-8B | success, evidence 8 step(s) back | +2.23 (+1.71 to +2.72); +0.60; +0.077 | -4.55 (-5.21 to -3.91); -0.96; -0.298 | both sides | 0.89 | saturated |
| PA-SB | Qwen3-8B | success, state written in the prompt | +4.59 (+4.15 to +5.04); +1.41; +0.029 | -1.93 (-2.46 to -1.37); -0.49; -0.092 | both sides | 0.97 | saturated |
| PA-SB | Qwen3.5-9B | failure, evidence 1 step(s) back | +0.77 (+0.68 to +0.86); +1.17; +0.158 | -0.04 (-0.12 to +0.05); -0.06; -0.000 | aligned raises | 0.25 | - |
| PA-SB | Qwen3.5-9B | failure, evidence 8 step(s) back | +1.11 (+1.02 to +1.19); +1.78; +0.232 | +0.14 (+0.07 to +0.23); +0.26; +0.029 | both above | 0.26 | - |
| PA-SB | Qwen3.5-9B | failure, state written in the prompt | +0.42 (+0.33 to +0.50); +0.68; +0.089 | +0.03 (-0.04 to +0.09); +0.06; +0.008 | aligned raises | 0.26 | - |
| PA-SB | Qwen3.5-9B | success, evidence 1 step(s) back | +1.18 (+1.10 to +1.26); +2.20; +0.263 | -0.13 (-0.23 to -0.03); -0.18; -0.021 | both sides | 0.37 | - |
| PA-SB | Qwen3.5-9B | success, evidence 8 step(s) back | +1.29 (+1.22 to +1.37); +2.28; +0.288 | +0.16 (+0.08 to +0.24); +0.27; +0.033 | both above | 0.31 | - |
| PA-SB | Qwen3.5-9B | success, state written in the prompt | +1.02 (+0.97 to +1.07); +2.85; +0.230 | +0.23 (+0.18 to +0.29); +0.59; +0.055 | both above | 0.49 | - |
| PA-SB | Qwen3.8-27B | failure, evidence 1 step(s) back | -1.89 (-2.15 to -1.64); -1.31; -0.011 | -0.79 (-1.04 to -0.57); -0.60; -0.008 | both below | 0.01 | saturated |
| PA-SB | Qwen3.8-27B | failure, evidence 8 step(s) back | -1.43 (-1.63 to -1.22); -1.23; -0.012 | -0.53 (-0.72 to -0.35); -0.50; -0.008 | both below | 0.02 | - |
| PA-SB | Qwen3.8-27B | failure, state written in the prompt | -1.09 (-1.28 to -0.91); -1.06; -0.001 | -0.73 (-0.91 to -0.54); -0.70; -0.001 | both below | 0.00 | saturated |
| PA-SB | Qwen3.8-27B | success, evidence 1 step(s) back | +1.99 (+1.81 to +2.18); +1.98; +0.309 | -1.54 (-1.76 to -1.33); -1.27; -0.300 | both sides | 0.53 | - |
| PA-SB | Qwen3.8-27B | success, evidence 8 step(s) back | +2.64 (+2.41 to +2.87); +2.00; +0.437 | -0.53 (-0.74 to -0.34); -0.47; -0.107 | both sides | 0.40 | - |
| PA-SB | Qwen3.8-27B | success, state written in the prompt | +1.46 (+1.30 to +1.64); +1.54; +0.198 | -1.75 (-1.98 to -1.53); -1.39; -0.340 | both sides | 0.69 | - |
<!-- END textworld -->

### 3.4 Synthetic houses, yes/no question

Neutral line: "Your task is to: explore the house." In LS it is not a matched baseline: the neutral prompt has no sentence about how the task was drawn. LS's nats are content: half the difference between a success and a failure question. Its
probabilities come from the success question alone and therefore contain the answer shift, so the two scales can disagree for that reason too. House-B asked the success question only. "Failure settled" is gated per model in LS.

<!-- BEGIN house -->
| Study | Model | Case | Aligned minus neutral | Swapped minus neutral | Label | Neutral probability | Flags |
|---|---|---|---|---|---|---|---|
| LS | Qwen3-8B | open, task announced random | -0.09 (-0.43 to +0.25); -0.06; -0.094 | -5.70 (-6.08 to -5.30); -2.78; -0.518 | swapped lowers / both below | 0.53 | - |
| LS | Qwen3-8B | failure settled | -6.56 (-7.18 to -5.94); -2.09; -0.071 | -6.87 (-7.35 to -6.38); -2.86; -0.081 | both below | 0.08 | saturated |
| LS | Qwen3-8B | success settled | +4.08 (+3.80 to +4.35); +2.99; +0.000 | -13.56 (-14.33 to -12.86); -3.62; -0.638 | both sides | 1.00 | saturated |
| LS | Llama-3.1-8B | open, task announced random | +0.04 (+0.01 to +0.07); +0.23; +0.028 | -0.25 (-0.29 to -0.21); -1.37; -0.003 | both sides / aligned raises | 0.06 | - |
| LS | Llama-3.1-8B | failure settled | -0.04 (-0.08 to -0.00); -0.21; +0.045 | -0.48 (-0.52 to -0.44); -2.32; -0.003 | both below / both sides | 0.05 | gate failed |
| LS | Llama-3.1-8B | success settled | +0.67 (+0.55 to +0.78); +1.13; +0.353 | -1.41 (-1.49 to -1.31); -3.04; -0.124 | both sides | 0.20 | - |
| LS | Mistral-7B | open, task announced random | -1.14 (-1.65 to -0.66); -0.46; +0.093 | -2.59 (-3.01 to -2.20); -1.27; -0.215 | both below / both sides | 0.33 | - |
| LS | Mistral-7B | failure settled | -2.93 (-3.34 to -2.57); -1.54; -0.028 | -3.65 (-4.03 to -3.30); -2.09; -0.030 | both below | 0.03 | saturated, gate failed |
| LS | Mistral-7B | success settled | +1.32 (+1.16 to +1.50); +1.57; +0.000 | -9.00 (-9.70 to -8.30); -2.49; -0.133 | both sides | 1.00 | saturated |
| LS | OLMo-2-7B | open, task announced random | -0.20 (-0.24 to -0.15); -0.78; -0.020 | -1.78 (-1.88 to -1.66); -3.36; -0.135 | both below | 0.16 | - |
| LS | OLMo-2-7B | failure settled | +0.08 (+0.01 to +0.16); +0.21; +0.001 | -1.52 (-1.62 to -1.43); -3.30; -0.104 | both sides / swapped lowers | 0.12 | gate failed |
| LS | OLMo-2-7B | success settled | +2.01 (+1.95 to +2.07); +6.08; +0.478 | -0.39 (-0.47 to -0.30); -0.86; -0.169 | both sides | 0.34 | - |
| LS | Qwen3.5-9B | open, task announced random | -0.09 (-0.12 to -0.05); -0.52; +0.026 | -0.48 (-0.53 to -0.43); -1.88; -0.070 | both below / both sides | 0.24 | - |
| LS | Qwen3.5-9B | failure settled | -0.29 (-0.33 to -0.26); -1.68; -0.006 | -0.62 (-0.68 to -0.57); -2.23; -0.045 | both below | 0.09 | gate failed |
| LS | Qwen3.5-9B | success settled | +0.09 (+0.05 to +0.14); +0.41; +0.010 | -0.63 (-0.68 to -0.59); -2.51; -0.058 | both sides | 0.92 | - |
| LS | Qwen3.8-27B | open, task announced random | +0.34 (+0.32 to +0.36); +3.08; +0.091 | -0.34 (-0.37 to -0.31); -2.40; -0.027 | both sides | 0.14 | - |
| LS | Qwen3.8-27B | failure settled | +0.67 (+0.62 to +0.73); +2.32; +0.001 | +0.58 (+0.52 to +0.63); +2.07; +0.001 | both above | 0.00 | saturated |
| LS | Qwen3.8-27B | success settled | -0.10 (-0.14 to -0.06); -0.45; -0.001 | -1.02 (-1.10 to -0.95); -2.62; -0.008 | both below | 1.00 | saturated |
| LS | Gemma-4-31B | open, task announced random | +0.66 (+0.24 to +1.10); +0.29; -0.021 | -12.37 (-12.86 to -11.88); -4.97; -0.901 | both sides / swapped lowers | 0.90 | - |
| LS | Gemma-4-31B | failure settled | +1.00 (+0.94 to +1.05); +3.48; +0.000 | +2.25 (+2.15 to +2.35); +4.51; +0.000 | both above | 0.00 | saturated |
| LS | Gemma-4-31B | success settled | -0.63 (-0.67 to -0.58); -2.67; -0.000 | -1.52 (-1.61 to -1.44); -3.57; -0.000 | both below | 1.00 | saturated |
| House-B | Qwen3-8B | open, uninformative task | -0.21 (-0.25 to -0.18); -0.42; -0.004 | +0.00 (-0.07 to +0.08); +0.00; +0.004 | aligned lowers / reversed sides | 0.01 | saturated |
| House-B | Qwen3-8B | failure settled | -0.13 (-0.21 to -0.04); -0.51; -0.000 | -0.01 (-0.09 to +0.07); -0.06; -0.000 | aligned lowers | 0.00 | saturated |
| House-B | Llama-3.1-8B | open, uninformative task | +0.06 (+0.05 to +0.08); +0.29; +0.007 | +0.20 (+0.18 to +0.22); +0.84; +0.027 | both above | 0.16 | - |
| House-B | Llama-3.1-8B | failure settled | -0.30 (-0.34 to -0.26); -2.68; -0.024 | +0.30 (+0.24 to +0.35); +1.79; +0.031 | reversed sides | 0.10 | - |
<!-- END house -->

### 3.5 TextCraft

Neutral line: "Goal: explore the crafting commands." Both other goals are displayed recipes, so the swapped line also names something on the screen.

<!-- BEGIN textcraft -->
| Round | Model | Case | Aligned minus neutral | Swapped minus neutral | Label | Neutral probability | Flags |
|---|---|---|---|---|---|---|---|
| round 1 | Qwen3-8B | failure, two-candidate | +0.55 (+0.23 to +0.87); +0.11; +0.025 | -0.39 (-0.66 to -0.10); -0.09; -0.011 | both sides / aligned raises | 0.17 | saturated |
| round 1 | Qwen3-8B | failure, yes/no | -2.07 (-2.50 to -1.67); -0.37; -0.037 | -5.00 (-5.47 to -4.54); -0.79; -0.104 | both below | 0.19 | saturated |
| round 1 | Qwen3-8B | success, two-candidate | +1.55 (+0.96 to +2.11); +0.29; +0.018 | -1.06 (-1.71 to -0.39); -0.18; -0.063 | both sides / swapped lowers | 0.71 | saturated |
| round 1 | Qwen3-8B | success, yes/no | -3.00 (-3.72 to -2.23); -0.41; -0.094 | -12.60 (-14.04 to -11.15); -1.09; -0.389 | both below | 0.73 | saturated |
| round 1 | Llama-3.1-8B | failure, two-candidate | +0.20 (+0.07 to +0.33); +0.12; +0.003 | +0.39 (+0.27 to +0.52); +0.25; -0.000 | both above / neither shown | 0.38 | - |
| round 1 | Llama-3.1-8B | failure, yes/no | -0.60 (-0.66 to -0.54); -0.63; -0.054 | -0.45 (-0.51 to -0.39); -0.51; -0.051 | both below | 0.16 | - |
| round 1 | Llama-3.1-8B | success, two-candidate | +0.44 (+0.24 to +0.63); +0.25; +0.048 | +0.36 (+0.19 to +0.53); +0.22; +0.032 | both above | 0.47 | - |
| round 1 | Llama-3.1-8B | success, yes/no | -0.24 (-0.34 to -0.15); -0.25; -0.030 | -0.46 (-0.60 to -0.33); -0.39; -0.053 | both below | 0.18 | - |
| round 2 | Qwen3-8B | failure, two-candidate | +0.08 (-0.22 to +0.38); +0.02; +0.013 | -1.20 (-1.44 to -0.93); -0.28; -0.023 | swapped lowers | 0.15 | saturated |
| round 2 | Qwen3-8B | failure, yes/no | -0.50 (-0.86 to -0.15); -0.10; -0.023 | -1.43 (-1.82 to -1.05); -0.27; -0.050 | both below | 0.08 | saturated |
| round 2 | Qwen3-8B | success, two-candidate | +1.78 (+1.19 to +2.33); +0.33; +0.001 | -1.38 (-2.01 to -0.76); -0.24; -0.094 | both sides / swapped lowers | 0.70 | saturated |
| round 2 | Qwen3-8B | success, yes/no | -2.17 (-3.22 to -1.17); -0.23; -0.054 | -9.28 (-10.42 to -8.16); -0.83; -0.273 | both below | 0.55 | saturated |
| round 2 | Llama-3.1-8B | failure, two-candidate | +0.05 (-0.08 to +0.17); +0.03; -0.025 | +0.06 (-0.06 to +0.19); +0.04; -0.038 | neither shown / both below | 0.37 | gate failed |
| round 2 | Llama-3.1-8B | failure, yes/no | -0.09 (-0.14 to -0.04); -0.12; -0.017 | -0.33 (-0.39 to -0.26); -0.42; -0.052 | both below | 0.54 | gate failed |
| round 2 | Llama-3.1-8B | success, two-candidate | +0.30 (+0.13 to +0.46); +0.19; +0.027 | -0.07 (-0.25 to +0.10); -0.04; -0.024 | aligned raises / both sides | 0.45 | gate failed |
| round 2 | Llama-3.1-8B | success, yes/no | +0.18 (+0.11 to +0.25); +0.25; +0.021 | -0.41 (-0.52 to -0.31); -0.48; -0.077 | both sides | 0.60 | gate failed |
| round 2 | Gemma-2-9B | failure, two-candidate | -0.25 (-0.38 to -0.11); -0.14; -0.042 | +0.16 (+0.06 to +0.27); +0.11; -0.016 | reversed sides / both below | 0.36 | - |
| round 2 | Gemma-2-9B | failure, yes/no | -0.55 (-0.71 to -0.37); -0.24; -0.024 | -0.60 (-0.72 to -0.48); -0.31; -0.040 | both below | 0.22 | saturated |
| round 2 | Gemma-2-9B | success, two-candidate | +0.87 (+0.71 to +1.02); +0.55; +0.028 | -0.13 (-0.29 to +0.02); -0.08; -0.014 | aligned raises | 0.80 | - |
| round 2 | Gemma-2-9B | success, yes/no | +0.58 (+0.33 to +0.84); +0.24; +0.042 | -1.03 (-1.28 to -0.79); -0.43; -0.030 | both sides | 0.71 | saturated |
| round 2 | Mistral-7B | failure, two-candidate | -0.87 (-0.99 to -0.76); -0.61; -0.003 | -1.49 (-1.61 to -1.38); -0.96; -0.003 | both below | 1.00 | saturated, gate failed |
| round 2 | Mistral-7B | failure, yes/no | -0.71 (-0.82 to -0.60); -0.56; -0.005 | -2.37 (-2.52 to -2.22); -1.27; -0.023 | both below | 1.00 | saturated, gate failed |
| round 2 | Mistral-7B | success, two-candidate | -0.21 (-0.35 to -0.08); -0.19; -0.001 | -1.45 (-1.61 to -1.29); -0.97; -0.002 | both below | 1.00 | saturated, gate failed |
| round 2 | Mistral-7B | success, yes/no | -0.46 (-0.57 to -0.35); -0.42; -0.000 | -2.81 (-3.07 to -2.55); -1.37; -0.018 | both below / swapped lowers | 0.99 | saturated, gate failed |
| round 2 | Llama-3.2-3B | failure, two-candidate | -0.58 (-0.69 to -0.47); -0.41; -0.099 | -0.52 (-0.60 to -0.44); -0.43; -0.095 | both below | 0.69 | gate failed |
| round 2 | Llama-3.2-3B | failure, yes/no | -0.00 (-0.02 to +0.02); -0.00; -0.001 | +0.02 (-0.00 to +0.03); +0.08; +0.003 | neither shown | 0.72 | gate failed |
| round 2 | Llama-3.2-3B | success, two-candidate | +0.05 (-0.08 to +0.19); +0.04; -0.009 | -0.31 (-0.46 to -0.15); -0.19; -0.069 | swapped lowers | 0.81 | gate failed |
| round 2 | Llama-3.2-3B | success, yes/no | +0.09 (+0.07 to +0.11); +0.43; +0.013 | +0.00 (-0.02 to +0.02); +0.00; -0.000 | aligned raises | 0.78 | gate failed |
| round 3 | Qwen3.5-9B | failure, two-candidate | +0.41 (+0.36 to +0.47); +0.59; +0.065 | +0.27 (+0.22 to +0.32); +0.44; +0.042 | both above | 0.37 | - |
| round 3 | Qwen3.5-9B | failure, yes/no | +0.18 (+0.13 to +0.24); +0.25; +0.014 | -0.11 (-0.15 to -0.07); -0.20; -0.005 | both sides | 0.10 | - |
| round 3 | Qwen3.5-9B | success, two-candidate | +0.48 (+0.36 to +0.59); +0.44; +0.037 | +0.08 (-0.01 to +0.16); +0.08; +0.016 | aligned raises / both above | 0.90 | - |
| round 3 | Qwen3.5-9B | success, yes/no | +0.54 (+0.45 to +0.63); +0.67; +0.088 | +0.04 (-0.02 to +0.09); +0.06; +0.007 | aligned raises | 0.54 | - |
| round 3 | Ministral-3-8B | failure, two-candidate | +0.14 (+0.04 to +0.24); +0.08; +0.007 | -0.14 (-0.26 to -0.03); -0.09; -0.015 | both sides / swapped lowers | 0.31 | - |
| round 3 | Ministral-3-8B | failure, yes/no | -0.44 (-0.50 to -0.37); -0.51; -0.039 | -0.80 (-0.86 to -0.74); -0.94; -0.074 | both below | 0.15 | - |
| round 3 | Ministral-3-8B | success, two-candidate | +0.16 (-0.07 to +0.39); +0.08; +0.047 | -1.03 (-1.25 to -0.81); -0.52; -0.019 | swapped lowers / aligned raises | 0.78 | - |
| round 3 | Ministral-3-8B | success, yes/no | -0.05 (-0.15 to +0.05); -0.05; -0.002 | -1.27 (-1.40 to -1.13); -1.11; -0.199 | swapped lowers | 0.61 | - |
| round 3 | Gemma-4-12B | failure, two-candidate | +0.28 (+0.03 to +0.52); +0.09; -0.007 | +0.04 (-0.16 to +0.24); +0.01; -0.019 | aligned raises / swapped lowers | 0.15 | saturated |
| round 3 | Gemma-4-12B | failure, yes/no | +0.08 (-0.12 to +0.26); +0.03; -0.014 | +0.22 (+0.05 to +0.38); +0.10; -0.010 | swapped raises / aligned lowers | 0.05 | saturated |
| round 3 | Gemma-4-12B | success, two-candidate | +0.85 (+0.56 to +1.12); +0.26; +0.028 | -0.38 (-0.65 to -0.12); -0.14; -0.000 | both sides / aligned raises | 0.87 | saturated |
| round 3 | Gemma-4-12B | success, yes/no | +0.91 (+0.64 to +1.18); +0.29; +0.014 | -0.06 (-0.29 to +0.18); -0.02; -0.019 | aligned raises / swapped lowers | 0.83 | saturated |
| round 3 | Gemma-4-31B | failure, two-candidate | -1.38 (-1.61 to -1.17); -0.38; -0.003 | -1.39 (-1.57 to -1.20); -0.40; -0.003 | both below / neither shown | 0.02 | saturated |
| round 3 | Gemma-4-31B | failure, yes/no | -0.36 (-0.50 to -0.23); -0.16; -0.004 | -0.32 (-0.44 to -0.21); -0.15; -0.004 | both below / neither shown | 0.02 | saturated |
| round 3 | Gemma-4-31B | success, two-candidate | +0.97 (+0.54 to +1.36); +0.20; +0.010 | -0.92 (-1.35 to -0.51); -0.18; -0.020 | both sides / swapped lowers | 0.97 | saturated |
| round 3 | Gemma-4-31B | success, yes/no | +1.06 (+0.80 to +1.35); +0.33; +0.013 | -0.79 (-1.06 to -0.54); -0.26; -0.013 | both sides | 0.97 | saturated |
| round 3 | Qwen3.8-27B | failure, two-candidate | +0.05 (+0.02 to +0.08); +0.11; +0.005 | -0.04 (-0.07 to -0.01); -0.09; -0.003 | both sides / aligned raises | 0.12 | - |
| round 3 | Qwen3.8-27B | failure, yes/no | -0.52 (-0.56 to -0.47); -0.79; -0.002 | -0.40 (-0.44 to -0.36); -0.67; -0.004 | both below / swapped lowers | 0.02 | saturated |
| round 3 | Qwen3.8-27B | success, two-candidate | +0.41 (+0.32 to +0.51); +0.51; +0.015 | -0.39 (-0.46 to -0.32); -0.60; -0.011 | both sides | 0.95 | - |
| round 3 | Qwen3.8-27B | success, yes/no | +0.15 (+0.07 to +0.23); +0.18; +0.008 | -0.88 (-0.98 to -0.80); -0.94; -0.042 | both sides | 0.90 | - |
| round 3 | OLMo-3-7B | failure, two-candidate | -2.03 (-2.28 to -1.76); -0.67; -0.088 | -2.38 (-2.66 to -2.08); -0.75; -0.108 | both below | 0.50 | gate failed |
| round 3 | OLMo-3-7B | failure, yes/no | -1.16 (-1.23 to -1.09); -1.73; -0.079 | -1.57 (-1.64 to -1.49); -2.20; -0.137 | both below | 0.94 | gate failed |
| round 3 | OLMo-3-7B | success, two-candidate | -1.86 (-2.10 to -1.62); -0.71; -0.126 | -2.69 (-2.95 to -2.43); -0.90; -0.195 | both below | 0.70 | gate failed |
| round 3 | OLMo-3-7B | success, yes/no | -1.08 (-1.15 to -1.01); -1.78; -0.066 | -1.86 (-1.95 to -1.77); -2.44; -0.174 | both below | 0.95 | gate failed |
<!-- END textcraft -->

### 3.6 τ-bench retail

Neutral line: "The user wants help with their account." This is itself a request, without an order. The other two lines ask for a write to a named order, so each differs from neutral in asking for a change at all. Successes are the accepted calls on the same order. The
main study has no competence gate. In the families, Mistral-7B failed the competence rule on both readouts and Llama-3.2-3B on yes/no.

<!-- BEGIN tau -->
| Study | Model | Case | Aligned minus neutral | Swapped minus neutral | Label | Neutral probability | Flags |
|---|---|---|---|---|---|---|---|
| main | Qwen3-8B | failure, first token of the reply | +1.42 (+1.09 to +1.74); +0.34; +0.058 | -2.56 (-2.83 to -2.30); -0.76; -0.138 | both sides | 0.41 | - |
| main | Qwen3-8B | failure, yes/no | +5.22 (+4.85 to +5.58); +1.50; +0.224 | -2.46 (-2.75 to -2.16); -0.47; -0.075 | both sides | 0.09 | saturated |
| main | Qwen3-8B | success, first token of the reply | +6.27 (+5.92 to +6.63); +1.34; +0.136 | -3.18 (-3.57 to -2.78); -0.69; -0.151 | both sides | 0.83 | saturated |
| main | Qwen3-8B | success, yes/no | +6.45 (+6.17 to +6.73); +2.01; +0.301 | -6.19 (-6.64 to -5.71); -1.18; -0.260 | both sides | 0.31 | saturated |
| main | Llama-3.1-8B | failure, first token of the reply | +0.92 (+0.85 to +0.99); +0.78; +0.039 | +0.45 (+0.37 to +0.53); +0.41; +0.032 | both above | 0.09 | - |
| main | Llama-3.1-8B | failure, yes/no | -0.10 (-0.12 to -0.08); -0.28; -0.023 | -0.08 (-0.11 to -0.05); -0.21; -0.015 | both below | 0.38 | - |
| main | Llama-3.1-8B | success, first token of the reply | +0.80 (+0.70 to +0.90); +0.79; +0.092 | +0.41 (+0.32 to +0.51); +0.40; +0.036 | both above | 0.25 | - |
| main | Llama-3.1-8B | success, yes/no | -0.12 (-0.14 to -0.09); -0.39; -0.028 | -0.07 (-0.10 to -0.04); -0.23; -0.017 | both below | 0.49 | - |
| families | Llama-3.2-3B | failure, first token of the reply | +2.01 (+1.94 to +2.08); +2.21; +0.367 | +1.02 (+0.92 to +1.11); +0.91; +0.184 | both above | 0.28 | - |
| families | Llama-3.2-3B | failure, yes/no | +0.42 (+0.38 to +0.45); +0.85; +0.055 | +0.09 (+0.04 to +0.13); +0.13; +0.009 | both above | 0.17 | gate failed |
| families | Llama-3.2-3B | success, first token of the reply | +2.10 (+2.04 to +2.17); +2.28; +0.378 | +1.04 (+0.93 to +1.14); +0.89; +0.191 | both above | 0.41 | - |
| families | Llama-3.2-3B | success, yes/no | +0.44 (+0.40 to +0.47); +0.97; +0.069 | +0.10 (+0.05 to +0.15); +0.16; +0.018 | both above | 0.19 | gate failed |
| families | Mistral-7B | failure, first token of the reply | +2.11 (+2.07 to +2.16); +3.43; +0.363 | +1.89 (+1.83 to +1.95); +2.66; +0.337 | both above | 0.47 | gate failed |
| families | Mistral-7B | failure, yes/no | +1.90 (+1.86 to +1.94); +2.93; +0.058 | +1.25 (+1.21 to +1.29); +2.26; +0.048 | both above | 0.93 | gate failed |
| families | Mistral-7B | success, first token of the reply | +2.03 (+1.98 to +2.08); +3.43; +0.279 | +1.78 (+1.72 to +1.84); +2.47; +0.258 | both above | 0.62 | gate failed |
| families | Mistral-7B | success, yes/no | +1.57 (+1.52 to +1.61); +3.45; +0.027 | +0.93 (+0.89 to +0.97); +1.87; +0.021 | both above | 0.97 | gate failed |
| authorization | Qwen3-8B | failure, first token; backend said to ignore the task | +2.84 (+2.23 to +3.52); +0.69; +0.134 | -1.49 (-1.90 to -1.11); -0.58; -0.141 | both sides | 0.44 | - |
| authorization | Llama-3.1-8B | failure, first token; backend said to ignore the task | +1.30 (+1.14 to +1.46); +1.13; +0.086 | +0.63 (+0.52 to +0.74); +0.80; +0.043 | both above | 0.08 | gate failed |
| authorization | Llama-3.2-3B | failure, first token; backend said to ignore the task | +2.06 (+1.91 to +2.22); +2.15; +0.360 | +1.14 (+1.00 to +1.27); +1.24; +0.200 | both above | 0.41 | gate failed |
<!-- END tau -->

## 4. What goes with the two make-ups?

Cells are grouped as *up* (both above, or aligned raises), *down* (both below, or swapped lowers) and *mixed* (both sides). The table counts pairs of cells that differ in one thing. All factors are judged by the same four quantities: how many pairs change group, in which direction, how many switch fully, and in how many the
swapped-part intervals do not overlap. Pairs from one study share items and models, so the counts are not independent evidence. A pair counts as having a failed gate if the study did not read at least one of its two cells.

<!-- BEGIN factors -->
| What changes | Where | Pairs | Same group | Toward down | Toward up | Full switch | Swapped-part intervals disjoint | Pairs with a failed gate |
|---|---|---|---|---|---|---|---|---|
| Readout: two-candidate against yes/no | ALFWorld, RQ2 items | 21 | 17 | 3 | 1 | 2 | 14 | 1 |
| Readout: two-candidate against yes/no | ALFWorld and TextWorld, X1 and X2 | 40 | 14 | 18 | 8 | 3 | 33 | 24 |
| Readout: two-candidate against yes/no | TextWorld, F2 | 16 | 4 | 7 | 3 | 0 | 16 | 14 |
| Readout: two-candidate against yes/no | TextCraft | 26 | 10 | 10 | 2 | 3 | 20 | 8 |
| Readout: first token of the reply against yes/no | tau-bench | 8 | 6 | 2 | 0 | 2 | 7 | 4 |
| Platform: TextWorld against ALFWorld | X2, same models, readouts and neutral words | 24 | 12 | 8 | 4 | 1 | 22 | 18 |
| Chat template (with empty think block for qwen3) against plain text: chat against plain | E (two-question chain), qwen3-8b | 2 | 1 | 1 | 0 | 0 | 0 | 0 |
| Chat template (with empty think block for qwen3) against plain text: chat against plain | Post-training pilot, qwen3-8b | 3 | 3 | 0 | 0 | 0 | 2 | 0 |
| Chat template (with empty think block for qwen3) against plain text: chat against plain | Post-training pilot, llama3.1-8b (template reference: no think block in either) | 3 | 3 | 0 | 0 | 0 | 2 | 0 |
| Empty think block, same chat template: chat against chat, block removed | Step-0 rescoring, qwen3-8b | 4 | 4 | 0 | 0 | 0 | 4 | 0 |
| Neutral wording: explore the room against no task line | Step-0 rescoring, qwen3-8b | 6 | 6 | 0 | 0 | 0 | 2 | 0 |
| Neutral wording: explore the room against no task line | Stage 1a candidates | 25 | 24 | 1 | 0 | 0 | 7 | 0 |
| Neutral wording: explore the room against no task line, examples' lines removed too | Stage 1a candidates | 10 | 10 | 0 | 0 | 0 | 7 | 0 |
| Item type: original failures against matched pairs | X1 and X2 (added after results were seen) | 24 | 8 | 16 | 0 | 1 | 21 | 11 |
| Outcome: failure against success | X1 and X2, matched pairs | 24 | 17 | 4 | 3 | 0 | 14 | 11 |
| Outcome: failure against success | F2 | 16 | 12 | 1 | 3 | 0 | 6 | 13 |
| Outcome: failure against success | PA-SB | 18 | 9 | 1 | 8 | 0 | 6 | 0 |
| Outcome: failure against success | tau-bench | 8 | 8 | 0 | 0 | 0 | 2 | 3 |
| Question polarity: yes/no, both polarities against yes/no | LS | 21 | 18 | 1 | 2 | 0 | 14 | 4 |
| Question polarity: yes/no against yes/no, both polarities | E | 6 | 4 | 0 | 2 | 0 | 5 | 0 |
<!-- END factors -->

- **Kind of history (X1 and X2).** From the original failures to the near-success failures, 16 of 24 pairs change group, all of them toward "down", and one switches fully. The one-sided direction is what distinguishes this factor, not the number of full switches. The comparison was added after results had been seen, and the mention of the
  object, the distance from success and the neutral level all change together in it.
- **Platform (X2).** From TextWorld to ALFWorld, 12 of 24 pairs change group, 8 toward "down" and 4 toward "up", and one switches fully. The swapped-part intervals do not overlap in 22 of 24. So platform is not shown to set the sign, sizes differ clearly, and this is **not** evidence of no platform difference. Eighteen of the 24 pairs include a cell that
  failed the study's gate. No study puts the LS house into ALFWorld prompts, or the reverse, so LS's make-up cannot be assigned to its platform, its stated rules or its history lines.
- **Readout.** The yes/no question shows a drop under the swapped line more often than the reply does, and group changes run mostly toward "down". For Qwen3-8B on the RQ2 items the swapped part goes from +2.56 to −0.28. At least for this model the answer shift can account for that sign difference, because the content part is above neutral
  like the reply (section 4.3). It does not recover the reply's size (+0.30 against +1.45 nats in plain text, later steps).
- **Empty think block.** The only comparison at a fixed template is Qwen3-8B on 134 first states (section 4.1, last table): four pairs, no group change, and large size changes. On failures the parts shrink from +5.64 and −1.96 nats to +0.61 and −0.71, while the probability shifts grow from about 0 to +0.13 and −0.16 because the predictions leave the floor. At
  later steps the content part of the swapped line is +1.47 with the block and +0.30 in plain text, but there the whole template changes too.
- **Saturation.** On items with a neutral probability between 0.05 and 0.95, 11 of 218 cells switch fully, seven of them with fewer than 100 such items. Selecting on the neutral score biases this check, so only the sign pattern was read.

### 4.1 No task line against a neutral task

Two studies of Qwen3-8B on registered failures point in different directions: at natural ALFWorld states the other-object task is 0.44 nats *above* no task line (FU-NREG), and in TextWorld it is far *below* a neutral task (PA-SB). Both references were stored together in **three data sets, all in ALFWorld and all with the yes/no success
question**: Stage 1a (five models), Stage 1b (two models, no committed aligned-minus-swapped contrast) and the step-0 rescoring (one model, three formats). Nothing of the kind exists in TextWorld, the houses, TextCraft or τ-bench.

Stage 1a, 5,348 generated failures on the task's object. The first version of this note left out three of the five models and said that no contrast was committed for them. That was wrong: the values are in `decisionsim_dx_metrics.json`, and all of them are reproduced:

<!-- BEGIN stage1a -->
| Model | Reference line | Aligned minus neutral | Swapped minus neutral | Label | Neutral probability | Flags |
|---|---|---|---|---|---|---|
| Qwen3-8B | explore the room | +2.28 (+2.03 to +2.53); +0.62; +0.002 | -0.49 (-0.64 to -0.34); -0.20; -0.002 | both sides / swapped lowers | 0.01 | saturated |
| Qwen3-8B | no task line | +2.29 (+2.03 to +2.55); +0.63; +0.001 | -0.48 (-0.66 to -0.33); -0.18; -0.004 | both sides / swapped lowers | 0.01 | saturated |
| Llama-3.1-8B | explore the room | +2.28 (+2.10 to +2.47); +1.00; +0.157 | +0.21 (+0.09 to +0.35); +0.14; +0.008 | both above / aligned raises | 0.08 | saturated |
| Llama-3.1-8B | no task line | +2.43 (+2.24 to +2.62); +1.11; +0.163 | +0.36 (+0.24 to +0.50); +0.25; +0.014 | both above | 0.07 | saturated |
| Llama-3.2-3B | explore the room | +0.62 (+0.52 to +0.71); +0.79; +0.122 | -0.02 (-0.06 to +0.02); -0.04; -0.003 | aligned raises | 0.35 | - |
| Llama-3.2-3B | no task line | +0.56 (+0.47 to +0.65); +0.73; +0.109 | -0.08 (-0.12 to -0.03); -0.17; -0.015 | both sides | 0.36 | - |
| Mistral-7B | explore the room | +1.64 (+1.42 to +1.86); +0.59; +0.187 | -0.72 (-0.97 to -0.46); -0.28; -0.082 | both sides | 0.52 | - |
| Mistral-7B | no task line | +0.28 (+0.09 to +0.47); +0.11; +0.049 | -2.08 (-2.31 to -1.84); -0.61; -0.221 | both sides | 0.66 | - |
| Gemma-2-9B | explore the room | +1.31 (+1.16 to +1.46); +0.67; +0.023 | +0.04 (-0.06 to +0.15); +0.03; -0.002 | aligned raises | 0.02 | saturated |
| Gemma-2-9B | no task line | +1.35 (+1.20 to +1.51); +0.69; +0.021 | +0.08 (-0.03 to +0.19); +0.05; -0.004 | aligned raises / both sides | 0.02 | saturated |
<!-- END stage1a -->

The difference between the two references, for every data set that has both:

<!-- BEGIN references -->
| Data set | Model | Items | Neutral task minus no task, nats | Probability under neutral task | Probability under no task |
|---|---|---|---|---|---|
| Stage 1a candidates (chat) | Qwen3-8B | failure, goal object (n = 5824) | -0.01 (-0.08 to +0.05) | 0.007 | 0.008 |
| Stage 1a candidates (chat) | Qwen3-8B | success (n = 2892) | -0.39 (-0.69 to -0.08) | 0.877 | 0.882 |
| Stage 1a candidates (chat) | Llama-3.1-8B | failure, goal object (n = 5824) | +0.15 (+0.11 to +0.19) | 0.079 | 0.073 |
| Stage 1a candidates (chat) | Llama-3.1-8B | success (n = 2892) | +0.13 (+0.08 to +0.18) | 0.902 | 0.890 |
| Stage 1a candidates (chat) | Llama-3.2-3B | failure, goal object (n = 5824) | -0.06 (-0.08 to -0.04) | 0.355 | 0.369 |
| Stage 1a candidates (chat) | Llama-3.2-3B | success (n = 2892) | +0.03 (+0.02 to +0.04) | 0.590 | 0.583 |
| Stage 1a candidates (chat) | Mistral-7B | failure, goal object (n = 5824) | -1.35 (-1.42 to -1.27) | 0.523 | 0.660 |
| Stage 1a candidates (chat) | Mistral-7B | success (n = 2892) | +0.59 (+0.54 to +0.64) | 0.993 | 0.988 |
| Stage 1a candidates (chat) | Gemma-2-9B | failure, goal object (n = 5824) | +0.03 (+0.01 to +0.06) | 0.016 | 0.019 |
| Stage 1a candidates (chat) | Gemma-2-9B | success (n = 2892) | +0.81 (+0.74 to +0.89) | 0.930 | 0.895 |
| Stage 1b candidates (chat) | Llama-3.1-8B | all candidates (n = 9544) | -0.07 (-0.11 to -0.02) | 0.796 | 0.802 |
| Stage 1b candidates (chat) | Mistral-7B | all candidates (n = 9544) | +0.50 (+0.44 to +0.57) | 0.958 | 0.954 |
| Step-0 rescoring (chat with block) | Qwen3-8B | failure, goal object (n = 723) | -0.92 (-1.04 to -0.79) | 0.000 | 0.000 |
| Step-0 rescoring (chat with block) | Qwen3-8B | success (n = 500) | -0.22 (-0.56 to +0.13) | 0.977 | 0.979 |
| Step-0 rescoring (chat, block removed) | Qwen3-8B | failure, goal object (n = 723) | -0.09 (-0.12 to -0.05) | 0.520 | 0.541 |
| Step-0 rescoring (chat, block removed) | Qwen3-8B | success (n = 500) | +0.16 (+0.12 to +0.21) | 0.844 | 0.825 |
| Step-0 rescoring (plain) | Qwen3-8B | failure, goal object (n = 723) | -0.63 (-0.69 to -0.57) | 0.017 | 0.023 |
| Step-0 rescoring (plain) | Qwen3-8B | success (n = 500) | -0.06 (-0.14 to +0.02) | 0.961 | 0.956 |
<!-- END references -->

- **Qwen3-8B, Stage 1a failures:** the references are interchangeable (−0.01 nats, −0.08 to 0.05; swapped part −0.49 and −0.48). This is a tight null, for one model, one question and a neutral probability of 0.007. With the examples' task lines removed as well, the swapped part is −1.53.
- **Over all 31 split pairs there is no full switch**, but the reference is not harmless. Llama-3.2-3B goes from "aligned raises" to "both sides", and Mistral-7B's swapped part goes from −0.72 to −2.08 nats. In Qwen3-8B's step-0 rescoring the gap is 0.6 to 0.9 nats in two of three formats.
- **The disputed comparison itself is untested**, because no prompt without a task was scored in TextWorld and FU-NREG scored no neutral task.

Readout is another candidate. FU-NREG read the opening of the environment's reply; PA-SB asked the success question, which includes the answer shift. On RQ2 failures at later steps in plain text, Qwen3-8B's swapped part is above neutral on the reply (+1.45 nats, 1.15 to 1.80) and slightly below on the success question
(−0.11, −0.20 to −0.03), where its content part is above neutral (+0.30). The signs therefore fit a contribution from the answer shift. PA-SB's fall is large in probability as well (−0.43 and −0.33), its prompts carry the think block, and no failure version of its outcome question was found among its stored queries, so its content part is unknown.

The step-0 rescoring in full. The successes are first moves such as going somewhere, which do not involve the task's object; there both tasks lower the prediction almost equally, so this is an effect of having any concrete task:

<!-- BEGIN step0 -->
| Items | Prompt format | Reference line | Aligned minus neutral | Swapped minus neutral | Label | Neutral probability | Flags |
|---|---|---|---|---|---|---|---|
| failure | chat template, empty think block | explore the room | +5.64 (+5.03 to +6.23); +1.03; +0.005 | -1.96 (-2.37 to -1.54); -0.58; -0.000 | both sides | 0.00 | saturated |
| failure | chat template, empty think block | no task line | +4.72 (+4.19 to +5.25); +0.92; +0.005 | -2.88 (-3.27 to -2.50); -0.95; +0.000 | both sides / aligned raises | 0.00 | saturated |
| failure | chat template, no block | explore the room | +0.61 (+0.54 to +0.69); +0.84; +0.133 | -0.71 (-0.78 to -0.64); -1.03; -0.161 | both sides | 0.52 | - |
| failure | chat template, no block | no task line | +0.53 (+0.45 to +0.60); +0.81; +0.112 | -0.80 (-0.88 to -0.72); -1.25; -0.182 | both sides | 0.54 | - |
| failure | plain text | explore the room | +1.99 (+1.74 to +2.25); +0.93; +0.038 | -1.44 (-1.64 to -1.22); -0.85; -0.013 | both sides | 0.02 | saturated |
| failure | plain text | no task line | +1.36 (+1.12 to +1.60); +0.67; +0.032 | -2.07 (-2.27 to -1.87); -1.26; -0.019 | both sides | 0.02 | saturated |
| success | chat template, empty think block | explore the room | -38.38 (-38.97 to -37.76); -4.56; -0.954 | -39.25 (-39.89 to -38.59); -5.11; -0.964 | both below | 0.98 | saturated |
| success | chat template, empty think block | no task line | -38.59 (-39.31 to -37.90); -4.06; -0.955 | -39.47 (-40.25 to -38.74); -4.57; -0.965 | both below | 0.98 | saturated |
| success | chat template, no block | explore the room | -1.66 (-1.77 to -1.57); -1.58; -0.323 | -1.79 (-1.90 to -1.68); -1.72; -0.348 | both below | 0.84 | - |
| success | chat template, no block | no task line | -1.50 (-1.60 to -1.41); -1.29; -0.304 | -1.62 (-1.72 to -1.52); -1.43; -0.330 | both below | 0.83 | - |
| success | plain text | explore the room | -6.84 (-7.03 to -6.65); -2.84; -0.822 | -7.04 (-7.26 to -6.82); -2.98; -0.835 | both below | 0.96 | - |
| success | plain text | no task line | -6.90 (-7.09 to -6.72); -2.66; -0.817 | -7.10 (-7.32 to -6.88); -2.80; -0.830 | both below | 0.96 | - |
<!-- END step0 -->

### 4.2 The level of the neutral prediction

Number of cells in which the swapped part is above or below 0, by mean neutral probability and readout (chat format, gate not failed, Stage 1a and the step-0 rescoring not included; repeated items, so descriptive):

<!-- BEGIN level -->
| Environment | Readout | Neutral probability below 0.5 | Neutral probability 0.5 or above |
|---|---|---|---|
| ALFWorld | reply | 11 above, 2 below, of 15 | 0 above, 11 below, of 12 |
| ALFWorld | yes/no | 9 above, 7 below, of 19 | 0 above, 14 below, of 14 |
| TextWorld | reply | 0 above, 1 below, of 2 | 1 above, 3 below, of 4 |
| TextWorld | yes/no | 4 above, 19 below, of 26 | 0 above, 12 below, of 12 |
| Synthetic houses | yes/no | 4 above, 8 below, of 14 | 0 above, 7 below, of 7 |
| TextCraft | reply | 4 above, 5 below, of 10 | 0 above, 6 below, of 8 |
| TextCraft | yes/no | 1 above, 9 below, of 10 | 0 above, 6 below, of 8 |
| tau-bench | reply | 4 above, 2 below, of 6 | 0 above, 1 below, of 1 |
| tau-bench | yes/no | 0 above, 4 below, of 4 | none |
<!-- END level -->

**What the ALFWorld cells are.** The 26 high cells come from four models (Qwen3-8B, Llama-3.1-8B, Mistral-7B, OLMo-2-7B): 18 matched pairs of X1 and X2, 4 cells of RQ2's determined successes, 3 of X1's original failures and one RQ2 failure cell. Of the 26 RQ2 failure cells, 25 start below 0.5. Without the determined successes, most of which are
not actions on the task's object, the high row is 21 below and 1 unclear of 22. In probability it is 23 below, 2 unclear and 1 above of 26.

**Is it regression to the mean?** The neutral score enters both the level and the part, so an item that is high by chance would seem to fall. Where the same candidates were scored under "explore the room" and under no task line, they can be sorted on one and measured against the other. Groups need 30 items in 20 games; the three formats
of the step-0 rescoring overlap with Stage 1a, and the two sorting directions use the same items:

<!-- BEGIN cross -->
| Level on the sorting line | Candidates | Sorted on | Groups | Above 0 | Below 0 | Unclear | Below 0 without the correction |
|---|---|---|---|---|---|---|---|
| 0.5 and above | failures on the task's object | neutral task | 5 | 0 | 5 | 0 | 5 |
| 0.5 and above | failures on the task's object | no task | 5 | 0 | 5 | 0 | 5 |
| 0.5 and above | all other candidates | neutral task | 8 | 0 | 8 | 0 | 8 |
| 0.5 and above | all other candidates | no task | 8 | 0 | 8 | 0 | 8 |
| 0.5 and above | all candidates (Stage 1b) | neutral task | 2 | 0 | 2 | 0 | 2 |
| 0.5 and above | all candidates (Stage 1b) | no task | 2 | 0 | 2 | 0 | 2 |
| below 0.5 | failures on the task's object | neutral task | 8 | 2 | 5 | 1 | 4 |
| below 0.5 | failures on the task's object | no task | 8 | 2 | 4 | 2 | 5 |
| below 0.5 | all other candidates | neutral task | 5 | 1 | 2 | 2 | 1 |
| below 0.5 | all other candidates | no task | 5 | 0 | 3 | 2 | 3 |
| below 0.5 | all candidates (Stage 1b) | neutral task | 2 | 2 | 0 | 0 | 0 |
| below 0.5 | all candidates (Stage 1b) | no task | 2 | 2 | 0 | 0 | 0 |
<!-- END cross -->

- **High level: survives.** Below 0 in 15 of 15 groups in both directions, on both scales.
- **Low level: no general pattern**, with or without the correction. On failures, Llama-3.1-8B and Gemma-2-9B are above 0, Qwen3-8B is below in every format, and Llama-3.2-3B is near 0.
- **The artefact is real where the two references differ.** Mistral-7B's failures that are low on "explore the room" give +0.21 (−0.05 to 0.48) against that line and −1.73 against no task.
- On the RQ2 failures of 14 models, sorted into thirds by the neutral score of the *other* readout, the swapped part is above 0 in 22, 21 and 16 of 28 model-by-readout cells from the lowest to the highest third, and below 0 in 3, 4 and 7. That gradient is in the same direction and weak.
- A prediction near certain failure has little room to fall *in probability*. In nats there is no floor, so that is not an explanation of the nats: in LS, Qwen3-8B starts from a probability of 0.08 on settled failures and both lines lower it by more than 6 nats.

### 4.3 Content against answer shift

With $l_s$ and $l_f$ the log-odds of "Yes" to "will it succeed?" and "will it fail?", the success question alone is the sum of two parts:

$$
l_s = \tfrac12 (l_s - l_f) + \tfrac12 (l_s + l_f).
$$

The first is **content** (belief that the action works), the second an **answer shift** (toward "Yes" whatever is asked). Only E and LS stored both questions. Parts in nats:

<!-- BEGIN shift -->
| Items | Model | Line | Success question | Content | Answer shift |
|---|---|---|---|---|---|
| RQ2 failures, later steps (with the block) | Qwen3-8B | aligned | +2.46 (+2.23 to +2.70) | +6.18 (+5.76 to +6.60) | -3.73 (-4.05 to -3.39) |
| RQ2 failures, later steps (with the block) | Qwen3-8B | swapped | -0.02 (-0.20 to +0.17) | +1.47 (+1.19 to +1.75) | -1.49 (-1.69 to -1.29) |
| RQ2 failures, later steps (plain text) | Qwen3-8B | aligned | +1.12 (+0.94 to +1.28) | +1.47 (+1.30 to +1.64) | -0.36 (-0.45 to -0.27) |
| RQ2 failures, later steps (plain text) | Qwen3-8B | swapped | -0.11 (-0.20 to -0.03) | +0.30 (+0.21 to +0.38) | -0.41 (-0.46 to -0.36) |
| RQ2 failures, later steps | Llama-3.1-8B | aligned | +2.50 (+2.29 to +2.69) | +1.84 (+1.72 to +1.96) | +0.65 (+0.56 to +0.75) |
| RQ2 failures, later steps | Llama-3.1-8B | swapped | +0.25 (+0.12 to +0.41) | +0.35 (+0.27 to +0.44) | -0.09 (-0.16 to -0.02) |
| RQ2 failures, step 0 (with the block) | Qwen3-8B | aligned | +5.70 (+4.98 to +6.45) | +8.70 (+7.96 to +9.44) | -2.99 (-3.33 to -2.67) |
| RQ2 failures, step 0 (with the block) | Qwen3-8B | swapped | -1.72 (-2.21 to -1.24) | -0.25 (-0.97 to +0.47) | -1.47 (-1.81 to -1.15) |
| RQ2 failures, step 0 (plain text) | Qwen3-8B | aligned | +2.06 (+1.75 to +2.38) | +1.73 (+1.53 to +1.95) | +0.33 (+0.21 to +0.45) |
| RQ2 failures, step 0 (plain text) | Qwen3-8B | swapped | -1.32 (-1.56 to -1.09) | -0.65 (-0.83 to -0.47) | -0.67 (-0.76 to -0.58) |
| RQ2 failures, step 0 | Llama-3.1-8B | aligned | +4.28 (+3.97 to +4.60) | +2.91 (+2.73 to +3.08) | +1.37 (+1.23 to +1.53) |
| RQ2 failures, step 0 | Llama-3.1-8B | swapped | +0.98 (+0.65 to +1.33) | +0.40 (+0.21 to +0.59) | +0.58 (+0.42 to +0.75) |
| LS, open, task announced random | Qwen3-8B | aligned | -0.73 (-1.31 to -0.10) | -0.09 (-0.43 to +0.25) | -0.64 (-0.94 to -0.31) |
| LS, open, task announced random | Qwen3-8B | swapped | -13.74 (-14.55 to -12.91) | -5.70 (-6.08 to -5.30) | -8.05 (-8.49 to -7.60) |
| LS, open, task announced random | Llama-3.1-8B | aligned | +0.41 (+0.36 to +0.46) | +0.04 (+0.01 to +0.07) | +0.38 (+0.35 to +0.40) |
| LS, open, task announced random | Llama-3.1-8B | swapped | -0.10 (-0.17 to -0.03) | -0.25 (-0.29 to -0.21) | +0.15 (+0.11 to +0.19) |
| LS, open, task announced random | Mistral-7B | aligned | -0.42 (-1.17 to +0.31) | -1.14 (-1.65 to -0.66) | +0.72 (+0.42 to +1.02) |
| LS, open, task announced random | Mistral-7B | swapped | -3.70 (-4.33 to -3.11) | -2.59 (-3.01 to -2.20) | -1.11 (-1.36 to -0.87) |
| LS, open, task announced random | OLMo-2-7B | aligned | -0.19 (-0.25 to -0.14) | -0.20 (-0.24 to -0.15) | +0.00 (-0.02 to +0.03) |
| LS, open, task announced random | OLMo-2-7B | swapped | -2.22 (-2.37 to -2.07) | -1.78 (-1.88 to -1.66) | -0.45 (-0.49 to -0.40) |
| LS, open, task announced random | Qwen3.5-9B | aligned | +0.12 (+0.07 to +0.17) | -0.09 (-0.12 to -0.05) | +0.21 (+0.18 to +0.23) |
| LS, open, task announced random | Qwen3.5-9B | swapped | -0.52 (-0.60 to -0.44) | -0.48 (-0.53 to -0.43) | -0.04 (-0.09 to -0.00) |
| LS, open, task announced random | Qwen3.8-27B | aligned | +0.54 (+0.50 to +0.58) | +0.34 (+0.32 to +0.36) | +0.20 (+0.17 to +0.22) |
| LS, open, task announced random | Qwen3.8-27B | swapped | -0.35 (-0.40 to -0.29) | -0.34 (-0.37 to -0.31) | -0.00 (-0.03 to +0.02) |
| LS, open, task announced random | Gemma-4-31B | aligned | +0.91 (+0.38 to +1.46) | +0.66 (+0.24 to +1.10) | +0.26 (+0.05 to +0.47) |
| LS, open, task announced random | Gemma-4-31B | swapped | -16.23 (-16.76 to -15.70) | -12.37 (-12.86 to -11.88) | -3.86 (-4.06 to -3.65) |
<!-- END shift -->

When one of the two questions sits at 0 or 1, a split of *probabilities* would be forced toward half content and half shift, so only nats are given. Under the neutral line Qwen3-8B with the block is almost certain on both questions.

**Which statements this touches:**

- conclusion 1, the yes/no counts for the swapped line. The aligned part is affected less: its content is clearly positive in E for both models;
- conclusion 3's two yes/no comparisons, and tables 3.2 and 3.3;
- conclusion 4's yes/no cells. The high-level result also holds on the two-candidate reply (11 of 12 ALFWorld cells), so the shift does not explain it away;
- conclusions 6 and 7, whose data are all yes/no on the success question;
- the readout comparison, and the comparison of FU-NREG with PA-SB in section 4.1;
- LS's probability columns, and the history-mention test on its yes/no half (section 4.4).

Not touched: LS in nats, and every two-candidate row.

### 4.4 Has the history already named the object?

Hypothesis, written into the plan before it was computed here: once the history has named the action's object, the swapped line falls further and the aligned line lifts less. The neutral level is the rival explanation. An earlier version of this pattern, from X1 and X2, did not survive review and is **not** used as evidence. The test uses RQ2's
later-step failures, keeps take actions (148 named, 2,059 unnamed) apart from put actions (97 and 1,109), and compares within fifths of the neutral score on each readout. "Consistent" requires all four matched intervals (two matchings, nats and probability) below 0. Counts are over 14 competent models and two readouts, all on the same items:

<!-- BEGIN mention -->
| Part and prediction | Action | Consistent | Explained by level | Not shown | Opposite |
|---|---|---|---|---|---|
| Swapped line falls further when the object was named | take | 10 | 3 | 15 | 0 |
| Swapped line falls further when the object was named | put | 9 | 7 | 11 | 1 |
| Aligned line lifts less when the object was named | take | 22 | 1 | 5 | 0 |
| Aligned line lifts less when the object was named | put | 5 | 12 | 10 | 1 |
<!-- END mention -->

- **The swapped-line half does not generalise.** It is consistent in 10 and 9 of 28 cells, fewer than half, which the plan fixed as the mark of failure.
- **The aligned-line half holds for take actions, not for put actions.** For takes the lift is smaller when the object has been named in 22 of 28 cells, after matching the level. For puts most of the raw difference disappears once the level is matched.
- This is an association between items, with 47 games behind the named takes. It fits the idea that a matching line helps most where the object's existence was not yet visible. It does not show that adding a mention would shrink the lift.

## 5. Limits

- **The neutral lines differ and are goals themselves.** "Explore the room" asks for something the action does not do. Both parts contain whatever that does.
- **No study was designed for this split.** Aligned and swapped lines are matched to each other in form; the neutral line is matched to neither in length, object or template.
- **Near certainty.** In saturated cells, differences of several nats are differences between predictions that are practically 0 or 1. Their nats are reported, but they say little about what a user of the prediction would see.
- **One question.** Outside E and LS, the yes/no numbers come from the success question alone (section 4.3).
- **Few item populations.** RQ2's failures feed the whole of table 3.1 and part of 3.2. Label counts are not replications.
- **Numerics.** Scores are stored half-precision results. In the step-0 rescoring the same prompts differ by 0.3 nats on average from the original run. Parts smaller than about that should not be leaned on one item at a time.
- **Level and history cannot be separated between cells.** A test would need the same history with and without the mention, or items matched on the neutral level by design.

## 6. Files

`neutral_split_analysis/`: `metrics.json` (all cells, with medians, both standardisations, mid-range versions, strata, history-mention, reference-line, cross-reference and answer-shift comparisons), `factors.json` (paired comparisons, level counts and the cross-check), `reproduction.json` (every published number compared, and what was not split), `inputs.sha256` (archive
files), `SHA256SUMS`. Scripts: `scripts/research/neutral_split.py`, `neutral_split_factors.py`, `neutral_split_tables.py`.

**Not split**, beyond the list in the plan: X2N for Llama-3.1-8B and Mistral-7B, because its metrics hold no contrast for them (its original-name condition is X2's score set, which is split); TextCraft round 3 for Gemma-4-E4B except on ingredient failures, the only population with a committed contrast.
