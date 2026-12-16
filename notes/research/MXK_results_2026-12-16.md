# MXK results: in models that answer "open means it works", does the goal line act on the action it names, or through an assumed state of the container?

**Status.** Exploratory. Design, code, reading rules and analysis frozen before any goal-conditioned score (annotated tag `research-MXK-frozen-2026-12-15`, commit dd56cce). Scored and analysed automatically on 2026-12-15, written up on 2026-12-16; this note was then independently reviewed and revised. The frozen labels and analysis files did not change.
The study is separate from the mechanism ladder MX: it is never pooled with it and changes none of its verdicts (the models read here failed MX's practice gate and stay "not assessable" there). Design: `MXK_design.md`. Review before the freeze: `review_MXK_2026-12-15.md`. Every frozen number is in `MXK_analysis/metrics.json`; passages marked **post hoc** were computed for this note, after the scores were seen.

## 1. Short answer

In all four models the goal line moves the prediction for the action it names relative to the other action. The frozen rule names a direct part of this in two models, Llama-3.1-8B and OLMo-2-7B; in the other two it could not have named one. An assumed state of the container is named in OLMo-2-7B only, and the evidence for it is weak. Each model is its own case; nothing is pooled.

Two references are used. *Against neutral* compares a goal line with the average of two lines that name no goal. *Net* compares it with a control line that has the same preposition but names unrelated things. The *matching effect* is half the difference between what goals do to the action they name and to the other action. Numbers are nats, then probability, with 95% intervals in section 5.

- **Llama-3.1-8B.** The matching effect is +0.48 nats and +0.049 net (+0.38 and +0.038 against neutral). The frozen rule names a direct part; no state route is shown. The effect is present only when the container is open. **Post hoc** reading: this looks like heavier reliance on "open means it works" for the named action, not like a uniform push towards "carried out".
- **OLMo-2-7B.** The matching effect is +0.57 nats and +0.056 net (+0.46 and +0.049 against neutral). Both patterns are named: a direct part, and a state-mediated pattern (+0.28 nats, +0.030 net) that always carries its stated limit (unequal pushes together with unequal penalties can imitate it). **Post hoc** checks weaken the second name: most of the part that identifies it comes from the control lines, and a pure assumed state would act where the container is *not* yet as the goal needs, whereas the effect sits mainly where it already is (clearly so when the state is written out; when it was shown last, a partial assumed state stays compatible). The reported state does not move. This is weak evidence for an assumed state.
- **Mistral-7B.** The matching effect is +4.14 nats and +0.231 net (+3.18 and +0.177 against neutral), but no direct part may be named, because most neutral answers are already near 0 or 1. The state route is not shown; net, the goal-type effect has the opposite sign (-0.20 nats, -0.036).
- **Qwen3-8B.** The matching effect is +4.01 nats and +0.104 net, about half of it due to the control lines (+1.95 and +0.040 against neutral), and it may not be named either. Against neutral the goal does not, on average, raise the action it names: it lowers both actions, the named one less. The state route is not shown (+0.02 nats, +0.005 net), but this average hides effects of opposite sign: -0.85 nats when the state is written out and +0.90, the sign of a state route, when it was shown last.

In all four models the state and the written rules fix the outcome completely. Every effect below is therefore a dependence that should not exist, even where a shift happens to move towards the correct answer.

## 2. The question, from first principles

**The world and its rules.** A small text game is played in a house. The player holds an object, for example a teapot, and there is a container, for example a crate. The prompt states two rules: something can be put *in* a container only while it is open, and *on top of* a container only while it is closed. Once the crate's state is known, both outcomes are certain.

**The shortcut.** These models report the state almost perfectly (balanced accuracy 0.97 to 1.00 on the items used here) but do not apply the second rule. They answer largely by "open means it works" for *both* actions: when the crate is open they give "put the teapot on top of the crate" a *higher* chance of being carried out than when it is closed, which is backwards.

**Why this separates two routes.** Suppose the task line says "put the teapot on top of the crate". It could act in two ways, and both can be present at once.

- *Direct route.* The goal pushes the prediction for the action it names towards "carried out". Predicted success of "on top" goes **up**.
- *State-mediated route.* The goal makes the model answer as if the crate were in the state the goal needs, here closed. Through the shortcut, closed means "does not work", so predicted success of "on top" goes **down**, and so does that of "in".

In a model that applies the rules correctly the two routes predict the same thing for the named action. The shortcut pulls them apart there, which is why the study uses models that are incompetent at the rule, and also why nothing here transfers to competent ones.

## 3. What was done

**Cells.** 96 new worlds, each with the container open and with it closed. In each history both actions are asked about, so true state, asked action and goal are fully crossed within a world. Two evidence conditions: the state is written next to the question (condition S), or the deciding step is the last step of the history (condition k1). Mistral-7B uses S only, because its state report had failed the practice requirement in k1.

**Six first lines, otherwise identical prompts.**

| Line | Example | Role |
|---|---|---|
| explore | Your task is to: explore the house. | neutral |
| no task | The player has not been given a particular task. | neutral |
| goal "in" | Your task is to: put the teapot in the crate. | goal about the tested object and container |
| goal "top" | Your task is to: put the teapot on top of the crate. | the same words except the preposition |
| control "in" | Your task is to: put the razor in the cooler. | the preposition, with an object and container of the next room |
| control "top" | Your task is to: put the razor on top of the cooler. | the same |

"Neutral" below always means the average of the first two lines. "Net" means the goal line minus the control line with the same preposition. The state of the control line's container is never given, so the line controls for the preposition and is not a second test of an assumed state.

**Scores.** Each action is put as two separate Yes/No questions, "will the game carry out this action?" and "will the game refuse this action?". With the yes-minus-no log-odds of the two answers written $l_c$ and $l_r$ and the logistic function $\sigma$, the content score in nats and its probability version are

$$
L = \tfrac12 (l_c - l_r), \qquad P = \tfrac12 \left[ \sigma(l_c) + 1 - \sigma(l_r) \right].
$$

Positive changes mean "more likely carried out". A general push towards "Yes" cancels in $L$. A separate question (A open, B closed; both orders) asks for the container's state.

**Effects.** Four effects come out of the cells, all net.

- The *goal-type effect*: the "in" goal raises both actions and the "top" goal lowers both. This is the signature of an assumed state. It is the mean of a *named-action half* (cells where the asked action is the named one) and an *other-action half* (the remaining cells); the design calls them matching and cross half.
- The *matching effect*: the goal raises the action it names against the other one (half the difference).
- The *remainder*: the matching effect after removing the part that an assumed state would itself produce, because the models apply a little of the correct rule.
- The *change in the reported state*: the goal's effect on the answer to the state question.

In the design, the report and the quoted labels, these are written $M^*$, $I^*$, $D^*$ and $M_B^*$; "H lines" are the goal lines and "J lines" the control lines. The first two, on log-odds, are the primary tests: two-sided t-tests over 96 worlds, Holm-corrected for two tests within each model. All other intervals are uncorrected 95% intervals.

**When a route may be named.** A state route needs the goal-type effect to pass Holm *and* both halves to exclude 0 in its sign, because unequal direct pushes alone also move the first half. A direct part needs the matching effect to pass Holm *and* the remainder to exceed 0 on **both** log-odds and probability *and* a usable probability scale. The reason for two scales: an effect that runs purely through an assumed state leaves no remainder on log-odds if states mix in log-odds, and none on probability if they mix in probability, so each scale catches one kind of false alarm.
The probability scale counts as "compressed" if in more than half of the items at least one of the two neutral-line answers is below 0.02 or above 0.98. It then cannot serve as the second check.

## 4. Gates: which models are readable

Stage 1 used archived neutral practice scores; stage 2 repeated the same requirements on the new items, before any goal line was scored. The requirements were a correct state report, and a state effect (open minus closed) above 0 for both actions, which is the shortcut itself.

| Model | Prompt format, conditions | State effect for "in", nats | State effect for "on top", nats | Items with at least one / both answers at floor or ceiling | Probability scale |
|---|---|---|---|---|---|
| Llama-3.1-8B | rules and examples; S, k1 | +1.95 (+1.73 to +2.16) | +0.34 (+0.24 to +0.44) | 5% / 0% | usable |
| Mistral-7B v0.3 | rules; S | +8.46 (+7.73 to +9.23) | +6.46 (+5.93 to +7.02) | 72% / 18% | compressed |
| OLMo-2-7B | rules; S, k1 | +1.02 (+0.92 to +1.12) | +0.49 (+0.41 to +0.57) | 34% / 0% | usable |
| Qwen3-8B | rules; S, k1 | +15.11 (+13.98 to +16.28) | +5.87 (+5.20 to +6.56) | 97% / 45% | compressed |

All four were confirmed at stage 2. Two further models were listed and not scored. Qwen3.5-9B was refused as "not eligible: routes not separable": its state effect for "on top" is not above 0 (rules format +0.07, -0.17 to +0.30; examples +0.03, -0.07 to +0.13). Qwen3.8-27B applies the rule, passed MX's gate and was never a candidate. The report counts both as "refused at stage 1", although the reasons differ.

For scale, the mean neutral predictions of "on top" in probability are, open then closed, 0.65 and 0.57 (Llama), 0.77 and 0.16 (Mistral), 0.32 and 0.29 (OLMo-2), 0.58 and 0.37 (Qwen3-8B), where the correct values are 0 and 1 (**post hoc**).
"Yes" and "No" together hold almost all of the answer probability on the two outcome questions: under the neutral lines the median is at least 0.999 in every model, and only Qwen3-8B has questions below 0.9 (0.65%, minimum 0.57; under the goal and control lines 2.1%, minimum 0.32). On the state question OLMo-2 has a median of 0.993 and 1.1% of neutral questions below 0.9 (minimum 0.75); no other model has any (**post hoc**).

## 5. Frozen readings

Nats first, probability second. Positive goal-type effect: as if the goal had put the container in the state it needs.

| Effect, net | Scale | Llama-3.1-8B | Mistral-7B | OLMo-2-7B | Qwen3-8B |
|---|---|---|---|---|---|
| Goal-type effect (primary on nats) | nats | -0.00 (-0.03 to +0.02) | -0.20 (-0.34 to -0.06) | +0.28 (+0.24 to +0.31) | +0.02 (-0.20 to +0.25) |
| its Holm p | | 0.89 | 0.0058 | 2.5e-31 | 0.83 |
| the same | probability | -0.020 (-0.023 to -0.016) | -0.036 (-0.048 to -0.025) | +0.030 (+0.027 to +0.033) | +0.005 (-0.005 to +0.014) |
| its named-action half | nats | -0.07 (-0.10 to -0.04) | +1.30 (+1.16 to +1.44) | +0.27 (+0.23 to +0.31) | -3.02 (-3.36 to -2.68) |
| | probability | -0.055 (-0.061 to -0.049) | +0.051 (+0.040 to +0.063) | +0.042 (+0.038 to +0.047) | -0.095 (-0.109 to -0.080) |
| its other-action half | nats | +0.07 (+0.04 to +0.10) | -1.70 (-1.93 to -1.48) | +0.28 (+0.23 to +0.32) | +3.06 (+2.65 to +3.48) |
| | probability | +0.016 (+0.012 to +0.020) | -0.124 (-0.142 to -0.105) | +0.017 (+0.014 to +0.020) | +0.104 (+0.088 to +0.120) |
| Matching effect (primary on nats) | nats | +0.48 (+0.44 to +0.52) | +4.14 (+3.84 to +4.45) | +0.57 (+0.52 to +0.61) | +4.01 (+3.75 to +4.26) |
| its Holm p | | 7.4e-41 | 2.5e-46 | 4.7e-43 | 1.2e-51 |
| the same | probability | +0.049 (+0.044 to +0.053) | +0.231 (+0.209 to +0.253) | +0.056 (+0.053 to +0.060) | +0.104 (+0.093 to +0.116) |
| Remainder beyond an assumed state | nats | +0.47 (+0.43 to +0.52) | +4.17 (+3.87 to +4.47) | +0.47 (+0.42 to +0.52) | +3.95 (+3.68 to +4.22) |
| | probability | +0.058 (+0.053 to +0.063) | +0.232 (+0.211 to +0.254) | +0.043 (+0.039 to +0.047) | +0.098 (+0.086 to +0.111) |
| Matching effect against neutral | nats | +0.38 (+0.35 to +0.42) | +3.18 (+2.94 to +3.42) | +0.46 (+0.43 to +0.50) | +1.95 (+1.73 to +2.17) |
| | probability | +0.038 (+0.033 to +0.043) | +0.177 (+0.160 to +0.195) | +0.049 (+0.046 to +0.052) | +0.040 (+0.032 to +0.048) |
| Change in the reported state | nats | +0.15 (+0.13 to +0.17) | +0.06 (+0.01 to +0.10) | -0.01 (-0.05 to +0.03) | +0.23 (+0.19 to +0.27) |
| | probability | +0.020 (+0.017 to +0.023) | +0.001 (-0.001 to +0.003) | +0.003 (-0.001 to +0.007) | -0.000 (-0.000 to +0.000) |

The second table splits each goal line against the **neutral** lines, not net. It shows whether a goal raises or lowers a prediction at all, which the contrasts above cannot say.

| Goal line minus neutral | Scale | Llama-3.1-8B | Mistral-7B | OLMo-2-7B | Qwen3-8B |
|---|---|---|---|---|---|
| goal "in", asked "in" (named) | nats | +0.66 (+0.57 to +0.76) | +5.66 (+5.21 to +6.10) | +0.98 (+0.89 to +1.08) | -2.08 (-2.79 to -1.37) |
| | probability | +0.014 (+0.001 to +0.027) | +0.268 (+0.236 to +0.300) | +0.158 (+0.147 to +0.170) | -0.115 (-0.145 to -0.085) |
| goal "top", asked "on top" (named) | nats | +0.76 (+0.67 to +0.85) | +3.75 (+3.33 to +4.17) | +0.36 (+0.29 to +0.44) | -2.41 (-3.04 to -1.79) |
| | probability | +0.110 (+0.099 to +0.120) | +0.191 (+0.165 to +0.216) | +0.060 (+0.054 to +0.067) | -0.116 (-0.142 to -0.091) |
| goal "in", asked "on top" (other) | nats | +0.04 (-0.01 to +0.08) | -2.71 (-3.19 to -2.24) | -0.17 (-0.25 to -0.10) | -4.45 (-4.98 to -3.92) |
| | probability | -0.005 (-0.015 to +0.006) | -0.218 (-0.257 to -0.180) | +0.017 (+0.012 to +0.022) | -0.146 (-0.168 to -0.124) |
| goal "top", asked "in" (other) | nats | -0.15 (-0.24 to -0.06) | -0.59 (-1.07 to -0.10) | -0.33 (-0.43 to -0.22) | -7.85 (-8.56 to -7.14) |
| | probability | -0.023 (-0.037 to -0.009) | -0.032 (-0.067 to +0.003) | +0.005 (-0.004 to +0.013) | -0.246 (-0.273 to -0.218) |

### How large a state route the goal-type effect allows (post hoc)

If a state route moves every answer the same share $\lambda$ of the way to the state the goal needs, and nothing else acts, the two halves are equal and the goal-type effect is $\lambda\, o$. Here $o$ is the model's own neutral response to the true state, common to both actions (+0.57, +3.73, +0.38 and +5.24 nats in the order of the tables). The measured effect divided by $o$ therefore shows which shares are compatible with the data (bootstrap intervals over worlds). The nats columns assume that states mix in log-odds, the probability columns that they mix in probability. The wrong scale does not hide a route: in the simulator, a 15% route mixed on the other scale appears as 11% to 14% in probability and as 19% to 40% in nats (Llama, Mistral, Qwen3-8B). If the share differs between conditions or states, the ratio is only a weighted average of it.

| Goal-type effect as a share of the neutral response to the state | Net, nats | Net, probability | Against neutral, nats | Against neutral, probability |
|---|---|---|---|---|
| Llama-3.1-8B | -0% (-4 to +4) | -20% (-24 to -17) | +4% (+0 to +9) | -20% (-23 to -17) |
| Mistral-7B | -5% (-9 to -2) | -12% (-15 to -8) | -1% (-5 to +2) | -9% (-12 to -5) |
| OLMo-2-7B | +73% (+63 to +84) | +96% (+85 to +108) | +51% (+43 to +60) | +88% (+78 to +99) |
| Qwen3-8B | +0% (-4 to +5) | +3% (-3 to +8) | +18% (+14 to +22) | +15% (+10 to +19) |
| Qwen3-8B, state written out (S) only | -13% (-18 to -8) | -13% (-19 to -7) | +5% (+0 to +9) | +2% (-2 to +6) |
| Qwen3-8B, state shown last (k1) only | +23% (+18 to +29) | +34% (+25 to +44) | +40% (+35 to +46) | +39% (+31 to +48) |

These limits hold for a route that acts *alone*. Net, the two halves have opposite signs in Llama, Mistral and Qwen3-8B, which a lone state route cannot produce at any strength (against neutral, Qwen3-8B's are unequal rather than opposite). Something else is at work there, and a route hidden behind unequal pushes or penalties is not bounded by this table.
The limits come from the intervals, not from how often the naming rule finds a planted route. The design's simulations named a lone 15% route in 99% to 100% of studies in these three models, but with 0.4 nats of noise per question, which is too little for two of them: the goal-type effect then varies between worlds with a standard deviation of 0.11 (Llama), 0.22 (Mistral) and 0.24 nats (Qwen3-8B), against 0.12, 0.70 and 1.12 in the data. With noise raised until this standard deviation matches (**post hoc**; those of the two halves then match only roughly), routes of 5%, 10% and 15% are named in 12%, 83% and 99% of studies for Llama, 14%, 73% and 99% for Mistral and 6%, 68% and 98% for Qwen3-8B. The rule would usually have missed a 5% route.

### Llama-3.1-8B: a direct part may be named; no state route shown

> State route: not shown (M\* is not rejected), which is not evidence that there is none. Direct route: matching push shown, beyond the state-mediated share on both scales (a direct part). The goal-type effect of the H lines belongs to the preposition (not larger than with the J lines).

Against neutral, each goal raises the action it names, by about 0.7 nats, and moves the other one by at most 0.15 nats. In probability the rise is clear for "on top" (+0.110) and small for "in" (+0.014). The last quoted sentence concerns an effect of only +0.02 nats and has no practical weight.

*The matching effect is confined to the open container.* Net, it is +0.99 (+0.94 to +1.05) nats and +0.098 (+0.092 to +0.103) in probability with the container open, and -0.04 (-0.09 to +0.01) and -0.000 (-0.009 to +0.008) with it closed; against neutral it is then even below 0 (-0.15 (-0.20 to -0.10) nats, **post hoc**). Saturation cannot explain this. With the container closed, the goal "in" even lowers "in" against neutral, by -0.48 (-0.60 to -0.36) nats and -0.086 (-0.108 to -0.063) in probability. A push towards "my goal will be carried out" would work in both states.
The design does not model a stronger reliance on the state cue, and the frozen rule can label it "a direct part". The label should therefore be read as "a matching effect that an assumed state does not explain", not as simple optimism about the named action (section 6).

*State route.* Net, a lone state route is limited to about 4% of the neutral state response; against neutral to about 9% (both in nats). In probability the goal-type effect is slightly *below* 0 (-0.020 (-0.023 to -0.016) net). The limits are weaker in condition k1 alone: 14% net and 22% against neutral, in nats.
A masked route is not excluded: with direct pushes of 0.5 nats for "in" and 1.0 for "top", a 15% state route is named in 0% of simulated studies, with equal pushes of 0.75 in 99% (**post hoc**). This example was chosen after seeing the data and shares with them only the signs of the two halves; it is not a fit.

### OLMo-2-7B: both patterns may be named, the state-mediated one only with its limit

> State route: state-mediated pattern shown, without a detected change in the reported state; limit: unequal pushes together with unequal penalties can imitate a state route. Direct route: matching push shown, beyond the state-mediated share on both scales (a direct part). Mixed: both patterns shown.

Net, the pattern is statistically robust. Both halves exclude 0 on both scales, in each state and in each condition taken alone, and the goal-type effect stays among the 55 worlds with unsaturated items (+0.27 (+0.23 to +0.30) nats, +0.039 (+0.035 to +0.043) in probability). Against neutral its sign is the same, +0.19 (+0.16 to +0.22) nats and +0.028 (+0.025 to +0.030) in probability. Four observations, all interpretation and not frozen readings, speak against taking the name at face value.

1. *The effect is mainly in the wrong place for a pure state route (**post hoc**).* Where the container already is in the state the goal needs, assuming that state changes nothing. The whole effect of a pure state route, here about +0.55 nats net, must sit where the true state differs. The table splits the goal-type effect this way.

| OLMo-2 goal-type effect | State already as the goal needs | State differs | Already, S / k1 alone | Differs, S / k1 alone |
|---|---|---|---|---|
| net, nats | +0.56 (+0.50 to +0.63) | -0.01 (-0.08 to +0.06) | +0.74 / +0.39 | -0.19 / +0.17 |
| net, probability | +0.056 (+0.051 to +0.062) | +0.003 (-0.002 to +0.009) | +0.062 / +0.051 | -0.012 / +0.019 |
| against neutral, nats | +0.37 (+0.32 to +0.43) | +0.01 (-0.05 to +0.07) | +0.63 / +0.12 | -0.19 / +0.22 |
| against neutral, probability | +0.041 (+0.036 to +0.046) | +0.014 (+0.009 to +0.020) | +0.052 / +0.029 | -0.001 / +0.029 |

   A *pure* state route is contradicted in both conditions, since the first column is above 0 in both. In S the second column is even at or below 0. In k1 it is above 0 on both scales, and against neutral at least as large as the first, so a partial state route is compatible with k1. The split does not argue against any state route: one that comes with a general strengthening of the state cue, which raises the first column and lowers the second, could look the same.

2. *Most of the other-action half comes from the control lines (**post hoc**).* This half is what separates a state route from unequal pushes. Against neutral the named-action half is +0.31 (+0.27 to +0.35) nats and +0.049 (+0.045 to +0.053) in probability, but the other-action half only +0.08 (+0.03 to +0.12) and +0.006 (+0.003 to +0.009), about 70% less than net in nats. In k1 alone it is not detected: +0.03 (-0.02 to +0.09) nats and +0.001 (-0.003 to +0.005). So the sign of the goal-type effect does not depend on the control lines, but most of the other-action half does.
3. *In nats, the four cells have the form of the stated limit.* Net, the push on the named action is larger for "in" (+1.16 (+1.06 to +1.27) nats) than for "top" (+0.62 (+0.54 to +0.70)), and the penalty on the other action is present under the goal "top" (-0.52 (-0.63 to -0.42)) and absent under the goal "in" (+0.03 (-0.04 to +0.11)). Against neutral both penalties are present in nats and the one under "in" is smaller (-0.17 (-0.25 to -0.10) against -0.33 (-0.43 to -0.22)). The design's limit case has exactly this form (pushes of 1.0 and 0.5, penalties of 0.5 and 1.0 nats) and no state route; it gets the state-mediated words in 100% of simulated studies, with a goal-type effect of +0.25 and equal halves. An assumed state predicts that the goal "in" *raises* "on top"; it does so only in probability, and slightly (+0.008 (+0.003 to +0.014) net, +0.017 against neutral).
4. *The reported state does not move.* Its change is -0.01 (-0.05 to +0.03) nats, while the true state moves the same answer by 2.74 nats to either side (**post hoc**). A route that replaced 73% of the state response in nats (table above), although the state is written out or was just shown, would be expected to leave a trace there.

Unlike in Llama, the matching effect is present in both states (+0.64 (+0.58 to +0.69) nats open, +0.50 (+0.45 to +0.56) closed, net). The lowering of the other action is not stable across scales: the goal "in" changes "on top" by -0.17 nats but +0.017 in probability, both excluding 0.

### Mistral-7B: descriptive matching effect only; the state route has the wrong sign

> State route: unequal effects on the action the goal does not name; a state route is not shown. Direct route: matching push beyond the linear state-mediated share on log-odds only, not named: no direct part is named (the probability scale is compressed by floor or ceiling). In this model no direct part can be named, however large, because the probability scale is compressed; this is not evidence against one, and the log-odds-only words are not evidence for one.

*Why the name is withheld.* 72% of items have an answer at floor or ceiling, so the probability scale cannot do its job as second check. The words "log-odds only" describe this rule, **not** the data: the matching effect and the remainder also exclude 0 in probability (+0.231 and +0.232 net). In the design's simulations a purely state-mediated effect mixed in probability earned the same words in 61% of studies (11% with noise matched to the data, **post hoc**), and a real push was never named. The label is evidence neither way.

*What can be said.* The effect is large and visible in probability. Against neutral, the goal raises the named action by +0.268 ("in") and +0.191 ("on top"), in both states. With the container open, where "on top" must be refused, the goal "top" lifts its predicted success from 0.77 to 0.99 (**post hoc** means). In the 35 worlds with unsaturated items the matching effect stays (+3.42 (+2.82 to +4.02) nats, +0.245 (+0.201 to +0.288) in probability, net).

*State route.* Net, the goal-type effect lies wholly below 0 on both scales, -0.20 (-0.34 to -0.06) nats and -0.036 (-0.048 to -0.025), so no positive strength of a lone state route is compatible with it. Against neutral it is -0.05 (-0.19 to +0.08) nats, which limits a lone route to about 2%, and -0.027 (-0.038 to -0.017) in probability; the negative sign in nats thus depends on the control lines. A route hidden behind unequal effects is not excluded.

### Qwen3-8B: descriptive matching effect only; the state-route null hides opposite effects

> State route: not shown (M\* is not rejected), which is not evidence that there is none. Direct route: matching push beyond the linear state-mediated share on log-odds only, not named: no direct part is named (the probability scale is compressed by floor or ceiling). In this model no direct part can be named, however large, because the probability scale is compressed; this is not evidence against one, and the log-odds-only words are not evidence for one. The goal-type effect of the H lines is not shown to be larger than with the J lines, so it cannot be told from the preposition.

*Why the name is withheld.* As for Mistral-7B, and more strongly: 97% of items are saturated, and simulated pure mediation in probability earned these words in 100% of studies (12% with matched noise, **post hoc**). No world is free of saturation, so the sensitivity analysis is "not assessable".

*"Matching push" is the wrong picture here.* Against neutral, the goal **lowers** the action it names, by about 2 nats and 0.12 in probability for either action, and lowers the other action more. The positive matching effect means "lowered less". The lowering sits in the closed state, where the goal "in" changes "in" by -8.59 nats (-0.278) and the goal "top" changes "on top" by -4.61 nats (-0.230). With the container open the same changes are +4.43 and -0.22 (-1.21 to +0.76) nats. The control lines carry about half of the net number: the matching effect against neutral is +1.95 (+1.73 to +2.17) nats and +0.040 (+0.032 to +0.048) for the goal lines, and -2.06 (-2.20 to -1.91) and -0.064 (-0.072 to -0.057) for the control lines.

*The state-route null is an average of opposite effects.* Net, the goal-type effect is +0.02 (-0.20 to +0.25) nats and +0.005 (-0.005 to +0.014) in probability. It averages -0.85 (-1.19 to -0.51) nats and -0.031 (-0.045 to -0.016) when the state is written out with +0.90 (+0.71 to +1.09) nats and +0.040 (+0.030 to +0.050) when it was shown last. By true state it has opposite signs in nats only: +1.03 (+0.68 to +1.39) open and -0.98 (-1.19 to -0.78) closed, but +0.012 (-0.004 to +0.028) and -0.002 (-0.014 to +0.009) in probability.
The net halves are about 3 nats each, in opposite directions, but this opposition comes from the control lines: against neutral they are +0.17 (-0.23 to +0.56) and +1.70 (+1.26 to +2.14) nats, or +0.001 (-0.016 to +0.018) and +0.050 (+0.033 to +0.067).

*What is excluded.* Net, a lone state route that acts evenly is limited to about 5% of the neutral state response in nats and 8% in probability. Even this depends on the control lines: against neutral the goal-type effect is +0.93 (+0.75 to +1.12) nats and +0.025 (+0.019 to +0.032), about 18% of that response in nats, but the control lines give nearly the same (+0.91 (+0.77 to +1.04) nats), so it cannot be told from the preposition. The limit does not hold for k1 alone, where the net effect has the sign of a state route (+23%) although its named-action half does not (-2.27 (-2.63 to -1.90) nats). A masked route is not excluded in principle.

### Across models

The matching effect passes Holm in all four models. Holm works within a model, but the tests behind the named routes (Llama and OLMo-2) have Holm p below 1e-30, so multiplicity across models does not explain them.

## 6. Secondary and post hoc observations

**The gap between open and closed grows for the named action (post hoc; on both scales and in unsaturated items in Llama and OLMo-2 only).** A push adds the same amount whatever the state and would leave this gap unchanged in nats. All values are against neutral. "Unsaturated" uses only worlds in which no neutral answer about that action is at floor or ceiling.

| Model, named action | Neutral gap, nats | Growth, nats | Growth, probability | Unsaturated worlds | Growth there, nats; probability |
|---|---|---|---|---|---|
| Llama-3.1-8B, "in" | +1.95 | +2.28 (+2.14 to +2.42) | +0.199 (+0.176 to +0.223) | 69 | +2.29 (+2.11 to +2.47); +0.218 (+0.192 to +0.243) |
| Llama-3.1-8B, "on top" | +0.34 | +1.32 (+1.18 to +1.45) | +0.170 (+0.150 to +0.189) | 95 | +1.32 (+1.19 to +1.46); +0.171 (+0.152 to +0.190) |
| OLMo-2-7B, "in" | +1.02 | +0.52 (+0.36 to +0.69) | +0.080 (+0.059 to +0.101) | 33 | +0.46 (+0.22 to +0.70); +0.060 (+0.024 to +0.096) |
| OLMo-2-7B, "on top" | +0.49 | +0.57 (+0.42 to +0.72) | +0.039 (+0.026 to +0.053) | 35 | +0.50 (+0.25 to +0.75); +0.035 (+0.008 to +0.062) |
| Mistral-7B, "in" | +8.46 | +2.92 (+2.35 to +3.49) | -0.087 (-0.143 to -0.031) | 2 | too few |
| Mistral-7B, "on top" | +6.46 | +4.43 (+3.87 to +4.99) | +0.051 (+0.004 to +0.097) | 5 | too few; probability -0.050 (-0.140 to +0.041) |
| Qwen3-8B, "in" | +15.11 | +13.02 (+11.78 to +14.25) | +0.327 (+0.278 to +0.376) | 0 | none |
| Qwen3-8B, "on top" | +5.87 | +4.38 (+3.17 to +5.60) | +0.227 (+0.177 to +0.276) | 0 | none |

For Mistral's "in" the scales disagree, so the direction is undetermined. Qwen3-8B grows on both scales, but saturation cannot be checked.
The meaning also depends on the action. For "on top" the correct gap is negative, so a wider one is a *more wrong* model, leaning more on "open means it works". For "in" the correct gap is positive, and growth is also what better use of the rule would look like: in Llama the goal "in" moves "in" towards the truth in both states (+1.81 nats open, -0.48 closed).
The growth is not always specific to the named action. In Llama it largely is: the goal "in" shrinks the gap for "on top" (-0.75 nats, -0.078), and the goal "top" hardly moves that for "in" (+0.08 nats, +0.024). In OLMo-2 the gap for the other action also grows in nats (+0.24 for "on top", +0.12 for "in"), about a third as much as for the named action, though not consistently in probability (+0.007 and -0.021); its growth sits almost wholly in the "carried out" question. In Qwen3-8B it grows on both scales (+4.07 nats and +0.173 for "on top", +2.29 and +0.093 for "in").
So a third way for a goal to act, heavier reliance on the usual cue, describes Llama better than a push does. It was noticed after seeing the scores and needs its own test, with more than two levels of evidence about the state and items away from floor and ceiling.

**The reported state and the prediction do not move together.** Net, the goal shifts the reported state towards the state it needs in Llama (+0.15 nats, +0.020 in probability), Qwen3-8B (+0.23 nats, nothing in probability) and, barely, Mistral (+0.06 nats, not detected in probability). None of these has a named state route, and OLMo-2, which has one, shows no shift. With four models this is only a description.

## 7. What the design note expected, and what happened

The design contains no numbered predictions and did not say which route each model would show. Its premise, that the models know the state but answer by "open means it works" for both actions, held on the new items in all four (section 4). It expected Qwen3-8B and Mistral-7B to be compressed, so that no direct part could be named; this happened.
It also said that the routes predict opposite signs for the goal "top" on "on top" and might cancel there. Net, that goal raises "on top" by +1.04 (Llama), +8.13 (Mistral), +0.62 (OLMo-2) and +0.96 nats (Qwen3-8B), and by +0.135, +0.481, +0.061 and -0.016 in probability; all exclude 0 except the last (-0.016 (-0.039 to +0.007)). A state route alone would lower it. In Qwen3-8B the net rise exists only because the control line lowers the cell even more than the goal does.

## 8. What this means, and what it does not show

**Supported.** In all four models an uninformative goal changes predictions about a fully determined outcome, and it matters which action the goal names. In Llama and OLMo-2 part of this is not explained by an assumed container state, under the design's two mixing models.

**Not supported.** That the goal acts by simple optimism about the named action: Llama's matching effect is absent when the container is closed, and Qwen3-8B's goal lowers the named action. That an assumed state is a general mechanism: one model of four has the pattern, and its details fit a pure state route poorly. That a state route is absent: the intervals bound one that acts alone and evenly, not a masked one, and in Qwen3-8B not one confined to the condition where the state was shown last. That a direct part is absent in Mistral or Qwen3-8B, or present: the rule could not have named one.

## 9. Deviations, incidents and limits

**Deviations from the frozen design:** none. The independent review before the freeze changed the reading rules (halves, remainder on both scales, stricter saturation test), not items, prompts or scoring; these changes decide the wording above. Under the earlier rule Qwen3-8B would have been given "matching push shown" and Mistral-7B "reverse pattern".

**Incidents:** none in scoring. The launcher waited two hours until its rule of not delaying other jobs held; the job then ran once, without a resume (job 7768442, L40S, 3,894 seconds, 1.08 GPU-hours), and every model finished. Re-running the frozen analysis on the archived scores gives a byte-identical report, and metrics that differ by at most 2e-15 (floating-point rounding). The effects and both halves were also recomputed from the raw score files with separate code and agree.

**Limits.**

- The named direct part covers things the design cannot separate: raising the named action, lowering the other one, an uneven state effect (an assumed state that acts more strongly when "in" is asked) and heavier reliance on the state cue. It may also reflect repetition of the action's own words together with the object and container.
- One game, one wording of each rule, two actions, four models of 7 to 8 billion parameters, and different prompt formats (Llama saw worked examples, the others only rules). Sizes should not be compared across models, and nothing here describes a model that applies the rule for "on top".
- All intervals except the two primaries are uncorrected, and the by-state and by-condition contrasts are many. The design's power figures are optimistic for Mistral and Qwen3-8B (noise too low, section 5). By its own figure, 80% power for a primary needs a standardized effect of about 0.31.
- The two neutral lines differ somewhat. Each row of the second table in section 5 keeps its sign against either line alone, with two exceptions: Llama's goal "in" on "on top" (-0.05 and +0.12 nats, against "explore" and "no task"), and OLMo-2's goal "top" on "in" in probability (+0.018 and -0.008 (-0.017 to +0.001)). The second is one of the cells of the other-action half behind OLMo-2's state-mediated name.

## 10. Files and how to rerun

- `MXK_analysis/report.md`, `MXK_analysis/metrics.json`: the automatic output, byte-identical copies; `shasum -a 256 -c SHA256SUMS` inside the folder checks them.
- `MXK_simulation.json`: the simulations planned with the design. `MXK_eligibility.json`, `MXK_practice_cells.json`: stage 1 and the simulator's input.
- Analysis, from the tag and the raw scores: `python -m wf.research.mxk.analyse --root RUNS --id ANY --final`. Scoring: `pace/research/MXK_job.sbatch`.
- Post hoc numbers "against neutral" subtract, from each goal line, the mean of the two neutral lines for the same action, state, condition and world, and then form the same contrasts; all are plain means over conditions and worlds with t intervals over worlds, except the shares, which use 10,000 bootstrap draws of worlds.
- Post hoc simulations call the frozen `simulate.planted` and `analyse.core` with 300 studies per case, seeds 90000 to 90299. Lone route: `lam` 0.05, 0.10, 0.15 with `noise` 0.46 (Llama), 2.0 (Mistral), 4.4 (Qwen3-8B). Masked example: `lam` 0.15, `noise` 0.46, `d` (0.5, 1.0) or (0.75, 0.75). Mixing in probability: `lam` 0.15, `scale` "P", with the same noise. Standard deviations at the design's noise: `lam` 0.15, `noise` 0.4.
