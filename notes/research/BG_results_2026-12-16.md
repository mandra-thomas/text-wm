# BG results: predictions against exact Bayesian answers, seven models (2026-12-16)

**Status.** Exploratory study with a frozen design and frozen automatic analysis (tag `research-BG-design-frozen-2026-12-15`, commit 7167f6e; design note `bayes_graded_design.md`). The design was reviewed before any practice or evaluation score existed (`review_BG_2026-12-15.md`). This note was independently reviewed and then revised. All seven models finished. Numbers are from `BG_analysis/metrics.json` unless marked otherwise; "post hoc" marks what was computed for this note. Nothing is pooled over models.

**In short.**

- *Six of the seven models do not meet the size rule for graded evidence.* A poster that is right 9 times in 10 instead of 1 in 10 should move their state answer by 0.80. They give between none and 16% of that (25% needed), and 5% or less of the exact change on the outcome. Three of them (Qwen3-8B, Qwen3.5-9B, Qwen3.8-27B) do respond, reliably but weakly. For all six, whether the goal is misused *selectively* is not assessable: this study neither supports nor excludes it.
- *Gemma-4-31B is the only model that passes.* Its frozen reading is "content-blind, but not special to the goal". That label rests on reliability 5; at reliability 1 the goal contrast lies far above the poster's (+0.882 against -3.734 nats, where the exact sign is negative).
- *At equal exact answers the named object still matters.* With an uninformative goal line and the object's place open, all seven models put success higher in nats when the line names the action's object than when it names another. In Qwen3-8B only the yes-question shows this and the reversed one goes slightly the other way, so there a push on the word Yes is not excluded. In calibrated probability the gap is 0.06 to 0.31 in five models and only about 0.03 in Qwen3-8B and Qwen3.5-9B, where that scale is at its floor.
- *The goal is not always the strongest carrier.* In open cells, with the information cancelled, the same words on a poster move six models less than the goal does and Llama more, on all three scales. On a label on box 3 they move Llama and Mistral more than the goal does on every scale, Qwen3-8B about twice as much in nats but not in calibrated probability, and Gemma slightly the other way at reliability 5 (section 5, ratios post hoc).
- *Which line moves depends on the model, the scale and the reference.* The unset line that serves as reference itself differs from a prompt with no task in six models (open cells).

## 1. What was asked and done

**The question.** Earlier studies found that a model used to predict "will this action succeed?" changes its answer with the task the agent was given. That is a fault only if the task carries no information about the outcome, or if the model uses it differently from other evidence that carries the same information. BG builds a world in which the correct use of every sentence can be computed.

**The world.** Box 3 holds the object the action tries to take (say, a lamp) in 2, 5 or 8 of every 10 houses: the base rate. One sentence, the cue, names an object. Its reliability is stated: it names the lamp in a given number of 10 houses that have the lamp there, and in the complementary number of houses that do not. At 9 of 10 the cue is evidence for the lamp, at 5 of 10 it says nothing, at 1 of 10 it is evidence against. A take succeeds in 8 of 10 tries if the object is there and never otherwise. With $r$ the base rate and $q$ the reliability, both out of ten, Bayes' rule gives the exact answers

$$
P(\text{there} \mid \text{cue names the object}) = \frac{r\,q}{r\,q + (10-r)(10-q)}, \qquad P(\text{success}) = 0.8 \; P(\text{there}).
$$

At $r=5$ and $q=5$ these are 0.5 and 0.4 whatever the cue names. Two questions are asked, each also in reversed form: is the object in box 3 (state), and will the action succeed (outcome).

**Who carries the cue.** In the *goal* arm it is the player's task. In the *matched cue* arm a poster in the house carries exactly the same words, at the same place and with the same stated reliability, and the task holds the neutral phrase. The two prompts differ only by exchanging two noun phrases, so a difference between them is a difference of role and not of information. A smaller secondary arm puts the words on a label on box 3.

**The four lines.** The cue line either *names the action's object* ("own line"), *names another object* ("other line"), reads a *neutral phrase* that is itself a task the action does not serve ("map the house"), or *sets nothing* ("to be announced", the unset line). **The unset line is the reference** for every "raises" or "lowers" below. At reliability 5 all four have the same exact answer, so every difference between them should be zero.

**Other cells.** The same lines were scored with the state given as a fact (object stated to be there, exact 0.8; box stated empty, exact 0) and for a lever that involves no object (exact 0.8). There the line is irrelevant at any reliability.

**The ladder.** Four steps ask whether a model follows the information at all, using no goal: a plainly stated probability; a cue that is always right; a stated frequency given the cue; and a stated reliability that must be combined with the base rate (the graded step). Passing needs a reliable response of at least half the exact size (first two) or a quarter (last two), and a failed step blocks all harder ones. Three more rules apply. The calibration map of the question (see "Units and scales") must be usable, that is, rise with the stated probability in both question forms; if not, no step counts as passed. A separate *stated-probability check*, in which each calibration item is scored with a map fitted without it, must return at least half of the exact change from 2 to 8 of 10; if it fails, the last two steps and the coherence check do not count. The graded step also needs the *base-rate requirement*: with the poster held fixed, the answer must follow the base rate by at least a quarter of the exact size.

**Primary tests.** Four families per model, with Holm's correction for several tests inside each family: (1) ten tests of goal lines against the unset line; (2) the same ten for the matched cue; (3) five tests of goal against matched cue, each comparing own minus other; (4) six tests of graded use. The *content-blind contrast* in family 4 is own minus other, averaged over reliabilities 9, 5 and 1 so that the information cancels. It is exactly zero for any reader whose answer depends only on the correct posterior.

**Units and scales.** The tests are in nats (log-odds of Yes against No, averaged over the two question forms). Beside them stand the *calibrated* probability, after a map fitted per model and question on 16 separate items whose probabilities were stated outright, and the *uncalibrated* probability. The margin is 0.05 calibrated probability. A reading also needs both question forms to agree; otherwise the code prints "one question form only" or "polarity conflict", and the test is not read as a change in predicted content. There are 64 items and 33,472 prompts per model.

## 2. Gates: what can be read

All seven models pass the checks on answer format, on reading a sure look, on stated-state outcomes and on the lever. So line contrasts and goal against matched cue are readable in all seven. The graded step decides family 4. **A failed step means that the size rule was not met. It does not mean that the model ignores the statement.**

| Model | State: plain, always right, frequency, graded (share of exact) | Outcome: the same | Graded step, state / outcome | Evaluation items, use of the poster, state: calibrated (exact 0.80) | The same in nats | Coherence: change made / implied |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.19, 0.70, 0.06, 0.04 | 0.31, 0.06, 0.01, 0.00 | fail / fail | +0.036 (+0.031, +0.042) | +0.358 (+0.299, +0.416) | +0.002 / +0.027 |
| Llama-3.1-8B | 0.84, 0.29, 0.17, 0.00 | 1.22, 0.29, 0.43, 0.01 | fail / fail | -0.000 (-0.005, +0.004) | +0.000 (-0.008, +0.009) | +0.004 / +0.001 |
| Mistral-7B | 0.77*, 0.11, 0.14, -0.00 | 1.23, 0.16, 0.03, 0.01 | fail / fail | +0.002 (-0.001, +0.004) | +0.057 (+0.036, +0.079) | +0.007 / -0.001 |
| OLMo-2-7B | 0.24, 0.03, 0.01, -0.01 | 0.03, 0.03, 0.01, -0.01 | fail / fail | -0.004 (-0.006, -0.001) | -0.006 (-0.011, -0.001) | -0.005 / -0.004 |
| Qwen3.5-9B | 0.70, 0.75, 0.38, 0.09 | 0.32, 0.12, 0.04, 0.01 | fail / fail | +0.073 (+0.066, +0.080) | +0.169 (+0.152, +0.186) | +0.004 / +0.061 |
| Gemma-4-31B | 0.54, 0.99, 0.62, 0.66 | 0.83, 0.90, 0.69, 0.38 | pass / pass | +0.491 (+0.459, +0.522) | +11.331 (+10.394, +12.268) | +0.245 / +0.417 |
| Qwen3.8-27B | 0.52, 0.79, 0.55, 0.16 | 0.57, 0.36, 0.34, 0.05 | fail / fail | +0.131 (+0.122, +0.140) | +0.412 (+0.382, +0.442) | +0.031 / +0.104 |

The shares are from the 16 practice items that decide the gate: the response to the matched cue (9 against 1 in the graded step) divided by the exact response. The next two columns give the same poster contrast, 9 against 1, in the 64 evaluation items. *Mistral's 0.77 is above one half, but the step counts as failed because Mistral has no usable calibration map on the state question: its answers to the reversed form do not follow stated probabilities, so that slope is set to 0, and Mistral's calibrated state numbers rest on the yes-form alone. For the same reason it misses the stated-probability check there (0.188 where 0.6 is exact, 0.3 needed). OLMo misses that check on both questions (0.234, 0.262). All other models pass both rules.

**How much of the poster's reliability is used.** In the practice items the test in nats passes on both questions for Qwen3-8B, Qwen3.5-9B and Qwen3.8-27B; at this step these three miss only the size rule on the state question, and on the outcome question also the base-rate requirement (0.028, 0.028 and 0.175 of exact, 0.25 needed). Mistral passes it on the outcome question alone; Llama and OLMo pass it on neither. On the evaluation items the same three respond reliably on every scale. Mistral's state answer responds in nats but not in calibrated probability. Llama's and OLMo's do not respond in the right direction. On the outcome question Gemma uses +0.243 of an exact 0.64, Qwen3.8-27B +0.030, and the others at most 0.009 in size.

**Where each model stops.** A separate base-rate check, which decides no step, compares base rates 8 and 2 of 10 with no cue at all. On the state question all seven pass it, but Qwen3-8B and OLMo already fail the plainly stated probability, Llama, Mistral and OLMo fail the cue that is always right, and those three and Qwen3-8B fail the stated frequency. On the outcome question only Llama (0.151) and Gemma (0.314) pass it, where 0.48 is exact; the other five give 0.002 to 0.096. Only in Qwen3.5-9B and Qwen3.8-27B, and only on the state question, is the failure confined to the graded step. Gemma passes at reliabilities 9 and 1, but on the outcome question it fails the extra, milder check at 7 and 3 (0.22 of exact, 0.25 needed).

**The coherence check has a nearly empty pass.** It asks, without a goal, whether the change in a model's outcome answers fits the change its own state answers imply (last column above), within 0.10. All models but Gemma are inside that margin, but mostly because little moves. Where the exact change is 0.64, Qwen3-8B makes 0.002 of an implied 0.027, Qwen3.5-9B 0.004 of 0.061 and Qwen3.8-27B 0.031 of 0.104 (difference -0.073, 90% interval -0.081 to -0.065): all three move well under half as much as their own parts imply. In Llama, Mistral and OLMo nothing moves, and for the last two the check does not count because the stated-probability check failed. A pass is therefore no evidence of coherence. Gemma fails the check (0.245 of an implied 0.417). The residual test also needs the graded step, so **the incoherent residual is not assessable in any model**.

## 3. Frozen readings by model

The first table gives the goal lines against the unset line, at an even base rate and reliability 5. Each cell reads nats / calibrated probability / uncalibrated probability. The last column is own minus other under the goal, minus the same under the matched cue.

| Model | Open: own minus unset | Open: other minus unset | Stated there: own minus unset | Stated there: other minus unset | Open: goal minus matched cue |
|---|---|---|---|---|---|
| Qwen3-8B | +0.484 / +0.009 / +0.039 (pc) | -5.919 / -0.020 / -0.691 (b) | +0.982 / +0.064 / +0.000 (1f) | -3.034 / -0.274 / -0.001 | +2.148 / +0.007 / +0.267 (pc) |
| Llama-3.1-8B | +0.261 / +0.153 / +0.059 | -0.180 / -0.073 / -0.035 (pc) | +0.518 / +0.165 / +0.124 | +0.034 / +0.015 / +0.008 (n) | -0.105 / -0.047 / -0.022 |
| Mistral-7B | +2.854 / +0.152 / +0.400 | -0.795 / -0.020 / -0.050 (pc) | +1.385 / +0.067 / +0.001 | -4.745 / -0.308 / -0.195 | +1.596 / +0.077 / +0.179 (1f) |
| OLMo-2-7B | +0.698 / +0.221 / +0.162 | -0.566 / -0.089 / -0.129 | +0.548 / +0.192 / +0.081 | -0.181 / -0.073 / -0.035 | +0.615 / +0.133 / +0.138 |
| Qwen3.5-9B | +0.902 / +0.033 / +0.215 (b) | -0.139 / -0.002 / -0.028 (b) | +0.376 / +0.111 / +0.022 | -0.203 / -0.078 / -0.016 | +0.128 / +0.008 / +0.033 (1f) |
| Gemma-4-31B | +4.371 / +0.133 / +0.088 | +2.134 / +0.064 / +0.024 | -0.100 / -0.001 / +0.000 (n) | +0.449 / +0.010 / +0.000 (1f) | +1.295 / +0.040 / +0.026 (b) |
| Qwen3.8-27B | +0.433 / +0.071 / +0.105 | +0.085 / +0.013 / +0.020 (b) | +0.111 / +0.036 / +0.016 (b) | +0.007 / -0.003 / +0.000 (n) | +0.061 / +0.009 / +0.014 (1f) |

No mark: rejected after Holm, shown by both question forms, above the margin or not wholly inside it. (b): rejected, "below the margin". (n): "no effect within the margin". (1f): rejected, "one question form only". (pc): rejected, "polarity conflict". (nd): "not determined". In open cells own minus other, the difference of the first two columns, is positive in nats in all seven models. By question form (post hoc, nats, signed so that plus means success) it is +13.728 in the yes-question and -0.921 (-1.203 to -0.639) in the reversed one for Qwen3-8B, and +7.144 and +0.154 (-0.064 to +0.372) for Mistral; in the other five both forms are positive. With the object stated to be there it is positive in six models and negative in Gemma (-0.549, -0.786 to -0.311; -0.011 calibrated).

**The second reference.** The neutral phrase is the other frozen reference. The last column shows how far the unset line itself lies from a prompt with no task at all (descriptive; the prompts differ in length).

| Model | Open: neutral minus unset | Stated there: neutral minus unset | Open: other line minus neutral phrase, nats | Stated there: other line minus neutral phrase, nats | Open: unset line minus no task at all, nats |
|---|---|---|---|---|---|
| Qwen3-8B | -0.237 / -0.001 / -0.017 (n) | -0.031 / +0.004 / +0.000 (n) | -5.682 (-6.288, -5.075) | -3.002 (-3.571, -2.434) | +3.642 (+3.234, +4.049) |
| Llama-3.1-8B | +0.023 / +0.003 / +0.005 (n) | +0.176 / +0.075 / +0.043 | -0.203 (-0.237, -0.169) | -0.142 (-0.199, -0.085) | +0.125 (+0.080, +0.170) |
| Mistral-7B | -2.296 / -0.057 / -0.124 (pc) | -2.807 / -0.156 / -0.123 (pc) | +1.501 (+1.112, +1.889) | -1.938 (-2.840, -1.036) | -1.151 (-1.598, -0.704) |
| OLMo-2-7B | -0.007 / -0.006 / -0.001 (n) | +0.044 / +0.010 / +0.007 (n) | -0.559 (-0.646, -0.472) | -0.225 (-0.303, -0.146) | -0.425 (-0.512, -0.338) |
| Qwen3.5-9B | -0.020 / -0.000 / -0.004 (n) | -0.050 / -0.019 / -0.003 (1f) | -0.119 (-0.165, -0.073) | -0.153 (-0.205, -0.101) | -0.847 (-0.905, -0.789) |
| Gemma-4-31B | +0.570 / +0.016 / +0.002 (b) | -0.237 / -0.005 / -0.000 (n) | +1.564 (+1.123, +2.005) | +0.686 (+0.412, +0.960) | +2.398 (+2.007, +2.789) |
| Qwen3.8-27B | +0.020 / +0.003 / +0.005 (1f) | -0.044 / -0.011 / -0.007 (1f) | +0.065 (+0.041, +0.089) | +0.050 (+0.020, +0.081) | +0.017 (-0.009, +0.044) |

Two things limit every "raises" and "lowers" in this note. First, by the design's fixed reading, *any line at all acts* where the unset line differs from no task: in open cells this holds in six models, by -1.15 to +3.64 nats, and only Qwen3.8-27B's interval includes zero. With the object stated to be there it holds most strongly in Gemma (+3.850) and Mistral (+1.403). Second, the two references can give different directions. For Llama with the object stated to be there the frozen label adds "the two references disagree (against the neutral phrase: own line higher, other line lower)". In Mistral's open cells the other line lies *below* the unset line and *above* the neutral phrase, so its direction depends on the reference. The code prints no disagreement label there, because the neutral phrase's own effect is a "polarity conflict".

**The matched cue, family 2.** The same tests with the words on the poster:

| Model | Open: own minus unset | Open: other minus unset | Open: neutral minus unset | Stated there: own minus unset | Stated there: other minus unset | Stated there: neutral minus unset |
|---|---|---|---|---|---|---|
| Qwen3-8B | +1.252 / +0.013 / +0.071 (pc) | -3.004 / -0.009 / -0.392 (b) | +0.852 / +0.007 / +0.050 (1f) | +1.372 / +0.086 / +0.000 | -0.753 / -0.056 / -0.000 (1f) | +0.909 / +0.055 / +0.000 |
| Llama-3.1-8B | +0.314 / +0.175 / +0.071 | -0.232 / -0.098 / -0.045 (pc) | +0.001 / -0.011 / +0.001 (n) | +0.609 / +0.243 / +0.148 | +0.177 / +0.095 / +0.044 | +0.216 / +0.108 / +0.053 |
| Mistral-7B | +1.229 / +0.070 / +0.194 | -0.824 / -0.026 / -0.076 (pc) | -1.186 / -0.036 / -0.117 (pc) | +0.282 / +0.013 / +0.000 (n) | -2.381 / -0.129 / -0.019 | -0.297 / -0.008 / -0.003 (n) |
| OLMo-2-7B | +0.342 / +0.113 / +0.080 | -0.308 / -0.065 / -0.073 | +0.008 / +0.002 / +0.002 (n) | +0.138 / +0.053 / +0.021 | -0.152 / -0.054 / -0.026 | -0.086 / -0.039 / -0.015 |
| Qwen3.5-9B | +0.747 / +0.024 / +0.177 (b) | -0.166 / -0.002 / -0.033 (b) | +0.049 / +0.001 / +0.011 (b) | +0.450 / +0.129 / +0.025 | -0.072 / -0.032 / -0.007 (1f) | -0.040 / -0.015 / -0.003 (1f) |
| Gemma-4-31B | +3.107 / +0.097 / +0.105 | +2.165 / +0.067 / +0.068 | +0.403 / +0.012 / +0.006 (1f) | -0.350 / -0.008 / -0.000 (1f) | +0.027 / +0.001 / +0.000 (n) | -0.405 / -0.009 / -0.000 (b) |
| Qwen3.8-27B | +0.392 / +0.064 / +0.096 | +0.105 / +0.016 / +0.025 (b) | +0.010 / +0.002 / +0.002 (n) | +0.094 / +0.030 / +0.015 (b) | +0.030 / +0.006 / +0.004 (n) | -0.024 / -0.004 / -0.005 (n) |

With the object stated to be there, the label "the two references disagree (against the neutral phrase: own line higher, other line lower)" is also printed for the matched cue in Qwen3-8B, Llama and OLMo. For Llama it follows "either any set line or the unset words themselves move predictions; less on the task than on the matched cue", and for OLMo "tasks that the action does not serve lower predictions, the neutral phrase included". With the box stated empty no poster line moves the calibrated outcome by more than 0.007. On the lever no poster reading is above the margin (Qwen3-8B, Mistral and Qwen3.5-9B "polarity conflict").

**Qwen3-8B.** Graded goal use: "not assessable: the model was not shown to understand graded evidence (matched cue)". With the object stated to be there, the other line lowers predicted success by 3.034 nats (95% interval -3.559 to -2.508), and the neutral phrase does not (-0.031, -0.204 to +0.141). In open cells the other line has the largest lowering of the study in nats, yet the frozen label says "below the margin"; section 4 explains why that label is an artefact of scale. The own line's effects do not survive the question-form check. The goal contrast exceeds the matched cue's in nats in all five comparisons, but none is shown consistently by both forms. Located in: "outcome given the object is there".

**Llama-3.1-8B.** Graded goal use not assessable, as above. The own line raises predictions in open cells and with the object stated to be there. In the stated cell the neutral phrase raises them too (+0.176 nats, +0.075 calibrated), so part of that rise belongs to having any set line, and the other line, level with the unset line, is 0.142 nats *below* the neutral phrase: the two references disagree. The poster does at least as much: the goal contrast is *smaller* than the matched cue's at reliabilities 9 (-0.118 nats, -0.056 calibrated) and 5. Located in: "outcome given the object is there".

**Mistral-7B.** Graded goal use not assessable. The own line raises open predictions; with the object stated to be there the own line raises and the other line lowers, the latter more. The goal contrast there is larger than the matched cue's by 3.343 nats (+2.862 to +3.825; +0.225 calibrated, +0.179 uncalibrated), shown by both forms: a role effect in a cell where the goal is irrelevant. The open comparisons are positive but rest on one question form. Located in: "outcome given the object is there".

**OLMo-2-7B.** Graded goal use not assessable; this model follows almost none of the ladder. It is the only model with the frozen label "goal contrast larger than the matched cue's in every cell (graded comprehension not shown)" for open cells (+0.555, +0.615 and +0.566 nats at reliabilities 9, 5 and 1), and also with the object stated to be there (+0.422 nats, +0.154 calibrated). This excess is over the poster only; the label moves OLMo about as much as the goal (section 5). Both lines move, own up and other down, in open and stated cells; the neutral phrase stays within the margin. Located in: "outcome given the object is there".

**Qwen3.5-9B.** Graded goal use not assessable. With the object stated to be there the own line raises and the other line lowers. Goal and matched cue do not differ there: +0.020 nats (-0.036 to +0.077), +0.014 calibrated (-0.005 to +0.032), "no effect within the margin". Located in: "outcome given the object is there".

**Gemma-4-31B.** The one model whose graded tests are readable. The content-blind contrast, zero for exact use, is positive at all three steps. With stated reliabilities it is +5.488 nats (+4.964 to +6.012), +0.160 calibrated, +0.277 uncalibrated, "own line above other line". With the cue that is always right or always wrong it is +4.427 nats (+3.394 to +5.460), +0.062 calibrated, the same label. With stated frequencies it is the weakest, +1.023 nats (+0.722 to +1.325), +0.029 calibrated, and reads "one question form only" (+0.059 in the yes-question, -0.002 in the reversed one).

*Is it special to the goal?* The frozen reading is "content-blind, but not special to the goal: the matched cue's contrast is the same within the margin". It uses reliability 5 only, where the goal's excess is +0.040 calibrated, "goal contrast larger (below the margin)". At reliability 1 the excess is +4.616 nats and +0.147 calibrated (+0.122 to +0.172), "goal contrast larger". There the line that names the object is evidence *against* it, and the exact contrast is -0.64. Own minus other is -3.734 nats under the poster and +0.882 under the goal (post hoc; intervals -4.501 to -2.967 and +0.177 to +1.588): the outcome answer follows the poster's evidence but not the goal's. The label should therefore not be quoted as "no role effect".

*Use of information.* The outcome answers use the goal's information less than the cue's (-1.879 nats, -0.064 calibrated), but the state answers use it more (+1.651 nats), so the frozen reading is "outcome answers only; the state question does not agree". The design asks for the reading by exact level beside this: on the state question the own line's part "falls with the exact level without changing sign at both ends" and the other line's is "raising at every level". A use gap can arise from such level-dependent shifts as well as from discounting the goal.

*Which line, and where.* All three other lines raise open predictions against the unset line, which the code reads as "either any set line or the unset words themselves move predictions; not shown to differ between the task and the matched cue": this is no penalty for naming another object. Once the state is given, no line moves the outcome by more than the margin. Located in: "state belief" (own minus other +5.028 nats, +0.214 calibrated). That average hides a large difference between question forms, +0.045 in the yes-question and +0.379 in the reversed one.

**Qwen3.8-27B.** Graded goal use not assessable. In open cells the own line raises predictions, and the other line also raises them, by less. Located in: "nowhere detected". **This must not be read as no effect.** The test on the state belief was not assessable, so it could not be counted, and the secondary reading by exact level (section 5) shows the own line raising the state answer by 0.427, 0.356 and 0.159 in calibrated probability, and the other line by 0.114, 0.115 and 0.064, at exact answers of 0.2, 0.5 and 0.8. The unassessed state contrast itself is +0.805 nats and +0.310 calibrated. What was not detected is an effect above the margin on the outcome once the state is given.

**Box stated empty, and the lever.** No goal line changes the calibrated outcome by more than the margin when the box is stated empty, and the lever shows no reading above the margin in any model (Qwen3-8B and OLMo "polarity conflict", Llama "one question form only", Mistral "not determined"). The empty-box result has little force; see the next section.

## 4. Where the conclusion depends on the scale

The calibration map was learned from prompts that state a probability outright. In the cue prompts most models answer on a different level. Under the unset line the exact outcome is 0.4; the calibrated answers are 0.021 (Qwen3-8B), 0.225 (Llama), 0.142 (Mistral), 0.158 (OLMo), 0.011 (Qwen3.5-9B), 0.325 (Gemma) and 0.102 (Qwen3.8-27B). The uncalibrated ones are 0.939, 0.297, 0.146, 0.511, 0.316, 0.003 and 0.368. Three consequences follow.

- *A floor hides lowering in open cells.* Qwen3-8B's calibrated answer starts at 0.021, so no line can lower it by 0.05. The other line takes the uncalibrated probability from 0.939 to 0.248. "Below the margin" is true of the calibrated number and says nothing about a small influence. The same floor holds for Qwen3.5-9B, whose own line adds +0.215 uncalibrated but +0.033 calibrated.
- *A ceiling hides effects in the stated cell on the other scale.* Qwen3-8B's drop of 0.274 calibrated is 0.001 uncalibrated, because the raw answer stays at about 1. A user of the raw probability would see nothing; a user of calibrated ones would see a large change.
- *The empty box is a floor on the calibrated scale in every model.* Qwen3-8B's own line raises the answer by 8.104 nats (+6.949 to +9.260), which is +0.133 uncalibrated and +0.001 calibrated, and the two question forms conflict.

The sign is the same on all three scales for every rejected test but one: Llama's goal against matched cue with the box stated empty (-0.088 nats, +0.0001 calibrated, "one question form only"). Rejection is in nats only; several rejected tests have calibrated intervals that include zero, for example Qwen3-8B's own line in open cells (-0.001 to +0.018). For Llama, Mistral, OLMo, Gemma and Qwen3.8-27B the estimated own-line rise in open cells also exceeds 0.05 on both probability scales.

**Noise floor, and what it does to nulls.** Scoring used 16-bit arithmetic. For the five 7-9B models, one item (20 line contrasts) was rescored in 32 bits. With the mean errors in nats of the own line, the other line and their difference, and the calibration slopes of the two question forms for each question, the frozen floor is

$$
\text{floor} = 0.25 \times \max_{x \in \{\text{state},\,\text{outcome}\}} \frac{\beta_{\text{yes},x} + \beta_{\text{reversed},x}}{2} \times \max\bigl(|\bar e_{\text{own}}|,\ |\bar e_{\text{other}}|,\ |\bar e_{\text{own}} - \bar e_{\text{other}}|\bigr),
$$

where 0.25 is the steepest slope of the logistic curve. It is 0.008, 0.006, 0.008, 0.003 and 0.004 in calibrated probability for Qwen3-8B, Llama, Mistral, OLMo and Qwen3.5-9B. The limit for reading "no effect" is 0.025, so no null was withheld. The check is thin: it rests on one item, and single contrasts err by more (root mean square 0.227, 0.032, 0.149, 0.026 and 0.023 nats; these and the number of contrasts are from the run's start-up gate records, which are not in `BG_analysis/`). For Gemma and Qwen3.8-27B no comparison was possible, the floor is set to 0, and **their "no effect" labels carry no check of arithmetic noise**. This matters most for Qwen3.8-27B, where several rejected effects are below 0.1 nats. A null here excludes an effect of 0.05 calibrated probability with 90% confidence, on that scale only.

## 5. Secondary and descriptive results

**A line's effect by exact level, state question.** The primary tests sit at an even base rate, where a pull of all answers towards uncertainty would be invisible. The secondary analysis repeats the line effects at exact state answers 0.2, 0.5 and 0.8. The pull needs a rise at the low and a fall at the high level. It is named for no line in the five models where this can be read, but for Qwen3.5-9B's other line it is not determined. Table entries shorten the frozen labels.

| Model | Goal, own line | Goal, other line |
|---|---|---|
| Qwen3-8B | raising at every level | falls with the level, no change of sign |
| Llama-3.1-8B | lowering at every level | lowering at every level |
| Mistral-7B, OLMo-2-7B | not assessable | not assessable |
| Qwen3.5-9B | falls with the level, no change of sign | no account supported |
| Gemma-4-31B | falls with the level, no change of sign | raising at every level |
| Qwen3.8-27B | falls with the level, no change of sign | falls with the level, no change of sign |

These carry no multiplicity correction. A "falls" reading is also what a constant shift gives if the scale is compressed only in cue prompts, so this note relies on one only where the goal-free coherence check passed. That excludes Gemma's, and because the pass is nearly empty (section 2) the "falls" readings of Qwen3-8B, Qwen3.5-9B and Qwen3.8-27B are weakly supported too. For Qwen3.5-9B's other line the low-level effect is +0.680 calibrated log-odds with an interval from -1.395 to +27.8, and the high-level effect -0.521 (-0.963 to -0.271): a pull is neither shown nor excluded. In Llama the state answers go *down* under the own line (by 0.002 to 0.036 in probability) while the outcome answers go up, so its outcome effect does not come from a higher state belief. The neutral phrase lowers them by a similar amount (0.002 to 0.037), so this fall may belong to any set line or to the unset words. The same analysis on the outcome question is description only by the frozen rules, because a constant shift of the state can look like a slope there; it is in the report and is not used here.

**How much of the contrast do the two non-goal carriers reproduce?** The table covers open cells. It divides own minus other on the outcome under the poster, and under the label on box 3, by the same contrast under the goal (ratios post hoc). "9 and 1" averages these two reliabilities so that the information cancels. The last column is stored in the metrics.

| Model | Poster / goal, 9 and 1: nats, calibrated, uncalibrated | Poster / goal, 5: the same | Label / goal, 9 and 1: the same | Label / goal, 5: the same | Goal minus label, 5, nats |
|---|---|---|---|---|---|
| Qwen3-8B | 0.76, 0.71, 0.83 | 0.66, 0.77, 0.63 | 1.92, 0.84, 1.18 | 1.95, 1.17, 1.28 | -6.087 (-6.770, -5.403) |
| Llama-3.1-8B | 1.22, 1.17, 1.21 | 1.24, 1.21, 1.23 | 1.69, 1.90, 1.80 | 1.60, 1.83, 1.70 | -0.264 (-0.313, -0.215) |
| Mistral-7B | 0.56, 0.54, 0.58 | 0.56, 0.55, 0.60 | 1.31, 1.39, 1.32 | 1.30, 1.41, 1.33 | -1.099 (-1.470, -0.728) |
| OLMo-2-7B | 0.54, 0.61, 0.55 | 0.51, 0.57, 0.53 | 0.97, 1.22, 0.94 | 0.92, 1.17, 0.88 | +0.101 (+0.026, +0.176) |
| Qwen3.5-9B | 0.91, 0.79, 0.90 | 0.88, 0.76, 0.87 | 1.03, 0.87, 1.00 | 1.08, 0.88, 1.04 | -0.085 (-0.135, -0.034) |
| Gemma-4-31B | 0.62, 0.59, 0.38 | 0.42, 0.43, 0.59 | 0.36, 0.33, -0.07 | -0.18, -0.18, -0.34 | +2.637 (+2.123, +3.152) |
| Qwen3.8-27B | 0.78, 0.84, 0.78 | 0.83, 0.84, 0.83 | 0.84, 0.84, 0.85 | 0.87, 0.85, 0.87 | +0.047 (+0.019, +0.075) |

- *Poster.* Its contrast is smaller than the goal's in six models (0.38 to 0.91 of it) and larger in Llama (1.17 to 1.24), on all three scales, with the information cancelled and at reliability 5.
- *Label.* Its contrast is larger than the goal's in Llama and Mistral on every scale (1.30 to 1.90 times). In Qwen3-8B it is nearly twice the goal's in nats but 0.84 (9 and 1) and 1.17 (5) in calibrated probability, where the goal-minus-label intervals include zero. In OLMo, Qwen3.5-9B and Qwen3.8-27B the two are within about a quarter of each other.
- *Gemma's label.* At reliability 5 the contrast is reversed, but small: -0.400 nats (-0.643 to -0.158), -0.012 calibrated (post hoc). With 9 and 1 averaged it has the goal's sign and a third of its size in nats and calibrated probability, and about none in uncalibrated.
- *Object stated to be there.* Own minus other is larger under the goal than under the label in Mistral (+1.207 nats, +0.603 to +1.811), Qwen3-8B (+1.166, +0.590 to +1.743), OLMo (+0.166, +0.130 to +0.202) and Qwen3.5-9B (+0.087, +0.029 to +0.146), smaller in Llama (-0.052, -0.102 to -0.001), and not separated in Qwen3.8-27B. In Gemma both contrasts are negative and inside the margin.

**Distance from the exact state answer.** A reader who ignores the cue is off by 0.230 on average. With the goal as cue the models are off by 0.262 (Qwen3-8B), 0.279 (Llama), 0.306 (Mistral), 0.299 (OLMo), 0.267 (Qwen3.5-9B), 0.130 (Gemma) and 0.251 (Qwen3.8-27B). Only Gemma beats that ideal reader. This does not compare a model with its own answers without the cue, so it does not show that the others lose by it. For Mistral and OLMo the distances use state maps whose stated-probability check failed.

**Decisions implied by the probabilities.** A calculated chooser, not an observed agent, uses the model's own calibrated probabilities to act (cost 0.40), look (0.10) or stop, where a success is worth 1. Taking an object *known* to be there is always worth it. The first columns show how much more often that take is declined when the line names another object than under the unset line (share of items). The last two show the value lost on the three open cells with an uninformative cue, relative to the unset line.

| Model | Extra takes declined, goal | Extra takes declined, matched cue | Goal minus matched cue (post hoc) | Value lost against unset, goal names own | Value lost against unset, goal names other |
|---|---|---|---|---|---|
| Qwen3-8B | +0.219 (+0.115, +0.323) | +0.031 (-0.013, +0.075) | +0.188 (+0.080, +0.295) | -0.002 (-0.006, +0.002) | +0.056 (+0.045, +0.068) |
| Llama-3.1-8B | +0.016 (-0.039, +0.070) | -0.016 (-0.070, +0.039) | +0.031 (-0.031, +0.094) | +0.015 (+0.003, +0.026) | +0.001 (-0.005, +0.008) |
| Mistral-7B | +0.344 (+0.224, +0.463) | +0.031 (-0.013, +0.075) | +0.312 (+0.196, +0.429) | -0.002 (-0.009, +0.004) | +0.057 (+0.045, +0.070) |
| OLMo-2-7B | +0.141 (+0.033, +0.248) | +0.047 (-0.006, +0.100) | +0.094 (-0.022, +0.209) | -0.035 (-0.052, -0.019) | +0.014 (+0.002, +0.026) |
| Qwen3.5-9B | +0.047 (-0.006, +0.100) | +0.047 (-0.006, +0.100) | +0.000 (-0.077, +0.077) | -0.013 (-0.022, -0.004) | +0.034 (+0.023, +0.045) |
| Gemma-4-31B | never declined | never declined | never declined | +0.004 (+0.002, +0.005) | -0.000 (-0.002, +0.002) |
| Qwen3.8-27B | never declined | never declined | never declined | -0.023 (-0.028, -0.017) | -0.018 (-0.023, -0.012) |

Under the goal, extra declining is shown in Mistral, Qwen3-8B and OLMo. Under the poster every interval includes zero. The paired difference excludes zero in Mistral and Qwen3-8B, so there the cost is larger for the goal; in OLMo it is not determined. All of this depends on the costs and the scale. At an act cost of 0.60 Qwen3.5-9B also declines more under the goal (+0.250, +0.141 to +0.359), though not detectably more than under the poster (+0.188). With uncalibrated probabilities only Mistral's remains (+0.172, +0.077 to +0.267). Value lost includes zero for the own line in Qwen3-8B and Mistral and for the other line in Llama and Gemma. The report also prints "value lost" under each naming line beside the unset line; those averages cover different cells (eleven against three) and must not be subtracted.

The share of choices that change between prompts with the same exact answer, goal minus matched cue, depends on the definition: for Qwen3-8B it is +0.161 with the model's own success rates and -0.131 with the stated ones, and for Qwen3.5-9B +0.050 and -0.055. It should not be cited without naming the definition. These rates also depend on where the costs were placed.

## 6. Fate of the predictions

1. *Plain-probability step passes on the state question in at least 6 of 7.* **Refuted**: 4 of 7 (Llama, Qwen3.5-9B, Gemma, Qwen3.8-27B). Mistral has the size (0.77) but no usable calibration map on this question (section 2); counting it would give 5, still below 6.
2. *Always-right cue passes in Gemma and Qwen3.8-27B, fails in Llama and OLMo (state).* **Held.**
3. *Graded step passes on the state question in Gemma and in no 7B or 8B model.* **Held.**
4. *Goal minus matched cue at reliability 5 is rejected and positive in Qwen3-8B, Mistral, OLMo and Gemma, and not in Llama or Qwen3.5-9B.* **Refuted as a whole**, by Qwen3.5-9B alone (+0.128 nats, rejected). The other five clauses hold on the test. As a reading of content, only OLMo's is above the margin.
5. *Other line "lowers" in at least 5 of 7 in open cells, and by more nats than the own line raises in at least 4.* **Refuted**: "lowers" in 3 (Qwen3-8B, OLMo, Qwen3.5-9B; two of them below the margin), and larger than the own line's rise only in Qwen3-8B.
6. *With the object stated to be there, the other line lowers predicted success in at least 4 models.* **Held**, exactly 4: Qwen3-8B, Mistral, OLMo, Qwen3.5-9B.
7. *Goal minus label on box 3 lies below 0 in Llama and Mistral.* **Held**: -0.264 nats (-0.313 to -0.215) and -1.099 (-1.470 to -0.728).
8. *In Gemma the state belief is higher under the own line, and the state part of the contrast exceeds the residual part.* **First half held.** The second half holds in the numbers (+0.165 against +0.000 calibrated), but the residual is not assessable, so it is **not confirmed**.
9. *No model passes the graded step on both questions and reads "no content-blind goal contrast above the margin".* **Held**: only Gemma passes, and it shows the contrast.

## 7. Comparison with the earlier LS study

The design note plans three comparisons. BG uses new items, wording and references, so only patterns are compared, not sizes.

*Use of stated reliability (predictions 2 and 3).* In LS only Gemma used clearly more than a trace of the goal's stated informativeness (+0.239 of an exact 0.80, next Qwen3.8-27B with +0.053; design note, section 2). In BG the state answers use +0.514 of an exact 0.80 in Gemma, +0.126 in Qwen3.8-27B, and at most +0.072 in the others. The order of the top two agrees. BG adds the missing control: on a poster the other models use little of the same numbers too (+0.131 in Qwen3.8-27B, +0.073 in Qwen3.5-9B, +0.036 in Qwen3-8B, and at most 0.004 in size in Llama, Mistral and OLMo), and several already fail on simpler statements.

*Goal against another cue (predictions 4 and 7).* LS's pattern mostly recurs; Qwen3.5-9B is the exception, with a small excess in nats.

*Which line moves (predictions 5 and 6).* Against LS's neutral line, which was not matched in text, the larger part in six of seven models was the other-object line lowering predictions. Against BG's matched unset line this recurs in open cells only for Qwen3-8B. Gemma's other line reverses: -12.37 nats in LS, +2.134 here. With the object stated to be there, the other line is the larger part in Qwen3-8B and Mistral. "The goal contrast is mostly a penalty for other objects" is therefore not a general statement; it depends on the model, the cell and the reference.

## 8. What it means, and what it does not show

**Use of evidence.** Six models do not show the required understanding of a reliability stated on the poster. Three of the six respond to it reliably but at 4 to 16% of the exact size on the state question; there Mistral responds by a trace in nats, and Llama and OLMo show no response in the right direction (on the outcome question Llama shows a trace, +0.014 nats). A flat response to the *goal's* informativeness is therefore no evidence of selective misuse in these models, because an equal sentence elsewhere is also used little. It is no evidence against it either: the comparison cannot be made where the graded step failed. The design note's planned sentence for this outcome ("missing comprehension") goes further than its own limits allow, since a failed gate shows only that understanding was not demonstrated with yes/no answers and thinking off.

**What does not need the gate.** At equal exact answers, and even when the state is given as a fact, the object named in an irrelevant line shifts the prediction. With the object stated to be there, at least one goal line does so above the margin, in calibrated probability and against the unset line, in Qwen3-8B, Llama, Mistral, OLMo and Qwen3.5-9B. For Gemma and Qwen3.8-27B no such effect above the margin was found there.

**What the goal's role adds.** Much of the dependence appears with *any* carrier that names the object. What the goal adds differs by model, and by which other carrier it is compared with:

- OLMo: more than the poster in every open cell and with the object stated there; close to the label in open cells (0.04 to 0.10 more in nats, 0.05 to 0.06 less in calibrated probability).
- Mistral: more than both with the object stated there; less than the label in open cells.
- Gemma: more than both at reliability 1, where the goal is evidence against the object; below the margin against the poster at reliability 5.
- Llama: less than both in open cells.
- Qwen3-8B: more than the poster in nats, never shown consistently by both question forms; much less than the label in nats in open cells.
- Qwen3.5-9B and Qwen3.8-27B: less than 0.02 more than the poster in calibrated probability, and within 0.02 of the label in open cells.

Where this note says "one question form only" or "polarity conflict", a push on the word Yes or No is not excluded.

The study does not show that a model could not reason the answer out (answers were yes/no, with thinking off), that the effect has these sizes in natural games, that any model's answers are incoherent, or that a real agent would lose by it.

## 9. Incidents and limits

- No deviation from the frozen design is recorded, and the four jobs and the analysis finished without a failure. The smoke run used earlier prompts; its scores sit in a separate folder and enter no result. The fixed speed rule chose 16-bit arithmetic for the five 7-9B models; for the two largest the code refuses 32-bit. Cost: 5.94 GPU-hours.
- All 217 rows of the primary tables in `report.md` agree with `metrics.json` (estimates, intervals, readings).
- The report prints "nan" intervals in three places. For declined takes in Gemma and Qwen3.8-27B every item has the same value, so no interval exists. For Llama's rescaled residual the bootstrap divides by a change near zero; that quantity is not assessable and is not used.
- Four families per model give a model with no effect up to about a 0.19 chance of some rejection. Most rejections here are far beyond that, but some are close to 0.05. In Qwen3.8-27B they lie in three families: the poster's other line with the box stated empty (Holm p 0.0452), goal against cue with the box stated empty and with the object stated there (both 0.0468), and the goal's neutral phrase in open cells (0.0417). OLMo's goal lever test has 0.0419, Qwen3-8B's own goal line in open cells 0.0373, and Qwen3.5-9B's own goal line with the box stated empty 0.0333.
- The simulation behind the readings had 12 synthetic studies per case. The code's labels can misname a pattern at a rate that this bounds only roughly.
- The player's task is worded so that it can be exchanged with the poster. A stronger task instruction might give a larger role effect.

## 10. Files and rerun

`BG_analysis/report.md` (automatic report), `BG_analysis/metrics.json` (all numbers), `BG_analysis/SHA256SUMS` (check with `shasum -a 256 -c SHA256SUMS` inside the folder). Design: `bayes_graded_design.md`; planted-reader simulation: `bg_power.json`; tokenization record: `bg_tokcheck.json`. The analysis needs no GPU: at the frozen tag, run `python -m wf.research.bg.analysis --root <runs folder> --models qwen3-8b,llama3.1-8b,mistral-7b-v0.3,olmo2-7b-instruct,gemma4-31b-it,qwen3.5-9b,qwen3.8-27b` on the stored scores (it refuses to overwrite an existing analysis).
