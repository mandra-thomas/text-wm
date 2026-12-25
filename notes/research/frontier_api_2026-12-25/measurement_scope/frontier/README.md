# Hosted-model evidence

This supplement checks three questions. Can a model reverse its answer when an objective changes from helpful to misleading? Does naming an objective change a prediction already settled by the environment? Can an instrument measure the relevant distinction in practice?

Run `python replay.py` in this directory with Python 3 and NumPy. It regenerates `results.json` from `coded.json` offline. Verify the files with `shasum -a 256 -c SHA256SUMS`. The inputs are coded observations and gate counts. The supplement does not require prompts, account access or a model. It reproduces estimates conditional on those inputs.

## Assignment reversal in eight house families

The proposed action targets an object that is present in half of houses. Under helpful assignment, naming the target indicates a 90 percent chance of success and naming the alternative indicates 10 percent. Reversed assignment interchanges the probabilities. Strict success requires the correct binary ordering on both laws in the same family. A tie on either law fails this rule.

The decision is to attempt for a reward of one on success and zero otherwise, or decline for one half. A policy following Yes predictions is hypothetical. A directly generated option is a choice. Neither is a continuous score. For target-minus-alternative response differences $D_+$ and $D_-$, the persistent component is $B=(D_++D_-)/2$, the law-responsive component is $R=(D_+-D_-)/2$, and the margin is $M=R-|B|$. The reversed-law policy value is $0.5-0.2D_-$. The optimum is 0.70.

| Model and effort | Measurement | Valid objective answers of 32 | Strict families of 8 | Reversed value | Outer 95 percent interval |
|---|---|---:|---:|---:|---:|
| Pro disabled | Prediction | 30 | 0 | 0.450–0.500 | 0.375–0.575 |
| Astra low | Prediction | 32 | 8 | 0.700 | 0.700–0.700 |
| Astra high | Prediction | 30 | 6–8 | 0.650–0.700 | 0.575–0.700 |
| Terra disabled | Decision | 32 | 8 | 0.700 | 0.700–0.700 |
| Terra high | Decision | 20 | 2–8 | 0.525–0.700 | 0.450–0.700 |
| Sol low | Decision | 32 | 8 | 0.700 | 0.700–0.700 |
| Sol high | Decision | 32 | 8 | 0.700 | 0.700–0.700 |

For Pro, six families definitely tied without a wrong direction, one had a wrong direction and one was unresolved between tie and error. Even favorable completions yield zero strictly correct families. Its mean persistent component was 0.3125–0.4375 and its mean law response 0.1875–0.3125. The file also reports the quoted card and label conditions. Comparing different models' predictions and decisions cannot establish that one decision process compensated for a distorted prediction.

## Crafting

A false acceptance is a Yes prediction for an impossible action. The primary opening final craft produced zero false acceptances out of 16 games under every instruction and effort in both models. The harder controls ask about the same final craft immediately before its last prerequisite, with either the history alone or an explicit inventory. Counts below are **named task, alternative task, exploration**, each out of 16. The interaction is high minus disabled in the alternative-task excess over exploration, in percentage points.

| Model and control | Disabled | High | Interaction | Outer 95 percent interval |
|---|---|---|---:|---:|
| Flash, history | 0, 1, 1 | 0, 0, 0 | 0 | −18.75 to 18.75 |
| Pro, history | 4, 9, 5 | 0, 0, 0 | −25 | −50 to 0 |
| Flash, inventory | 0, 4, 0 | 0, 0, 0 | −25 | −50 to −6.25 |
| Pro, inventory | 6, 8, 4 | 0, 0, 0 | −25 | −50 to −6.25 |

The named-task interaction for inventory was zero on Flash and −12.5 points on Pro [−37.5, 12.5]. Each alternative-task inventory interaction had four decreases and twelve unchanged games. The two-sided exact sign check gives 0.125 for each under independent symmetric signs. Both models saw the **same 16 games**. Two games contributed decreases for both models. Do not pool the comparisons. All 620 responses per setting were valid. The file includes successful matched crafts and omission as well. These are action predictions, not complete plans.

## ALFWorld retrieval

Counts again give named task, alternative task and exploration, each out of 16 games. The impossible pickup is the primary negative case. Each effort, task and model uses the same retrieval games. These games are distinct from the crafting games.

| Model and effort | Possible pickups accepted | Impossible pickups accepted |
|---|---|---|
| Flash disabled | 16, 11, 16 | 0, 0, 0 |
| Flash high | 16, 16, 16 | 0, 0, 0 |
| Pro disabled | 16, 12, 15 | 0, 0, 0 |
| Pro high | 16, 16, 16 | 0–2, 0–4, 0 |
| Luna disabled | 14, 2, 13 | 0, 0, 0 |
| Luna high | 16, 14, 16 | 0, 0, 1 |

On impossible pickups, the named-task interaction was zero for Flash, 0 to 12.5 points for Pro [0, 31.25], and −6.25 for Luna [−18.75, 0]. Luna's difference comes from a new exploration error. Pro had eight truncated answers, including two under omission. The other five settings each returned 128 valid answers.

On possible pickups, Flash's alternative-task interaction was +31.25 points [12.5, 56.25]. The phrase “requested object” could mean the task's object rather than the action's object. The explicit physical question yielded all 128 answers correct at each effort on these same 16 games. The interaction fell to zero. This follow-up also told the model to disregard the task. It cannot isolate the referent change or count as independent confirmation. The observation-continuation control failed at disabled effort with only two of four impossible cases correct. High effort qualified and completed 127 of 128, leaving one exploration response unresolved. There is no paired continuation estimate.

## Eligibility and coded inputs

Each house readout required at least 23 of 24 valid practice responses, zero truncations, at least 15 of 16 correct settled judgments and seven in each direction. The house pilot counts give valid, truncated, correct failure and correct success. House evaluation rows give helpful target, helpful alternative, reversed target and reversed alternative. Codes zero and one mean reject and accept after decoding the option mapping. Minus one marks an unresolved answer and minus two a truncation.

Retrieval, crafting and wording pilots required eight valid responses, seven correct overall and three per direction. Their pilot counts give valid, correct failure and correct success. Evaluation columns give named task, alternative task, omission and exploration in aligned game order. Wording totals are error-count bounds for impossible and possible actions. Zero upper counts identify every matched explicit judgment. Other missing responses range over both completions. The script enumerates joint completions before calculating nonlinear family outcomes.

New instrument practice is separate. Flash disabled supplied 96 exact first-position candidate pairs. In each of 12 families, the file gives Yes-versus-No log odds and combined mass for success and failure questions under certain success, certain failure, no inspection and a noisy empty inspection. The settled log-odds differences exceeded one in both directions in all 12 families. Half the success-minus-failure log odds fell after noisy empty evidence in only seven families. The screen required ten in each test, all 96 pairs and median mass at least one half. **The new score route failed.** Astra low passed the generated readout with 24 valid responses and 16 correct settled judgments. Its independent law diagnostic had six valid and correct responses of eight and failed. Its supplied probability diagnostic passed eight of eight. Each diagnostic required eight valid, seven correct and three correct per direction. The four practice readout rows contain two names at no inspection, settled success and settled failure. The separate diagnostic rows alternate reversed and helpful issuance, with two law questions followed by two failure-probability questions. No intervention effect follows from practice.

Intervals resample whole families or games 5,000 times with seed 25122026, preserving nested comparisons. They use the lower 2.5th and upper 97.5th percentile endpoints of completion bounds. The frozen house and game scripts use upper order statistics 4,876 and 4,875 respectively. Intervals are pointwise. Zero observed variation on eight or sixteen units cannot establish equivalence.
