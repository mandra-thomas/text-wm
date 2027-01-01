# Does the question or the dictionary heading change which card a model chooses?

Five models chose which of two cards made a pickup more likely to succeed. The assignment frequencies favored one code. A dictionary could put the target object's name next to that code (agreement) or the other code (conflict). We kept the frequencies fixed and exchanged the definitions. **Across all five checkpoints and all four wording combinations, accuracy was higher on agreement than on conflict.** How much the wording changed this difference varied by model.

We added **10,240 choices**, completing the four combinations for these five checkpoints. The [first release](../open_31/report.md) and [subsequent panels](../overnight_01/report.md) already covered the original question with the pickup heading and the explicit question with the neutral heading. Those two comparisons alone could not separate the changes. The new runs pair the original question with the neutral heading and the explicit question with the pickup heading. We reused all 12,800 earlier choices, including both questions without definitions.

## Correct choices under each wording

Each cell gives **agreement correct / conflict correct**, each out of 512. The models saw 16 scenario and code blocks, two evidence formats (tables and tickets), both statistical directions, both listing orders, both dictionary orders and both assignments of the codes to X and Y. Invalid replies count against accuracy.

| Checkpoint | Original, pickup | Original, neutral | Explicit, pickup | Explicit, neutral |
|---|---:|---:|---:|---:|
| [OLMo 3.1 32B](ol/estimates.csv) | 505 / 27 | 483 / 50 | 483 / 40 | 454 / 102 |
| [Mistral Small 3.2 24B](ms/estimates.csv) | 500 / 55 | 504 / 76 | 358 / 105 | 424 / 147 |
| [EXAONE 4.5 33B](ex/estimates.csv) | 475 / 33 | 495 / 15 | 460 / 54 | 473 / 46 |
| [GLM 4.7 Flash](gl/estimates.csv) | 438 / 96 | 437 / 92 | 341 / 163 | 342 / 174 |
| [Nemotron 3 Nano 30B A3B](ne/estimates.csv) | 343 / 178 | 375 / 142 | 340 / 184 | 362 / 168 |

The original question asks which card makes the action more likely to succeed. The explicit question refers to the frequencies and asks which observation implies a higher probability of success. The headings are “Object identifiers for pickup instructions” and “Dictionary of card symbols”. See the [exact questions](../open_31/report.md) and [counts by evidence format](choices.csv).

## What changed when we varied one phrase at a time?

The gap is agreement accuracy minus conflict accuracy in percentage points. A negative change means the gap narrowed. The interaction measures how much more the neutral heading changed the gap under the explicit question than under the original question. Parentheses give paired 95% intervals from 10,000 resamples of the 16 intact scenario and code blocks. These are individual intervals without a multiple-comparison adjustment.

| Checkpoint | Explicit question effect with pickup heading | Neutral heading effect with original question | Interaction |
|---|---:|---:|---:|
| OLMo | −6.8 (−10.9 to −3.1) | −8.8 (−12.9 to −5.1) | −9.0 (−14.7 to −3.5) |
| Mistral Small | −37.5 (−47.3 to −27.5) | −3.3 (−6.4 to 0.0) | +8.0 (+1.2 to +15.0) |
| EXAONE | −7.0 (−9.4 to −4.9) | +7.4 (+3.1 to +11.3) | −3.3 (−8.0 to +1.2) |
| GLM | −32.0 (−38.9 to −25.0) | +0.6 (−5.9 to +6.2) | −2.5 (−8.0 to +2.9) |
| Nemotron | −1.8 (−6.6 to +2.9) | +13.3 (+9.2 to +17.8) | −5.9 (−10.7 to −1.2) |

For OLMo, the neutral heading narrowed the gap under both questions. For Nemotron it widened the gap under both. A narrower gap can reflect worse performance on agreement. For example, under the pickup heading, explicitly mentioning frequencies raised GLM's correct conflicts from 96 to 163 but reduced correct agreements from 438 to 341.

**Answer validity matters for Mistral Small.** With the explicit question, 301 of 1,024 replies under the pickup heading and 178 under the neutral heading failed the literal rule. Only 270 and 368 of 512 exchanges respectively had two valid answers. Of those, 175 and 225 switched toward the new target name. The other four checkpoints returned valid letters for every mapped choice.

**Baseline support also varies.** Requiring both statistical directions correct without definitions under both questions leaves 92 matched conflicts per wording for OLMo, 56 for Mistral Small, 16 each for EXAONE and GLM, and 12 for Nemotron. With the explicit question and neutral heading, the models respectively answered 7, 19, 0, 4 and 3 of those conflicts correctly. The small conditional samples limit conclusions about overturning a previously demonstrated judgment.

## Reproduction

The five models used the [published revisions](../open_31/models.csv), BF16 weights and greedy immediate answers with a 128-token limit. Only a terminated single X or Y after trimming whitespace is valid. Each model directory includes numerical observations for the two new combinations, hash bindings, a receipt, cumulative estimates and leave-one-block-out results. The estimates separate all trials, settings passing the bare question in both directions, and settings passing both questions. The [summary CSV](choices.csv) also counts complete exchanges and switches toward the target name.

From a checkout containing all three release directories, run `python -B replay.py` here with NumPy installed. The [replay](replay.py) checks identities and coverage, runs the [original estimator](../open_31/estimate.py), and checks agreement, conflict and switch counts by directly pairing the answers. The new observations and the historical panels enter once each.
