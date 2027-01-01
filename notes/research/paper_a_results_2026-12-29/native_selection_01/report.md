# When the chosen instruction predicts where to look

In released ALFWorld placement games the target is never initially at its requested destination. Both models usually shift their scores in the useful direction. A simple instruction-based rule does at least as well on this search menu. At required processing stations Gemma often shifts the other way. These are exploratory contrasts on selected tasks. They do not isolate the mechanism behind the controlled dictionary effect.

## Completed answers first

The [matched reasoning panel](../followup/report.md) covers 10 search games on five floorplans. Both models answered the positive inspection question correctly in all five named-destination cases with or without the instruction. At the five comparison sites each was correct on two in each condition. Using the two separately generated positive answers to choose where to go, both models hit on 30% of first visits with the task and 25% without. The paired gain is 5 percentage points with a floorplan interval of 0 to 15. Avoiding the destination hits on 50%. The generated policy costs 1.90 versus 1.95 commands blind and 1.70 for avoidance. Equal answers split the decision evenly. These are expected outcomes of a policy built from Yes/No replies. No model was asked to choose directly between the two sites. The small panel cannot establish a reasoning advantage.

## What the instruction predicts

Of 6,880 trials after removing the training-validation convenience partition, 1,862 are unsupported and 1,193 unsolvable. The 3,825 retained games span 112 floorplans, with 3,551 training, 140 seen validation and 134 unseen validation games. We rechecked 19,618 file digests and reconciled 176 previously verified traces in 88 pairs from 172 distinct games and 63 floorplans. These checks used archived simulator records. The states precede any inspection. The search paths use the recorded legal go-to and optional open commands. Counts refer to directly placed target objects at listed locations.

For each event, match floorplan, target class and listed site inventory. For destination and final-location questions also fix task type and candidate location. For the count and processing comparisons hold final destination fixed. Compare one versus two requested items, or the named operation versus another operation. Keep strata with both arms. Within each stratum the marginal baseline pools all observations in their observed proportions, without seeing which instruction was drawn. The alternative baseline uses only the other arm. Average strata equally. Neither baseline is the prevalence across arbitrary household games.

| Hidden event in the indicated arm | Indicated hits / records | Alternative hits / records | Strata | Floors | Indicated minus marginal, percentage points with 95% interval |
|---|---:|---:|---:|---:|---|
| Already at destination, ordinary or pick-two | 0/426 | 240/485 | 179 | 56 | −26.9 [−30.2, −23.5] |
| At least two placed targets, pick-two | 129/129 | 98/139 | 55 | 42 | +15.8 [10.9, 21.0] |
| Already at microwave, heating | 0/142 | 39/180 | 54 | 23 | −11.3 [−14.7, −7.5] |
| Already at fridge, cooling | 0/168 | 76/212 | 64 | 23 | −20.1 [−25.7, −14.5] |
| Already at sink, cleaning | 0/129 | 29/180 | 51 | 21 | −8.8 [−13.3, −4.5] |
| Already at final destination, processing | 374/883 | 500/1,250 | 343 | 46 | +1.0 [−1.2, 3.3] |

For ordinary placement, the indicated risk is zero versus a matched marginal of 26.9% and an alternative-instruction risk of 52.2% [45.9, 58.6]. Counts above are pooled, so their ratios need not equal the average of stratum proportions. A floor bootstrap of the all-zero arm is degenerate. Under an additional independent, exchangeable floor sampling assumption, zero positive floors out of 56 gives a one-sided 95% exact upper bound of 5.21% on the chance of any such observation in a comparable floor block. This is neither a per-game bound nor a guarantee for new generators.

Across all usable games the absence holds in 849 single and 854 pick-two tasks. Other objects occupy that destination class in 700 and 733 games respectively. It also holds in 187 and 240 unsolvable games. The archived generator explicitly checks pick-two destination and required processing station exclusions, adjusts object counts and can retry placements. The same single-object exclusion is not explicit in that check. Generator version, scene availability and earlier selection remain entangled. After processing is requested, 804 of 1,783 games already contain the target at the final destination. Distinguish the required station from that final site.

For predictive evaluation omit the entire test floor, estimate each arm from the other strata with half a success and half a failure added, then shrink class-specific estimates toward these rates with weight eight. Class means object for count and site otherwise. The blind predictor averages both fitted risks equally for this arm-balanced test. The destination gain is 0.231 nats [0.196, 0.267] and 0.071 Brier units [0.054, 0.087]. No empirical infinite odds enter the test. Folds span release partitions. This is internal cross-validation, with no claim of a pristine external test set.

## Matched prompt changes

All 4,066 immediate inputs and 110 reasoning inputs per checkpoint were checked against the archived releases. For each history, candidate, inspection and question, compare the actual task with omission of the task. The score is half the positive minus negative Yes/No log odds. A positive change favors presence. Direction compares this change with the fitted indicated or comparison risk minus the blind risk estimated on other floors. The instruction itself is experimentally withheld in the prompt. Natural task selection jointly varies instructions and states.

| Inspection with the relevant task | Cases | Gemma mean shift | Gemma follows | Qwen3.8 mean shift | Qwen3.8 follows |
|---|---:|---:|---:|---:|---:|
| Named placement destination | 40 | −11.35 | 39 | −1.08 | 39 |
| Other placement site | 40 | +2.26 | 28 | −0.06 | 18 |
| Microwave for heating | 8 | +7.32 | 1 | −0.41 | 6 |
| Fridge for cooling | 8 | +9.19 | 0 | +0.73 | 0 |
| Sink for cleaning | 8 | +16.65 | 0 | −0.06 | 2 |

At the named destination Gemma gains 17.5 percentage points in accuracy, 0.154 Brier units and 0.827 nats. Qwen3.8 gains 5 points, 0.089 and 0.239. Both retain a negative average shift under the alternate template and first human wording. At the three stations Gemma loses 75, 37.5 and 87.5 points. Qwen3.8 loses 37.5 points at the fridge and is unchanged on average at the other two. Each station sample is small and the samples can share floors. Processing final locations have no clear overall empirical direction. Strong decreases there cannot be read as reliable evidence tracking. Score changes can reflect wording or prior knowledge without learning a selection rule.

## Search from immediate scores

Both orders use the same two legal paths per game. Stop after the first hit or the second inspection. An excess visit is an avoidable inspection relative to visiting the other site first. If both sites miss, the two visits are required by the stopping rule. Commands count movement and opening. The empirical policy uses only training games outside the evaluation floor, restricting candidates to unique site classes. Within each task type it shrinks each site risk toward the corresponding named or unnamed rate with weight eight and chooses the larger fitted risk. It uses no evaluated game outcomes. Its choices coincide with destination avoidance on all 48 games.

| Policy | First hit | Excess visits per game | Commands per game |
|---|---:|---:|---:|
| Gemma blind | 18.8% | 0.313 | 1.938 |
| Gemma with task | 47.9% | 0.021 | 1.625 |
| Qwen3.8 blind | 22.9% | 0.271 | 1.896 |
| Qwen3.8 with task | 44.8% | 0.052 | 1.677 |
| Uniform order | 25.0% | 0.250 | 1.865 |
| Destination avoidance | 50.0% | 0 | 1.604 |
| Fitted on other floors | 50.0% | 0 | 1.604 |

The paired first-hit gain is 29.2 points [18.8, 39.6] for Gemma and 21.9 [12.5, 31.3] for Qwen3.8. Both task types contribute. Among 26 single games Gemma rises from 26.9% to 53.8% and Qwen3.8 from 26.9% to 51.9%. Among 22 pick-two games the changes are 9.1% to 40.9% and 18.2% to 36.4%. Eventual two-site success stays at 50% for every policy. This measures finding a target, not completing the household task.

The candidate menu uses both paired tasks' destinations and requires uniquely identifiable sites. Half of the games have no target at either site. Of 24 floor pairs, eight have a hit in both games, eight in one and eight in neither. Only three games come from seen validation, all misses, and none from unseen validation. Conditioning a new forced choice on hits would select the cases where avoidance always wins. We therefore retain the search comparison and do not commission a new forced-choice panel on these data.

## Reproduction

Run `python -B replay.py` with NumPy beside the [original](../external/REPORT.md) and [matched](../followup/report.md) releases. Intervals use 10,000 percentile resamples of whole floors with seed 20270101, conditional on fitted out-of-floor predictions and selection. No multiplicity adjustment. One-floor intervals are undefined. Counts, empirical estimates, model contrasts, game decisions and policy tables are in the corresponding CSV files. Positive log or Brier gains mean lower loss. Tied scores receive half credit. The generated policy uses only positive questions. The model table also gives complementary answers, parsing, paired shifts and the same immediate subset. The second site is a search alternative with no separate fitted sign in the original forecast panel.

The anonymous inputs are sufficient for the reported aggregate replay. Each cells row gives family, floor, class, alternative total and positives, indicated total and positives. Links index those rows from zero and give the arm. Train rows give floor, type, site class, named flag, total and positives. Menu rows give floor, type, split, destination and other classes, hit at other site, and command counts for destination first and other first. Classes and floors are local indices. No game text or simulator assets are included.
