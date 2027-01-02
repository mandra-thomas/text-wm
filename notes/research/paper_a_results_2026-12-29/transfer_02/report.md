# Which choices transfer to new scenarios and models?

On 32 independent OLMo houses, a simple rule matched all 2,560 hard predictions of the frozen display-specific additive model. Choose the statistically better code unless it names the competitor while the other names the target. In that conflict, choose whichever code is listed first. **Both predicted 2,381 choices correctly, including 439 of 512 conflicts.** They shared 179 errors. The rule was proposed after seeing these results. This agreement on the code-grouped display does not identify the model’s internal computation.

## Llama replication

We reused 384 bare answers from the [pickup baseline](../ice_02/report.md) and [presence screen](../cross_family_02/report.md). The corresponding complete-block counts were 13/16 for explicit pickup, 0/16 for state-grouped presence and 15/16 for code-grouped presence. New choices enter only when the matched batch passes technical verification. The 32 confirmation houses were unseen by Llama in this experiment. Other models had already encountered them.

- Matched dictionary panels, 3,456 new choices — awaiting verified data
- Independent confirmation, 5,120 choices — awaiting verified data
- OLMo shortcut confirmation, 1,024 choices — verified and included

The penalty is unrelated accuracy minus conflict accuracy. The position interaction compares the advantage of listing the better code first under conflict with the same advantage under unrelated definitions. Effects below are percentage points with paired 95% intervals.

| Sample | Model | Display | Houses | Bare | Filler | Unrelated | Agreement | Conflict | Penalty | Position interaction |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| confirmation | Gemma 4 31B | code | 32 | 256/256 | 256/256 | 1024/1024 | 512/512 | 512/512 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| confirmation | Gemma 4 31B | state | 32 | 256/256 | 252/256 | 995/1024 | 512/512 | 29/512 | 91.5 [88.8, 94.0] | -13.1 [-19.3, -7.0] |
| confirmation | Qwen3.8 27B | code | 32 | 256/256 | 256/256 | 1024/1024 | 512/512 | 499/512 | 2.5 [0.6, 5.7] | 0.4 [-1.6, 2.7] |
| confirmation | Qwen3.8 27B | state | 32 | 182/256 | 165/256 | 838/1024 | 512/512 | 2/512 | 81.4 [77.7, 85.0] | -29.3 [-36.7, -22.5] |
| confirmation | Mistral Small 3.2 24B | code | 16 | 103/128 | 106/128 | 421/512 | 236/256 | 169/256 | 16.2 [7.2, 26.2] | 18.4 [3.5, 35.5] |
| confirmation | Mistral Small 3.2 24B | state | 16 | 86/128 | 83/128 | 370/512 | 184/256 | 116/256 | 27.0 [19.7, 33.8] | 28.9 [17.6, 39.5] |
| confirmation | OLMo 3.1 32B | code | 32 | 247/256 | 255/256 | 934/1024 | 506/512 | 289/512 | 34.8 [29.8, 39.7] | 55.5 [45.7, 65.0] |
| confirmation | OLMo 3.1 32B | state | 32 | 165/256 | 140/256 | 606/1024 | 504/512 | 28/512 | 53.7 [49.5, 57.5] | -29.3 [-37.1, -21.7] |

[Original multiplicity-adjusted contrasts](../display_02/report.md) are unchanged. The separate Llama confirmation family uses simultaneous 98.33% intervals. No behavioral result determines whether a panel is reported.


## Predicting choices beyond the original 16 OLMo houses

The frozen probabilities predict which answer the model gives. A high choice prediction rate can coexist with a poor prediction of the position interaction. The same OLMo fit predicts a large interaction on the code-grouped Gemma panel even though Gemma answered every conflict correctly. Cross-model comparisons other than the new Llama panels are retrospective.

| Model | Code-grouped houses | Valid | Hard agreement | Log loss | Brier | Predicted interaction | Observed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B | 32 | 2560 | 90.0 | 0.1987 | 0.0667 | 58.0 | 0.0 |
| Qwen3.8 27B | 32 | 2560 | 90.0 | 0.1996 | 0.0669 | 58.0 | 0.4 |
| Mistral Small 3.2 24B | 16 | 1274 | 80.9 | 0.6587 | 0.1628 | 58.0 | 18.7 |
| OLMo 3.1 32B | 32 | 2560 | 93.0 | 0.2451 | 0.0632 | 58.0 | 55.5 |

These interaction estimates use valid prediction targets, which can change denominators for Mistral. Training on state-grouped OLMo examples from other confirmation houses predicted a **negative** interaction of 30.5 points on the code-grouped display. The observed interaction was positive at 55.5 points. The original code-grouped fit trained without conflicts matched just 56.4% of held-out conflict choices. [Prediction scores](predictions.csv) separate within-display validation, transfer across questions or grouping, complementary-to-asymmetric extrapolation and cross-model predictions.

## Which statistical shortcut fits?

On the four-house OLMo pilot, every asymmetric trial made the higher marginal frequency and larger occupied count point to the same code. The code-grouped bare result was 64/64 when that code was correct and 3/64 when it was wrong. Holding the occupied count fixed and reversing the correct answer left all 32 paired decisions unchanged. At matched absolute log evidence the asymmetric cases scored 32/64 and the symmetric cases 26/32.

Across all 1,600 code-grouped pilot decisions, leaving one house out at a time gave log loss 0.623 with evidence, meaning, position, letter and entry order. Adding occupied count and marginal frequency indicators reduced loss to 0.324. The marginal indicator is zero on tied symmetric trials. A specification containing all candidate terms had rank nine for ten columns. The four houses cannot establish which computation the model learned.

- OLMo 3.1 32B grouped by state — 46/64 versus 16/64 when the occupied shortcut agrees versus disagrees with the better code.
- OLMo 3.1 32B grouped by code — 64/64 versus 3/64 when the occupied shortcut agrees versus disagrees with the better code.
- Gemma 4 31B grouped by state — 64/64 versus 31/64 when the occupied shortcut agrees versus disagrees with the better code.
- Gemma 4 31B grouped by code — 64/64 versus 64/64 when the occupied shortcut agrees versus disagrees with the better code.

On the independent 16-house rate test, 256 choices separated occupied from marginal frequency. OLMo chose the larger occupied count 190 times and greater marginal frequency 66 times, with 0 invalid. The paired difference was 48.4 [40.6, 57.0] points.

### Grouping and wording in isolation

The controlled pilot varied grouping and the row explanation separately. This differs from the entire display rewrite. The four cells show state generic, state explicit, code generic and code explicit penalties in that order. Grouping is state minus code, wording is generic minus explicit and interaction is the difference between grouping effects. All are percentage points.

| Model | Four penalties | Grouping | Wording | Interaction |
|---|---|---|---|---|
| OLMo 3.1 32B | 54.3, 63.3, 55.1, 56.6 | 2.9 [-10.0, 10.5] | -5.3 [-14.1, 6.4] | -7.4 [-10.2, -3.5] |

## OLMo lexical specificity

Across 11 screened blocks, exact names yielded the largest increase in dependence on listing position. The reference is the corresponding prespecified side of unrelated pairs. The position measure uses conflict choices. A directed switch follows the target-side expression under both assignments.

| Definition | Directed switches, percent | Excess position gap, points | Mean input tokens |
|---|---:|---:|---:|
| exact | 48.3 [39.8, 57.4] | 53.4 [44.3, 61.4] | 454.3 |
| synonym | 22.7 [14.2, 32.4] | 33.0 [17.0, 50.0] | 454.5 |
| description | 25.6 [14.2, 39.2] | 25.0 [13.6, 37.5] | 462.6 |
| associated | 8.0 [3.4, 13.1] | 8.0 [-4.5, 20.5] | 454.6 |
| domain | 2.8 [0.0, 6.8] | 0.0 [-11.4, 11.4] | 454.4 |
| unrelated | 2.8 [0.0, 5.7] | 0.0 [0.0, 0.0] | 454.5 |

The six class means for directed switching and the position gap correlated at 0.982. Dropping exact names gave 0.961. This descriptive comparison shares trials across outcomes. Length associations changed substantially when a single class was omitted. Only exact definitions repeated a target word in these materials. The independent screen checked linguistic distinctions. [Gemma recognition checks](../lexical_01/report.md) cannot establish OLMo recognition. Lexical frequency and recognition remain potential confounds.

## Data and checks

See the [frozen design](plan.md), [numeric inventory](inventory.json), [methods and table guide](methods.md), [analysis script](replay.py), [conditional and unconditional effects](effects.csv), [transition counts](transitions.csv), [paired prediction errors](errors.csv), [heuristic disagreements](disagreement.csv), [factorial estimates](factorial.csv) and [lexical comparisons](lexical_contrasts.csv).
