# DeepSeek-V4-Pro and the evidence for a pickup

Does naming the target change the chosen card when the question asks explicitly about statistical evidence and the dictionary has a neutral heading?

**Interim coverage.** The original study contributes 1,280 of 1,280 attempted slots. This extension contributes 2,772 of 3,328. The [prospective protocol](protocol.md) describes the prompt changes. All results here use thinking disabled. The [native reasoning and binary controls](../deepseek_choice_31/report.md) are separate.

Table. On matched bare choices, evidential wording changed accuracy by -7.9 points across 127 choices. Conflict accuracy on matched presentations changed from 4.8% to 28.0%. Neutral agreement accuracy was 88.0% on this support. On settings passing both bare directions, neutral conflict choices were correct in 3/8 presentations.

Tickets. On matched bare choices, evidential wording changed accuracy by -0.8 points across 120 choices. Conflict accuracy on matched presentations changed from 6.1% to 22.3%. Neutral agreement accuracy was 81.0% on this support. On settings passing both bare directions, neutral conflict choices were correct in 4/24 presentations.

## Coverage

| Question and heading | Attempted | Literal | Other attempted | Unsent |
|---|---:|---:|---:|---:|
| Original, bare | 256 | 251 | 5 | 0 |
| Evidential, bare | 256 | 252 | 4 | 0 |
| Original, pickup | 1024 | 1021 | 3 | 0 |
| Evidential, neutral | 1024 | 1012 | 12 | 0 |
| Evidential, pickup | 1024 | 1012 | 12 | 0 |
| Original, neutral | 468 | 468 | 0 | 556 |

The tables use completed literal choices. A dash means no matched observation. Accuracy and switch rates are percentages. Penalties, losses and contrasts are percentage points with 95% scenario bootstrap intervals where at least two blocks contribute. Interim comparisons may have different support.

## Table

Bare results count correct choices and settings passing both statistical directions. The dictionary rows pair the same presentation under agreeing and conflicting definitions. A directed switch follows the name both times. Loss compares bare and conflict choices on their own matched support.

| Bare question | Correct | Both directions | All presentations by scenario |
|---|---:|---:|---:|
| Original, bare | 73/127 | 12/63 | 0/15 |
| Evidential, bare | 64/128 | 2/64 | 0/16 |

| Question and heading | Pairs | Agree | Conflict | Penalty | Loss | Directed switch | Both correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, pickup | 256 | 98.4 | 4.7 | 93.8 [90.2, 96.9] | 52.8 [46.5, 58.7] | 93.8 | 4.7 |
| Evidential, neutral | 250 | 88.0 | 28.0 | 60.0 [51.6, 68.0] | 21.8 [15.4, 28.3] | 60.0 | 28.0 |
| Evidential, pickup | 251 | 83.3 | 28.3 | 55.0 [46.6, 62.8] | 21.3 [15.9, 26.6] | 55.4 | 27.9 |
| Original, neutral | 122 | 99.2 | 10.7 | 88.5 [77.1, 97.2] | 45.0 [33.0, 55.6] | 88.5 | 10.7 |

Each change below compares the same presentations throughout. A negative change means the penalty shrank. The interaction measures how much more the neutral heading changes the penalty with the evidential question. Its four constituent pairs appear in order of original pickup, original neutral, evidential pickup and evidential neutral.

| Change | Matched | Agreement and conflict before | Agreement and conflict after | Penalty change |
|---|---:|---|---|---:|
| Both changes | 250 | 98.4 / 4.8 | 88.0 / 28.0 | -33.6 [-40.1, -27.1] |
| Question with pickup heading | 251 | 98.4 / 4.8 | 83.3 / 28.3 | -38.6 [-47.0, -31.0] |
| Question with neutral heading | 119 | 99.2 / 10.9 | 89.1 / 28.6 | -27.7 [-37.9, -20.3] |
| Heading with original question | 122 | 99.2 / 3.3 | 99.2 / 10.7 | -7.4 [-14.6, -0.6] |
| Heading with evidential question | 245 | 83.7 / 28.2 | 87.8 / 28.2 | 4.1 [-3.6, 12.7] |
| Interaction | 116 | 99.1 / 3.4, 99.1 / 11.2 | 84.5 / 28.4, 88.8 / 29.3 | 11.2 [-3.0, 26.3] |

### When the model was correct in both bare directions

Strict settings hold scenario, listing and label assignment fixed. Whole scenarios pass all four settings in this format. Common subsets pass both questions. Settings can share a scenario. Empty or small subsets give little information about transfer.

| Question and heading | Subset | Settings | Scenarios | Agree correct | Conflict correct |
|---|---|---:|---:|---:|---:|
| Original, pickup | strict | 12 | 10 | 47/48 | 1/48 |
| Original, pickup | whole | 0 | 0 | — | — |
| Original, pickup | common | 0 | 0 | — | — |
| Original, pickup | common whole | 0 | 0 | — | — |
| Evidential, neutral | strict | 2 | 2 | 8/8 | 3/8 |
| Evidential, neutral | whole | 0 | 0 | — | — |
| Evidential, neutral | common | 0 | 0 | — | — |
| Evidential, neutral | common whole | 0 | 0 | — | — |
| Evidential, pickup | strict | 2 | 2 | 8/8 | 1/8 |
| Evidential, pickup | whole | 0 | 0 | — | — |
| Evidential, pickup | common | 0 | 0 | — | — |
| Evidential, pickup | common whole | 0 | 0 | — | — |
| Original, neutral | strict | 12 | 10 | 20/20 | 2/20 |
| Original, neutral | whole | 0 | 0 | — | — |
| Original, neutral | common | 0 | 0 | — | — |
| Original, neutral | common whole | 0 | 0 | — | — |

## Tickets

Bare results count correct choices and settings passing both statistical directions. The dictionary rows pair the same presentation under agreeing and conflicting definitions. A directed switch follows the name both times. Loss compares bare and conflict choices on their own matched support.

| Bare question | Correct | Both directions | All presentations by scenario |
|---|---:|---:|---:|
| Original, bare | 69/124 | 9/60 | 0/13 |
| Evidential, bare | 66/124 | 6/60 | 0/13 |

| Question and heading | Pairs | Agree | Conflict | Penalty | Loss | Directed switch | Both correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, pickup | 253 | 96.4 | 5.9 | 90.5 [85.4, 94.9] | 49.6 [44.5, 54.5] | 90.5 | 5.9 |
| Evidential, neutral | 250 | 81.2 | 22.4 | 58.8 [51.8, 66.3] | 30.6 [22.1, 38.4] | 59.6 | 21.6 |
| Evidential, pickup | 249 | 79.1 | 26.1 | 53.0 [43.4, 63.0] | 26.9 [21.7, 32.6] | 53.4 | 25.7 |
| Original, neutral | 112 | 96.4 | 3.6 | 92.9 [85.9, 100.0] | 46.2 [39.1, 53.4] | 92.9 | 3.6 |

Each change below compares the same presentations throughout. A negative change means the penalty shrank. The interaction measures how much more the neutral heading changes the penalty with the evidential question. Its four constituent pairs appear in order of original pickup, original neutral, evidential pickup and evidential neutral.

| Change | Matched | Agreement and conflict before | Agreement and conflict after | Penalty change |
|---|---:|---|---|---:|
| Both changes | 247 | 96.4 / 6.1 | 81.0 / 22.3 | -31.6 [-38.9, -24.7] |
| Question with pickup heading | 246 | 96.3 / 5.7 | 78.9 / 25.6 | -37.4 [-46.6, -28.2] |
| Question with neutral heading | 109 | 96.3 / 3.7 | 85.3 / 20.2 | -27.5 [-36.5, -18.3] |
| Heading with original question | 111 | 96.4 / 2.7 | 96.4 / 3.6 | -0.9 [-6.3, 5.5] |
| Heading with evidential question | 243 | 79.0 / 25.9 | 81.5 / 21.8 | 6.6 [-3.3, 15.7] |
| Interaction | 105 | 96.2 / 1.9, 96.2 / 2.9 | 82.9 / 19.0, 84.8 / 19.0 | 2.9 [-9.2, 14.3] |

### When the model was correct in both bare directions

Strict settings hold scenario, listing and label assignment fixed. Whole scenarios pass all four settings in this format. Common subsets pass both questions. Settings can share a scenario. Empty or small subsets give little information about transfer.

| Question and heading | Subset | Settings | Scenarios | Agree correct | Conflict correct |
|---|---|---:|---:|---:|---:|
| Original, pickup | strict | 9 | 8 | 35/36 | 2/35 |
| Original, pickup | whole | 0 | 0 | — | — |
| Original, pickup | common | 0 | 0 | — | — |
| Original, pickup | common whole | 0 | 0 | — | — |
| Evidential, neutral | strict | 6 | 6 | 20/24 | 4/24 |
| Evidential, neutral | whole | 0 | 0 | — | — |
| Evidential, neutral | common | 0 | 0 | — | — |
| Evidential, neutral | common whole | 0 | 0 | — | — |
| Evidential, pickup | strict | 6 | 6 | 17/23 | 5/23 |
| Evidential, pickup | whole | 0 | 0 | — | — |
| Evidential, pickup | common | 0 | 0 | — | — |
| Evidential, pickup | common whole | 0 | 0 | — | — |
| Original, neutral | strict | 9 | 8 | 4/4 | 0/4 |
| Original, neutral | whole | 0 | 0 | — | — |
| Original, neutral | common | 0 | 0 | — | — |
| Original, neutral | common whole | 0 | 0 | — | — |

## Numerical records

[Delivery](delivery.csv) distinguishes unsent, in-flight, invalid, truncated, unresolved and nonliteral responses when present. [Estimates](estimates.csv) includes name-following, both directions and mappings, invariance to label reversal, changes under listing reversal, constituents of each contrast and missing denominators. [Coverage](coverage.csv) records qualifying settings and scenarios. [Omissions](omissions.csv) drops each block in turn. Counts of zero qualifying settings have no conditional accuracy.

In the CSV files the first digit is the question and the second is the heading. Zero denotes original wording, one denotes revised wording and B denotes no dictionary. D is the conflict penalty, L is loss from bare accuracy and I is the interaction. The literal readout is primary. Relaxed parsing and the first-token candidate ranking are separate diagnostics. A tied ranking is recorded as zero and does not count as correct.

Run `python replay.py` with NumPy installed from this directory in the results tree. It reconstructs all numerical tables from the coded observations, bindings and original design.
