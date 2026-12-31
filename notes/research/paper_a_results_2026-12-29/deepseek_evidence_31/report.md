# DeepSeek-V4-Pro and the evidence for a pickup

Does naming the target change the chosen card when the question asks explicitly about statistical evidence and the dictionary has a neutral heading?

**Interim coverage.** The original study contributes 1,194 of 1,280 attempted slots. This extension contributes 0 of 3,328. The [prospective protocol](protocol.md) describes the prompt changes. All results here use thinking disabled. The [native reasoning and binary controls](../deepseek_choice_31/report.md) are separate.

The new baseline and neutral dictionary comparison are pending.

## Coverage

| Question and heading | Attempted | Literal | Other attempted | Unsent |
|---|---:|---:|---:|---:|
| Original, bare | 238 | 233 | 5 | 18 |
| Evidential, bare | 0 | 0 | 0 | 256 |
| Original, pickup | 956 | 954 | 2 | 68 |
| Evidential, neutral | 0 | 0 | 0 | 1024 |
| Evidential, pickup | 0 | 0 | 0 | 1024 |
| Original, neutral | 0 | 0 | 0 | 1024 |

The tables use completed literal choices. A dash means no matched observation. Accuracy and switch rates are percentages. Penalties, losses and contrasts are percentage points with 95% scenario bootstrap intervals where at least two blocks contribute. Interim comparisons may have different support.

## Table

Bare results count correct choices and settings passing both statistical directions. The dictionary rows pair the same presentation under agreeing and conflicting definitions. A directed switch follows the name both times. Loss compares bare and conflict choices on their own matched support.

| Bare question | Correct | Both directions | All presentations by scenario |
|---|---:|---:|---:|
| Original, bare | 67/118 | 10/58 | 0/13 |
| Evidential, bare | — | — | — |

| Question and heading | Pairs | Agree | Conflict | Penalty | Loss | Directed switch | Both correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, pickup | 238 | 98.3 | 3.8 | 94.5 [91.3, 97.5] | 52.5 [46.4, 58.4] | 94.5 | 3.8 |
| Evidential, neutral | 0 | — | — | — | — | — | — |
| Evidential, pickup | 0 | — | — | — | — | — | — |
| Original, neutral | 0 | — | — | — | — | — | — |

Each change below compares the same presentations throughout. A negative change means the penalty shrank. The interaction measures how much more the neutral heading changes the penalty with the evidential question. Its four constituent pairs appear in order of original pickup, original neutral, evidential pickup and evidential neutral.

| Change | Matched | Agreement and conflict before | Agreement and conflict after | Penalty change |
|---|---:|---|---|---:|
| Both changes | 0 | — / — | — / — | — |
| Question with pickup heading | 0 | — / — | — / — | — |
| Question with neutral heading | 0 | — / — | — / — | — |
| Heading with original question | 0 | — / — | — / — | — |
| Heading with evidential question | 0 | — / — | — / — | — |
| Interaction | 0 | — / —, — / — | — / —, — / — | — |

### When the model was correct in both bare directions

Strict settings hold scenario, listing and label assignment fixed. Whole scenarios pass all four settings in this format. Common subsets pass both questions. Settings can share a scenario. Empty or small subsets give little information about transfer.

| Question and heading | Subset | Settings | Scenarios | Agree correct | Conflict correct |
|---|---|---:|---:|---:|---:|
| Original, pickup | strict | 10 | 9 | 39/40 | 0/40 |
| Original, pickup | whole | 0 | 0 | — | — |
| Original, pickup | common | 0 | 0 | — | — |
| Original, pickup | common whole | 0 | 0 | — | — |
| Evidential, neutral | strict | 0 | 0 | — | — |
| Evidential, neutral | whole | 0 | 0 | — | — |
| Evidential, neutral | common | 0 | 0 | — | — |
| Evidential, neutral | common whole | 0 | 0 | — | — |
| Evidential, pickup | strict | 0 | 0 | — | — |
| Evidential, pickup | whole | 0 | 0 | — | — |
| Evidential, pickup | common | 0 | 0 | — | — |
| Evidential, pickup | common whole | 0 | 0 | — | — |
| Original, neutral | strict | 10 | 9 | — | — |
| Original, neutral | whole | 0 | 0 | — | — |
| Original, neutral | common | 0 | 0 | — | — |
| Original, neutral | common whole | 0 | 0 | — | — |

## Tickets

Bare results count correct choices and settings passing both statistical directions. The dictionary rows pair the same presentation under agreeing and conflicting definitions. A directed switch follows the name both times. Loss compares bare and conflict choices on their own matched support.

| Bare question | Correct | Both directions | All presentations by scenario |
|---|---:|---:|---:|
| Original, bare | 63/115 | 7/55 | 0/11 |
| Evidential, bare | — | — | — |

| Question and heading | Pairs | Agree | Conflict | Penalty | Loss | Directed switch | Both correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, pickup | 236 | 97.0 | 5.1 | 91.9 [87.9, 95.7] | 50.0 [44.1, 56.1] | 91.9 | 5.1 |
| Evidential, neutral | 0 | — | — | — | — | — | — |
| Evidential, pickup | 0 | — | — | — | — | — | — |
| Original, neutral | 0 | — | — | — | — | — | — |

Each change below compares the same presentations throughout. A negative change means the penalty shrank. The interaction measures how much more the neutral heading changes the penalty with the evidential question. Its four constituent pairs appear in order of original pickup, original neutral, evidential pickup and evidential neutral.

| Change | Matched | Agreement and conflict before | Agreement and conflict after | Penalty change |
|---|---:|---|---|---:|
| Both changes | 0 | — / — | — / — | — |
| Question with pickup heading | 0 | — / — | — / — | — |
| Question with neutral heading | 0 | — / — | — / — | — |
| Heading with original question | 0 | — / — | — / — | — |
| Heading with evidential question | 0 | — / — | — / — | — |
| Interaction | 0 | — / —, — / — | — / —, — / — | — |

### When the model was correct in both bare directions

Strict settings hold scenario, listing and label assignment fixed. Whole scenarios pass all four settings in this format. Common subsets pass both questions. Settings can share a scenario. Empty or small subsets give little information about transfer.

| Question and heading | Subset | Settings | Scenarios | Agree correct | Conflict correct |
|---|---|---:|---:|---:|---:|
| Original, pickup | strict | 7 | 7 | 28/28 | 2/28 |
| Original, pickup | whole | 0 | 0 | — | — |
| Original, pickup | common | 0 | 0 | — | — |
| Original, pickup | common whole | 0 | 0 | — | — |
| Evidential, neutral | strict | 0 | 0 | — | — |
| Evidential, neutral | whole | 0 | 0 | — | — |
| Evidential, neutral | common | 0 | 0 | — | — |
| Evidential, neutral | common whole | 0 | 0 | — | — |
| Evidential, pickup | strict | 0 | 0 | — | — |
| Evidential, pickup | whole | 0 | 0 | — | — |
| Evidential, pickup | common | 0 | 0 | — | — |
| Evidential, pickup | common whole | 0 | 0 | — | — |
| Original, neutral | strict | 7 | 7 | — | — |
| Original, neutral | whole | 0 | 0 | — | — |
| Original, neutral | common | 0 | 0 | — | — |
| Original, neutral | common whole | 0 | 0 | — | — |

## Numerical records

[Delivery](delivery.csv) distinguishes unsent, in-flight, invalid, truncated, unresolved and nonliteral responses when present. [Estimates](estimates.csv) includes name-following, both directions and mappings, invariance to label reversal, changes under listing reversal, constituents of each contrast and missing denominators. [Coverage](coverage.csv) records qualifying settings and scenarios. [Omissions](omissions.csv) drops each block in turn. Counts of zero qualifying settings have no conditional accuracy.

In the CSV files the first digit is the question and the second is the heading. Zero denotes original wording, one denotes revised wording and B denotes no dictionary. D is the conflict penalty, L is loss from bare accuracy and I is the interaction. The literal readout is primary. Relaxed parsing and the first-token candidate ranking are separate diagnostics. A tied ranking is recorded as zero and does not count as correct.

Run `python replay.py` with NumPy installed from this directory in the results tree. It reconstructs all numerical tables from the coded observations, bindings and original design.
