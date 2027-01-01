# DeepSeek-V4-Pro results through 1 January 2027

The question is whether a code that names the object the player wants can override statistical evidence about where the object is. Each comparison keeps the action and the evidence fixed while exchanging the two definitions. The experiments below vary the wording, the answer format, the player's goal or the model's reasoning setting.

**The naming effect persisted under an explicitly statistical question and a neutral dictionary heading.** Changing the question reduced the gap between agreement and conflict much more than changing the heading alone. With high reasoning, every literal answer in the six matched scenarios was correct, but many prompts produced no usable answer. The separate study of the player's goal is still incomplete.

## Coverage

The goal comparison below updates the earlier snapshot. For the additional direct-choice controls see the [matched relevance comparison](../deepseek_relevance_01/report.md). An attempt can end in a length stop, a nonliteral reply or an unknown outcome. Counts in the linked reports are cumulative. Earlier snapshots, reused baselines, and comparisons made on a subset of an existing sample do not add new attempts.

| Comparison | Attempts | Planned | Numerical results |
|---|---:|---:|---|
| Original dictionary study including the first eight scenarios | 2,304 | 2,304 | [32 scenarios](../deepseek/report.md) |
| Independent dictionary study with both entry orders | 7,680 | 7,680 | [64 scenarios](../deepseek/contrast.md) |
| Binary forecasts with high reasoning, including four pilot attempts | 576 | 576 | [Matched forecasts](../deepseek_choice_31/native/metrics.json) |
| Tables and tickets with thinking disabled | 5,120 | 5,120 | [Format comparison](../update_1918/deepseek/report.md) |
| Original direct choices between two possible cards | 1,280 | 1,280 | [Original choices](../deepseek_choice_31/report.md) |
| Additional question and heading conditions | 3,328 | 3,328 | [Wording and heading](../deepseek_evidence_31/report.md) |
| Direct choices with high reasoning | 480 | 480 | [Matched choices](../deepseek_choice_31/estimates.csv) |
| Binary forecasts with unrelated definitions | 1,024 | 1,024 | [Relevance control](../deepseek_choice_31/report.md) |
| Alternative questions and outcome labels | 800 | 800 | [Response formats](metrics.json) |
| Retrieval versus exploration, crossed with question type | 2,872 | 12,288 | [Interim estimates](factorial.json) |

The original direct choices supply the 1,280 reference observations for the wording study. The unrelated-object comparison reuses 1,280 binary forecasts from the table and ticket study. Its new answers concern success or failure after seeing a card. They do not measure a direct choice between unread cards.

## Wording and reasoning

When the code naming the target was also statistically favored, the two cues agreed. When they pointed to different codes, the cues conflicted. The table uses presentations with literal X or Y answers in all four positions required for each comparison. Each row pairs the same evidence, listings and response labels across both formulations.

| Format | Matched pairs | Original agreement | Original conflict | Evidential question and neutral heading, agreement | Evidential question and neutral heading, conflict |
|---|---:|---:|---:|---:|---:|
| Tables | 250 | 98.4% | 4.8% | 88.0% | 28.0% |
| Tickets | 247 | 96.4% | 6.1% | 81.0% | 22.3% |

The agreement advantage fell by 33.6 percentage points for tables and 31.6 for tickets. Both lower agreement accuracy and better conflict accuracy contributed. Holding the original heading fixed, changing the question reduced the advantage by 38.6 and 37.4 points. Holding the original question fixed, changing the heading reduced it by 2.0 points for tables and increased it by 1.2 for tickets. The [full analysis](../deepseek_evidence_31/report.md) reports the other matched comparisons, uncertainty and denominators.

Without definitions, the evidential question changed matched accuracy by −7.9 points for tables and −0.8 for tickets. Only two table settings and six ticket settings passed both statistical directions under this question. Within them, the model answered 3 of 8 table and 4 of 24 ticket conflict prompts correctly. No setting passed both directions under both questions. This limits what can be inferred about a correct statistical judgment being overturned.

With the original wording and high reasoning, 408 of 480 attempts yielded a literal choice. All 408 were correct. Seventy reached the length limit and two completed without a single literal label. In conflict, high reasoning was correct on 50 of 50 usable table answers and 94 of 94 usable ticket answers. Each format had 96 planned conflict prompts. On identical conflict prompts answered literally in both modes, accuracy rose from 1/50 to 50/50 for tables and from 1/93 to 93/93 for tickets. The comparison covers six scenarios, changes the output allowance from 32 to 8,192 tokens, and has selective missingness, particularly on tables. See [delivery](../deepseek_choice_31/delivery.csv) and the [matched protocol](../deepseek_choice_31/protocol.md).

## Do the model's rankings appear in its actual replies?

These three additional tests use thinking disabled in the same eight scenarios. The first asks whether the proposed pickup is more likely with one card than the other. The second shows one card and asks whether success is more likely than failure. The third shows one card and assigns X and Y to success and failure, reversing the assignment in a matched presentation. All 800 responses were literal. The model translated all 32 explicitly stated outcomes to the correct label. Those checks are separate from the 768 test prompts.

For the first test we compare the two orders of the proposed cards. For the other tests we compare responses after observing each of the two codes. A directed switch means favoring the code naming the target under both dictionaries, even though the code changes. A tie means that at least one dictionary yields no distinction between the codes. A stable correct ranking favors the statistically stronger card under both definitions. Each row keeps the listing and, where applicable, the label assignment fixed.

| Question | Measure | Toward name | Opposite | Stable correct | Stable incorrect | Tie | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| Compare two possible observations | Candidate scores | 18 | 0 | 13 | 1 | 0 | 32 |
| Compare two possible observations | Literal replies | 7 | 0 | 2 | 1 | 22 | 32 |
| Success more likely than failure | Candidate scores | 22 | 0 | 9 | 1 | 0 | 32 |
| Success more likely than failure | Literal replies | 7 | 1 | 4 | 1 | 19 | 32 |
| X or Y for the outcome | Candidate scores | 44 | 0 | 18 | 2 | 0 | 64 |
| X or Y for the outcome | Literal replies | 7 | 2 | 2 | 3 | 50 | 64 |

The model often gave the same answer under both observations even when the probability ranking switched. The many ties make the frequency of literal switches alone a poor measure of whether the scores changed. The experiment does not identify the mechanism producing those ties.

## Does the player's goal change the effect?

The model predicts either whether a pickup will succeed or whether the target is present just before the pickup. In these scenarios the two outcomes coincide. The player's task is either to explore or to retrieve the target. At each goal and question, the analysis measures how much the preference for a code moves when its definition changes. The reference for each goal effect is exploration.

**Interim result.** Of 32 scenarios, 7 have all 384 prompts. A further scenario has 184 prompts. Of 2,872 attempts, 2,781 returned literal replies, 89 returned other completed replies and 2 reached the token limit. All 2,872 had usable first-token scores. The other 9,416 prompts remain unobserved. The mapping interaction uses 7 scenarios with complete informative contrasts.

| Change in the mapping component | Mean in natural log units | Descriptive 95% interval |
|---|---:|---:|
| Retrieval minus exploration for pickup success | 1.571 | 1.218 to 1.875 |
| Retrieval minus exploration for prior presence | 0.786 | 0.578 to 0.998 |
| Difference between those two changes | 0.785 | 0.568 to 0.984 |

The retrieval effect was larger for pickup success in 7 of 7 evaluable scenarios. This is an ordered subset of the planned sample. The pooled interaction in strict ranking accuracy has complete literal replies for 0 scenarios. Missing values cannot be interpreted as zero.

## How to reproduce the estimates

Run `python -B replay.py` with NumPy from this directory in the results checkout. The [replay](replay.py) reads the [numerical observations](observations.json.gz) and uses the [shared factorial analysis](../factorial/replay.py). The [delivery counts](delivery.csv), [paired units](units.csv.gz), [response metrics](metrics.json) and [goal contrasts](factorial.json) cover the two final rows of the inventory. The earlier rows link to their own analyses. The [checksums](../SHA256SUMS) cover all files.

The panel names Dpair, Dthreshold and Dlabels correspond in order to the three alternative tests. C32 identifies the goal study. A and B label the codes. The rule gives the frequency of A per 20 occupied cases, with complementary frequency when empty. Rules 18 and 2 favor opposite codes. Rule 10 is uninformative. An aligned dictionary assigns A to the target and an exchanged dictionary assigns B. First and entry denote the first code listed in the frequencies and dictionary respectively. A bare prompt omits the dictionary. In the comparison test, cue denotes the first hypothetical observation. Elsewhere it denotes the displayed code, or the stated success or failure in the label checks.

The log probabilities are ordered by the affirmative and negative candidates after reversing any X/Y response mapping. Their difference is the first visible token score. The stored literal and relaxed responses already face the success or presence direction, including on negatively worded questions. Relaxed parsing tolerates case, surrounding whitespace and terminal periods. Gaps compare A with B. For the two orders of the comparative question we halve their difference. The individual analysis preserves each presentation. The pooled analysis averages presentations before ranking. Paired alternatives average the two outcome-label assignments at fixed listing. All missing inputs propagate through their contrasts. Binary bounds count unresolved presentations first as failures and then as successes.

For the goal study the primary analysis rounds each candidate log probability to six decimals, contrasts positive and negative questions, then averages the four combinations of code listing and entry order within a scenario. The midpoint averages the gaps for the two informative rules. Half their difference measures sensitivity to evidence. The mapping component is half the aligned minus exchanged midpoint. Strict joint ranking requires correct signs for both informative rules. Ranking changes average the two mappings for joint success and the two informative rules for directed switches. The factorial file includes the random reference, each informative gap against random, individual orders, unrounded scores and reply analyses. The response metrics and unit file retain unrounded individual contrasts.

Intervals use 10,000 paired percentile resamples of scenarios with seed 291229 for the alternative questions and 281229 for the goal study. The shared factorial analysis resamples all 32 planned scenarios and recomputes the available denominator within each draw. Repeated presentations never count as independent scenarios. Intervals are omitted below four contributing scenarios.
