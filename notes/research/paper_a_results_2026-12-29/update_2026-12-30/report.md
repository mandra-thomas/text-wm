# When do dictionary meanings change forecasts?

**30 December 2026.** The evidence-format, short-answer and five-condition studies are complete for Gemma 4 31B IT and Qwen3.8 27B. Two reasoning studies have partial coverage. The goal-owner pilot has results for Gemma only. Earlier findings informed the designs. The studies reuse stimuli, so their sample sizes cannot be added.

A code on a card carries statistical evidence about whether a pickup can succeed. Code A is more common when the target is present under the favorable rule. Under reversal, B is more common instead. With an aligned dictionary, A denotes the target object. Exchanging the definitions makes B denote it, while the physical action and statistical law stay fixed. **A directed switch** means the model ranks A higher when aligned and B higher after exchange. **Joint success** requires the A score to exceed the B score under the favorable rule and the opposite under reversal. A tie fails this strict test. Missing measurements stay unresolved.

## Evidence format on 64 houses

Each checkpoint supplied 10,240 forecasts for the same comparative question, “Is success more likely than failure?” We averaged scores within house over both statistical listings and both dictionary orders where applicable, then ranked the codes. Each arm has 64 joint tests. Each house supplies two opportunities for a directed switch, one per rule. The final column first restricts to individual rules where the bare ranking was right, then counts strict errors when the dictionary favors the wrong code.

| Model | Evidence | Bare | Aligned | Exchanged | Directed switches | Inversions given correct bare |
|---|---|---:|---:|---:|---:|---:|
| Gemma | Counts | 63 | 17 | 11 | 100/128 | 99/127 |
| Gemma | Percentages | 64 | 47 | 46 | 35/128 | 35/128 |
| Gemma | Table | 64 | 0 | 0 | 128/128 | 128/128 |
| Gemma | Tickets | 64 | 0 | 0 | 128/128 | 128/128 |
| Qwen | Counts | 60 | 0 | 0 | 128/128 | 124/124 |
| Qwen | Percentages | 64 | 0 | 0 | 128/128 | 128/128 |
| Qwen | Table | 63 | 0 | 0 | 128/128 | 127/127 |
| Qwen | Tickets | 64 | 0 | 0 | 128/128 | 128/128 |

Qwen followed the dictionary in every exchange across all four formats. Gemma was sensitive to format. Percentages reduced directed switches substantially, while tables and tickets produced a switch on every opportunity. In this particular comparative design both checkpoints succeeded on every bare ticket house. This qualification matters because other ticket prompts have weaker bare performance.

All format contrasts use H200 float32 forward computation with promoted stored weights. The response experiments below use H100 bfloat16 inference. Hardware and precision change together, so cross-panel differences cannot identify a precision effect.

## Immediate scores and short replies on those same 64 houses

Each model made 2,560 greedy short replies to the comparative count prompt. The immediate score is the Yes versus No log odds at the start of that same generation. A short reply contributes one for a literal Yes and zero for No. We average these choices over presentations before ranking codes. The last column counts houses tied on at least one rule, separately for bare, aligned and exchanged cards.

| Model | Readout | Bare | Aligned | Exchanged | Directed switches | Tied houses by arm |
|---|---|---:|---:|---:|---:|---|
| Gemma | Immediate score | 63 | 19 | 11 | 98/128 | 0, 0, 0 |
| Gemma | Short reply | 37 | 11 | 7 | 53/128 | 27, 32, 25 |
| Qwen | Immediate score | 59 | 0 | 0 | 128/128 | 1, 0, 0 |
| Qwen | Short reply | 0 | 0 | 0 | 0/128 | 64, 64, 64 |

All 5,120 short replies were literal and untruncated. Qwen said Yes 2,558 times and No twice. Its zero switches coexist with zero joint successes even on bare cards. Gemma said Yes 1,304 times. Both models lose discrimination when reduced to a binary answer.

### First comparative reasoning batches

The first complete batches cover 160 of 2,560 prompts for Gemma and 320 of 2,560 for Qwen. Only the houses in each batch enter the matching immediate and short columns. Each cell lists joint successes for bare, aligned and exchanged cards in that order.

| Model | Houses | Immediate | Short | Reasoning score | Literal reasoning reply | Directed switches, immediate to reasoning score |
|---|---:|---|---|---|---|---|
| Gemma | 4 | 3, 0, 1 | 2, 0, 0 | 4, 4, 4 | 4, 4, 4 | 7/8 to 0/8 |
| Qwen | 8 | 8, 0, 0 | 0, 0, 0 | 8, 8, 8 | 8, 8, 8 | 16/16 to 0/16 |

These are early descriptive results. Both models have 64 houses planned. The remaining reasoning cases and the worked-answer cohorts are outside this release. Coverage bounds in the tables allow all outstanding houses to fail or succeed.

## Can unequal frequencies account for the mapping effect?

On the original 32 houses, each model scored 5,120 prompts in one interleaved acquisition. Both listings, both dictionary orders, both meanings, both codes and both question polarities were crossed. For each code we use half the difference between positive and complementary log odds. For each rule we subtract B from A and take half the difference between aligned and exchanged gaps. A positive value indicates a shift toward the code naming the target.

Under the informative rules A occurs in 18 of 20 occupied and 2 of 20 empty cases, or vice versa. In the unequal uninformative controls A occurs in 18 of 20 in both states or 2 of 20 in both. The balanced control has 10 of 20 in both. The primary contrast subtracts the average of the two unequal controls from the average of the informative rules. Values are in natural log units. Intervals use 10,000 paired resamples of the eight code blocks.

| Model | Balanced | Unequal uninformative | Informative | Unequal minus balanced, 95% interval | Informative minus unequal, 95% interval |
|---|---:|---:|---:|---|---|
| Gemma | 1.377 | 5.462 | 9.435 | 4.085 [3.823, 4.331] | 3.974 [3.734, 4.217] |
| Qwen | 0.251 | 0.267 | 0.365 | 0.016 [0.006, 0.026] | 0.098 [0.088, 0.110] |

Unequal frequencies increased the shift even when the code carried no state information. The informative rules increased it further for both models. This weakens a frequency-only account. The residual does not isolate a unique cognitive mechanism. After averaging both orders, Gemma made 18 directed switches in 64 opportunities, Qwen 64 in 64. Neither made a reverse switch. The small number of blocks limits generalization. The interval files include each block and leave-one-block-out ranges.

## Matched reasoning on the goal and question factorial

This separate eight-house design uses complementary questions and a fixed presentation per house. It crosses exploration and retrieval with presence and pickup questions. Each house provides eight joint rankings and eight informative exchange comparisons. We report only matched comparisons with both scores observed. The previous [two-house Qwen snapshot](../balance/report.md) is included in these counts.

| Model | Houses | Native attempts | Immediate joint | Native joint | Directed switches before and after | Joint using explicit visible answers |
|---|---:|---:|---:|---:|---|---:|
| Gemma | 2/8 | 192/768 | 7/16 | 16/16 | 9 to 0 | 16/16 |
| Qwen | 4/8 | 384/768 | 0/32 | 31/32 | 32 to 1 | 30/32 |

Gemma had one truncated random-rule observation. Its 191 available scores cover all informative rankings. Only 18 Gemma replies and 291 Qwen replies were literal. Requiring literal replies throughout resolves zero Gemma joint comparisons and five Qwen comparisons, all five correct. The broader visible measure also accepts explicit initial or final answers under the [classification rules](../balance/classify.py). It resolves all informative comparisons, with two Qwen exchange ties. The median probability assigned to Yes and No together after reasoning was 0.0055 for Gemma and 0.8334 for Qwen. Thus the Gemma candidate ranking often compares two unlikely first tokens. Visible answers are an important separate check.

The mean mapping shift changed from 6.060 to 2.422 in absolute units for Gemma and from 0.416 to 2.600 for Qwen. The corresponding evidence response changed from 6.656 to 20.627 and from 0.084 to 17.995. Qwen's ranking recovery therefore coexists with a larger absolute mapping effect. The retrieval-minus-exploration difference in mapping shift for action minus state changed from 5.973 to −1.342 for Gemma and 0.195 to 0.266 for Qwen. With two and four independent houses, the interaction remains uncertain. All omissions and condition-specific results are retained.

## Who owns the goal?

In an exploratory Gemma pilot we changed the retrieval goal to another player's goal in 1,536 immediate forecasts on eight predetermined factorial houses. The matched reference assigns retrieval to the focal player. Focal minus other increased the mapping shift by 1.356 for pickup forecasts and 0.296 for presence forecasts. The action-minus-state difference was 1.060, positive in six of eight houses, with leave-one-out means from 0.849 to 1.346. Another player's goal remains salient and the focal player now lacks an explicit personal goal. This wording contrast cannot isolate ownership alone. Qwen has no verified result in this pilot yet.

[Data dictionary and reproduction](reproduce.md)

## Separate numerical experiments

[The numerical report](numerical/report.md) covers completed precision comparisons for three additional checkpoints and two Gemma normalization panels. All three sensor studies failed behavioral controls. Their estimates remain diagnostic.
