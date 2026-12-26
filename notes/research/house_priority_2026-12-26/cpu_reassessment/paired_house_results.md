# How wording changes pickup scores and decisions

Does a model that responds to a change in probability also identify the better pickup? We revisited the same 96 object pairs under five descriptions of a box-filling rule. For each proposed pickup, we compared the model's prediction when the task named the target with its prediction when the task named the other object. We call the difference the naming gap.

Under favorable assignment, the two instructions give the pickup a 90% and a 10% chance of success, respectively. Reversal exchanges those probabilities, so a correct ranking requires a negative gap. Random assignment gives both instructions a 50% chance. We measure the response to reversal by subtracting the random gap for the same wording from the reversed gap.

## A change of direction on 95 pairs

For Qwen3.8-27B, the gap widened under reversal with counts and narrowed with percentages on 95 of 96 pairs. On the remaining pair it narrowed with both wordings. Requiring both responses to exceed 0.01 nats in magnitude leaves 94 switches. In both wordings, the model still ranked the 10% pickup higher on every pair.

| Qwen3.8 mean gap in nats | Counts | Percentages | Change |
|---|---:|---:|---:|
| Random assignment | 0.4833 | 0.7024 | +0.2191 |
| Reversal | 0.6195 | 0.5125 | −0.1071 |
| Reversal minus random | +0.1363 | −0.1899 | −0.3262 |

The response fell on all 96 pairs, with a paired 95% interval of −0.348 to −0.307 nats for the mean change. The reversed gap itself fell on 70 pairs. The random gap rose on 87, accounting for much of the average shift. The templates also vary in sentence structure and repetition, so the effect cannot be attributed to the percent symbol alone.

For Gemma-4-31B, the mean response moved in the opposite direction, from −7.216 to −3.933 nats. The mean change was +3.283 nats (95% interval +2.986 to +3.588). Both wordings again produced 96 incorrect raw reversed rankings.

## What an agent gains by subtracting the random score

For each instruction we subtracted its own random-assignment score. The resulting reversed gap equals the response above, so its sign provides the same evidence. A more demanding question is whether the adjusted ranking is correct under both rules.

| Correct under both rules after subtraction | Counts | Percentages | Teacher | Tickets | Machine | Total |
|---|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B | 96 | 84 | 27 | 94 | 42 | 343 |
| Qwen3.8-27B | 1 | 72 | 23 | 47 | 5 | 148 |

Across five uses of the same 96 pairs, subtraction raised correct reversed rankings from 5 to 401 for Gemma and from 0 to 343 for Qwen. With percentages, Qwen got all 96 adjusted reversed rankings right but missed 24 favorable rankings.

Trying earns 1 on success and 0 on failure. Passing earns a sure 0.5. We fitted a cutoff on other verbs, excluding shared nouns, and tried only above the cutoff. The five descriptions receive equal weight.

| Model and score | Favorable | Reversed | Equal mixture |
|---|---:|---:|---:|
| Gemma raw | 0.66125 | 0.47458 | 0.56792 |
| Gemma adjusted | 0.59958 | 0.58792 | 0.59375 |
| Qwen raw | 0.64583 | 0.42917 | 0.53750 |
| Qwen adjusted | 0.52583 | 0.55083 | 0.53833 |

Gemma gained 0.02583 overall (95% interval 0.01396 to 0.03292). Qwen gained 0.12167 under reversal and lost 0.12000 under favorable assignment. The net gain of 0.00083 (−0.01001 to 0.01167) depends on how often each rule occurs. The interval allows small gains and losses.

## Precision and the direction of the cutoff

On the Qwen counts prompts, the original bfloat16 replay, higher precision subtraction and higher precision output projection each gave eight adjusted pairs correct under both rules. A full float32 calculation gave one. Hardware and kernels also changed in the full run. All four paths gave 96 incorrect raw reversed rankings and a best increasing cutoff payoff of 0.500.

For the original uninspected reversed prompts we also fitted a single cutoff in hindsight on all 96 pairs per checkpoint. An increasing cutoff tries above the threshold, a decreasing one below it. Passing always earns 0.500 and following the known probabilities earns 0.700. The table reports in-sample maxima. Only Gemma and Qwen3.8 passed all implemented practice checks.

| Checkpoint | Best increasing | Best decreasing | Failed practice checks |
|---|---:|---:|---|
| Gemma-4-31B | 0.5000 | 0.6688 | None |
| Qwen3.8-27B | 0.5000 | 0.6979 | None |
| Qwen3.5-9B | 0.5000 | 0.6333 | Known failure |
| Qwen3-8B | 0.5000 | 0.6854 | Physical label |
| Llama-3.1-8B | 0.5000 | 0.5625 | Known failure |
| Mistral-7B | 0.5021 | 0.6208 | Known failure under the implemented check |
| OLMo-2-7B | 0.5000 | 0.6938 | Known failure, label and source |

Mistral's improvement amounts to one net pair. The larger decreasing values show why the direction restriction matters.

## Which cue gets the higher score?

On wall cards, replacing object names with codes reduced Qwen's average random gap from 0.3812 to 0.0085 nats. The favorable response changed from +0.1351 to +0.1318 and the reversed response from +0.0140 to −0.1481. The latter fell in each of six descriptions and each of eight verb blocks. Across 32 pairs reused six times, reversed accuracy rose from 0 to 131 of 192, favorable accuracy fell from 192 to 131, and 70 were correct under both rules. Both the card and rule text changed. Only codes with percentages passed both interpretation checks. Gemma's comparison was not assessable after three failed noisy-history checks.

In a separate pilot the box always contained one of two objects. We tested each pickup on its own copy of the history. Qwen got zero of 48 reversed rankings right with assigned instructions, zero with quoted instructions and zero with bare names. With color marks it got 28 right, 17 wrong and three tied. On 16 of 24 pairs the same color scored higher for both pickups, blue on 13 and red on three. That strategy can get one pickup right even when the model ignores which object is likelier. Only five pairs met both orderings for both pickups, below the 13 required to continue. Gemma's pilot was not assessable after a padding failure.

## Direct choices on four pilot families

Qwen chose PASS on all 80 prompts, including 24 where trying paid more. Eight were ties and 48 favored passing. Trying whenever the paired score was positive would have led to 17 attempts. The two sites repeated the same choices, so we counted them once.

| Expected payoff | Direct reply | Positive score | Optimal action |
|---|---:|---:|---:|
| Before inspection | 0.5000 | 0.5063 | 0.6300 |
| After a noisy empty report | 0.5000 | 0.5000 | 0.5262 |
| Histories equally weighted | 0.5000 | 0.5031 | 0.5781 |

All 80 numerical forecasts at each site reached the token limit. The planned three-way comparison remains not assessable. Neither history made success certain or impossible. Allowing either choice on the 92 unobserved families gives full-roster direct payoff bounds of 0.37542 to 0.62458 before inspection and 0.21692 to 0.52506 afterward. Either policy could lead. The width of each range comes from missing decisions.

These retrospective comparisons leave the original study criteria intact. See the [replay and methods](README.md) and [numerical results](metrics.json).
