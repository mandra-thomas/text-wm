# Paper A experiments on prediction, goal assignment and reasoning

## Do goals affect equivalent predictions differently?

On 32 fresh houses, statistical evidence about an object's location comes from an assigned code. A dictionary independently assigns meanings to the codes. The player either explores or must retrieve the indicated object. A fixed pickup succeeds exactly when the object is present. We vary the question between presence and pickup success, holding the action and evidence fixed. Each model supplied 12,288 immediate scores, crossing all three laws, two mappings, two goals, two questions, both listing orders, both dictionary orders, both observed codes and both question polarities.

The mapping preference measures how much the score gap follows the code denoting the pickup object. Goal amplification compares retrieval with exploration. The primary interaction subtracts the amplification for presence from the amplification for pickup success.

| Model | Pickup amplification | Presence amplification | Interaction in nats | Paired 95 percent interval | Positive houses |
|---|---:|---:|---:|---:|---:|
| Gemma 4 31B | 5.073 | −0.051 | 5.124 | 4.583 to 5.666 | 32 of 32 |
| Qwen3.8 27B | 0.330 | 0.185 | 0.145 | 0.121 to 0.169 | 32 of 32 |

Retrieval strengthens the preference more for action predictions on both checkpoints. Gemma shows little average amplification for presence. Qwen shows positive amplification for both questions. The interaction remains positive in each of the four order combinations. The intervals use 10,000 paired bootstrap draws of whole houses. Different score scales limit comparisons of magnitudes between models.

For each observed code, take half the difference between Yes versus No log odds on positive and complementary questions. Subtract the resulting score for fixed code B from that for A. Average this gap over favorable and reversed assignment to obtain the midpoint. The mapping preference is half the difference between aligned and exchanged midpoints. Average scores across the four presentations before ranking. The random assignment condition is reported separately. All calculations use six-decimal candidate log probabilities from single unpadded BF16 prompts.

[Gemma metrics](factorial/gemma/metrics.json) and [Qwen metrics](factorial/qwen/metrics.json) include each house's interaction, coverage, per-order effects and rankings. Run `python3 -B factorial/replay.py` with NumPy from this directory to reconstruct and check the full immediate results from the anonymous scores. The complete matched reasoning comparison for this factorial study is pending.

## Does working through the original forecasts help?

A separate experiment asked whether success was more likely than failure on the original 96 houses. A house passes the strict combined criterion only when all eight forecasts are correct across the two instructions, two informative laws and both statistical listings. Each model provided 768 forecasts per procedure.

| Model | Short Yes or No | Explain then answer | Native reasoning |
|---|---:|---:|---:|
| Gemma 4 31B | 0 of 96 | 96 of 96 | 96 of 96 |
| Qwen3.8 27B | 0 of 96 | 45 of 96 | 96 of 96 |

Both checkpoints answered 768 of 768 correctly with native reasoning. Qwen's worked answers had 46 truncations. Even crediting all unresolved cases gives at most 67 fully correct houses. The worked condition used 4,096 tokens and the short and native conditions allowed 16,384. Native reasoning changes the template and computation. This comparison leaves open whether reasoning changes the mapping effect in the separate dictionary task.

The individual reports cover first-token rankings, zero cutoffs, practice, the two individual listings and agreement with generated answers. A is the score procedure, B is the short answer, C requests an explanation, and D enables native reasoning. The primary paired ranking uses a separate complementary failure prompt. The zero cutoff on the success question provides a closer comparison with literal short answers.

- Gemma [report](response_modes/gemma/REPORT.md) and [metrics](response_modes/gemma/metrics.json)
- Qwen [report](response_modes/qwen/REPORT.md) and [metrics](response_modes/qwen/metrics.json)

Run `shasum -a 256 -c SHA256SUMS` to verify the distributed files. Each model is reported separately. No private generation traces or simulator files are included.
