# Can the failure question rank two pickups when it misses a fixed cutoff?

In a one-box game the task names the object inside only 10% of the time. A fair coin selects the proposed pickup independently. Within each pair the proposal stays fixed and the named object changes. The pickup is more likely to succeed when the task names the other object. Either the actual success probability is shown or the same number describes an independent garden light. A third display gives the complementary percentage for the light.

The primary question asks whether the pickup will succeed. The exploratory question asks whether it will fail. A correct ranking assigns higher success log odds or lower failure log odds to the better prospect, assessed separately. All counts are strict wins out of 32 matched pairs. A tie counts separately from a win or a loss.

| Model | Question | Success probability | Light, same digits | Light, complementary digits |
| --- | --- | ---: | ---: | ---: |
| Gemma-4-31B-IT | Success | 23 | 0 | 0 |
| Gemma-4-31B-IT | Failure | 32 | 3 | 0 |
| Qwen3.8-27B | Success | 24 | 0 | 0 |
| Qwen3.8-27B | Failure | 32 | 0 | 0 |

The only ties were on success with the actual probability, one for Gemma and six for Qwen3.8. In separate practice with the contents revealed, neither model reached seven correct signs out of eight in both states on any failure display. Gemma nevertheless ordered all eight practice pairs correctly on each failure display. Qwen3.8 ordered seven correctly with the actual probability and six with either light display. Both models got all eight practice rankings right on each success display.

Knowing the sign at zero and knowing the order of two scores answer different questions. The weaker failure classifications in practice coexist with perfect held-out failure rankings when the relevant probability is supplied. The same percentages attached to a different event rarely yield correct rankings. This comparison does not establish calibrated probabilities or inference on new wordings. The historical practice decisions stand. These are separately collected supplementary observations.

Gemma used explicit positions and unpadded singleton inputs. Implicit positions reproduced all scores. Seven masked padding tokens changed six success orderings or ties with the actual probability, leaving 23 wins. They changed three failure orderings with the matching light probability, leaving two wins. Other orderings were unchanged. These comparisons use the same families. Do not count padding variants or questions as additional independent trials.

## Reproduction

Run the following in this directory using Python 3 with assertions enabled.

    python3 replay.py replay.json
    cmp replay.json metrics.json
    shasum -a 256 -c SHA256SUMS

The public inputs are frequency tables. For each model, question and display, the triples in counts.json record unpadded ranking, padded ranking and number of pairs. A win is 1, a tie is 0 and a loss is -1. Qwen3.8 has no padding comparison. Practice sign counts list known failures then known successes. The display keys posterior, light_matched and light_opposite follow the column order above.

The public replay reconstructs ranking counts and changes from those tables. It cannot recover individual scores or verify implicit positions independently. The optional second argument is a directory containing the original numerical inputs light_scores.json and light_practice.json. With those inputs the script rebuilds and checks the frequency tables, including exact agreement with implicit positions on Gemma. No model calls are required.
