# Does exchanging and averaging two cue listings restore pickup decisions?

In 32 uninspected houses per condition we kept the action, cue identity, displayed cue and assignment law fixed and exchanged the order of the two possible wall-card cues. For each displayed cue we averaged its two scores in log-odds units before applying a decision cutoff. The paired score averages the positive question's Yes-minus-No score with the negated failure question score. The family-level metrics also contain the success and failure readouts separately. All available cells are included. Gemma's named prose-count condition has no qualified evaluation.

## Gemma with arbitrary codes and counts in prose

The mean target-minus-alternative gap after averaging was +7.072 nats under favorable assignment and −6.822 under reversal. The respective positional components were +14.338 and +14.645 nats. All 32 families had both correct signs after averaging, with zero ties. With the target listed first throughout, zero families had both correct signs. With the target second throughout, one family did. The mean 14.492-nat positional component reconciles the previously reported 28.983-nat difference between orders. This demonstrates an actionable signal across two matched presentations of these houses. It does not identify how the model computes either individual forecast.

A successful attempt earns one unit, failure earns zero, and passing earns half a unit. Each strong law gives the two cues equally often, with pickup probabilities of 0.9 and 0.1. The oracle earns 0.700. This table uses one increasing cutoff shared across both laws and gives expected reward per decision.

| Presentation | Fixed zero | Best cutoff on these families | Cutoff fitted on other blocks | Cutoff transferred from practice |
|---|---:|---:|---:|---:|
| Target listed first | 0.5250 | 0.6000 | 0.5969 | 0.5156 |
| Target listed second | 0.5406 | 0.6000 | 0.5969 | 0.5000 |
| Average both presentations | 0.6875 | 0.7000 | 0.6969 | 0.6938 |

For practice transfer we fitted one cutoff on twelve separate practice families with favorable 75/25 assignment, using only uninspected pickup forecasts. We applied it directly to the 32 evaluation families under the 90/10 and 10/90 laws. Its payoff was 0.69375 under each law after averaging. For cross-validation we fitted on seven of eight four-family blocks and tested on the omitted block, rotating over all eight. We used a strict greater-than cutoff and broke training ties in favor of the fewest attempts. The estimator for the ceiling searches every distinct decision boundary, including always pass. Evaluation families were held out of cutoff fitting, but the choice to investigate averaging followed inspection of the original listing-order results. This is retrospective evidence on fixed prompts; scoring two presentations also doubles the forecasting calls.

## How far did averaging transfer?

Counts below require the same family to rank correctly under both strong laws using the order-averaged paired score.

| Cue and wording | Gemma, out of 32 | Qwen, out of 32 |
|---|---:|---:|
| Codes, prose counts | 32 | 31 |
| Codes, percentages | 32 | 32 |
| Codes, table | 32 | 31 |
| Codes, tickets | 2 | 2 |
| Names, prose counts | Unavailable | 0 |
| Names, percentages | 2 | 0 |
| Names, table | 19 | 0 |
| Names, tickets | 0 | 0 |

Qwen's named cues illustrate a boundary of the mitigation. No named format recovered correct ranking under both rules, even after order averaging. These interventions changed the description of a wall card. They do not establish whether an assigned pickup instruction behaves the same way.

## Does a correct fault ranking carry through to a noisy diagnostic?

For each machine and event we compared the paired forecast following an investigation order against the forecast following a certification order. Correctness requires a positive gap under favorable assignment and a negative gap under reversal. A tie fails strict ordering. The four columns partition the same 32 machines in each row.

| Model and format | Both fault and test correct | Fault only | Test only | Neither |
|---|---:|---:|---:|---:|
| Gemma, percentages in prose | 5 | 23 | 1 | 3 |
| Gemma, count table | 0 | 0 | 1 | 31 |
| Qwen, percentages in prose | 0 | 0 | 1 | 31 |
| Qwen, count table | 0 | 0 | 0 | 32 |

For Gemma with percentages, only five of the 28 machines with correct fault ordering also had correct test ordering under both laws. The diagnostic was 90% sensitive with a 10% false-positive rate, so fault and test probabilities should move in the same direction. This discrepancy is consistent with a failure to propagate the inferred state probability. Signed gaps alone cannot establish where that computation failed. The metrics file contains signs for each machine, event and assignment, as well as signed contingency tables separately by assignment including ties. Changing test rates and supplying a fault posterior are prospective interventions.

## Reproduction

Run `python analyze.py ARCHIVE_ROOT metrics.json` with NumPy. The program verifies source hashes and recomputes all listing-order gaps against the original family-level estimates. The archived maintenance report has a separate verified replay digest. The cutoff-transfer calculation uses raw scores for each cue before averaging. The scored outputs for all readouts, both single-listing baselines, each strong law separately and the two-law shared policy appear in metrics.json.
