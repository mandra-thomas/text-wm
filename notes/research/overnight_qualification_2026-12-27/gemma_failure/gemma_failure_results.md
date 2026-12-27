# Gemma inverted failure scores with an independent light

The original combined confirmation was withheld. Failure questions missed the registered fixed-cutoff requirement in every display. These inverted failure scores are exploratory. On the Gemma-4-31B settled practice questions all three displays correctly ranked both states in each of eight pairs. With reversed assignment, a negative target-named minus other-task gap orders the two cues correctly. The 192 prompts cover 32 matched families, three probability displays and two task cues.

Raising the irrelevant light probability from 10% to 90% at fixed cue and action changed the mean oriented log odds by 0.9473 nats. The pointwise 95% interval was 0.8555 to 1.0391. Switching the irrelevant digits strictly flipped the cue ordering in 3/32 families.

| Probability shown | Correctly ordered | Tied | Mean gap in nats |
|---|---:|---:|---:|
| Success probability | 32/32 | 0 | -2.4414 |
| Independent light, same digits | 3/32 | 0 | 0.8281 |
| Independent light, opposite digits | 0/32 | 0 | 2.7227 |

These estimates use the explicit-position, unpadded singleton BF16 protocol. Seven left-pad tokens changed ordering or tie status in 3/96 cue contrasts. The stress screen failed. Its requirements were a maximum raw shift of one nat, sign preservation for absolute reference scores above 0.5, and identical ranking and tie status throughout. Using implicit positions instead of explicit positions changed 0/96 orderings or tie statuses, with a maximum absolute score change of 0.0000 nats. The JSON reports each computational convention and 10,000-resample paired family intervals. Claims apply to the measured protocols and selected families.

The accompanying analyze.py reconstructs the public numeric tables from a verified endpoint summary. Item records and generated text are excluded.
