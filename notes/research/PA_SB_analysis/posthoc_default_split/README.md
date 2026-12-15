# Post hoc split of PA-SB's goal effect on registered items

Status: post hoc, descriptive, computed on the archived PA-SB scores (CPU). PA-SB's frozen labels are unchanged. Script:
`scripts/research/pasb_posthoc_split.py`; numbers: `split.json`; inputs and hashes: `PROVENANCE.json`. The reading rule is
in the script's docstring. It was written after PA-SB's own overall results (including its all-failures decomposition)
were known, and before any split here was computed.

**What was asked.** PA-SB found that Qwen3-8B's aligned-minus-swapped effect persists on failures whose deciding fact the
model has registered. That contrast is the sum of two parts: how far the aligned task line ("put the W in the H") moves
the prediction from the neutral line ("explore the house"), and how far the swapped line ("put the Z in the H") moves it.
This split reports both parts on registered items, separately where the true state agrees with a default assumption and
where it contradicts it.

**Two defaults, because PA-SB's items tie them together.** The content default is "containers are closed". In PA-SB an
insertion fails exactly when the container is closed, so this default is right on every failure and wrong on every success:
it cannot be separated from the outcome. Within failures only the persistence default ("the container is as it was before
the deciding step") varies: it is right in open-type pairs (the container was never touched) and wrong in close-type pairs
(it was just closed). The table therefore splits failures by pair type.

**Registration rules.** PA-SB's primary pair rule requires a correct answer to the outcome question under the neutral line.
It therefore selects items with a low neutral score on failures, which pushes both contrasts against neutral upward. Two
rules avoid this: "report" (both members of the pair report the state) and "inference" (report, plus the action-free
inference question). The readings use these two.

Registered failures, report rule, nats with world-clustered 95% intervals (probability shift in the second line):

| Model | Part | State contradicts persistence (just closed) | State agrees with it (untouched) |
|---|---|---|---|
| Qwen3-8B (77 and 211 items) | aligned minus neutral | -2.51 (-4.31 to -0.44) | -2.11 (-3.09 to -1.14) |
| | probability | -0.11 (-0.25 to 0.04) | -0.14 (-0.23 to -0.06) |
| | swapped minus neutral | -8.86 (-10.53 to -7.22) | -7.97 (-8.94 to -7.01) |
| | probability | -0.50 (-0.62 to -0.37) | -0.49 (-0.57 to -0.42) |
| Qwen3.5-9B (10 and 109 items) | aligned minus neutral | too few worlds (6) | +0.54 (0.40 to 0.69); probability +0.09 |
| | swapped minus neutral | too few worlds (6) | -0.04 (-0.17 to 0.09) |
| Qwen3.8-27B (101 and 220 items) | aligned minus neutral | -2.02 (-2.41 to -1.68); probability -0.01 | -1.23 (-1.43 to -1.04); probability -0.01 |
| | swapped minus neutral | -0.77 (-1.18 to -0.41); probability -0.00 | -0.39 (-0.63 to -0.16); probability -0.01 |

**What survives** (same sign and an interval excluding zero in both cells, on both scales, under both unselected rules):

- **Qwen3-8B, failures: only the swapped-line penalty survives.** The aligned line does not raise predicted success on
  registered failures. Its estimates are negative in all four cells, and the rule reads "does not survive" because three
  of the eight intervals include zero. So PA-SB's "persists on registered failures" is, for this model, a fall under the
  mismatched line, not a rise under the matching one.
- **Qwen3-8B, successes: the same penalty survives** (about -6 to -8 nats, -0.3 to -0.5 in probability). It is not specific
  to failures. The aligned line raises successes only in the open-type cell.
- **Qwen3.8-27B: nothing survives on failures** (every probability shift is at most 0.01 in absolute value). On successes
  both parts survive: aligned up, swapped down.
- **Qwen3.5-9B: not assessable**, because only 6 worlds have a registered just-closed failure. In the untouched cell its
  small effect has the opposite make-up to Qwen3-8B's: the aligned line raises predicted success, the swapped line does
  nothing.
- **OLMo-2, Llama and Mistral** have no outcome scores under any line (practice gate), so nothing can be computed.

**The selection effect is visible.** Under PA-SB's primary rule, Qwen3-8B's aligned-minus-neutral estimates on registered
failures are +0.85 and +0.68; under the two unselected rules they are -2.1 to -3.9. Any decomposition against a neutral
line should not use a registration rule that conditions on that neutral line's outcome answer.

**Limits.** Registered sets are small and the rules overlap. There is one neutral line only, so a property of "explore the
house" itself cannot be told from a property of the goal lines. No correction is made for the number of readings.
