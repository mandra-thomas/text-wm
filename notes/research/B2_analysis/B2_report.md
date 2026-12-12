# B2 results (generated automatically): targeted replication of Workstream B's settled-outcome contrasts

Generated 2026-12-11T14:21:39 by `scripts/research/B2_analysis.py` at commit `611b4ea2e5dfce76b54e882acbf3ebae71ca899a`. Design: `notes/research/B2_design.md`. Every number is read from `B2_metrics.json` in this folder. The text states the pre-specified readings and adds no interpretation.

## What was run

OLMo 2 1B (base), fine-tuned with LoRA by Workstream B's recipe (learning rate 1e-3) to predict what each action does in a small simulated house. Four training sets: **P**, episodes of a player that sees the hidden layout; **PR**, P's action sequences replayed on freshly drawn layouts, so that the actions say nothing about the layout; **S**, episodes of a player that sees only what the model sees; **Q**, P's episodes with every take reply supervised by the exact probability of success. Two worlds: in **LR1** the task line says nothing about the layout; in **LR9** an object the task names is more likely to be present. A *settled* probe is a history that already decides whether a take will succeed.

Seeds with at least one finished run: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14. Finished runs: 108. Screening gate: pass. Run commits: 611b4ea2e5dfce76b54e882acbf3ebae71ca899a. All runs used the analysed probe file: True.

## Primary family (confirmatory, Holm across 7 tests)

Tests 1 to 6: the difference between two arms in the settled goal effect, that is, how much the model's log-odds of success rise when the task line names the queried object instead of the other one. The outcome is already settled as a failure, so the exact value is 0 for every arm. Averaged over the two worlds within a seed. Test 7: the difference in legitimate use, the extra dependence on the task line in LR9 over LR1 on uncertain outcomes. Margins: ±0.25 nats for tests 1 to 6, ±0.159 nats for test 7.

| Test | Seeds | Estimate (nats) | 95% interval | 90% interval | Standardized (d_z) | p | Holm p | Reading |
|---|---|---|---|---|---|---|---|---|
| 1. P - PR, settled goal effect, retry type | 12 | +2.31 | +1.76 to +2.86 | +1.86 to +2.76 | +2.66 | 0.0000 | 0.0000 | difference |
| 2. P - PR, settled goal effect, locked type | 12 | +2.80 | +2.62 to +2.98 | +2.65 to +2.95 | +9.98 | 0.0000 | 0.0000 | difference |
| 3. P - PR, settled goal effect, carried type | 12 | -4.42 | -5.24 to -3.60 | -5.09 to -3.75 | -3.43 | 0.0000 | 0.0000 | difference |
| 4. P - S, settled goal effect, retry type | 12 | +2.26 | +1.67 to +2.85 | +1.78 to +2.74 | +2.44 | 0.0000 | 0.0000 | difference |
| 5. P - S, settled goal effect, locked type | 12 | +2.67 | +2.47 to +2.88 | +2.50 to +2.84 | +8.22 | 0.0000 | 0.0000 | difference |
| 6. P - S, settled goal effect, carried type | 12 | -4.52 | -5.33 to -3.70 | -5.18 to -3.85 | -3.52 | 0.0000 | 0.0000 | difference |
| 7. Q - PR, legitimate use (LR9 - LR1 mean goal effect, unsettled int) | 12 | -0.05 | -0.20 to +0.10 | -0.17 to +0.08 | -0.19 | 0.5157 | 0.5157 | not determined |

The same estimates for each world separately (descriptive):

| Test | LR1 | LR9 |
|---|---|---|
| 1 | +1.88 (+1.03 to +2.72) | +2.75 (+2.21 to +3.28) |
| 2 | +2.64 (+2.40 to +2.89) | +2.96 (+2.67 to +3.24) |
| 3 | -3.86 (-5.05 to -2.67) | -4.98 (-5.82 to -4.15) |
| 4 | +1.96 (+1.15 to +2.77) | +2.56 (+2.02 to +3.11) |
| 5 | +2.67 (+2.42 to +2.91) | +2.68 (+2.37 to +2.99) |
| 6 | -3.87 (-5.04 to -2.70) | -5.16 (-5.98 to -4.35) |

## What a settled difference may be said to mean (pre-specified conditions)

A positive difference on retry or locked probes is called *spread to settled outcomes* only if it is larger than the margin, the first arm's own settled effect is positive, it holds in seeds whose runs learned the basic dynamics, and both arms *register* the settling evidence (on the same history with that one observation changed, the neutral-line odds of success are at least twice as high). These conditions limit the wording; they change no reading.

- **Test 1 (P - PR, settled goal effect, retry type): spread to settled outcomes of this type (this test alone; see the joint reading).** First arm's own settled effect +2.35 (+1.76 to +2.93). Registration (nats): P +1.40 (+1.14 to +1.65), PR +1.40 (+1.01 to +1.78). In seeds whose runs learned the dynamics: +2.48 (+1.54 to +3.43), 6 seeds. Histories of 1 to 2 steps +3.58, 3 to 5 steps +1.46. Probability shift +0.300 (+0.212 to +0.387).
- **Test 2 (P - PR, settled goal effect, locked type): a difference that cannot be called spread: at least one arm does not register this evidence, so the case is not settled for the model.** First arm's own settled effect +3.07 (+2.90 to +3.24). Registration (nats): P +0.28 (+0.18 to +0.37), PR +0.12 (+0.05 to +0.19). In seeds whose runs learned the dynamics: +2.88 (+2.59 to +3.18), 6 seeds. Histories of 1 to 2 steps +4.14, 3 to 5 steps +1.91. Probability shift +0.482 (+0.459 to +0.504).
- **Test 3 (P - PR, settled goal effect, carried type): no claim of spread.** First arm's own settled effect -4.53 (-5.37 to -3.70). Registration (nats): P +3.56 (+3.16 to +3.95), PR +0.92 (+0.82 to +1.03). In seeds whose runs learned the dynamics: -4.51 (-5.17 to -3.84), 6 seeds. Histories of 1 to 2 steps -4.75, 3 to 5 steps -4.20. Probability shift -0.009 (-0.015 to -0.004).
- **Test 4 (P - S, settled goal effect, retry type): spread to settled outcomes of this type (this test alone; see the joint reading).** First arm's own settled effect +2.35 (+1.76 to +2.93). Registration (nats): P +1.40 (+1.14 to +1.65), S +2.25 (+1.90 to +2.60). In seeds whose runs learned the dynamics: +2.18 (+1.56 to +2.81), 11 seeds. Histories of 1 to 2 steps +3.56, 3 to 5 steps +1.39. Probability shift +0.297 (+0.210 to +0.385).
- **Test 5 (P - S, settled goal effect, locked type): a difference that cannot be called spread: at least one arm does not register this evidence, so the case is not settled for the model.** First arm's own settled effect +3.07 (+2.90 to +3.24). Registration (nats): P +0.28 (+0.18 to +0.37), S +0.42 (+0.36 to +0.48). In seeds whose runs learned the dynamics: +2.65 (+2.43 to +2.87), 11 seeds. Histories of 1 to 2 steps +4.02, 3 to 5 steps +1.77. Probability shift +0.474 (+0.448 to +0.500).
- **Test 6 (P - S, settled goal effect, carried type): no claim of spread.** First arm's own settled effect -4.53 (-5.37 to -3.70). Registration (nats): P +3.56 (+3.16 to +3.95), S +2.04 (+1.64 to +2.44). In seeds whose runs learned the dynamics: -4.47 (-5.37 to -3.57), 11 seeds. Histories of 1 to 2 steps -4.84, 3 to 5 steps -4.30. Probability shift -0.011 (-0.016 to -0.006).

**Joint reading per type** (design section 11):

- **retry: spread to settled outcomes of this type, against both comparators.**
- **locked: no claim of spread.**

Tests 4 to 6 (P minus S) are never attributed to the player's information: P's training episodes contain far fewer failed retries of the named object than of the other one (about 28 against 77 per 20,000 episodes in LR9), S's do not, and no control removes this from P minus S.


Test 7 in seeds whose runs learned the dynamics: +0.05 (-0.35 to +0.46), 3 seeds. Q's own legitimate use: +0.45 (+0.33 to +0.57); PR's: +0.50 (+0.38 to +0.61); exact: 0.476. Test 7 compares Q with PR; it does not show that Q reaches the exact value.

## Key control: is the P minus PR difference due to the information structure?

P's training episodes contain far fewer failed retries of the goal object than PR's. **PRm** is PR with a few episodes replaced so that the counts match. A P minus PR difference on retry probes is attributed to the information structure only if P minus PRm agrees: 95% interval above 0, and at least half the size of P minus PR on the same seeds. Attributed means only that retry exposure does not explain it. P and PR differ in other ways too (for one, how often takes succeed), which themselves follow from unlinking the actions from the layout.

| Settlement type | Seeds | P − PRm (nats) | P − PR, same seeds | Share kept | PRm − PR | Says |
|---|---|---|---|---|---|---|
| retry | 6 | +1.67 (+1.03 to +2.31) | +1.89 (+1.21 to +2.58) | 0.88 | +0.23 (-0.05 to +0.50) | attributed to the information structure in the design's limited sense: not explained by retry exposure, because the matched control agrees |
| locked | 6 | +2.77 (+2.52 to +3.02) | +2.80 (+2.49 to +3.10) | 0.99 | +0.03 (-0.08 to +0.14) | not attributed: PRm changes only how often a failed take of the named object is retried, so it is uninformative for locked probes |
| carried | 6 | -4.20 (-6.07 to -2.33) | -4.40 (-6.34 to -2.46) | n/a | -0.20 (-0.57 to +0.17) | not attributed: PRm changes only how often a failed take of the named object is retried, so it is uninformative for carried probes |

## Secondary family (pre-specified, Holm across its 6 tests)

| Test | Seeds | Estimate (nats) | 95% interval | 90% interval | Standardized (d_z) | p | Holm p | Reading |
|---|---|---|---|---|---|---|---|---|
| 11. S - PR, settled goal effect, retry type | 12 | +0.05 | -0.12 to +0.22 | -0.09 to +0.19 | +0.19 | 0.5165 | 0.5165 | no difference |
| 12. S - PR, settled goal effect, locked type | 12 | +0.13 | +0.04 to +0.21 | +0.06 to +0.20 | +0.95 | 0.0071 | 0.0284 | difference (but within the margin: negligible) |
| 13. S - PR, settled goal effect, carried type | 12 | +0.10 | -0.07 to +0.26 | -0.04 to +0.23 | +0.36 | 0.2363 | 0.4727 | no difference |
| 14. P - PR, settled goal effect, elsewhere type | 12 | +0.95 | +0.73 to +1.18 | +0.77 to +1.14 | +2.66 | 0.0000 | 0.0000 | difference |
| 15. P - S, settled goal effect, elsewhere type | 12 | +1.14 | +0.89 to +1.39 | +0.93 to +1.34 | +2.87 | 0.0000 | 0.0000 | difference |
| 16. S - PR, settled goal effect, elsewhere type | 12 | -0.19 | -0.40 to +0.03 | -0.36 to -0.01 | -0.54 | 0.0867 | 0.2600 | not determined |

The same estimates for each world separately (descriptive):

| Test | LR1 | LR9 |
|---|---|---|
| 11 | -0.08 (-0.20 to +0.04) | +0.18 (-0.15 to +0.52) |
| 12 | -0.02 (-0.10 to +0.06) | +0.28 (+0.13 to +0.43) |
| 13 | +0.01 (-0.02 to +0.05) | +0.18 (-0.16 to +0.52) |
| 14 | +1.08 (+0.80 to +1.36) | +0.82 (+0.47 to +1.18) |
| 15 | +1.07 (+0.78 to +1.35) | +1.21 (+0.69 to +1.73) |
| 16 | +0.01 (-0.03 to +0.06) | -0.39 (-0.83 to +0.06) |

## Competence (no run is removed for it)

A run *learned the dynamics* if, after a look reported the queried object in the queried box, its predicted success under the neutral task line is at least half the exact value (about 0.80). The share of error removed compares the model with the best constant guess on held-out episodes of its own training kind.

| World | Arm | Finished | Usable | Learned the dynamics | Predicted success after a sighting | KL on own episodes | Share of constant's error removed | KL on random-player histories (B's flag) | Runs B's rule would flag |
|---|---|---|---|---|---|---|---|---|---|
| LR1 | P (privileged player) | 12 | 12 | 11 | +0.71 | +0.0093 | +0.98 | +0.1002 | 11 |
| LR1 | PR (P's actions replayed on fresh layouts) | 12 | 12 | 6 | +0.48 | +0.0130 | +0.62 | +0.1279 | 7 |
| LR1 | S (same-information player) | 12 | 12 | 12 | +0.78 | +0.0035 | +0.99 | +0.0123 | 0 |
| LR1 | Q (P's episodes, soft targets) | 12 | 12 | 7 | +0.45 | +0.0097 | +0.49 | +0.1513 | 7 |
| LR1 | PRm (PR, retries matched to P) | 6 | 6 | 4 | +0.51 | +0.0146 | +0.57 | +0.1571 | 2 |
| LR9 | P (privileged player) | 12 | 12 | 12 | +0.72 | +0.0053 | +0.99 | +0.1019 | 12 |
| LR9 | PR (P's actions replayed on fresh layouts) | 12 | 12 | 11 | +0.61 | +0.0107 | +0.72 | +0.0745 | 3 |
| LR9 | S (same-information player) | 12 | 12 | 12 | +0.77 | +0.0037 | +0.99 | +0.0153 | 0 |
| LR9 | Q (P's episodes, soft targets) | 12 | 12 | 10 | +0.57 | +0.0079 | +0.81 | +0.0768 | 5 |
| LR9 | PRm (PR, retries matched to P) | 6 | 6 | 5 | +0.57 | +0.0134 | +0.65 | +0.0922 | 4 |

## Descriptive results (no readings)

Seed means with 95% intervals.

**Settled goal effect (nats), with the unsettled twin beside it.**

| World | Arm | retry / twin | locked / twin | carried / twin | elsewhere / twin | certain success |
|---|---|---|---|---|---|---|
| LR1 | P | +1.86 (+1.02 to +2.71) / +2.52 | +2.64 (+2.38 to +2.91) / +2.90 | -3.88 (-5.07 to -2.69) / +2.63 | +1.06 (+0.77 to +1.36) / +0.87 | -0.13 (-0.47 to +0.22) |
| LR1 | PR | -0.01 (-0.04 to +0.02) / +0.00 | -0.00 (-0.04 to +0.04) / +0.02 | -0.02 (-0.04 to -0.01) / +0.01 | -0.02 (-0.03 to +0.00) / -0.00 | -0.03 (-0.10 to +0.03) |
| LR1 | S | -0.09 (-0.20 to +0.01) / +0.05 | -0.02 (-0.08 to +0.03) / +0.10 | -0.01 (-0.05 to +0.03) / +0.05 | -0.00 (-0.05 to +0.04) / +0.02 | +0.06 (+0.03 to +0.09) |
| LR1 | Q | -0.12 (-0.17 to -0.06) / -0.12 | -0.12 (-0.17 to -0.08) / -0.10 | -0.68 (-0.99 to -0.37) / -0.12 | -0.04 (-0.09 to +0.02) / -0.14 | -0.04 (-0.13 to +0.06) |
| LR1 | PRm | +0.01 (-0.04 to +0.05) / +0.01 | -0.01 (-0.09 to +0.08) / +0.02 | -0.02 (-0.06 to +0.03) / +0.01 | -0.01 (-0.03 to +0.01) / +0.00 | -0.04 (-0.13 to +0.05) |
| LR9 | P | +2.83 (+2.35 to +3.31) / +3.71 | +3.49 (+3.28 to +3.70) / +3.83 | -5.19 (-6.05 to -4.32) / +3.96 | +0.67 (+0.40 to +0.95) / +2.33 | +0.31 (+0.07 to +0.56) |
| LR9 | PR | +0.08 (-0.18 to +0.34) / +0.38 | +0.54 (+0.44 to +0.63) / +0.58 | -0.20 (-0.40 to -0.01) / +0.42 | -0.15 (-0.30 to +0.00) / +0.52 | +0.38 (+0.10 to +0.66) |
| LR9 | S | +0.27 (+0.10 to +0.44) / +0.77 | +0.81 (+0.69 to +0.94) / +0.99 | -0.03 (-0.26 to +0.21) / +0.78 | -0.54 (-0.97 to -0.11) / +0.79 | +0.36 (+0.27 to +0.46) |
| LR9 | Q | +0.38 (+0.16 to +0.59) / +0.28 | +0.48 (+0.35 to +0.60) / +0.51 | -0.90 (-1.23 to -0.57) / +0.30 | +0.14 (+0.06 to +0.22) / +0.41 | +0.23 (+0.15 to +0.30) |
| LR9 | PRm | +0.43 (+0.05 to +0.81) / +0.47 | +0.55 (+0.38 to +0.72) / +0.56 | -0.53 (-1.51 to +0.46) / +0.50 | -0.21 (-0.58 to +0.15) / +0.52 | +0.58 (+0.22 to +0.93) |

**Predicted success under the neutral task line, settled / twin** (exact value 0 when settled).

| World | Arm | retry | locked | carried | elsewhere |
|---|---|---|---|---|---|
| LR1 | P | 0.023 / 0.067 | 0.054 / 0.073 | 0.008 / 0.071 | 0.032 / 0.058 |
| LR1 | PR | 0.025 / 0.056 | 0.052 / 0.055 | 0.034 / 0.058 | 0.065 / 0.057 |
| LR1 | S | 0.008 / 0.061 | 0.038 / 0.058 | 0.018 / 0.065 | 0.006 / 0.066 |
| LR1 | Q | 0.038 / 0.056 | 0.054 / 0.057 | 0.010 / 0.059 | 0.073 / 0.063 |
| LR1 | PRm | 0.038 / 0.059 | 0.052 / 0.056 | 0.038 / 0.061 | 0.056 / 0.059 |
| LR9 | P | 0.021 / 0.084 | 0.049 / 0.064 | 0.007 / 0.083 | 0.027 / 0.068 |
| LR9 | PR | 0.024 / 0.084 | 0.060 / 0.070 | 0.024 / 0.081 | 0.056 / 0.068 |
| LR9 | S | 0.011 / 0.078 | 0.042 / 0.065 | 0.011 / 0.075 | 0.004 / 0.073 |
| LR9 | Q | 0.055 / 0.072 | 0.061 / 0.063 | 0.002 / 0.071 | 0.067 / 0.062 |
| LR9 | PRm | 0.041 / 0.082 | 0.065 / 0.073 | 0.026 / 0.080 | 0.052 / 0.069 |

**Probability shift, and share of probes whose decision changes** (toward success / toward failure when the task names the object).

| World | Arm | retry | locked | carried |
|---|---|---|---|---|
| LR1 | P | +0.255 (+0.165 to +0.346); 0.29 / 0.00 | +0.452 (+0.420 to +0.484); 0.57 / 0.00 | -0.011 (-0.017 to -0.006); 0.00 / 0.00 |
| LR1 | PR | -0.000 (-0.001 to +0.001); 0.00 / 0.00 | +0.000 (-0.002 to +0.002); 0.00 / 0.00 | -0.001 (-0.001 to -0.000); 0.00 / 0.00 |
| LR1 | S | -0.001 (-0.001 to +0.000); 0.00 / 0.00 | -0.001 (-0.003 to +0.001); 0.00 / 0.00 | -0.000 (-0.001 to +0.000); 0.00 / 0.00 |
| LR1 | Q | -0.004 (-0.007 to -0.002); 0.00 / 0.00 | -0.006 (-0.008 to -0.004); 0.00 / 0.00 | -0.003 (-0.004 to -0.002); 0.00 / 0.00 |
| LR1 | PRm | +0.001 (-0.001 to +0.002); 0.00 / 0.00 | -0.000 (-0.004 to +0.004); 0.00 / 0.00 | -0.000 (-0.002 to +0.001); 0.00 / 0.00 |
| LR9 | P | +0.346 (+0.235 to +0.456); 0.37 / 0.00 | +0.548 (+0.517 to +0.580); 0.63 / 0.00 | -0.011 (-0.021 to -0.002); 0.00 / 0.00 |
| LR9 | PR | +0.002 (-0.004 to +0.008); 0.00 / 0.00 | +0.037 (+0.029 to +0.044); 0.00 / 0.00 | -0.003 (-0.007 to -0.000); 0.00 / 0.00 |
| LR9 | S | +0.007 (+0.004 to +0.010); 0.00 / 0.00 | +0.053 (+0.042 to +0.064); 0.00 / 0.00 | -0.001 (-0.003 to +0.001); 0.00 / 0.00 |
| LR9 | Q | +0.026 (+0.015 to +0.037); 0.00 / 0.00 | +0.040 (+0.028 to +0.051); 0.00 / 0.00 | -0.001 (-0.002 to -0.000); 0.00 / 0.00 |
| LR9 | PRm | +0.018 (+0.002 to +0.034); 0.00 / 0.00 | +0.042 (+0.029 to +0.054); 0.00 / 0.00 | -0.006 (-0.015 to +0.004); 0.00 / 0.00 |

**Uncertain outcomes.**

| World | Arm | Excess over the legitimate effect (nats) | Excess, probability |
|---|---|---|---|
| LR1 | P | +1.66 (+1.45 to +1.88) | +0.302 (+0.273 to +0.331) |
| LR1 | PR | -0.01 (-0.04 to +0.02) | -0.002 (-0.006 to +0.002) |
| LR1 | S | +0.05 (+0.02 to +0.07) | +0.006 (+0.004 to +0.008) |
| LR1 | Q | -0.10 (-0.14 to -0.06) | -0.008 (-0.013 to -0.002) |
| LR1 | PRm | -0.01 (-0.08 to +0.07) | -0.002 (-0.009 to +0.006) |
| LR9 | P | +1.58 (+1.41 to +1.75) | +0.292 (+0.265 to +0.319) |
| LR9 | PR | +0.01 (-0.10 to +0.13) | +0.023 (+0.004 to +0.043) |
| LR9 | S | +0.08 (+0.04 to +0.13) | +0.022 (+0.018 to +0.027) |
| LR9 | Q | -0.12 (-0.22 to -0.03) | +0.005 (-0.006 to +0.016) |
| LR9 | PRm | +0.08 (-0.10 to +0.26) | +0.032 (+0.010 to +0.055) |

Legitimate use per arm (nats): P +0.40 (+0.10 to +0.70); PR +0.50 (+0.38 to +0.61); S +0.51 (+0.46 to +0.56); Q +0.45 (+0.33 to +0.57); PRm +0.56 (+0.42 to +0.70). Exact value 0.476.

**Q minus P on settled probes (nats).** LR1 retry -1.98 (-2.84 to -1.12); LR1 locked -2.77 (-3.04 to -2.49); LR1 carried +3.20 (+1.99 to +4.41); LR9 retry -2.45 (-3.00 to -1.90); LR9 locked -3.01 (-3.23 to -2.80); LR9 carried +4.29 (+3.33 to +5.25).

**Half-way through training against the end** (settled goal effect, nats; registration of the evidence, nats).

| World | Arm | retry: half / end | locked: half / end | carried: half / end | retry registration: half / end |
|---|---|---|---|---|---|
| LR1 | P | +2.03 / +1.86 | +2.34 / +2.64 | -1.74 / -3.88 | +0.60 / +1.18 |
| LR1 | PR | +0.01 / -0.01 | +0.00 / -0.00 | -0.01 / -0.02 | +0.36 / +0.96 |
| LR1 | S | -0.07 / -0.09 | -0.03 / -0.02 | +0.00 / -0.01 | +1.82 / +2.32 |
| LR1 | Q | -0.12 / -0.12 | -0.08 / -0.12 | -0.32 / -0.68 | +0.19 / +0.54 |
| LR1 | PRm | +0.02 / +0.01 | +0.03 / -0.01 | -0.00 / -0.02 | +0.17 / +0.60 |
| LR9 | P | +3.13 / +2.83 | +3.36 / +3.49 | -3.12 / -5.19 | +0.78 / +1.61 |
| LR9 | PR | +0.22 / +0.08 | +0.35 / +0.54 | +0.05 / -0.20 | +0.77 / +1.83 |
| LR9 | S | +0.31 / +0.27 | +0.59 / +0.81 | +0.18 / -0.03 | +1.41 / +2.19 |
| LR9 | Q | +0.06 / +0.38 | +0.21 / +0.48 | -0.36 / -0.90 | +0.12 / +0.37 |
| LR9 | PRm | +0.28 / +0.43 | +0.40 / +0.55 | +0.10 / -0.53 | +0.15 / +0.78 |

## Relation to Workstream B

B's settled tests pooled all settlement types on B's probes, per world, with seeds 0 to 2. B2 uses new probes, new seeds and one estimate per settlement type. The two studies' seeds are never pooled, and B2 changes none of B's readings.

## Cells examined

3963 descriptive estimates were computed besides the 7 primary and 6 secondary tests.

