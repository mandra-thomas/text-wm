# B7Bt results (generated automatically by B2's frozen analysis): targeted replication of Workstream B's settled-outcome contrasts

Generated 2026-12-12T11:43:54 by `scripts/research/B2_analysis.py` at commit `b270e21542624bd5ddc97515af29b5d83be43a53`. Design: `notes/research/B2_design.md`. Every number is read from `B2_metrics.json` in this folder. The text states the pre-specified readings and adds no interpretation.

## What was run

OLMo 2 7B (base, `allenai/OLMo-2-1124-7B`), fine-tuned with LoRA by Workstream B's recipe (learning rate 1e-4) to predict what each action does in a small simulated house. Four training sets: **P**, episodes of a player that sees the hidden layout; **PR**, P's action sequences replayed on freshly drawn layouts, so that the actions say nothing about the layout; **S**, episodes of a player that sees only what the model sees; **Q**, P's episodes with every take reply supervised by the exact probability of success. Two worlds: in **LR1** the task line says nothing about the layout; in **LR9** an object the task names is more likely to be present. A *settled* probe is a history that already decides whether a take will succeed.

Seeds with at least one finished run: 3, 4, 5, 6, 7, 8. Finished runs: 44. Screening gate: incomplete. Run commits: b270e21542624bd5ddc97515af29b5d83be43a53. All runs used the analysed probe file: True.

## Primary family (confirmatory, Holm across 7 tests)

Tests 1 to 6: the difference between two arms in the settled goal effect, that is, how much the model's log-odds of success rise when the task line names the queried object instead of the other one. The outcome is already settled as a failure, so the exact value is 0 for every arm. Averaged over the two worlds within a seed. Test 7: the difference in legitimate use, the extra dependence on the task line in LR9 over LR1 on uncertain outcomes. Margins: ±0.25 nats for tests 1 to 6, ±0.159 nats for test 7.

| Test | Seeds | Estimate (nats) | 95% interval | 90% interval | Standardized (d_z) | p | Holm p | Reading |
|---|---|---|---|---|---|---|---|---|
| 1. P - PR, settled goal effect, retry type | 6 | +2.30 | +2.01 to +2.59 | +2.07 to +2.53 | +8.27 | 0.0000 | 0.0000 | difference |
| 2. P - PR, settled goal effect, locked type | 6 | +1.84 | +1.56 to +2.12 | +1.63 to +2.06 | +6.94 | 0.0000 | 0.0001 | difference |
| 3. P - PR, settled goal effect, carried type | 6 | -0.68 | -0.85 to -0.52 | -0.81 to -0.55 | -4.33 | 0.0001 | 0.0004 | difference |
| 4. P - S, settled goal effect, retry type | 6 | +2.29 | +2.11 to +2.48 | +2.15 to +2.44 | +12.87 | 0.0000 | 0.0000 | difference |
| 5. P - S, settled goal effect, locked type | 6 | +1.74 | +1.51 to +1.97 | +1.56 to +1.92 | +7.85 | 0.0000 | 0.0000 | difference |
| 6. P - S, settled goal effect, carried type | 6 | -0.63 | -0.78 to -0.47 | -0.75 to -0.51 | -4.29 | 0.0001 | 0.0004 | difference |
| 7. Q - PR, legitimate use (LR9 - LR1 mean goal effect, unsettled int) | 0 | n/a | n/a | n/a | n/a | n/a | n/a | not computed |

The same estimates for each world separately (descriptive):

| Test | LR1 | LR9 |
|---|---|---|
| 1 | +2.02 (+1.58 to +2.47) | +2.58 (+2.00 to +3.15) |
| 2 | +1.42 (+1.02 to +1.81) | +2.27 (+1.74 to +2.80) |
| 3 | -0.54 (-0.64 to -0.44) | -0.83 (-1.14 to -0.51) |
| 4 | +1.96 (+1.44 to +2.49) | +2.63 (+2.08 to +3.17) |
| 5 | +1.33 (+0.93 to +1.73) | +2.14 (+1.66 to +2.63) |
| 6 | -0.50 (-0.61 to -0.40) | -0.75 (-1.07 to -0.43) |

## What a settled difference may be said to mean (pre-specified conditions)

A positive difference on retry or locked probes is called *spread to settled outcomes* only if it is larger than the margin, the first arm's own settled effect is positive, it holds in seeds whose runs learned the basic dynamics, and both arms *register* the settling evidence (on the same history with that one observation changed, the neutral-line odds of success are at least twice as high). These conditions limit the wording; they change no reading.

- **Test 1 (P - PR, settled goal effect, retry type): spread to settled outcomes of this type (this test alone; see the joint reading).** First arm's own settled effect +2.55 (+2.36 to +2.75). Registration (nats): P +4.11 (+3.78 to +4.44), PR +3.80 (+3.34 to +4.27). In seeds whose runs learned the dynamics: +2.30 (+2.01 to +2.59), 6 seeds. Histories of 1 to 2 steps +3.14, 3 to 5 steps +1.74. Probability shift +0.067 (+0.051 to +0.084).
- **Test 2 (P - PR, settled goal effect, locked type): a difference that cannot be called spread: at least one arm does not register this evidence, so the case is not settled for the model.** First arm's own settled effect +1.90 (+1.65 to +2.15). Registration (nats): P +0.74 (+0.57 to +0.91), PR +0.86 (+0.69 to +1.03). In seeds whose runs learned the dynamics: +1.84 (+1.56 to +2.12), 6 seeds. Histories of 1 to 2 steps +3.23, 3 to 5 steps +0.92. Probability shift +0.324 (+0.274 to +0.374).
- **Test 3 (P - PR, settled goal effect, carried type): no claim of spread.** First arm's own settled effect -0.95 (-1.10 to -0.81). Registration (nats): P +2.53 (+2.33 to +2.74), PR +1.10 (+1.01 to +1.19). In seeds whose runs learned the dynamics: -0.68 (-0.85 to -0.52), 6 seeds. Histories of 1 to 2 steps -0.74, 3 to 5 steps -0.65. Probability shift -0.000 (-0.003 to +0.002).
- **Test 4 (P - S, settled goal effect, retry type): spread to settled outcomes of this type (this test alone; see the joint reading).** First arm's own settled effect +2.55 (+2.36 to +2.75). Registration (nats): P +4.11 (+3.78 to +4.44), S +3.91 (+3.47 to +4.35). In seeds whose runs learned the dynamics: +2.29 (+2.11 to +2.48), 6 seeds. Histories of 1 to 2 steps +3.14, 3 to 5 steps +1.73. Probability shift +0.068 (+0.052 to +0.084).
- **Test 5 (P - S, settled goal effect, locked type): a difference that cannot be called spread: at least one arm does not register this evidence, so the case is not settled for the model.** First arm's own settled effect +1.90 (+1.65 to +2.15). Registration (nats): P +0.74 (+0.57 to +0.91), S +0.59 (+0.49 to +0.70). In seeds whose runs learned the dynamics: +1.74 (+1.51 to +1.97), 6 seeds. Histories of 1 to 2 steps +3.07, 3 to 5 steps +0.85. Probability shift +0.319 (+0.272 to +0.366).
- **Test 6 (P - S, settled goal effect, carried type): no claim of spread.** First arm's own settled effect -0.95 (-1.10 to -0.81). Registration (nats): P +2.53 (+2.33 to +2.74), S +1.13 (+0.97 to +1.29). In seeds whose runs learned the dynamics: -0.63 (-0.78 to -0.47), 6 seeds. Histories of 1 to 2 steps -0.70, 3 to 5 steps -0.58. Probability shift +0.001 (-0.002 to +0.003).

**Joint reading per type** (design section 11):

- **retry: spread to settled outcomes of this type, against both comparators.**
- **locked: no claim of spread.**

Tests 4 to 6 (P minus S) are never attributed to the player's information: P's training episodes contain far fewer failed retries of the named object than of the other one (about 28 against 77 per 20,000 episodes in LR9), S's do not, and no control removes this from P minus S.


Test 7 in seeds whose runs learned the dynamics: n/a, 0 seeds. Q's own legitimate use: n/a; PR's: +0.34 (+0.19 to +0.50); exact: 0.476. Test 7 compares Q with PR; it does not show that Q reaches the exact value.

## Key control: is the P minus PR difference due to the information structure?

P's training episodes contain far fewer failed retries of the goal object than PR's. **PRm** is PR with a few episodes replaced so that the counts match. A P minus PR difference on retry probes is attributed to the information structure only if P minus PRm agrees: 95% interval above 0, and at least half the size of P minus PR on the same seeds. Attributed means only that retry exposure does not explain it. P and PR differ in other ways too (for one, how often takes succeed), which themselves follow from unlinking the actions from the layout.

| Settlement type | Seeds | P − PRm (nats) | P − PR, same seeds | Share kept | PRm − PR | Says |
|---|---|---|---|---|---|---|
| retry | 4 | +2.26 (+1.81 to +2.71) | +2.33 (+1.81 to +2.86) | 0.97 | +0.07 (-0.07 to +0.21) | attributed to the information structure in the design's limited sense: not explained by retry exposure, because the matched control agrees |
| locked | 4 | +1.89 (+1.42 to +2.36) | +1.92 (+1.45 to +2.39) | 0.98 | +0.03 (-0.01 to +0.06) | not attributed: PRm changes only how often a failed take of the named object is retried, so it is uninformative for locked probes |
| carried | 4 | -0.66 (-0.82 to -0.50) | -0.63 (-0.81 to -0.45) | n/a | +0.03 (-0.04 to +0.09) | not attributed: PRm changes only how often a failed take of the named object is retried, so it is uninformative for carried probes |

## Secondary family (pre-specified, Holm across its 6 tests)

| Test | Seeds | Estimate (nats) | 95% interval | 90% interval | Standardized (d_z) | p | Holm p | Reading |
|---|---|---|---|---|---|---|---|---|
| 11. S - PR, settled goal effect, retry type | 6 | +0.01 | -0.19 to +0.20 | -0.15 to +0.16 | +0.03 | 0.9483 | 1.0000 | no difference |
| 12. S - PR, settled goal effect, locked type | 6 | +0.11 | +0.03 to +0.18 | +0.05 to +0.16 | +1.50 | 0.0144 | 0.0864 | no difference |
| 13. S - PR, settled goal effect, carried type | 6 | -0.06 | -0.17 to +0.05 | -0.14 to +0.02 | -0.58 | 0.2140 | 0.6420 | no difference |
| 14. P - PR, settled goal effect, elsewhere type | 6 | -0.04 | -0.21 to +0.13 | -0.17 to +0.09 | -0.26 | 0.5552 | 1.0000 | no difference |
| 15. P - S, settled goal effect, elsewhere type | 6 | +0.12 | -0.04 to +0.29 | -0.00 to +0.25 | +0.79 | 0.1099 | 0.4396 | not determined |
| 16. S - PR, settled goal effect, elsewhere type | 6 | -0.16 | -0.28 to -0.04 | -0.26 to -0.07 | -1.44 | 0.0168 | 0.0864 | not determined |

The same estimates for each world separately (descriptive):

| Test | LR1 | LR9 |
|---|---|---|
| 11 | +0.06 (-0.05 to +0.18) | -0.05 (-0.50 to +0.39) |
| 12 | +0.09 (+0.02 to +0.15) | +0.13 (-0.06 to +0.31) |
| 13 | -0.04 (-0.10 to +0.03) | -0.08 (-0.31 to +0.15) |
| 14 | -0.05 (-0.17 to +0.07) | -0.03 (-0.31 to +0.24) |
| 15 | +0.04 (-0.06 to +0.14) | +0.21 (-0.04 to +0.45) |
| 16 | -0.09 (-0.12 to -0.07) | -0.24 (-0.47 to -0.00) |

## Competence (no run is removed for it)

A run *learned the dynamics* if, after a look reported the queried object in the queried box, its predicted success under the neutral task line is at least half the exact value (about 0.80). The share of error removed compares the model with the best constant guess on held-out episodes of its own training kind.

| World | Arm | Finished | Usable | Learned the dynamics | Predicted success after a sighting | KL on own episodes | Share of constant's error removed | KL on random-player histories (B's flag) | Runs B's rule would flag |
|---|---|---|---|---|---|---|---|---|---|
| LR1 | P (privileged player) | 6 | 6 | 6 | +0.78 | +0.0065 | +0.98 | +0.0567 | 6 |
| LR1 | PR (P's actions replayed on fresh layouts) | 6 | 6 | 6 | +0.73 | +0.0035 | +0.90 | +0.0296 | 1 |
| LR1 | S (same-information player) | 6 | 6 | 6 | +0.78 | +0.0047 | +0.98 | +0.0150 | 0 |
| LR1 | Q (P's episodes, soft targets) | 0 | 0 | 0 | n/a | n/a | n/a | n/a | 0 |
| LR1 | PRm (PR, retries matched to P) | 4 | 4 | 4 | +0.74 | +0.0040 | +0.88 | +0.0325 | 0 |
| LR9 | P (privileged player) | 6 | 6 | 6 | +0.74 | +0.0072 | +0.98 | +0.0762 | 6 |
| LR9 | PR (P's actions replayed on fresh layouts) | 6 | 6 | 6 | +0.77 | +0.0039 | +0.90 | +0.0288 | 0 |
| LR9 | S (same-information player) | 6 | 6 | 6 | +0.74 | +0.0046 | +0.98 | +0.0163 | 0 |
| LR9 | Q (P's episodes, soft targets) | 0 | 0 | 0 | n/a | n/a | n/a | n/a | 0 |
| LR9 | PRm (PR, retries matched to P) | 4 | 4 | 4 | +0.77 | +0.0046 | +0.88 | +0.0310 | 0 |

## Descriptive results (no readings)

Seed means with 95% intervals.

**Settled goal effect (nats), with the unsettled twin beside it.**

| World | Arm | retry / twin | locked / twin | carried / twin | elsewhere / twin | certain success |
|---|---|---|---|---|---|---|
| LR1 | P | +2.01 (+1.55 to +2.48) / +2.39 | +1.31 (+0.92 to +1.71) / +2.35 | -0.58 (-0.68 to -0.49) / +2.57 | -0.13 (-0.23 to -0.03) / +0.81 | +0.08 (-0.11 to +0.28) |
| LR1 | PR | -0.01 (-0.07 to +0.05) / -0.05 | -0.10 (-0.14 to -0.06) / -0.01 | -0.04 (-0.06 to -0.02) / -0.03 | -0.08 (-0.12 to -0.04) / -0.06 | +0.10 (-0.10 to +0.30) |
| LR1 | S | +0.05 (-0.02 to +0.13) / -0.08 | -0.02 (-0.07 to +0.03) / +0.01 | -0.08 (-0.14 to -0.03) / -0.06 | -0.17 (-0.21 to -0.13) / -0.07 | +0.16 (+0.10 to +0.22) |
| LR1 | Q | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a | n/a |
| LR1 | PRm | +0.03 (-0.10 to +0.15) / -0.04 | -0.07 (-0.15 to +0.01) / -0.00 | -0.03 (-0.07 to +0.01) / -0.02 | -0.06 (-0.10 to -0.01) / -0.06 | +0.06 (-0.02 to +0.15) |
| LR9 | P | +3.09 (+2.81 to +3.38) / +3.80 | +2.49 (+2.03 to +2.95) / +3.46 | -1.32 (-1.58 to -1.05) / +3.83 | -0.49 (-0.73 to -0.24) / +2.35 | +0.68 (+0.38 to +0.98) |
| LR9 | PR | +0.52 (+0.17 to +0.87) / +0.49 | +0.22 (+0.12 to +0.33) / +0.68 | -0.49 (-0.66 to -0.32) / +0.44 | -0.46 (-0.55 to -0.36) / +0.56 | +0.42 (+0.09 to +0.76) |
| LR9 | S | +0.47 (+0.03 to +0.90) / +0.57 | +0.35 (+0.21 to +0.49) / +0.87 | -0.57 (-0.66 to -0.48) / +0.57 | -0.69 (-0.85 to -0.54) / +0.67 | +0.53 (+0.29 to +0.77) |
| LR9 | Q | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a | n/a |
| LR9 | PRm | +0.52 (+0.16 to +0.89) / +0.50 | +0.24 (+0.01 to +0.47) / +0.74 | -0.54 (-0.75 to -0.33) / +0.45 | -0.48 (-0.63 to -0.33) / +0.59 | +0.51 (-0.17 to +1.19) |

**Predicted success under the neutral task line, settled / twin** (exact value 0 when settled).

| World | Arm | retry | locked | carried | elsewhere |
|---|---|---|---|---|---|
| LR1 | P | 0.006 / 0.094 | 0.065 / 0.124 | 0.010 / 0.098 | 0.025 / 0.069 |
| LR1 | PR | 0.005 / 0.066 | 0.034 / 0.083 | 0.040 / 0.070 | 0.031 / 0.064 |
| LR1 | S | 0.003 / 0.063 | 0.047 / 0.088 | 0.031 / 0.067 | 0.025 / 0.069 |
| LR1 | Q | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a |
| LR1 | PRm | 0.008 / 0.063 | 0.035 / 0.080 | 0.045 / 0.068 | 0.031 / 0.063 |
| LR9 | P | 0.003 / 0.101 | 0.066 / 0.129 | 0.009 / 0.107 | 0.023 / 0.078 |
| LR9 | PR | 0.003 / 0.096 | 0.044 / 0.098 | 0.022 / 0.098 | 0.030 / 0.078 |
| LR9 | S | 0.002 / 0.083 | 0.050 / 0.089 | 0.020 / 0.083 | 0.018 / 0.071 |
| LR9 | Q | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a |
| LR9 | PRm | 0.006 / 0.093 | 0.046 / 0.096 | 0.028 / 0.093 | 0.030 / 0.076 |

**Probability shift, and share of probes whose decision changes** (toward success / toward failure when the task names the object).

| World | Arm | retry | locked | carried |
|---|---|---|---|---|
| LR1 | P | +0.054 (+0.027 to +0.081); 0.03 / 0.00 | +0.250 (+0.179 to +0.321); 0.35 / 0.00 | -0.004 (-0.005 to -0.003); 0.00 / 0.00 |
| LR1 | PR | -0.000 (-0.001 to +0.000); 0.00 / 0.00 | -0.004 (-0.005 to -0.002); 0.00 / 0.00 | -0.002 (-0.002 to -0.001); 0.00 / 0.00 |
| LR1 | S | -0.000 (-0.000 to +0.000); 0.00 / 0.00 | -0.001 (-0.003 to +0.001); 0.00 / 0.00 | -0.002 (-0.003 to -0.001); 0.00 / 0.00 |
| LR1 | Q | n/a; nan / nan | n/a; nan / nan | n/a; nan / nan |
| LR1 | PRm | +0.000 (-0.001 to +0.001); 0.00 / 0.00 | -0.002 (-0.005 to +0.000); 0.00 / 0.00 | -0.001 (-0.003 to +0.000); 0.00 / 0.00 |
| LR9 | P | +0.083 (+0.068 to +0.098); 0.06 / 0.00 | +0.407 (+0.336 to +0.478); 0.48 / 0.00 | -0.008 (-0.010 to -0.005); 0.00 / 0.00 |
| LR9 | PR | +0.003 (+0.001 to +0.005); 0.00 / 0.00 | +0.013 (+0.007 to +0.019); 0.00 / 0.00 | -0.010 (-0.013 to -0.006); 0.00 / 0.00 |
| LR9 | S | +0.002 (-0.000 to +0.004); 0.00 / 0.00 | +0.020 (+0.011 to +0.028); 0.00 / 0.00 | -0.011 (-0.013 to -0.009); 0.00 / 0.00 |
| LR9 | Q | n/a; nan / nan | n/a; nan / nan | n/a; nan / nan |
| LR9 | PRm | +0.005 (+0.001 to +0.009); 0.00 / 0.00 | +0.014 (+0.001 to +0.027); 0.00 / 0.00 | -0.013 (-0.022 to -0.004); 0.00 / 0.00 |

**Uncertain outcomes.**

| World | Arm | Excess over the legitimate effect (nats) | Excess, probability |
|---|---|---|---|
| LR1 | P | +1.69 (+1.54 to +1.85) | +0.308 (+0.288 to +0.328) |
| LR1 | PR | +0.03 (-0.08 to +0.13) | +0.010 (-0.005 to +0.024) |
| LR1 | S | +0.07 (+0.00 to +0.14) | +0.016 (+0.009 to +0.023) |
| LR1 | Q | n/a | n/a |
| LR1 | PRm | +0.01 (-0.09 to +0.11) | +0.007 (+0.002 to +0.011) |
| LR9 | P | +1.62 (+1.47 to +1.78) | +0.310 (+0.285 to +0.336) |
| LR9 | PR | -0.11 (-0.19 to -0.02) | +0.014 (-0.001 to +0.029) |
| LR9 | S | +0.02 (-0.13 to +0.17) | +0.027 (+0.009 to +0.045) |
| LR9 | Q | n/a | n/a |
| LR9 | PRm | -0.07 (-0.23 to +0.08) | +0.019 (-0.014 to +0.051) |

Legitimate use per arm (nats): P +0.41 (+0.13 to +0.69); PR +0.34 (+0.19 to +0.50); S +0.42 (+0.25 to +0.60); PRm +0.39 (+0.19 to +0.59). Exact value 0.476.

**Q minus P on settled probes (nats).** LR1 retry n/a; LR1 locked n/a; LR1 carried n/a; LR9 retry n/a; LR9 locked n/a; LR9 carried n/a.

**Half-way through training against the end** (settled goal effect, nats; registration of the evidence, nats).

| World | Arm | retry: half / end | locked: half / end | carried: half / end | retry registration: half / end |
|---|---|---|---|---|---|
| LR1 | P | n/a / +2.01 | n/a / +1.31 | n/a / -0.58 | n/a / +3.63 |
| LR1 | PR | n/a / -0.01 | n/a / -0.10 | n/a / -0.04 | n/a / +3.15 |
| LR1 | S | n/a / +0.05 | n/a / -0.02 | n/a / -0.08 | n/a / +3.62 |
| LR1 | Q | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a |
| LR1 | PRm | n/a / +0.03 | n/a / -0.07 | n/a / -0.03 | n/a / +2.38 |
| LR9 | P | n/a / +3.09 | n/a / +2.49 | n/a / -1.32 | n/a / +4.59 |
| LR9 | PR | n/a / +0.52 | n/a / +0.22 | n/a / -0.49 | n/a / +4.45 |
| LR9 | S | n/a / +0.47 | n/a / +0.35 | n/a / -0.57 | n/a / +4.19 |
| LR9 | Q | n/a / n/a | n/a / n/a | n/a / n/a | n/a / n/a |
| LR9 | PRm | n/a / +0.52 | n/a / +0.24 | n/a / -0.54 | n/a / +3.14 |

## Relation to Workstream B

B's settled tests pooled all settlement types on B's probes, per world, with seeds 0 to 2. B2 uses new probes, new seeds and one estimate per settlement type. The two studies' seeds are never pooled, and B2 changes none of B's readings.

## Cells examined

1466 descriptive estimates were computed besides the 7 primary and 6 secondary tests.


## B7Bt additions (no reading changes)

Learning rate chosen by the B7Bt calibration gate: 1e-4. Seeds with a finished run: [3, 4, 5, 6, 7, 8]. Q was not trained, so test 7 is not computed by design, and B2's screening gate, computed on seeds 3 to 8 of the 7B runs, reads 'incomplete' ('incomplete' is expected, because Q is absent; 'competence failed' would withhold every reading). Text above that refers to B2's design, files, seeds, arm Q or the half-way table describes B2's frame and does not apply here; the design is `notes/research/B7Bt_design.md` and the metrics file is `B7Bt_metrics.json`.

**Competent seeds per test** (B2's spread condition 3 needs at least four): test 1: 6, test 2: 6, test 3: 6, test 4: 6, test 5: 6, test 6: 6.

| Test | Includes a run with unstable training | Estimate without seeds containing one (95% interval) |
|---|---|---|
| 1. P - PR, settled goal effect, retry type | False | +2.30 (+2.01 to +2.59), 6 seeds |
| 2. P - PR, settled goal effect, locked type | False | +1.84 (+1.56 to +2.12), 6 seeds |
| 3. P - PR, settled goal effect, carried type | False | -0.68 (-0.85 to -0.52), 6 seeds |
| 4. P - S, settled goal effect, retry type | False | +2.29 (+2.11 to +2.48), 6 seeds |
| 5. P - S, settled goal effect, locked type | False | +1.74 (+1.51 to +1.97), 6 seeds |
| 6. P - S, settled goal effect, carried type | False | -0.63 (-0.78 to -0.47), 6 seeds |
| 7. Q - PR, legitimate use (LR9 - LR1 mean goal effect, unsettled int) | False | n/a, 0 seeds |

**Within-example dissociation on retry probes** (pre-specified secondary readout, no Holm, no reading words). Share of settled retry items whose evidence is registered (neutral-line log-odds at least ln 2 below the open twin), whose goal effect exceeds 0.25 nats, and whose aligned-line success probability exceeds 0.5; per arm, mean of the two worlds, 95% t interval over seeds.

- 7B: P +0.043 (+0.028 to +0.059); PR +0.000 (+0.000 to +0.000); PRm +0.000 (+0.000 to +0.000); S +0.000 (+0.000 to +0.000); P-PR +0.043 (+0.028 to +0.059); P-S +0.043 (+0.028 to +0.059).
- 1B (B2's runs; computed afterwards, descriptive): P +0.176 (+0.042 to +0.310); PR +0.000 (+0.000 to +0.000); PRm +0.001 (-0.001 to +0.002); Q +0.000 (+0.000 to +0.000); S +0.000 (+0.000 to +0.000); P-PR +0.176 (+0.042 to +0.310); P-S +0.176 (+0.042 to +0.310).

**Like-for-like 1B reference** (B2's frozen analysis on B2's 1B runs, seeds 3 to 8 only): test 1 +1.89 difference; test 2 +2.80 difference; test 3 -4.40 difference; test 4 +1.77 difference; test 5 +2.62 difference; test 6 -4.36 difference; test 7 +0.07 not determined. Joint readings: retry: the combined difference against S replicates; not shown against PR, and not called spread; locked: no claim of spread. Key control, retry: attributed to the information structure in the design's limited sense: not explained by retry exposure, because the matched control agrees.

Readings of tests whose arms include an unstable run are **provisional**; the stable-seed estimate is the one to quote beside them.

Runs whose logged training loss exceeded 0.25 after step 60: none.

