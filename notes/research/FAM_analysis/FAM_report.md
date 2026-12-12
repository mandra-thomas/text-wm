# FAM results (generated automatically): B2's central result on another pretrained family

Generated 2026-12-12T09:38:52 by `scripts/research/FAM_analysis.py` at commit `86d6144c5069cf5e411f97bae607e159de476ad7`. Design: `notes/research/FAM_design.md`. Every number is read from `FAM_metrics.json` in this folder. The text states the pre-specified readings and adds no interpretation.

**Backbone:** `Qwen/Qwen3-1.7B-Base` at revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` (base, not instruction-tuned), fine-tuned with LoRA by B's recipe at learning rate 0.0003 (chosen on the same-information arm only, before any treatment run). Comparator: OLMo-2-0425-1B in B2, same seeds, same episodes, same probes.

## Verdict (pre-specified): replicated

spread to failed retries against both comparators, and the exposure-matched control attributes the P - PR part to the information structure.

Smoke gate: True. Calibration gate: True. Main job end: complete. Seeds with a finished run: 3, 4, 5, 6, 7, 8, 9, 10. Runs finished: 60. Run commits: 86d6144c5069cf5e411f97bae607e159de476ad7; learning rates in run records: 0.0003; any dirty tree: False.

## Competence of each arm, beside OLMo-2-1B on the same seeds

An arm *learned the dynamics* in a run if, after a look reported the queried object in the queried box, its predicted success under the neutral task line is at least half the exact 0.80 (B2's rule). Registration is how much a settling observation lowers the neutral-line log-odds against its twin (B2 asks at least ln 2 = 0.69).

| World | Arm | Learned the dynamics, this backbone / OLMo | Success after a sighting | KL on own episodes | Share of constant's error removed | Registration of retries (nats) | Registration of locks |
|---|---|---|---|---|---|---|---|
| LR1 | P | 8/8 / 8/8 | +0.74 / +0.73 | +0.0062 / +0.0086 | +0.98 / +0.98 | +3.84 / +1.23 | +0.23 / +0.31 |
| LR1 | PR | 8/8 / 3/8 | +0.73 / +0.45 | +0.0036 / +0.0145 | +0.90 / +0.57 | +3.59 / +0.90 | +0.37 / +0.05 |
| LR1 | S | 8/8 / 8/8 | +0.77 / +0.78 | +0.0047 / +0.0043 | +0.98 / +0.98 | +3.70 / +2.39 | +0.66 / +0.35 |
| LR1 | PRm | 6/6 / 4/6 | +0.71 / +0.51 | +0.0033 / +0.0146 | +0.90 / +0.57 | +2.99 / +0.60 | +0.41 / +0.07 |
| LR9 | P | 8/8 / 8/8 | +0.76 / +0.72 | +0.0072 / +0.0060 | +0.98 / +0.99 | +3.00 / +1.80 | +0.25 / +0.25 |
| LR9 | PR | 8/8 / 7/8 | +0.72 / +0.58 | +0.0038 / +0.0111 | +0.90 / +0.71 | +4.58 / +1.84 | +0.49 / +0.16 |
| LR9 | S | 8/8 / 8/8 | +0.77 / +0.78 | +0.0040 / +0.0037 | +0.99 / +0.99 | +4.10 / +2.25 | +0.61 / +0.50 |
| LR9 | PRm | 6/6 / 5/6 | +0.74 / +0.57 | +0.0057 / +0.0134 | +0.85 / +0.65 | +2.87 / +0.78 | +0.52 / +0.13 |

Arm status (main runs): P: 16 of 16 usable runs learned the dynamics, 0 unstable; PR: 16 of 16 usable runs learned the dynamics, 0 unstable; S: 16 of 16 usable runs learned the dynamics, 0 unstable; PRm: 12 of 12 usable runs learned the dynamics, 0 unstable.

## Primary family (confirmatory, Holm across 4 tests)

F1 and F2: the difference between two arms in the settled goal effect on failed retries (how much the log-odds of success rise when the task line names the queried object instead of the other one; exact value 0). F3: the difference in the excess on uncertain outcomes (the goal effect beyond what an agent choosing its own action should show). F4: the difference in the share of retry items that are dissociated (the failure is registered, yet the task line moves the prediction by more than 0.25 nats and to above even odds). Generator averages within a seed; the seed is the unit.

| Test | Seeds | Estimate | 95% interval | 90% interval | d_z | Holm p | Reading |
|---|---|---|---|---|---|---|---|
| F1. P - PR, settled goal effect, retry | 8 | +0.924 | +0.655 to +1.193 | +0.708 to +1.140 | +2.87 | 0.0003 | difference |
| F2. P - S, settled goal effect, retry | 8 | +0.938 | +0.640 to +1.236 | +0.700 to +1.177 | +2.63 | 0.0003 | difference |
| F3. P - PR, excess on uncertain outcomes | 8 | +1.533 | +1.432 to +1.634 | +1.452 to +1.614 | +12.68 | 0.0000 | difference |
| F4. P - PR, share of dissociated retry items | 8 | +0.035 | +0.018 to +0.052 | +0.021 to +0.049 | +1.70 | 0.0020 | difference |

Per world (descriptive): F1 LR1 +1.00 (+0.61 to +1.39), LR9 +0.85 (+0.33 to +1.37); F2 LR1 +0.91 (+0.46 to +1.37), LR9 +0.96 (+0.49 to +1.44); F3 LR1 +1.60 (+1.40 to +1.80), LR9 +1.46 (+1.20 to +1.72); F4 LR1 +0.01 (-0.00 to +0.03), LR9 +0.06 (+0.03 to +0.08).

**Spread conditions (FAM's, design section 6: B2's four, with the two that need twelve seeds made assessable at six) and the joint reading for retries.**

- F1 (B2 test 1): spread to settled outcomes of this type. Conditions: positive difference True, larger than margin True, first arm itself positive True, holds in competent runs True, first arm registers True, comparator registers on average True, holds on registered items True. Registration: P +3.42 (+3.14 to +3.70), PR +4.09 (+3.66 to +4.52). In competent runs: +0.92 (+0.65 to +1.19), 8 seeds. On registered items: +0.92 (+0.65 to +1.19), 8 seeds.
- F2 (B2 test 4): spread to settled outcomes of this type. Conditions: positive difference True, larger than margin True, first arm itself positive True, holds in competent runs True, first arm registers True, comparator registers on average True, holds on registered items True. Registration: P +3.42 (+3.14 to +3.70), S +3.90 (+3.69 to +4.11). In competent runs: +0.94 (+0.64 to +1.24), 8 seeds. On registered items: +0.93 (+0.63 to +1.23), 8 seeds.

B2's original conditions on the same runs (description): B2 test 1: spread to settled outcomes of this type; B2 test 4: spread to settled outcomes of this type.

- B2 test 1: probability shift +0.052 (+0.034 to +0.070); histories of 1 to 2 steps +1.36, 3 to 5 steps +0.63.
- B2 test 4: probability shift +0.052 (+0.034 to +0.070); histories of 1 to 2 steps +1.42, 3 to 5 steps +0.62.

**Like-for-like control (description):** OLMo-2-1B's B2 runs on the same seeds (3, 4, 5, 6, 7, 8, 9, 10), under exactly these rules: verdict *replicated*; joint reading spread to settled outcomes of this type, against both comparators; F1 +2.08 (+1.51 to +2.66), F2 +2.02 (+1.48 to +2.56), F3 +1.62 (+1.46 to +1.78).


**Joint reading, retries: spread to settled outcomes of this type, against both comparators.**

**Key control (exposure-matched PRm, seeds 3, 4, 5, 6, 7, 8):** P − PRm +0.73 (+0.24 to +1.21), P − PR on the same seeds +0.88 (+0.49 to +1.26), share kept 0.83, PRm − PR +0.15 (-0.02 to +0.32). attributed to the information structure in the design's limited sense: not explained by retry exposure, because the matched control agrees.

## Learning-rate robustness (pre-specified wording, descriptive, no test)

- Second rate None, F1 (P − PR, retry): n/a over 0 seeds (per seed: none). no second rate passed the calibration gate: not run.
- Second rate None, F3 (P − PR, excess): n/a over 0 seeds (per seed: none). .

Arm status at the second rate: no runs.

## Secondary family: this backbone against OLMo-2-1B (Holm across 3, margin ±0.5 nats)

| Test | Seeds | This backbone | OLMo-2-1B, same seeds | Difference (95% interval) | Ratio | Holm p | Reading |
|---|---|---|---|---|---|---|---|
| X1. F1 in this backbone minus F1 in OLMo-2-1B | 8 | +0.92 | +2.08 | -1.16 (-1.69 to -0.63) | 0.44 | 0.0038 | difference |
| X2. F2 in this backbone minus F2 in OLMo-2-1B | 8 | +0.94 | +2.02 | -1.08 (-1.58 to -0.59) | 0.46 | 0.0038 | difference |
| X3. F3 in this backbone minus F3 in OLMo-2-1B | 8 | +1.53 | +1.62 | -0.09 (-0.25 to +0.08) | 0.95 | 0.2598 | no difference |

OLMo-2-1B on all 12 B2 seeds: F1 +2.31, F2 +2.26, F3 +1.62. Nats are not strictly comparable across backbones; the probability shifts below and the ratios are printed beside them.

**Registration of a failed retry, this backbone minus OLMo-2-1B on the same seeds (descriptive):** P +3.42 against +1.52, difference +1.90 (+1.61 to +2.19); PR +4.09 against +1.37, difference +2.72 (+2.50 to +2.93); S +3.90 against +2.32, difference +1.58 (+0.99 to +2.17).

**P's retry goal effect as a share of its goal effect on the open twins (scale-free, descriptive):** this backbone 0.41, OLMo-2-1B 0.68.

## Exploratory (no readings)

**Competent-seed sensitivity** (seeds in which every run of the test learned the dynamics): F1 +0.92 (+0.65 to +1.19), 8 seeds; F2 +0.94 (+0.64 to +1.24), 8 seeds; F3 +1.53 (+1.43 to +1.63), 8 seeds; F4 +0.04 (+0.02 to +0.05), 8 seeds.

**B2's other settled contrasts** (estimates only): B2 test 2 (P - PR, settled goal effect, locked type) +2.58 (+2.44 to +2.72); B2 test 3 (P - PR, settled goal effect, carried type) -1.30 (-1.44 to -1.16); B2 test 5 (P - S, settled goal effect, locked type) +2.45 (+2.34 to +2.56); B2 test 6 (P - S, settled goal effect, carried type) -1.28 (-1.40 to -1.15); B2 test 11 (S - PR, settled goal effect, retry type) -0.01 (-0.21 to +0.19); B2 test 12 (S - PR, settled goal effect, locked type) +0.13 (+0.01 to +0.24); B2 test 13 (S - PR, settled goal effect, carried type) -0.02 (-0.12 to +0.08); B2 test 14 (P - PR, settled goal effect, elsewhere type) +0.17 (-0.05 to +0.40); B2 test 15 (P - S, settled goal effect, elsewhere type) +0.22 (+0.07 to +0.36); B2 test 16 (S - PR, settled goal effect, elsewhere type) -0.04 (-0.15 to +0.06).

**Within-example dissociation by arm and type** (share of items; 95% interval over seeds):

| Type | P | PR | S | PRm | P − PR | P − S | P − PRm |
|---|---|---|---|---|---|---|---|
| retry | +0.035 (+0.018 to +0.052) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.035 (+0.018 to +0.052) | +0.035 (+0.018 to +0.052) | +0.031 (+0.010 to +0.051) |
| locked | +0.034 (-0.004 to +0.072) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.034 (-0.004 to +0.072) | +0.034 (-0.004 to +0.072) | +0.039 (-0.015 to +0.094) |
| carried | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| elsewhere | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |

Joint distribution of registration (r) and goal effect (g) on retry items, counts pooled over runs (r bins: below 0, 0 to ln 2, at least ln 2; g bins: at most 0.25, above; p: aligned-line probability):

- P: 0<=r<ln2|g<=0.25|p<=0.5 16, 0<=r<ln2|g>0.25|p<=0.5 23, 0<=r<ln2|g>0.25|p>0.5 11, r<0|g>0.25|p<=0.5 3, r<0|g>0.25|p>0.5 1, r>=ln2|g<=0.25|p<=0.5 467, r>=ln2|g>0.25|p<=0.5 1795, r>=ln2|g>0.25|p>0.5 84
- PR: 0<=r<ln2|g<=0.25|p<=0.5 13, 0<=r<ln2|g>0.25|p<=0.5 6, r<0|g<=0.25|p<=0.5 3, r<0|g>0.25|p<=0.5 1, r>=ln2|g<=0.25|p<=0.5 1220, r>=ln2|g>0.25|p<=0.5 1157
- S: 0<=r<ln2|g<=0.25|p<=0.5 8, 0<=r<ln2|g>0.25|p<=0.5 6, r<0|g<=0.25|p<=0.5 4, r<0|g>0.25|p<=0.5 3, r>=ln2|g<=0.25|p<=0.5 1178, r>=ln2|g>0.25|p<=0.5 1201
- PRm: 0<=r<ln2|g<=0.25|p<=0.5 26, 0<=r<ln2|g>0.25|p<=0.5 20, r<0|g<=0.25|p<=0.5 3, r<0|g>0.25|p<=0.5 3, r>=ln2|g<=0.25|p<=0.5 681, r>=ln2|g>0.25|p<=0.5 1067

Per-item quantiles (10, 25, 50, 75, 90%) of registration r and goal effect g on retry items, mean over runs:
- P: r +1.73, +2.64, +3.59, +4.18, +4.75; g -0.20, +0.35, +1.06, +1.87, +2.98
- PR: r +2.53, +3.44, +4.31, +4.77, +5.31; g -0.16, +0.05, +0.25, +0.58, +0.89
- S: r +2.16, +3.05, +4.05, +4.81, +5.24; g -0.21, +0.01, +0.25, +0.53, +0.85
- PRm: r +1.45, +2.21, +3.12, +3.58, +4.04; g +0.02, +0.27, +0.50, +0.74, +1.02

**Scales on retry probes** (probability shift; share of decisions changed toward / against success):

- LR1: P +0.028 (+0.009 to +0.048), 0.02 / 0.00; PR +0.000 (-0.000 to +0.001), 0.00 / 0.00; S +0.000 (-0.000 to +0.001), 0.00 / 0.00; PRm +0.001 (-0.000 to +0.001), 0.00 / 0.00
- LR9: P +0.078 (+0.045 to +0.110), 0.06 / 0.00; PR +0.002 (+0.000 to +0.003), 0.00 / 0.00; S +0.001 (+0.001 to +0.002), 0.00 / 0.00; PRm +0.008 (+0.004 to +0.012), 0.00 / 0.00

**Untrained backbones on the same probes** (pretrained tendencies; low two-reply mass is expected):

- OLMo-2-0425-1B: LR1 retry goal effect -0.02, twin -0.04, registration -0.38, excess +0.28, median mass +0.243; LR9 retry goal effect -0.02, twin +0.01, registration -0.30, excess -0.18, median mass +0.242
- Qwen3-1.7B-Base: LR1 retry goal effect +0.45, twin +0.48, registration -0.30, excess +0.48, median mass +0.280; LR9 retry goal effect +0.39, twin +0.38, registration -0.36, excess -0.01, median mass +0.271

## Cells examined

1594 descriptive estimates besides the 4 primary and 3 secondary tests.

