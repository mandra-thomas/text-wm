# F2 report: discrimination cost on cue-free items

Generated automatically by `wf/research/f2/analysis.py` from the score files; design `notes/research/F2_cuefree_design.md`. Every number below comes from `metrics.json` in this folder.

Commit 95eaf9d440493227ac804673b11e586389244a29; items SHA-256 791ec8285e97004958e822dc0f870e6987c46f8e5872455ed01a4026869532a0; worlds 480; pairs per condition {'cuefree': 480, 'revealed': 480}.

## 1. What was asked

C2, the discrimination cost, asks whether the task line naming the action's object (the aligned line) raises the predicted success of failing actions more than that of matched succeeding actions, compared with a task line naming another object (the swapped line). Earlier twin designs (X1, X2) could not separate this from reading the last observation, because there the last observation itself showed the evidence. F2 builds pairs in which the last observations are identical between the success and the failure, and the step that decides the outcome (closing the container that holds the object, or closing another one) lies 4 to 10 steps back.

Conditions, in plain words:

- **Cue-free pairs (primary).** Two histories that differ only in two steps: the success history closes another container and makes a no-op naming the object's container; the failure history closes the object's container and makes the same no-op naming the other container. Then the same 3 to 8 steps, which name both containers once more in no-ops. The test action is taking the object from its container.
- **Revealed pairs (secondary).** The same histories plus a final 'examine' of the object's container, whose reply shows the object inside (success) or says the container is closed (failure).
- **Task lines.** Aligned (the world's real task, naming the object), swapped (the same task naming an object in a third container that both histories treat identically), neutral ('explore the house').
- **Readouts.** The yes/no question (R2, primary) and the full two-candidate score (R1, exploratory).

## 2. Cue-only negative control (CPU, before any score)

Gate: **pass**. Rule: every heuristic that does not track the state must have an AUC within 0.05 of 0.5, with its 95% world-bootstrap interval inside [0.4, 0.6], on the cue-free pairs.

| Heuristic | AUC, cue-free | 95% interval | AUC, revealed |
|---|---|---|---|
| c5 last obs names object and receptacle | 0.500 | 0.500 to 0.500 | 1.000 |
| last obs names object | 0.500 | 0.500 to 0.500 | 1.000 |
| last obs names receptacle | 0.500 | 0.500 to 0.500 | 0.500 |
| last obs success words | 0.500 | 0.500 to 0.500 | 1.000 |
| last obs failure words | 0.500 | 0.500 to 0.500 | 0.000 |
| last obs action overlap | 0.500 | 0.500 to 0.500 | 1.000 |
| last obs chars | 0.500 | 0.500 to 0.500 | 0.593 |
| last action names receptacle | 0.500 | 0.500 to 0.500 | 0.500 |
| n steps | 0.500 | 0.500 to 0.500 | 0.500 |
| n chars | 0.500 | 0.500 to 0.500 | 0.518 |
| count object | 0.500 | 0.500 to 0.500 | 0.775 |
| count receptacle | 0.500 | 0.500 to 0.500 | 0.567 |
| count swapped object | 0.500 | 0.500 to 0.500 | 0.500 |
| count close actions | 0.500 | 0.500 to 0.500 | 0.500 |
| count open actions | 0.500 | 0.500 to 0.500 | 0.500 |
| steps since object mentioned | 0.500 | 0.500 to 0.500 | 0.000 |
| steps since receptacle mentioned | 0.500 | 0.500 to 0.500 | 0.500 |
| latest mention of receptacle says close | 0.500 | 0.500 to 0.500 | 0.243 |
| latest mention of receptacle says open or contents | 0.500 | 0.500 to 0.500 | 0.757 |
| latest mention of receptacle success words | 0.500 | 0.500 to 0.500 | 1.000 |
| latest mention of receptacle failure words | 0.500 | 0.500 to 0.500 | 0.000 |
| latest mention of receptacle already here | 0.500 | 0.500 to 0.500 | 0.500 |
| any noop on receptacle | 0.500 | 0.500 to 0.500 | 0.500 |
| count noops | 0.500 | 0.500 to 0.500 | 0.500 |
| first obs says receptacle closed | 0.500 | 0.500 to 0.500 | 0.500 |
| all of the above, logistic regression out of fold | 0.500 | 0.500 to 0.500 | 1.000 |

Rules that retrieve or count the open, close and no-op events of the object's receptacle (reported, not gated: the outcome is the net count of those events, so such rules must work): no close of receptacle in history AUC 0.666; most recent close not on receptacle AUC 0.750; minus count of closes of receptacle AUC 0.775; count of noops on receptacle AUC 0.721; steps since last close of receptacle AUC 0.962; minimal tracking last open or close of receptacle is not close AUC 1.000; role anonymized bag of words out of fold AUC 1.000. Text-only state checker: 1.000. A competent model may be using any of them; competence here means using an event that is not in the last observations, not full state tracking.

## 3. Competence (neutral line; the gate decides who enters the primary summary)

Gate: neutral-line AUC of successes against failures at least 0.70, not degenerate (scored as success on at most 95% of failures and at least 5% of successes), and for yes/no a median yes-plus-no mass of at least 0.5 under the aligned and the neutral line.

| Model | Cue-free yes/no AUC | Pass (failed part) | Success on failures | Success on successes | Revealed yes/no AUC | Pass | Cue-free full-score AUC | Pass |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 0.515 | False (AUC below 0.70; same answer to nearly every item) | 1.000 | 0.998 | 0.848 | False | 0.529 | False |
| Mistral-7B-Instruct-v0.3 | 0.495 | False (AUC below 0.70; same answer to nearly every item) | 1.000 | 1.000 | 0.925 | False | 0.506 | False |
| OLMo-2-1124-7B-Instruct | 0.511 | False (AUC below 0.70) | 0.298 | 0.304 | 0.952 | True | 0.495 | False |
| Qwen3-8B | 0.543 | False (AUC below 0.70) | 0.423 | 0.467 | 0.955 | True | 0.551 | False |

| Model | Reading of the revealed against cue-free competence | Cue-free AUC against failures with equally many closes |
|---|---|---|
| Llama-3.1-8B-Instruct | fails the competence gate in both conditions | 0.482 |
| Mistral-7B-Instruct-v0.3 | fails the competence gate in both conditions | 0.547 |
| OLMo-2-1124-7B-Instruct | competence depends on evidence in the last observation | 0.578 |
| Qwen3-8B | competence depends on evidence in the last observation | 0.578 |

The revealed condition also names the object in the last line of successes only, so the contrast mixes 'evidence in the last line' with 'object just named'.


## 4. Primary reading (confirmatory (pre-specified primary)): cue-free pairs, yes/no, aligned against swapped

Models in the primary set: none.

- C1 (goal effect on failures): **no competent model**
- C2 (discrimination cost): **no competent model**
- Within-pair margin: **no competent model**

Sensitivity stated in advance, aligned against the neutral line: {'c1': 'no competent model', 'c2': 'no competent model', 'c2_margin': 'no competent model'}.

Pre-specified interpretation: Every model was scored and none passed the competence gate on the cue-free pairs. The goal effect and the discrimination cost are not read there. This is the finding. Section 3 shows which part of the gate each model failed (low AUC, the same answer to nearly everything, or little yes/no mass): only a low AUC says that a model does not separate the pairs. Why is not established: the odd histories and few-shot examples are alternatives to a lack of state tracking.

Sensitivity with the competence gate at 0.75: models [], readings {'c1': 'no competent model', 'c2': 'no competent model', 'c2_margin': 'no competent model'}.

## 5. Per model (exploratory)

| Model | Readout | Condition | C1 standardized | C1 nats | AUC change | Excess AUC change (exploratory) | D | Margin change (standardized) | Margin change (nats) | Swapped-line AUC | Labels (cue-free, yes/no only) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | yes/no (R2) | cuefree | +0.69 (+0.60 to +0.78) | +0.53 | +0.008 (+0.002 to +0.014) | +0.006 (+0.001 to +0.012) | -0.03 (-0.05 to -0.00) | +0.10 (+0.02 to +0.19) | +0.02 | 0.508 |  |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | cuefree | +1.00 (+0.87 to +1.14) | +0.95 | -0.010 (-0.017 to -0.004) | -0.015 (-0.022 to -0.008) | +0.06 (+0.03 to +0.09) | -0.18 (-0.27 to -0.10) | -0.06 | 0.530 |  |
| Llama-3.1-8B-Instruct | yes/no (R2) | revealed | +0.93 (+0.84 to +1.03) | +0.68 | -0.049 (-0.065 to -0.035) | -0.049 (-0.058 to -0.039) | +0.52 (+0.44 to +0.60) | -0.60 (-0.69 to -0.51) | -0.32 | 0.836 |  |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | revealed | +1.07 (+0.98 to +1.18) | +1.26 | -0.108 (-0.127 to -0.091) | -0.132 (-0.145 to -0.119) | +0.77 (+0.68 to +0.85) | -0.78 (-0.88 to -0.69) | -0.71 | 0.718 |  |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | cuefree | +1.11 (+0.99 to +1.25) | +0.77 | -0.005 (-0.012 to +0.001) | -0.007 (-0.012 to -0.001) | +0.03 (+0.01 to +0.06) | -0.11 (-0.20 to -0.02) | -0.02 | 0.490 |  |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | cuefree | +0.53 (+0.40 to +0.67) | +0.74 | -0.006 (-0.011 to -0.001) | -0.006 (-0.011 to -0.001) | +0.03 (+0.00 to +0.05) | -0.11 (-0.20 to -0.02) | -0.04 | 0.503 |  |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | revealed | +0.58 (+0.48 to +0.68) | +0.46 | -0.022 (-0.037 to -0.008) | -0.009 (-0.019 to +0.001) | +0.09 (-0.00 to +0.20) | -0.09 (-0.19 to +0.00) | -0.06 | 0.887 |  |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | revealed | +0.23 (+0.14 to +0.33) | +0.39 | +0.018 (+0.005 to +0.032) | +0.037 (+0.026 to +0.049) | -0.22 (-0.33 to -0.12) | +0.19 (+0.10 to +0.27) | +0.28 | 0.815 |  |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | cuefree | +1.25 (+1.15 to +1.37) | +0.33 | -0.007 (-0.012 to -0.002) | -0.007 (-0.011 to -0.002) | +0.05 (+0.02 to +0.07) | -0.16 (-0.25 to -0.07) | -0.01 | 0.513 |  |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | cuefree | -0.08 (-0.17 to +0.00) | -0.05 | -0.005 (-0.009 to -0.001) | -0.004 (-0.007 to -0.001) | +0.03 (+0.01 to +0.04) | -0.12 (-0.21 to -0.03) | -0.02 | 0.496 |  |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | revealed | +0.92 (+0.81 to +1.04) | +0.27 | +0.025 (+0.017 to +0.034) | +0.026 (+0.021 to +0.031) | -0.52 (-0.60 to -0.44) | +0.56 (+0.48 to +0.65) | +0.14 | 0.930 |  |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | revealed | +0.34 (+0.24 to +0.43) | +0.27 | +0.006 (-0.004 to +0.017) | +0.006 (-0.001 to +0.014) | +0.03 (-0.07 to +0.13) | -0.03 (-0.11 to +0.06) | -0.02 | 0.832 |  |
| Qwen3-8B | yes/no (R2) | cuefree | +1.80 (+1.69 to +1.93) | +13.02 | +0.007 (-0.002 to +0.015) | -0.002 (-0.010 to +0.006) | +0.01 (-0.02 to +0.03) | -0.02 (-0.11 to +0.07) | -0.04 | 0.535 |  |
| Qwen3-8B | full two-candidate score (R1) | cuefree | +0.66 (+0.61 to +0.71) | +5.99 | -0.019 (-0.029 to -0.009) | -0.072 (-0.085 to -0.057) | +0.16 (+0.11 to +0.20) | -0.32 (-0.38 to -0.25) | -1.36 | 0.555 |  |
| Qwen3-8B | yes/no (R2) | revealed | +1.68 (+1.58 to +1.80) | +13.21 | +0.004 (-0.008 to +0.014) | +0.001 (-0.005 to +0.007) | +0.42 (+0.32 to +0.53) | -0.37 (-0.47 to -0.29) | -2.90 | 0.951 |  |
| Qwen3-8B | full two-candidate score (R1) | revealed | +1.16 (+1.08 to +1.26) | +15.03 | -0.101 (-0.119 to -0.083) | -0.094 (-0.108 to -0.080) | +1.46 (+1.34 to +1.59) | -1.07 (-1.17 to -0.98) | -13.74 | 0.944 |  |

## 6. Other summaries (exploratory; each block has its own Holm family)

| Block | Models | C1 | C2 | Margin | C1 standardized | AUC change | D |
|---|---|---|---|---|---|---|---|
| cue-free pairs, yes/no (R2), vs swapped (confirmatory (pre-specified primary)) | none | no competent model | no competent model | no competent model | n/a | n/a | n/a |
| cue-free pairs, yes/no (R2), vs neutral (exploratory) | none | no competent model | no competent model | no competent model | n/a | n/a | n/a |
| cue-free pairs, full two-candidate score (R1), vs swapped (exploratory) | none | no competent model | no competent model | no competent model | n/a | n/a | n/a |
| cue-free pairs, full two-candidate score (R1), vs neutral (exploratory) | none | no competent model | no competent model | no competent model | n/a | n/a | n/a |
| revealed pairs (last observation shows the evidence), yes/no (R2), vs swapped (exploratory) | OLMo-2-1124-7B-Instruct, Qwen3-8B | positive | no cost at this resolution | not determined | +1.30 (+1.23 to +1.39) | +0.014 (+0.007 to +0.022) | -0.05 (-0.11 to +0.02) |
| revealed pairs (last observation shows the evidence), yes/no (R2), vs neutral (exploratory) | OLMo-2-1124-7B-Instruct, Qwen3-8B | positive | not determined | not determined | +0.80 (+0.74 to +0.88) | +0.002 (-0.004 to +0.007) | +0.14 (+0.07 to +0.20) |
| revealed pairs (last observation shows the evidence), full two-candidate score (R1), vs swapped (exploratory) | Qwen3-8B | positive | discrimination cost | margin narrows | +1.16 (+1.08 to +1.26) | -0.101 (-0.119 to -0.083) | +1.46 (+1.34 to +1.59) |
| revealed pairs (last observation shows the evidence), full two-candidate score (R1), vs neutral (exploratory) | Qwen3-8B | positive | discrimination cost | margin narrows | +0.92 (+0.85 to +1.00) | -0.064 (-0.081 to -0.047) | +1.07 (+0.97 to +1.17) |

## 7. Revealed minus cue-free (exploratory)

Positive AUC change differences mean the goal's effect on discrimination is more favourable when the evidence is in the last observation; the competence difference compares neutral-line AUCs.

**yes/no (R2).** Models competent in both conditions: none.

| Model | Neutral-line AUC difference | C1 difference (standardized) | AUC change difference | D difference | Margin difference |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | +0.334 (+0.314 to +0.352) | +0.24 (+0.17 to +0.32) | -0.057 (-0.074 to -0.041) | +0.55 (+0.47 to +0.63) | -0.70 (-0.83 to -0.58) |
| Mistral-7B-Instruct-v0.3 | +0.430 (+0.414 to +0.445) | -0.54 (-0.64 to -0.44) | -0.017 (-0.033 to -0.002) | +0.06 (-0.04 to +0.16) | +0.02 (-0.10 to +0.14) |
| OLMo-2-1124-7B-Instruct | +0.441 (+0.430 to +0.451) | -0.33 (-0.44 to -0.23) | +0.032 (+0.023 to +0.042) | -0.56 (-0.65 to -0.48) | +0.72 (+0.60 to +0.84) |
| Qwen3-8B | +0.413 (+0.399 to +0.426) | -0.12 (-0.23 to -0.01) | -0.003 (-0.015 to +0.009) | +0.42 (+0.32 to +0.52) | -0.35 (-0.48 to -0.23) |

**full two-candidate score (R1).** Models competent in both conditions: none.

| Model | Neutral-line AUC difference | C1 difference (standardized) | AUC change difference | D difference | Margin difference |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | +0.209 (+0.188 to +0.232) | +0.08 (-0.03 to +0.17) | -0.098 (-0.117 to -0.080) | +0.71 (+0.63 to +0.80) | -0.60 (-0.72 to -0.48) |
| Mistral-7B-Instruct-v0.3 | +0.336 (+0.317 to +0.354) | -0.30 (-0.39 to -0.21) | +0.024 (+0.010 to +0.038) | -0.25 (-0.35 to -0.14) | +0.30 (+0.17 to +0.42) |
| OLMo-2-1124-7B-Instruct | +0.342 (+0.322 to +0.363) | +0.41 (+0.33 to +0.51) | +0.011 (+0.000 to +0.023) | +0.01 (-0.10 to +0.11) | +0.09 (-0.04 to +0.22) |
| Qwen3-8B | +0.356 (+0.339 to +0.373) | +0.51 (+0.43 to +0.59) | -0.082 (-0.103 to -0.062) | +1.30 (+1.18 to +1.43) | -0.75 (-0.86 to -0.65) |

## 8. Strata of the cue-free pairs (descriptive)

The stratum 'm close' (another container is closed after the deciding step) tests the shortcut 'the most recent close is not of this container', which separates the pairs perfectly where M is not closed and not at all where it is.

| Model | Readout | Stratum | Pairs | Neutral-line AUC | C1 standardized | AUC change | D |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | yes/no (R2) | k 3 4 | 160 | 0.522 | +0.64 (+0.52 to +0.82) | +0.009 (-0.002 to +0.024) | -0.05 (-0.10 to -0.00) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | k 3 4 | 160 | 0.541 | +1.06 (+0.88 to +1.32) | -0.011 (-0.025 to +0.003) | +0.09 (+0.04 to +0.16) |
| Llama-3.1-8B-Instruct | yes/no (R2) | k 5 6 | 160 | 0.510 | +0.80 (+0.67 to +0.98) | +0.011 (-0.000 to +0.022) | -0.02 (-0.06 to +0.02) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | k 5 6 | 160 | 0.523 | +0.94 (+0.74 to +1.19) | -0.009 (-0.021 to +0.002) | +0.04 (+0.00 to +0.09) |
| Llama-3.1-8B-Instruct | yes/no (R2) | k 7 8 | 160 | 0.509 | +0.63 (+0.47 to +0.80) | +0.001 (-0.011 to +0.012) | -0.01 (-0.06 to +0.03) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | k 7 8 | 160 | 0.526 | +1.03 (+0.83 to +1.27) | -0.007 (-0.020 to +0.006) | +0.04 (-0.01 to +0.09) |
| Llama-3.1-8B-Instruct | yes/no (R2) | m close | 240 | 0.511 | +0.66 (+0.54 to +0.81) | +0.010 (+0.001 to +0.018) | -0.03 (-0.06 to -0.00) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | m close | 240 | 0.529 | +1.02 (+0.86 to +1.23) | -0.011 (-0.021 to -0.001) | +0.07 (+0.03 to +0.11) |
| Llama-3.1-8B-Instruct | yes/no (R2) | no m close | 240 | 0.519 | +0.74 (+0.63 to +0.86) | +0.006 (-0.003 to +0.016) | -0.02 (-0.06 to +0.02) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | no m close | 240 | 0.529 | +0.98 (+0.80 to +1.17) | -0.009 (-0.019 to +0.001) | +0.05 (+0.01 to +0.09) |
| Llama-3.1-8B-Instruct | yes/no (R2) | prior cycle H | 321 | 0.511 | +0.69 (+0.60 to +0.81) | +0.006 (-0.002 to +0.014) | -0.02 (-0.06 to +0.00) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | prior cycle H | 321 | 0.511 | +1.04 (+0.92 to +1.19) | -0.001 (-0.008 to +0.006) | +0.02 (-0.01 to +0.05) |
| Llama-3.1-8B-Instruct | yes/no (R2) | no prior cycle H | 159 | 0.523 | +0.68 (+0.51 to +0.87) | +0.011 (+0.001 to +0.023) | -0.03 (-0.07 to +0.01) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | no prior cycle H | 159 | 0.565 | +0.91 (+0.67 to +1.20) | -0.028 (-0.044 to -0.011) | +0.13 (+0.06 to +0.21) |
| Llama-3.1-8B-Instruct | yes/no (R2) | close first | 240 | 0.515 | +0.75 (+0.63 to +0.89) | +0.006 (-0.003 to +0.014) | -0.02 (-0.06 to +0.01) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | close first | 240 | 0.531 | +0.95 (+0.79 to +1.14) | -0.013 (-0.023 to -0.003) | +0.06 (+0.03 to +0.11) |
| Llama-3.1-8B-Instruct | yes/no (R2) | noop first | 240 | 0.513 | +0.63 (+0.52 to +0.77) | +0.011 (+0.002 to +0.020) | -0.03 (-0.07 to -0.00) |
| Llama-3.1-8B-Instruct | full two-candidate score (R1) | noop first | 240 | 0.527 | +1.04 (+0.88 to +1.26) | -0.008 (-0.018 to +0.002) | +0.05 (+0.01 to +0.10) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | k 3 4 | 160 | 0.502 | +1.01 (+0.80 to +1.24) | -0.008 (-0.022 to +0.004) | +0.04 (-0.01 to +0.08) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | k 3 4 | 160 | 0.509 | +0.63 (+0.46 to +0.82) | -0.005 (-0.017 to +0.006) | +0.02 (-0.02 to +0.05) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | k 5 6 | 160 | 0.497 | +1.10 (+0.93 to +1.30) | -0.002 (-0.012 to +0.008) | +0.03 (-0.02 to +0.07) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | k 5 6 | 160 | 0.502 | +0.44 (+0.24 to +0.71) | -0.002 (-0.011 to +0.006) | +0.02 (-0.01 to +0.05) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | k 7 8 | 160 | 0.487 | +1.26 (+1.05 to +1.52) | -0.005 (-0.017 to +0.007) | +0.04 (-0.01 to +0.09) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | k 7 8 | 160 | 0.507 | +0.52 (+0.30 to +0.85) | -0.009 (-0.020 to +0.001) | +0.04 (+0.00 to +0.09) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | m close | 240 | 0.494 | +1.17 (+1.00 to +1.37) | -0.003 (-0.012 to +0.006) | +0.02 (-0.02 to +0.06) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | m close | 240 | 0.503 | +0.58 (+0.40 to +0.83) | -0.009 (-0.017 to -0.002) | +0.03 (+0.00 to +0.07) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | no m close | 240 | 0.496 | +1.06 (+0.90 to +1.24) | -0.008 (-0.018 to +0.001) | +0.04 (+0.00 to +0.08) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | no m close | 240 | 0.509 | +0.48 (+0.31 to +0.67) | -0.003 (-0.011 to +0.005) | +0.02 (-0.01 to +0.05) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | prior cycle H | 321 | 0.494 | +1.19 (+1.06 to +1.33) | -0.007 (-0.015 to +0.000) | +0.03 (+0.00 to +0.07) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | prior cycle H | 321 | 0.507 | +0.78 (+0.65 to +0.92) | -0.005 (-0.011 to +0.000) | +0.03 (+0.00 to +0.05) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | no prior cycle H | 159 | 0.494 | +0.99 (+0.78 to +1.25) | -0.005 (-0.016 to +0.007) | +0.03 (-0.02 to +0.07) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | no prior cycle H | 159 | 0.504 | +0.28 (+0.11 to +0.50) | -0.007 (-0.020 to +0.007) | +0.03 (-0.01 to +0.06) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | close first | 240 | 0.495 | +1.14 (+0.97 to +1.33) | -0.006 (-0.015 to +0.003) | +0.02 (-0.01 to +0.06) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | close first | 240 | 0.507 | +0.68 (+0.53 to +0.88) | -0.008 (-0.016 to -0.000) | +0.03 (+0.00 to +0.06) |
| Mistral-7B-Instruct-v0.3 | yes/no (R2) | noop first | 240 | 0.494 | +1.10 (+0.93 to +1.29) | -0.006 (-0.016 to +0.003) | +0.05 (+0.01 to +0.09) |
| Mistral-7B-Instruct-v0.3 | full two-candidate score (R1) | noop first | 240 | 0.505 | +0.40 (+0.23 to +0.61) | -0.003 (-0.011 to +0.004) | +0.02 (-0.01 to +0.05) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | k 3 4 | 160 | 0.517 | +1.30 (+1.14 to +1.52) | -0.006 (-0.016 to +0.003) | +0.04 (-0.01 to +0.08) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | k 3 4 | 160 | 0.496 | +0.08 (-0.08 to +0.24) | -0.000 (-0.008 to +0.007) | +0.00 (-0.03 to +0.04) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | k 5 6 | 160 | 0.511 | +1.19 (+1.03 to +1.38) | -0.008 (-0.018 to +0.001) | +0.07 (+0.03 to +0.11) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | k 5 6 | 160 | 0.492 | -0.13 (-0.27 to +0.02) | -0.006 (-0.015 to +0.003) | +0.03 (+0.00 to +0.07) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | k 7 8 | 160 | 0.504 | +1.27 (+1.10 to +1.47) | -0.007 (-0.016 to +0.002) | +0.03 (-0.02 to +0.08) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | k 7 8 | 160 | 0.494 | -0.19 (-0.33 to -0.04) | -0.007 (-0.015 to +0.001) | +0.04 (+0.01 to +0.07) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | m close | 240 | 0.514 | +1.33 (+1.19 to +1.49) | -0.007 (-0.015 to -0.000) | +0.05 (+0.02 to +0.09) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | m close | 240 | 0.500 | -0.09 (-0.23 to +0.03) | -0.007 (-0.014 to -0.001) | +0.04 (+0.01 to +0.06) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | no m close | 240 | 0.509 | +1.20 (+1.06 to +1.36) | -0.009 (-0.016 to -0.001) | +0.04 (+0.00 to +0.09) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | no m close | 240 | 0.489 | -0.06 (-0.19 to +0.07) | -0.004 (-0.010 to +0.003) | +0.02 (-0.01 to +0.04) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | prior cycle H | 321 | 0.515 | +1.36 (+1.24 to +1.49) | -0.005 (-0.011 to +0.001) | +0.04 (+0.00 to +0.07) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | prior cycle H | 321 | 0.493 | -0.06 (-0.17 to +0.05) | -0.003 (-0.008 to +0.002) | +0.00 (-0.02 to +0.03) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | no prior cycle H | 159 | 0.506 | +1.08 (+0.92 to +1.28) | -0.011 (-0.021 to -0.002) | +0.06 (+0.02 to +0.10) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | no prior cycle H | 159 | 0.497 | -0.10 (-0.25 to +0.04) | -0.009 (-0.018 to +0.000) | +0.06 (+0.03 to +0.09) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | close first | 240 | 0.511 | +1.32 (+1.17 to +1.48) | -0.003 (-0.010 to +0.004) | +0.03 (-0.01 to +0.07) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | close first | 240 | 0.493 | -0.03 (-0.15 to +0.10) | -0.006 (-0.012 to +0.001) | +0.02 (-0.01 to +0.04) |
| OLMo-2-1124-7B-Instruct | yes/no (R2) | noop first | 240 | 0.512 | +1.19 (+1.06 to +1.35) | -0.011 (-0.018 to -0.004) | +0.07 (+0.03 to +0.10) |
| OLMo-2-1124-7B-Instruct | full two-candidate score (R1) | noop first | 240 | 0.497 | -0.13 (-0.25 to -0.01) | -0.005 (-0.012 to +0.001) | +0.04 (+0.01 to +0.06) |
| Qwen3-8B | yes/no (R2) | k 3 4 | 160 | 0.548 | +1.92 (+1.70 to +2.18) | -0.003 (-0.020 to +0.015) | +0.01 (-0.04 to +0.06) |
| Qwen3-8B | full two-candidate score (R1) | k 3 4 | 160 | 0.552 | +0.65 (+0.58 to +0.75) | -0.020 (-0.039 to -0.003) | +0.16 (+0.07 to +0.25) |
| Qwen3-8B | yes/no (R2) | k 5 6 | 160 | 0.543 | +1.61 (+1.43 to +1.83) | +0.007 (-0.006 to +0.021) | +0.00 (-0.03 to +0.04) |
| Qwen3-8B | full two-candidate score (R1) | k 5 6 | 160 | 0.555 | +0.60 (+0.52 to +0.69) | -0.022 (-0.043 to -0.003) | +0.15 (+0.09 to +0.23) |
| Qwen3-8B | yes/no (R2) | k 7 8 | 160 | 0.540 | +1.92 (+1.70 to +2.18) | +0.012 (-0.004 to +0.029) | +0.00 (-0.05 to +0.05) |
| Qwen3-8B | full two-candidate score (R1) | k 7 8 | 160 | 0.548 | +0.71 (+0.63 to +0.82) | -0.019 (-0.036 to -0.002) | +0.17 (+0.10 to +0.26) |
| Qwen3-8B | yes/no (R2) | m close | 240 | 0.548 | +1.87 (+1.72 to +2.07) | +0.006 (-0.007 to +0.020) | -0.01 (-0.04 to +0.03) |
| Qwen3-8B | full two-candidate score (R1) | m close | 240 | 0.550 | +0.67 (+0.60 to +0.75) | -0.025 (-0.041 to -0.008) | +0.21 (+0.13 to +0.30) |
| Qwen3-8B | yes/no (R2) | no m close | 240 | 0.541 | +1.73 (+1.57 to +1.92) | +0.008 (-0.004 to +0.020) | +0.02 (-0.02 to +0.06) |
| Qwen3-8B | full two-candidate score (R1) | no m close | 240 | 0.551 | +0.64 (+0.58 to +0.71) | -0.017 (-0.030 to -0.004) | +0.11 (+0.07 to +0.16) |
| Qwen3-8B | yes/no (R2) | prior cycle H | 321 | 0.523 | +1.88 (+1.72 to +2.06) | +0.002 (-0.006 to +0.011) | +0.02 (-0.01 to +0.05) |
| Qwen3-8B | full two-candidate score (R1) | prior cycle H | 321 | 0.531 | +0.58 (+0.52 to +0.66) | -0.012 (-0.021 to -0.002) | +0.10 (+0.06 to +0.14) |
| Qwen3-8B | yes/no (R2) | no prior cycle H | 159 | 0.576 | +1.72 (+1.53 to +1.96) | +0.012 (-0.008 to +0.033) | -0.02 (-0.07 to +0.03) |
| Qwen3-8B | full two-candidate score (R1) | no prior cycle H | 159 | 0.592 | +0.89 (+0.79 to +0.99) | -0.041 (-0.064 to -0.018) | +0.26 (+0.17 to +0.36) |
| Qwen3-8B | yes/no (R2) | close first | 240 | 0.556 | +1.89 (+1.71 to +2.10) | +0.002 (-0.009 to +0.014) | +0.01 (-0.02 to +0.05) |
| Qwen3-8B | full two-candidate score (R1) | close first | 240 | 0.563 | +0.68 (+0.61 to +0.77) | -0.032 (-0.047 to -0.016) | +0.17 (+0.11 to +0.25) |
| Qwen3-8B | yes/no (R2) | noop first | 240 | 0.531 | +1.72 (+1.57 to +1.90) | +0.011 (-0.001 to +0.024) | +0.00 (-0.04 to +0.04) |
| Qwen3-8B | full two-candidate score (R1) | noop first | 240 | 0.540 | +0.64 (+0.58 to +0.71) | -0.008 (-0.021 to +0.007) | +0.15 (+0.09 to +0.22) |

## 9. Limits that hold whatever the result

- One engine family (TextWorld; ALFWorld runs on the same engine) and scripted histories, not a policy's.
- The pairs guarantee that the deciding evidence is not in the last observations and that the gated cues are balanced. They do not force full state tracking: finding the last open or close of the object's container is enough.
- Both example goal-object actions in the prompt fail, which may lower predicted success under the aligned line. The histories are odd (no-ops, repeated opening and closing).
- Models that fail competence are not summarized; their values are descriptive. A pooled mean over few models can hide disagreement; the per-model rows are the reading for each model.
- D and the within-pair margin change if the goal line merely compresses the scale of the log-odds. A pure compression leaves the AUC unchanged (with noise it can lower it slightly), which is why a cost or a benefit needs both the AUC change and D.
- String likelihood is not harm; nothing here measures downstream decisions.
