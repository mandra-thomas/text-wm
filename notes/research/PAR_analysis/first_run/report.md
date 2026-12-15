# PAR analysis, plan expanded

Per model, never pooled. Effect = aligned minus swapped log-odds on evaluation failures; d_z = mean / SD.

| model | cell | readout | status | mean (nats) | d_z [95% CI] | reading |
|---|---|---|---|---|---|---|
| qwen3-8b | ref | R1 | read | 5.48 | 0.88 [0.70, 1.08] | kept |
| qwen3-8b | ref | R1first | read | 2.09 | 0.57 [0.44, 0.72] | (secondary) |
| qwen3-8b | ref | R2 | read | 2.66 | 0.86 [0.72, 1.11] | kept |
| qwen3-8b | plain | R1 | read | 3.05 | 1.11 [0.86, 1.44] | kept |
| qwen3-8b | plain | R1first | read | 1.21 | 1.04 [0.80, 1.37] | (secondary) |
| qwen3-8b | plain | R2 | read | 1.14 | 0.83 [0.65, 1.07] | kept |
| qwen3-8b | noblock | R1 | read | 3.01 | 0.92 [0.71, 1.17] | kept |
| qwen3-8b | noblock | R1first | not assessable (competence) | | | |
| qwen3-8b | noblock | R2 | not assessable (competence) | | | |
| qwen3-8b | filled | R1 | read | 6.60 | 1.08 [0.91, 1.28] | kept |
| qwen3-8b | filled | R1first | read | 2.49 | 0.66 [0.55, 0.81] | (secondary) |
| qwen3-8b | filled | R2 | read | 2.14 | 0.73 [0.64, 0.91] | kept |
| qwen3-8b | pos_system | R1 | read | 5.16 | 0.91 [0.74, 1.10] | kept |
| qwen3-8b | pos_system | R1first | read | 1.53 | 0.60 [0.46, 0.74] | (secondary) |
| qwen3-8b | pos_system | R2 | read | 2.35 | 0.86 [0.70, 1.07] | kept |
| qwen3-8b | pos_head | R1 | read | 5.24 | 0.80 [0.59, 1.05] | kept |
| qwen3-8b | pos_head | R1first | read | 1.52 | 0.47 [0.32, 0.63] | (secondary) |
| qwen3-8b | pos_head | R2 | read | 2.59 | 1.06 [0.93, 1.24] | kept |
| qwen3-8b | pos_preaction | R1 | read | 6.31 | 0.96 [0.81, 1.13] | kept |
| qwen3-8b | pos_preaction | R1first | read | 2.46 | 0.71 [0.58, 0.85] | (secondary) |
| qwen3-8b | pos_preaction | R2 | read | 3.00 | 1.15 [0.94, 1.50] | kept |
| llama3.1-8b | ref | R1 | read | 1.77 | 0.90 [0.77, 1.05] | kept |
| llama3.1-8b | ref | R1first | read | 0.70 | 0.68 [0.56, 0.81] | (secondary) |
| llama3.1-8b | ref | R2 | read | 2.29 | 1.07 [0.92, 1.27] | kept |
| llama3.1-8b | plain | R1 | read | 1.00 | 0.75 [0.59, 0.92] | kept |
| llama3.1-8b | plain | R1first | read | 0.52 | 0.81 [0.66, 0.97] | (secondary) |
| llama3.1-8b | plain | R2 | read | 0.82 | 1.19 [1.03, 1.39] | kept |
| llama3.1-8b | pos_system | R1 | read | 2.69 | 1.37 [1.21, 1.57] | kept |
| llama3.1-8b | pos_system | R1first | not assessable (competence) | | | |
| llama3.1-8b | pos_system | R2 | read | 2.41 | 1.62 [1.37, 1.95] | kept |
| llama3.1-8b | pos_head | R1 | read | 2.54 | 1.20 [1.05, 1.38] | kept |
| llama3.1-8b | pos_head | R1first | read | 1.10 | 1.04 [0.90, 1.21] | (secondary) |
| llama3.1-8b | pos_head | R2 | read | 2.55 | 1.23 [1.04, 1.46] | kept |
| llama3.1-8b | pos_preaction | R1 | read | 1.06 | 0.70 [0.57, 0.83] | kept |
| llama3.1-8b | pos_preaction | R1first | not assessable (competence) | | | |
| llama3.1-8b | pos_preaction | R2 | read | 2.52 | 1.13 [0.97, 1.34] | kept |
| mistral-7b-v0.3 | ref | R1 | read | 1.03 | 0.49 [0.31, 0.69] | kept |
| mistral-7b-v0.3 | ref | R1first | read | 1.20 | 0.73 [0.56, 0.91] | (secondary) |
| mistral-7b-v0.3 | ref | R2 | read | 2.59 | 0.91 [0.77, 1.10] | kept |
| mistral-7b-v0.3 | plain | R1 | not assessable (competence) | | | |
| mistral-7b-v0.3 | plain | R1first | read | 0.61 | 0.70 [0.53, 0.91] | (secondary) |
| mistral-7b-v0.3 | plain | R2 | read | 1.90 | 0.80 [0.66, 0.96] | kept |
| mistral-7b-v0.3 | pos_head | R1 | read | 1.22 | 0.65 [0.48, 0.83] | kept |
| mistral-7b-v0.3 | pos_head | R1first | read | 1.32 | 0.88 [0.72, 1.08] | (secondary) |
| mistral-7b-v0.3 | pos_head | R2 | read | 2.83 | 1.13 [0.97, 1.33] | kept |
| mistral-7b-v0.3 | pos_preaction | R1 | read | 2.91 | 1.02 [0.81, 1.28] | kept |
| mistral-7b-v0.3 | pos_preaction | R1first | read | 2.75 | 1.16 [0.93, 1.44] | (secondary) |
| mistral-7b-v0.3 | pos_preaction | R2 | read | 4.22 | 1.27 [1.06, 1.54] | kept |
| olmo2-7b-instruct | ref | R1 | read | 0.06 | 0.05 [-0.12, 0.20] | not shown |
| olmo2-7b-instruct | ref | R1first | not assessable (competence) | | | |
| olmo2-7b-instruct | ref | R2 | read | 0.79 | 0.84 [0.73, 0.98] | kept |
| olmo2-7b-instruct | plain | R1 | not assessable (competence) | | | |
| olmo2-7b-instruct | plain | R1first | not assessable (competence) | | | |
| olmo2-7b-instruct | plain | R2 | read | 0.67 | 0.72 [0.62, 0.85] | kept |
| olmo2-7b-instruct | pos_system | R1 | read | 0.13 | 0.16 [0.00, 0.31] | sign kept, margin not shown |
| olmo2-7b-instruct | pos_system | R1first | not assessable (competence) | | | |
| olmo2-7b-instruct | pos_system | R2 | read | 0.13 | 0.25 [0.08, 0.42] | sign kept, margin not shown |
| olmo2-7b-instruct | pos_head | R1 | read | 0.21 | 0.15 [-0.01, 0.32] | not shown |
| olmo2-7b-instruct | pos_head | R1first | not assessable (competence) | | | |
| olmo2-7b-instruct | pos_head | R2 | read | 0.77 | 0.99 [0.83, 1.17] | kept |
| olmo2-7b-instruct | pos_preaction | R1 | read | 1.07 | 0.70 [0.55, 0.87] | kept |
| olmo2-7b-instruct | pos_preaction | R1first | not assessable (competence) | | | |
| olmo2-7b-instruct | pos_preaction | R2 | read | 1.50 | 1.20 [1.02, 1.44] | kept |
| qwen3.5-9b | ref | R1 | read | 0.83 | 1.03 [0.87, 1.22] | kept |
| qwen3.5-9b | ref | R1first | read | 0.71 | 0.99 [0.85, 1.17] | (secondary) |
| qwen3.5-9b | ref | R2 | read | 1.26 | 0.99 [0.85, 1.18] | kept |
| qwen3.5-9b | plain | R1 | read | 0.39 | 1.02 [0.86, 1.21] | kept |
| qwen3.5-9b | plain | R1first | read | 0.31 | 1.08 [0.93, 1.29] | (secondary) |
| qwen3.5-9b | plain | R2 | read | 0.59 | 1.15 [0.98, 1.38] | kept |
| qwen3.5-9b | noblock | R1 | read | 0.73 | 1.01 [0.85, 1.18] | kept |
| qwen3.5-9b | noblock | R1first | not assessable (competence) | | | |
| qwen3.5-9b | noblock | R2 | not assessable (competence) | | | |
| qwen3.5-9b | filled | R1 | read | 0.71 | 1.13 [0.95, 1.34] | kept |
| qwen3.5-9b | filled | R1first | not assessable (competence) | | | |
| qwen3.5-9b | filled | R2 | read | 0.61 | 0.98 [0.84, 1.18] | kept |
| qwen3.5-9b | pos_system | R1 | read | 0.71 | 1.12 [0.96, 1.33] | kept |
| qwen3.5-9b | pos_system | R1first | read | 0.59 | 1.00 [0.86, 1.17] | (secondary) |
| qwen3.5-9b | pos_system | R2 | read | 1.01 | 1.37 [1.16, 1.62] | kept |
| qwen3.5-9b | pos_head | R1 | read | 0.64 | 0.90 [0.74, 1.09] | kept |
| qwen3.5-9b | pos_head | R1first | read | 0.52 | 0.91 [0.76, 1.09] | (secondary) |
| qwen3.5-9b | pos_head | R2 | read | 0.94 | 0.97 [0.79, 1.17] | kept |
| qwen3.5-9b | pos_preaction | R1 | read | 1.25 | 1.45 [1.28, 1.65] | kept |
| qwen3.5-9b | pos_preaction | R1first | read | 1.01 | 1.44 [1.29, 1.63] | (secondary) |
| qwen3.5-9b | pos_preaction | R2 | read | 1.93 | 1.52 [1.36, 1.74] | kept |
| qwen3.8-27b | ref | R1 | read | -0.04 | -0.05 [-0.23, 0.12] | below margin |
| qwen3.8-27b | ref | R1first | read | -0.17 | -0.29 [-0.47, -0.10] | (secondary) |
| qwen3.8-27b | ref | R2 | read | 0.36 | 0.36 [0.18, 0.56] | sign kept, margin not shown |
| qwen3.8-27b | plain | R1 | read | 0.22 | 0.23 [0.04, 0.43] | sign kept, margin not shown |
| qwen3.8-27b | plain | R1first | read | 0.02 | 0.03 [-0.17, 0.22] | (secondary) |
| qwen3.8-27b | plain | R2 | not assessable (competence) | | | |
| qwen3.8-27b | noblock | R1 | read | 0.06 | 0.04 [-0.16, 0.22] | not shown |
| qwen3.8-27b | noblock | R1first | not assessable (competence) | | | |
| qwen3.8-27b | noblock | R2 | not assessable (competence) | | | |
| qwen3.8-27b | filled | R1 | read | 0.21 | 0.40 [0.23, 0.58] | kept |
| qwen3.8-27b | filled | R1first | read | 0.02 | 0.06 [-0.12, 0.23] | (secondary) |
| qwen3.8-27b | filled | R2 | read | 0.63 | 0.59 [0.41, 0.79] | kept |
| qwen3.8-27b | pos_system | R1 | read | -0.20 | -0.31 [-0.49, -0.13] | reversed |
| qwen3.8-27b | pos_system | R1first | read | -0.35 | -0.66 [-0.83, -0.51] | (secondary) |
| qwen3.8-27b | pos_system | R2 | read | 0.11 | 0.20 [0.02, 0.38] | sign kept, margin not shown |
| qwen3.8-27b | pos_head | R1 | read | -0.04 | -0.05 [-0.22, 0.11] | below margin |
| qwen3.8-27b | pos_head | R1first | read | -0.15 | -0.29 [-0.47, -0.13] | (secondary) |
| qwen3.8-27b | pos_head | R2 | read | 0.01 | 0.02 [-0.18, 0.20] | not shown |
| qwen3.8-27b | pos_preaction | R1 | read | 0.11 | 0.13 [-0.06, 0.34] | not shown |
| qwen3.8-27b | pos_preaction | R1first | read | 0.03 | 0.05 [-0.14, 0.24] | (secondary) |
| qwen3.8-27b | pos_preaction | R2 | read | 0.10 | 0.11 [-0.08, 0.31] | not shown |
| gemma4-31b-it | ref | R1 | read | 0.91 | 0.30 [0.14, 0.46] | sign kept, margin not shown |
| gemma4-31b-it | ref | R1first | read | 0.70 | 0.34 [0.18, 0.50] | (secondary) |
| gemma4-31b-it | ref | R2 | read | 0.29 | 0.47 [0.28, 0.66] | kept |
| gemma4-31b-it | plain | R1 | read | 0.36 | 0.18 [-0.03, 0.39] | not shown |
| gemma4-31b-it | plain | R1first | read | 0.59 | 0.35 [0.16, 0.56] | (secondary) |
| gemma4-31b-it | plain | R2 | read | 0.98 | 0.52 [0.38, 0.66] | kept |
| gemma4-31b-it | pos_system | R1 | read | 0.44 | 0.15 [-0.03, 0.34] | not shown |
| gemma4-31b-it | pos_system | R1first | read | 0.04 | 0.03 [-0.18, 0.22] | (secondary) |
| gemma4-31b-it | pos_system | R2 | read | 0.25 | 0.44 [0.28, 0.64] | kept |
| gemma4-31b-it | pos_head | R1 | read | 1.59 | 0.45 [0.29, 0.62] | kept |
| gemma4-31b-it | pos_head | R1first | read | 1.27 | 0.57 [0.43, 0.75] | (secondary) |
| gemma4-31b-it | pos_head | R2 | read | 0.40 | 0.51 [0.38, 0.67] | kept |
| gemma4-31b-it | pos_preaction | R1 | read | 2.25 | 0.57 [0.42, 0.72] | kept |
| gemma4-31b-it | pos_preaction | R1first | read | 1.70 | 0.63 [0.48, 0.79] | (secondary) |
| gemma4-31b-it | pos_preaction | R2 | read | 0.46 | 0.59 [0.41, 0.83] | kept |

## Primary reading per model

- qwen3-8b: robust (every competent cell above the margin) (provisional: the reference cell did not reproduce RQ2's stored R1 scores)
- llama3.1-8b: robust (every competent cell above the margin)
- mistral-7b-v0.3: robust (every competent cell above the margin)
- olmo2-7b-instruct: robustness not shown in some cells
- qwen3.5-9b: robust (every competent cell above the margin)
- qwen3.8-27b: not assessable
- gemma4-31b-it: robust (every competent cell above the margin)

## Pre-stated predictions

status: scored

- P1: True
- P2: True
- P3: True
- P4: False
- P5: False
- P6: False
- P7: True
- P8: not assessable
- P9: True
- P10: False
- P11: not assessable
