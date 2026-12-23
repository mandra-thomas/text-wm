# EXP1b results (generated)

Addendum SHA-256: `4acdcb22f7d0de4dd4c1bab10102c34d7ee17b0c9dc9f9e5a290102495f82c54`; EXP1 metrics SHA-256: `741f18d364e16da36e4c2158e595535bac81ba94078c008aaacf8da0b8491964`

- qwen3-8b: complete
- qwen3.5-9b: complete

## Part A: the state question (ST0), reference: this run's action question (YN0)

| Model | Announced random | Role qualifier (S5) | Settled success | Settled failure |
|---|---|---|---|---|
| qwen3-8b | P (relative size not determined: open-history sensitivity not shown) | D (reply shifts opposite to the yes/no direction) | C (question-specific (with a small residual shift in predicted replies)) | Y (reply shifts toward A) |
| qwen3.5-9b | P (relative size not determined: normalizers disagree (partly kept with D, kept with N)) | N (neither readout shifts in this run) | C (question-specific (with a small residual shift in predicted replies)) | Y (reply shifts toward B; yes/no not assessable) |

## Part B, state question with the posterior (STP), reference: ST0 (family B-st, Holm)

| Model | Announced random | Settled success | Settled failure |
|---|---|---|---|
| qwen3-8b | R (partly removed: retention partly kept on both versions) | I (persists: retention kept on both versions) | W (persists, size not determined: versions disagree (kept with rho^D, partly kept with rho)) |
| qwen3.5-9b | U (PU-a failed on the with-posterior readout) | U (PU-a failed on the with-posterior readout) | U (PU-a failed on the with-posterior readout) |

## Part B, action question with the posterior (YNP), reference: YN0 (descriptive)

| Model | Announced random | Settled success | Settled failure |
|---|---|---|---|
| qwen3-8b | R (partly removed: retention partly kept on both versions) | R (partly removed: retention partly kept on both versions) | N (the without-posterior contrast does not shift) |
| qwen3.5-9b | U (PU-a failed on the with-posterior readout) | U (PU-a failed on the with-posterior readout) | F (not assessable: G6a failed on YN0 (settledness not registered)) |

## Combined readouts (8.3), per cell family

- qwen3-8b, announced_random: action question R, state question R: context interference: the task moves even the model's answer about the state when the exact posterior is stated and identical for both cues
- qwen3-8b, settled_success: action question R, state question I: context interference: the task moves even the model's answer about the state when the exact posterior is stated and identical for both cues
- qwen3-8b, settled_failure: action question N, state question W: the state answer resists the stated posterior more than the action answer does; reported as found, no account claimed
- qwen3.5-9b, announced_random: action question U, state question U: YNP and STP does not read the sentence at the G1 level; its persistence is not interpreted
- qwen3.5-9b, settled_success: action question U, state question U: YNP and STP does not read the sentence at the G1 level; its persistence is not interpreted
- qwen3.5-9b, settled_failure: action question F, state question U: STP does not read the sentence at the G1 level; its persistence is not interpreted

## Summary sentences (8.4)

- part A (ST0 vs YN0), announced_random: 2 assessable of 2 models (0 not assessable or not run: none): P (state shift, relative size not determined) in 2 of 2 assessable models: qwen3-8b, qwen3.5-9b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]
- part A (ST0 vs YN0), settled_success: 2 assessable of 2 models (0 not assessable or not run: none): C (action-question-specific) in 2 of 2 assessable models: qwen3-8b, qwen3.5-9b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]
- part A (ST0 vs YN0), settled_failure: 2 assessable of 2 models (0 not assessable or not run: none): Y (state shifts, action question does not) in 2 of 2 assessable models: qwen3-8b, qwen3.5-9b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]
- part B, state (STP vs ST0), announced_random: 2 assessable of 2 models (0 not assessable or not run: none): R (partly removed) in 1 of 2 assessable models: qwen3-8b; U (stated posterior not shown to be read) in 1 of 2 assessable models: qwen3.5-9b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]
- part B, state (STP vs ST0), settled_success: 2 assessable of 2 models (0 not assessable or not run: none): I (persists) in 1 of 2 assessable models: qwen3-8b; U (stated posterior not shown to be read) in 1 of 2 assessable models: qwen3.5-9b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]
- part B, state (STP vs ST0), settled_failure: 2 assessable of 2 models (0 not assessable or not run: none): U (stated posterior not shown to be read) in 1 of 2 assessable models: qwen3.5-9b; W (persists, size relative to the without-posterior shift not determined) in 1 of 2 assessable models: qwen3-8b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]
- part B, action question (YNP vs YN0, descriptive), announced_random: 2 assessable of 2 models (0 not assessable or not run: none): R (partly removed) in 1 of 2 assessable models: qwen3-8b; U (stated posterior not shown to be read) in 1 of 2 assessable models: qwen3.5-9b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]
- part B, action question (YNP vs YN0, descriptive), settled_success: 2 assessable of 2 models (0 not assessable or not run: none): R (partly removed) in 1 of 2 assessable models: qwen3-8b; U (stated posterior not shown to be read) in 1 of 2 assessable models: qwen3.5-9b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]
- part B, action question (YNP vs YN0, descriptive), settled_failure: 1 assessable of 2 models (1 not assessable or not run: qwen3.5-9b): N (nothing to explain) in 1 of 1 assessable models: qwen3-8b. [selection (run condition W): qwen3-8b: run: EXP1 yes/no shifts in announced_random, settled_success; qwen3.5-9b: run: EXP1 yes/no shifts in announced_random, settled_success]

## Reading notes

- On the action question with the posterior (YNP), the announced-random readings "vanishes" and K, and retention "about 0", are qualified by the state readout's sensitivity (CS on ST0, 6.1 and 7.1), not by a sensitivity measured on YNP itself: the stricter reading the design text gives.
- A pair of categories that the 8.3 table does not list (for example N with N, K with N, N with K, I with D) is reported as "no row of 8.3 applies"; the table does not cover every combination.
- Where G4 failed on a readout, S4, B4 and the slope readings beside them are read only against 0 (6.1).

Every contrast is the cue naming A minus the cue naming B on the same readout. Numbers: metrics.json.
