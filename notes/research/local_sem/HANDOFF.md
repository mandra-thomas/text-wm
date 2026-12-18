# Manuscript handoff, 2026-12-18

Branch `research/paperA-local-gpu`. The manuscript was not edited. Study 7's failed gates were not reopened. No human has labeled the new packet.

## Action-conditioned generations

A second rule requires the observation to name the proposed action. Practice files are development. Evaluation files are held out. Canonical "Nothing happens." is a failure of the proposed action, because that sentence does not repeat the object.

On the 548 held-out composition failures, Qwen3.5-9B's action-matched success shares are 0.679 aligned and 0.367 swapped (difference 0.312, interval 0.263 to 0.364, 91 games). That matches the prefix rule on this model, so the written successes are about the proposed action. Qwen3-8B's held-out shares are 0.206 and 0.097 (difference 0.109, interval 0.072 to 0.150). Study 7 still does not read that model. Gemma's held-out shares are 0.022 and 0.007.

Of Llama-3.1-8B's 228 practice rows the old classifier called `other`, 196 are failures under the action-conditioned rule (187 with no competing object, 9 naming another object). Nineteen describe a different action, and nine match the proposed action. The generation gate is still a classifier limit. Human labels were not collected. The smallest sample is 96 blinded rows for two annotators, in `cpu/semantic_action/human_sample.html`, with the key in a separate file. Instructions are `ANNOTATION.md`.

## Outcome-format file

Candidate-condition coverage is 18,840 of 20,620 confirmatory queries. The missing count is 1,780, which is the 89 states. `outcome-analyze` exits 3 and does not compute the contrast. Appending local scores now requires a bridge file with `"pass": true`.

## Closed-loop diagnostic pairs

Qwen3.5-9B, 180 of 180 games paired, retrospective. Steps per episode: aware 11.478, suppression correction 7.861, inflation correction 11.489, both corrections 7.517, blind 8.800, random sham 9.961, sign-flip sham 10.611, anti sham 11.872.

Suppression minus aware: −3.617 [−3.994, −3.267]. Inflation minus aware: 0.011 [−0.111, 0.139]. Suppression minus random sham: −2.100 [−2.428, −1.789]. Suppression minus sign-flip sham: −2.750 [−3.072, −2.439]. Suppression minus anti sham: −4.011 [−4.400, −3.622]. Aware minus blind: 2.678 [2.367, 3.022]. The step gap equals the fail gap on these episodes. The corrections use oracle feasibility. They are not a deployable mitigation.

## Corrected development screen

The earlier screen's `rank1` rule picked the highest accepted score. The closed-loop rule is the earliest rank with score strictly above the threshold. Recomputed on the qualification selection half, with condition-specific 10% thresholds (blind 0.375, aware 1.4375), the original rule's aware success rate is 0.756 and its blind rate is 0.833. A blind-score gate makes the aware choice identical to the blind choice (0.833) and does not worsen the blind verifier. Abstention lowers the success rate because a skipped state is not a success. This is a fixed-trajectory screen on an inspected partition, not a closed-loop result. No separate utility estimator exists in the scores, and none was invented.

## Not yet run

Fresh ALFWorld generations for Llama-3.1-8B, Qwen3-8B and Qwen3.5-9B. The command is `generate`; it refuses game ids listed in `--exclude-games` and refuses to load a checkpoint when the GPU is below the roster minimum. This machine has no CUDA device. The mock path and the refusal were both executed.

## Suggested claim

Qwen3.5-9B's 68% and 37% written successes on settled failures are observations of the proposed action, and they disagree with the two-string score on about one row in seven. Llama's failed generation gate is mostly the old classifier calling a failure paraphrase `other`. On the already run DepDAG loop, restoring suppressed feasible scores cuts 3.62 interactions per episode relative to the true objective, with the interval above, and beats both shams; restoring inflated failures does not. That restoration uses the true feasibility label.

Do not claim human validation, a finished outcome-format contrast, or a deployable mitigation.
