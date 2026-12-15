# LM: do the controlled training results hold in 7-14B world models?

**Status, 2026-12-15.** Stage A (calibration, sections 1 to 4) is fixed by this commit, before any calibration run of a
larger model exists. Stage B (main runs, tests, readings) is written and reviewed separately and frozen before any
coupled, privileged or weighted larger model is trained. Owner's brief: 2026-12-15 ("substantial expansion of Paper B's
causal training experiments beyond the small-model regime").

## 1. Question

The house-world studies trained mostly 1 to 2B models: B2 and FAM (a player that sees the hidden layout against the same
actions replayed on fresh layouts), DR3 (the strength and direction of the association between a player's choice to take
its task's object and that take's success) and TG (correcting the association by weighting the loss by the inverse of the
player's choice probabilities). LM trains 7 to 14B models on the same episodes and scores them on the same probes.

## 2. Platform

| Short name | Base model | Why |
|---|---|---|
| qwen3-1.7b | Qwen/Qwen3-1.7B-Base | existing runs of DR3, FAM and TG; not retrained except for an anchor |
| qwen3-8b | Qwen/Qwen3-8B-Base | same family, 4.8 times the size: the main scale comparison |
| qwen3-14b | Qwen/Qwen3-14B-Base | same family, third point |
| olmo2-7b | allenai/OLMo-2-1124-7B | second family; its privileged arms were trained in B7Bt |

Revisions and the SHA-256 of every weight shard are in `wf/research/lm/models.json`; weights go to node-local disk only.

**Recipe.** DR3's and B2's: LoRA rank 32 on every linear layer, AdamW, batch 64, 20,000 episodes, 626 steps (two epochs),
cosine schedule with 3% warm-up, loss on observation lines only, the same episodes and batch order per arm and seed. Only
the base model and the learning rate change. `wf/research/lm/train.py` lists five engineering changes (one process for
many runs, logits only where needed, micro-batches, length-ordered scoring, background data preparation);
`tests/research/test_LM.py` checks loss, training updates, scores and planner predictions against the frozen code.
Scoring projects to the vocabulary in float32, which removes rounding noise of up to 0.125 nats per token.

## 3. Calibration runs

Uncoupled arm r0 only (the player's choices carry no information about the hidden layout), calibration seeds 1300 and 1301
(never used in a main run), learning rates 1e-4 and 3e-4, scored on DR3's calibration probes **on the neutral task line
only**, so no goal effect can be computed from any file. The two rates are the ones that passed at 1.7B (3e-4 chosen) and
at OLMo-2-7B (1e-4 chosen, 3e-4 also passed, 3e-5 undertrained); 1e-3 failed at both.

## 4. Calibration gate (`scripts/research/LM_gate.py`)

A rate passes if both seeds meet DR2's four neutral-line competence criteria and FAM's stability rule. The passing rate with
the lowest mean divergence from the exact conditional on unsettled probes is chosen; a lower rate within 10% of it is
preferred. If no rate passes, the model's main runs are not submitted and that is the result.

**The criteria can be met by an ideal learner.** `scripts/research/LM_ideal.py` puts each arm's exact data conditional in
place of a model's scores. A perfect learner of every arm, the privileged and coupled ones included, passes all four
criteria (`LM_ideal_learner.json`): on the neutral line the coupling leaves the conditional unchanged. No gate reads an
aligned or other task line, so a model cannot be rejected for learning the association under study.

**Training quality across sizes.** The gate also reports the chosen rate's divergence as a ratio to the 1.7B runs of DR3's
calibration on the same episodes and probes (flag above 1.5). With two seeds this ratio is noisy; the main runs' uncoupled
arm decides it.
