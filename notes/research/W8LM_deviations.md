# W8LM deviations (dated, append-only)

Design frozen at `research-W8LM-design-frozen-2026-12-12` (62a8381). Each entry is written before the results it
affects are read.

## W8LM-D1, 2026-12-12: the scorer-agreement tolerance in the gate

**What happened.** The first chain (smoke 7702741, main 7702742, analysis 7702743, all at 62a8381) ended with
`gate.json` pass = false and no model run. The main job exited after 1 second without work, and no closed-loop
episode with any language model exists. The gate's `eligible` criterion failed because, besides OLMo-2 (not competent),
the three other models were marked "pipeline: false". For each of them, the one failing pipeline criterion was
`agreement`: the check that the cached, batched scorer gives the same scores as scoring each prompt whole and alone, on 48
probes.

**Cause: an infrastructure tolerance set below the measurement's resolution.** The models run in bf16, so their output
logits are rounded to the bf16 grid. For logits of magnitude 8 to 64 that grid has steps of 1/16 to 1/2. The score is the
difference of two such logits ("Yes" against "No"), so two correct computations of the same prompt with different batch
shapes can differ by whole steps. Every observed difference is an exact multiple of 1/16 nat (Qwen's are multiples of 0.25,
from −1 to +0.75). The correlations between the two scorers are 0.995 to 0.9998 and the mean differences at most 0.04 nats.
A fault in prefix reuse or padding would give large, continuous errors instead. The fp32 CPU test had already shown the
two paths agree to 1e-4 nats on all four architectures. The smoke's tolerance (median at most 0.10 nats, 95th percentile at
most 0.35, mean at most 0.10, correlation at least 0.99) was finer than that grid:

| Model | Median absolute difference | 95th percentile | Mean | Correlation | Smoke's tolerance | W8's tolerance |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.25 | 0.75 | −0.03 | 0.9988 | fail | pass |
| Llama-3.1-8B-Instruct | 0.125 | 0.17 | −0.02 | 0.9946 | fail | pass |
| OLMo-2-1124-7B-Instruct | 0.0625 | 0.125 | +0.01 | 0.9993 | pass | pass |
| Mistral-7B-Instruct-v0.3 | 0.125 | 0.42 | +0.04 | 0.9998 | fail | pass |

**Change.**

- The tolerance was replaced **after it was seen to fail**.
- The replacement is not fitted to these numbers. It is the tolerance this project already used for the same purpose:
  W8's GPU-type tolerance (`wf.research.w8.lm_loop.CHECK_TOL`, median at most 0.25 nats, 95th percentile at most 1.00,
  absolute mean at most 0.15, correlation at least 0.99). W8 set it before its data for rounding between GPU types and
  batch shapes. The W8LM main job already applied it to its cross-GPU check.
- Only `wf/research/w8lm/gate.py` changed under `wf/`. It recomputes the agreement from the stored scores with that
  tolerance, and it accepts the smoke and preparation outputs written at 62a8381 only if nothing under `wf/` other than
  the gate changed since (checked with git when the gate runs). The smoke's own `run.AGREE_TOL` is left as it was, so the
  smoke code is unchanged; the gate no longer reads the smoke's stored pass flag. The other changes are tests, a gate mode
  in the CPU job script and a resubmission script.

**What did not change.**

- No closed-loop score existed when this was decided.
- The smoke is not rerun. The probe scores, calibration maps and competence results are reused **byte for byte**. The
  resubmission script records the SHA-256 of every file under `run1/smoke` and `run1/prep` before anything runs, and the
  analysis job checks them again (`analysis/smoke_sha256_check_D1.txt`).
- Competence, read before this deviation, is unchanged by it. Only Qwen3-8B is competent: settled AUC 0.84, ranking AUC
  1.00, answer mass 0.56. Llama-3.1-8B fails the settled criterion (AUC 0.65) and the answer format (median mass 0.018).
  OLMo-2-7B fails the settled criterion (0.60), and so does Mistral-7B (0.64).
- So the run list is Qwen3-8B alone. The design pre-specified this case: the model runs, labelled exploratory, and W8's
  step 4 cannot be met, because it needs two models.
- The paired design, the oracle and goal-free controls, the readings, the route decomposition, the requirement-4 rule and
  the legitimate-use null are unchanged.

**Compute.** The first chain used about 0.08 GPU-h (smoke 4 min 24 s on an L40S; main 1 s). The 4.0 GPU-h reservation
is released. The new chain is a gate (CPU), then main (one GPU, 45 minutes, scoring budget 35 minutes; Qwen took 0.46 s
per episode pair in the smoke, so 1,000 primary pairs and 500 raw pairs need about 12 minutes), then analysis (CPU),
with 0.75 GPU-h reserved.

**Review.** A fresh reviewer checked the fix; the review is saved verbatim as `review_W8LM_D1_fix_2026-12-12.md`.
Re-tagged afterwards as `research-W8LM-design-frozen-2026-12-12-r1`.
