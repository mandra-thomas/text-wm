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

**Cause: an infrastructure tolerance set below the measurement's resolution.** The models run in bf16. Two correct
computations of the same prompt with different batch shapes and kernels (the cached, batched scorer and the
one-prompt-at-a-time scorer) round differently through the whole network, and the difference shows up on the bf16 grid of
the output logits (steps of 1/16 to 1/2 for logits of magnitude 8 to 64). The score is the difference of two such logits
("Yes" against "No"). That the observed differences are whole grid steps is only *consistent* with this, since any score
lies on that grid. The evidence:

- **The decisive check: an fp32 diagnostic.** Job 7702982 (L40S, commit 897e73c, `scripts/research/w8lm_fp32_agreement.py`,
  outside `wf/`, not a gate) rescored Qwen3-8B's 48 agreement probes in float32. There the cached and whole-prompt scorers
  agree to a median of 0.00004 nats, a largest difference of 0.00024 and a correlation of 0.99999999992. In bf16, the
  whole-prompt scorer alone differs from fp32 by a median of 0.21 nats (95th percentile 0.69, largest 0.73). The cached
  bf16 scorer is no further from fp32 than the whole-prompt one (median 0.20, largest 0.78). So the prefix reuse is
  exact, and the smoke's disagreement is bf16 noise that both paths share in size.
- **Consistent with that:** correlations of 0.995 to 0.9998, mean differences of at most 0.04 nats, and the fp32 CPU test
  on tiny models of all four architectures (agreement to 1e-4 nats).

The smoke's tolerance (median at most 0.10 nats, 95th percentile at most 0.35, mean at most 0.10, correlation at least
0.99) was finer than this noise. With 48 probes, the 95th percentile leaves the two largest differences free, so each
model's largest difference and the count above two grid steps are given too:

| Model | Median absolute difference | 95th percentile | Largest | Probes above two grid steps | Mean | Correlation | Smoke's tolerance | W8's tolerance |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 0.25 | 0.75 | 1.00 | 6 of 48 (above 0.5 nats) | −0.03 | 0.9988 | fail | pass, median exactly on the bound |
| Llama-3.1-8B-Instruct | 0.125 | 0.17 | 0.25 | 0 | −0.02 | 0.9946 | fail | pass |
| OLMo-2-1124-7B-Instruct | 0.0625 | 0.125 | 0.25 | 0 | +0.01 | 0.9993 | pass | pass |
| Mistral-7B-Instruct-v0.3 | 0.125 | 0.42 | 0.56 | 1 (above 0.5 nats) | +0.04 | 0.9998 | fail | pass |

**Why re-judging this gate is allowed.** The design says "a gate failure is never retried" (section 11) and "a failed
scientific gate is never bypassed" (section 10). `agreement` is a pipeline criterion: it checks the measuring apparatus
(that two implementations of the same scorer agree), not a scientific or competence criterion. The fix does not retry
the smoke. It re-judges the gate on unchanged outputs with a corrected apparatus tolerance. Every scientific criterion
(competence, exposure) is applied exactly as frozen, to the same files.

**What was known when the fix was chosen.** The competence results had been read: Qwen3-8B is the only competent model.
So the practical effect of D1 is to let Qwen3-8B's closed loop run. Qwen passes the replacement tolerance's median
criterion with zero margin: its median difference is 0.25 nats and the bound is "at most 0.25". The pass therefore
depends on the bound being inclusive, as it is in W8's code (`<=`). The fp32 diagnostic, not this margin, is the evidence
that the scorer is correct.

**Change.**

- The tolerance was replaced **after it was seen to fail**, and after the competence results were read (above).
- The replacement is not fitted to these numbers. It is the tolerance this project already used for the same purpose:
  W8's GPU-type tolerance (`wf.research.w8.lm_loop.CHECK_TOL`, median at most 0.25 nats, 95th percentile at most 1.00,
  absolute mean at most 0.15, correlation at least 0.99). W8 set it before its data for rounding between GPU types and
  batch shapes. The W8LM main job already applied it to its cross-GPU check.
- Only `wf/research/w8lm/gate.py` changed under `wf/`. It recomputes the agreement from the stored scores with that
  tolerance, and it accepts the smoke and preparation outputs written at 62a8381 only if nothing under `wf/` other than
  the gate changed since (checked with git when the gate runs). The smoke's own `run.AGREE_TOL` is left as it was, so the
  smoke code is unchanged; the gate no longer reads the smoke's stored pass flag. The other changes are tests, a gate mode
  in the CPU job script and a resubmission script.
- After the fresh review of this fix: the gate requires exactly 48 stored score pairs and a full 40-character smoke
  commit. The resubmission script checks that the code is at the r1 tag; that `job_meta_7702741.json` is the only smoke
  job record and names 62a8381 with a clean checkout; and that the before-hashes are written once only. It prints the
  hash of the reference list. The analysis job checks the hashes and the file list *before* running the analysis.
- **The main job is pinned to the smoke's GPU type (L40S).** The frozen main job rescores 64 probes and compares them with
  the smoke's stored scores, using the same W8 tolerance. Qwen sits on its median bound, so on another GPU type that check
  could stop the only run. No code under `wf/` changes for this; it is a `--constraint` on the main job's `sbatch` line.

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

**Review.** A fresh reviewer checked the fix (commit 8a9750d) and judged it safe to re-tag, on two conditions: complete
this note, and pin the main job to the smoke's GPU type. It also listed minor hardening and asked for each model's
largest difference. All are done above. The review is saved verbatim as `review_W8LM_D1_fix_2026-12-12.md`. Re-tagged
afterwards as `research-W8LM-design-frozen-2026-12-12-r1`.

**Compute for the diagnostic.** 0.34 GPU-h reserved; the job ran 3 min 22 s.
