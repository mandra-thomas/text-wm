# HCX: pre-data deviation from the item C design (2026-12-15)

**Status.** D1 is confirmed: the owner's written brief describes the earlier cost criterion as a resource constraint,
not a scientific rejection (recorded here as relayed by the session lead). D2 and D3 are engineering choices accepted by
the session lead. Scoring tag: `research-HCX-scoring-frozen-2026-12-15` on commit `00eca39`. **Written before any score of the 69,234 admissible actions was opened
beyond the 30-state smoke, whose readout is contrast-blind.** It changes engineering settings only. The question, the
prompts, the scorer, the states file, the models' order and every scientific gate are unchanged.

**D1, the cost criterion (confirmed).** `harm_causal_gpu_design.md` section 4 stopped item C if the smoke projected more than 2.5
GPU-hours. The smoke (job 7755537, tag `research-HC-smoke-2026-12-15`, commit `3688824`, L40S) passed the engineering
gate, gave finite scores, and reproduced the archived scores to about $10^{-7}$ nats, but projected 3.55 GPU-hours
(139,718 scores at 0.0914 s). By its written rule item C stopped, and that record stands. The criterion was a limit on
resources, not a scientific condition, and the GPU-hour limits are now soft. HCX is
therefore a new study that uses the same scorer and states file without that criterion.

**D2, the GPU type.** The item C design restricted the main stage to H100 or H200 for speed. Scores archived earlier
(natcons, jobs 7751433, 7751687 and 7751688) show that this would have failed the design's own reproducibility gate
(per prompt, median absolute difference from the archive at most 0.05 nats, 95th percentile at most 0.5). Absolute
differences in nats, on the archived candidates that natcons rescored:

| GPU of the new score | Model | Candidates (aware, blind) | Median (aware, blind) | 95th percentile | Largest |
|---|---|---|---|---|---|
| L40S | Llama-3.1-8B | 310, 345 | below 1e-6, below 1e-6 | below 1e-6 | below 1e-6 |
| L40S | Mistral-7B | 310, 345 | below 1e-6, below 1e-6 | below 1e-6 | below 1e-6 |
| A40 | Llama-3.1-8B | 241, 280 | 0.125, 0.125 | 0.25 | 0.50 |
| A40 | Mistral-7B | 241, 280 | 0.125, 0.125 | 0.25 | 0.375 |
| H200 (smoke only) | Llama-3.1-8B | 5, 5 | 0.125, 0.125 | 0.25 | 0.25 |
| H200 (smoke only) | Mistral-7B | 5, 5 | 0.125, 0.125 | 0.22 | 0.25 |

The H200 rows rest on five candidates per prompt. A second comparison on H200, against the same candidates' later
L40S or A40 scores (18 per prompt and model), also has a median of 0.125 nats, but it mixes two GPU types. HCX runs on
L40S only. The gate is not changed.

**D3, names and scheduling.** New study name, output tree and tags (HCX); job names start with `PAS-`; partitions
`ice-gpu,coc-gpu`; `--nice=500`; time limit 5:00:00 per model; up to two resumes per model; Mistral-7B in a second job.

**Seal.** Scoring does not depend on the analysis. It may start before the analysis code is committed, on the condition
that nobody opens a score file until the analysis plan and code are committed; the output folder carries a file that
says so, and the job log prints counts and seconds only.
