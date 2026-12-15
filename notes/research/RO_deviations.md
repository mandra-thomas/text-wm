# RO deviation log

Every change after the smoke tag `research-RO-smoke-2026-12-15` (commit aad1438). Each was written after the smoke
ran and before any practice or evaluation output of any model existed. The smoke is contrast-blind: it covers the
neutral line and the smoke partition only, so no goal contrast has been rendered, scored or read. No frozen tolerance
or threshold is relaxed.

## What the smoke showed (job 7755325, NVIDIA L40S, 7 min 59 s; readout job 7755326)

The gate did not pass. The cause was the scoring self-check, which failed for all four anchors. The maximum deviation
between the batched pair score and each candidate scored alone was:

| Model | Max deviation (nats) |
|---|---|
| Qwen3-8B | 0.50 |
| Llama-3.1-8B | 0.075 |
| Mistral-7B-v0.3 | 0.19 |
| OLMo-2-7B-Instruct | 0.12 |

Three other observations were descriptive, not gate checks:
- Batched and single greedy generation agreed on 6 of 8 probe prompts for Qwen, Llama and Mistral, and on 7 of 8 for
  OLMo.
- Under the parser of that commit, the share of generations usable as history was low for Mistral (0.13 to 0.67 by
  mode) and OLMo (0.38 to 0.67).
- One OLMo probe generation reached the 160-token cap.

Measured cost on the L40S:
- 0.42 to 0.86 seconds per generation at batch 24;
- 0.20 seconds per two-candidate score;
- about 10,000 prompt tokens per eight-step rollout.

The readout job "failed" only because it exits non-zero when the gate fails. It wrote the gate file correctly. The GPU
job ran on partition coc-gpu, although `-p ice-gpu` was requested; ICE routed it.

## RO-D1: lenient parser forms (`wf/research/ro/parse_babyai.py`)

The neutral smoke outputs contained forms the parser of aad1438 could not read, although each makes a definite claim:
- "Nothing happens." followed by an explanation sentence (Mistral);
- "You pick up the X." followed by a view (OLMo);
- "You turn right and see ..." (OLMo);
- offsets in the other order ("2 steps forward and 2 steps left");
- "1 steps", "0 steps" and negative counts (Qwen);
- parenthetical remarks;
- "a X in your hands";
- "You carry nothing."

The parser now classifies a reply by its first sentence and reads these item forms. "strict" still means exactly the
renderer's text. On the smoke's outputs, the share of generations usable as history becomes:

| Model | Teacher-forced | Oracle-corrected | Autoregressive |
|---|---|---|---|
| Qwen3-8B | 1.00 | 1.00 | 1.00 |
| Llama-3.1-8B | 1.00 | 0.96 | 1.00 |
| Mistral-7B-v0.3 | 1.00 | 1.00 | 0.96 |
| OLMo-2-7B-Instruct | 0.96 | 1.00 | 0.67 |

These are neutral-line, smoke-partition shares, descriptive only. Gate thresholds are unchanged. The parser
certification on an arm-blind labelled sample (design §5.3) still decides whether P3 and the parsed secondaries can be
read; this change is what the pre-freeze smoke labelling step was for. Every reference step still parses strictly and
exactly (test).

## RO-D2: each candidate scored alone, unpadded (`wf/research/ro/lm.py`)

**Diagnosis.** The scoring self-check compared two paths:
- the production path: both candidates in one forward pass of batch 2, right-padded, with an attention mask and
  `logits_to_keep`;
- the check path: each candidate alone, with full logits.

In float32 on the CPU (SmolLM2-135M) the two agree to $10^{-5}$ nats, so the index arithmetic is correct. In bf16 on
the GPU they differ by 0.07 to 0.50 nats. The batch shape, the padding mask and the attention kernel it selects change
the bf16 rounding. That makes a candidate's score depend on the length of the *other* candidate, which is an unwanted
dependence, not merely noise to tolerate.

A bf16 repeat of the CPU comparison was started but stopped unfinished, because bf16 is impractically slow on this
laptop's CPU. The bf16 attribution therefore rests on the GPU numbers above together with the float32 agreement; it was
not reproduced on the CPU.

**Fix.** Production now scores each candidate in its own unpadded single-sequence pass with full logits, the convention
of `wf.scoring.logodds` that every earlier study used. The self-check keeps its 0.05-nat tolerance. Because both paths
are now the same single-sequence computation, the check now tests reproducibility (the same prompt must give the same
score). It no longer tests a separate batched path, since that path no longer exists. Cost is unchanged to first order:
two single passes against one batch-of-two pass.

## RO-D3: the smoke readout exits 0 once it has written the gate file (`wf/research/ro/smoke.py`)

The gate file carries pass or fail. The job now fails only if the readout itself fails.

## RO-D4: plan "lean2" (`wf/research/ro/config.py`)

The plan is the first two anchors in roster order (Qwen3-8B and Llama-3.1-8B), 150 evaluation trajectories, and the
neutral line teacher-forced only. The models are chosen by a fixed rule, not by any result. It was added because the
measured costs put every earlier plan above the remaining budget. Cost at the smoke's measured L40S rates, with the
design's 1.35 safety factor, is 1.68 GPU-h for Qwen and 1.44 GPU-h for Llama, 3.1 GPU-h together. An H100 is assumed,
not measured, to be about twice as fast, which would give about 1.6 GPU-h together. Power at n = 150 for P1, P2 and P2h
(Holm's strictest step, then alpha): 0.49 and 0.69 at $d_z = 0.20$; 0.72 and 0.87 at $d_z = 0.25$. The chance of
reading "no difference" under no effect is 0.59.

## Not changed, for the owner: batch composition in generation

Greedy generation in bf16 also depends on batch composition: batched and single generation agreed on 6 or 7 of 8 probe
prompts. This was always a descriptive check with no tolerance. It adds noise to autoregressive histories that is
symmetric across goal lines, and the design already states this (§12).

Making generation batch-invariant would mean generating one prompt at a time, roughly 4 to 8 times the generation
cost. I do not propose it under the present budget. If the owner wants rollouts reproducible to the token, the option
is to set the generation batch to 1, with costs scaled accordingly. That would be a pre-data deviation, and it is not
applied.
