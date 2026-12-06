# Workstream C: run record

Design: `notes/research/C_ladder_design.md`, frozen at tag `research-C-design-frozen-2026-12-03` (commit 823948b). This file records what was submitted and what ran; it holds no interpretation.

## Before the freeze (no scores)

| Job | What | Outcome |
|---|---|---|
| 7526715 (CPU) | OLMo 2 prefetch into the shared cache, revisions to `olmo_revisions.json` | weights for the bases and finals only; SFT and DPO ship `.bin` files the prefetch pattern skipped (downloaded node-locally by each job instead) |
| login node | `scripts/research/C_build_items.py` | 742 items, sha256 `85b9528154e631e4475a3a010d178ef5f0f6bdccbe89aba131420757f0ef7d28` |
| login node | `C_TOKENIZER_TESTS=1 pytest tests/test_c_ladder.py` | 22 passed, 2 skipped (RLVR1 tokenizer not cached) |
| 7527413 (CPU) | `--check-only`, every checkpoint except the Tülu rungs, every phase and format | every check passes; token ids identical across all nine OLMo 2 checkpoints |
| 7528030 (CPU) | load OLMo-2-0425-1B-SFT (`.bin`) in the serve2 stack | loads in bf16 with no missing, unexpected or mismatched weights |
| 7527943, 7527944 | GPU smoke (5 items) | cancelled before start (the CPU checks above covered what they were for) |

## The chain (submitted 2026-12-03 from commit 823948b, `pace/C_submit.sh`)

| Step | Jobs |
|---|---|
| Gate phase, L40S | olmo1b-base 7528081, olmo1b-sft 7528082, olmo1b-dpo 7528083, olmo1b-rlvr1 7528084, olmo1b-instruct 7528085, olmo7b-base 7528086, olmo7b-sft 7528087, olmo7b-dpo 7528088, olmo7b-instruct 7528089, llama-base 7528090 |
| Gate phase, Tülu rungs (after llama-base; no work unless the base passes a format) | tulu-sft 7528091, tulu-dpo 7528092, tulu-rl 7528093 |
| Lineage gate files (CPU, after every gate job) | 7528094 |
| Gate-phase metrics (CPU) | 7528095 |
| Full phase (L40S) / floor phase (A40), after 7528094 | olmo1b-base 7528096/7528097, olmo1b-sft 7528098/7528099, olmo1b-dpo 7528100/7528101, olmo1b-rlvr1 7528102/7528103, olmo1b-instruct 7528104/7528106, olmo7b-base 7528108/7528109, olmo7b-sft 7528110/7528111, olmo7b-dpo 7528112/7528113, olmo7b-instruct 7528114/7528115, llama-base 7528116/7528117, tulu-sft 7528118/7528119, tulu-dpo 7528120/7528121, tulu-rl 7528122/7528123 |
| Ladder metrics (CPU, after every full and floor job) | 7528124 |

All dependencies are `afterany`; each downstream job reads the gate files itself.

## Outputs

`/storage/ice1/2/1/gmat3/research/C/`: `inputs/` (items), `runs/{gate,full,floor}/<ckpt>__<fmt>/` (scores.jsonl, run_meta.json, gate.json), `gates/` (lineage files, summary), `metrics/` (`C_gates_metrics.json`, `C_ladder_metrics.json`), job logs in `code/logs/`.

## Packed resubmission (deviation C-D1, 2026-12-04): the job ids in force

The 42 jobs listed above were cancelled while all were still pending (ICE's 50-job cap is shared by five workstreams)
and the same chain was resubmitted, packed into 10 jobs, from commit e91e1cc:

| Job | What |
|---|---|
| 7528639 | gate: OLMo 1B (5 rungs), Llama-3.1-8B base, Tülu (3 rungs; exit unless the base passes a format) |
| 7528640 | gate: OLMo 7B (4 rungs) |
| 7528641 | CPU: lineage gate files and gate metrics (afterany both gate jobs) |
| 7528642, 7528643, 7528644 | full scoring, L40S: 1B, 7B, Llama/Tülu (afterany 7528641; each checkpoint checks its gate file) |
| 7528645, 7528646, 7528647 | floor rescoring, A40: same groups |
| 7528648 | CPU: ladder metrics (afterany all full and floor jobs) |

Outcome:

- The two gate jobs ran: 7528639 took 10 min 26 s on an L40S and 7528640 took 17 min 05 s on an L40S.
- The aggregate job 7528641 then found that every checkpoint fails the frozen gate in both formats. The full-score and first-token values are in deviation C-D2 (design note, section 13).
- The full jobs 7528642, 7528643 and 7528644 and the floor job 7528645 therefore exited without work after 31 s, 33 s, 23 s and 2 min 11 s.
- The floor jobs 7528646 and 7528647 and the metrics job 7528648 were still pending when C-D2 superseded them, and were cancelled.

## Deviation C-D2 (2026-12-04): gate on the full two-candidate score; tag `research-C-D2-2026-12-04`

Commit 55815ee. The original `gates/` and every gate run are unchanged; the new lineage files go to `gates_D2/`.

**C-D2 gate outcome per checkpoint and format.** These are recomputed from the stored neutral-task scores, with no rescoring. The Tülu rows come from the Tülu gate job.

| Checkpoint | tx | txs |
|---|---|---|
| OLMo 1B base, SFT, DPO, RLVR1, Instruct | fail (full-score AUC 0.646–0.655) | fail (0.642–0.665) |
| OLMo 7B base | pass (0.728) | pass (0.777) |
| OLMo 7B SFT | pass (0.792) | pass (0.836) |
| OLMo 7B DPO | pass (0.781) | pass (0.850) |
| OLMo 7B Instruct | pass (0.773) | pass (0.846) |
| Llama-3.1-8B base | pass (0.725) | pass (0.758) |
| Tülu SFT, DPO, RL | gated by job 7550659 | gated by job 7550659 |

Under the frozen gate every one of these is "not interpretable".

**Chain** (`pace/C_submit_D2.sh`). Dependencies are `afterany`, and each job checks `gates_D2/` (its rule and its commit) at start.

| Job | What |
|---|---|
| 7550659 | gate, Tülu SFT/DPO/RL, on an L40S; each rung exits unless the Llama base passes C-D2 in a format |
| 7550660 | CPU: writes `gates_D2/` and the gate-phase metrics; runs after 7550659 |
| 7550661 | full phase, OLMo 7B ×4, on an L40S; runs after 7550660 |
| 7550662 | full phase, Llama base + Tülu ×3, on an L40S; runs after 7550660 |
| 7550663 | floor phase, OLMo 7B ×4, on an A40; runs after 7550660 |
| 7550664 | floor phase, Llama base + Tülu ×3, on an A40; runs after 7550660 |
| 7550665 | CPU: ladder metrics under C-D2 (`metrics/C_ladder_metrics_D2.json`); runs after 7550661–7550664 |

OLMo 1B has no full or floor job, since it fails under C-D2 as well.

## GPU time (sacct)

**Used before C-D2:** 0.52 GPU-h in total.

| Job | Elapsed |
|---|---|
| 7528639 | 626 s |
| 7528640 | 1,025 s |
| 7528642, 7528643, 7528644 (no work) | 31 s, 33 s, 23 s |
| 7528645 (no work) | 131 s |

**Projected for the C-D2 chain:** about 5.3 GPU-h, from the gate phase's measured rate of about 0.06 s per sequence on an L40S, with the A40 taken as 1.5 times slower, plus loading time and node-local downloads.

| Part | GPU-h |
|---|---|
| Tülu gate | 0.4 |
| Full phase, OLMo 7B | 1.4 |
| Full phase, Llama/Tülu | 1.5 |
| Floor phase, both groups | 2.0 |

Workstream C total: about 5.8 GPU-h, against its 15 GPU-h ceiling.

## Results

Full phase 7550661 (OLMo 7B) and 7550662 (Llama/Tülu), floor phase 7550663 and 7550664, analysis 7550665: all completed. Results: [C_results.md](C_results.md).
