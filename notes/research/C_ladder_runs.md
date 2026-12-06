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

Gate numbers: not yet available (all jobs pending at the time of writing).
