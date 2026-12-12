# W8LM: run record

Design: [W8LM_design.md](W8LM_design.md), frozen at tag `research-W8LM-design-frozen-2026-12-12` (commit 62a8381). Review (method and code, one independent
reviewer) and its confirming review: `review_W8LM_method_code_2026-12-12.md`, `review_W8LM_confirm_2026-12-12.md`.
Before the freeze no language-model score in this house existed; the only runs were CPU tests and tokenizer-only checks.

## Pre-freeze jobs (CPU only; no model weights loaded)

- 7702433: the test suite at 1aa6cc6 (28 passed: CPU tests, the cached scorer against whole-prompt scoring on tiny random
  Llama, Qwen3, Mistral and OLMo 2 models, and the four real chat templates).
- 7702449: tokenizer-only measurement at 1aa6cc6: prompts 429 to 461 tokens, shared prefix 335 to 357; "Yes" and "No"
  are single template tokens on all four models and equal the words tokenized alone.
- 7702660: the test suite at 9c6c6a1 (33 passed).
- 7702733: the test suite at the frozen commit 62a8381 (35 passed).

## Chain

Submitted 2026-12-12 from `/storage/ice1/2/1/gmat3/research/W8LM` by
`RUN_DIR=/storage/ice1/2/1/gmat3/research/W8LM/run1 bash code/pace/research/W8LM_submit_chain.sh`, with `code` a clean
checkout at 62a8381. Account coc, QOS coc-ice, nice 300. All outputs go to `run1/`.

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7702741 (W8LM-smoke) | CPU preparation; smoke of the four models (smoke budget 45 min); `run1/gate.json` (one GPU: L40S, A40, A100, H100 or H200) | none | 1 h |
| 7702742 (W8LM-main) | closed loop of the gate's run list, primary then raw (one GPU; scoring budget 170 min); checks `gate.json` itself | afterok 7702741 | 3 h |
| 7702743 (W8LM-ana) | `run1/analysis/`: metrics, report, checksums (CPU) | afterany 7702741, 7702742 | 45 min |

**Ledger.** 4.0 GPU-h reserved for W8LM on 2026-12-12 (cap 5), jobs "pending" at the time of reservation: these three.
If the gate fails, 7702742 exits without work; its 3.0 GPU-h are then to be released.

**Retry rule.** At most one resubmission in total, for an infrastructure failure only: main with `-t 1:00:00` and
`BUDGET_MIN=50`, or smoke with `-t 1:00:00` (`SMOKE_MIN=45`), into `run1/` (finished units are skipped), each with the
same dependency pattern as the submit script. A gate failure is never retried. Logged below.

## Inputs

Models (pinned snapshots in `/storage/ice1/2/1/gmat3/hfcache`): Qwen/Qwen3-8B b968826d, meta-llama/Llama-3.1-8B-Instruct
0e9e39f2, allenai/OLMo-2-1124-7B-Instruct 470b1fba, mistralai/Mistral-7B-Instruct-v0.3 c170c708. Probes: B's
`/storage/ice1/2/1/gmat3/research/B/probes/probes_LR9.jsonl` (the 1,200 LR9 `int` probes; B's probe file SHA-256
96bfef31...). Environment `/storage/ice1/2/1/gmat3/envs/serve2` (torch 2.14.1, transformers 5.23.0).

## Retry log

None.
