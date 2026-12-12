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

## First chain: result

All three jobs completed on 2026-12-12. The smoke (7702741, L40S, 4 min 24 s) scored all four models. The gate wrote
pass = false with no eligible model: the scorer-agreement criterion was finer than bf16 noise (deviation W8LM-D1). The
main job (7702742) exited after 1 s without work. The analysis job (7702743) wrote a report covering competence only, kept
as `run1/analysis_62a8381/`, with the first gate kept as `run1/gate_62a8381.json`. The 4.0 GPU-h reservation was released;
actual use was about 0.08 GPU-h.

## Deviation W8LM-D1 chain (tag `research-W8LM-design-frozen-2026-12-12-r1`, af03940)

- 7702927: a dry run of the new gate, as an `srun` CPU job, on a copy of run1's smoke and prep outputs at 8a9750d: pass,
  run list qwen3-8b. The copy was deleted afterwards.
- 7702982 (W8LM-fp32diag, L40S, 3 min 22 s, commit 897e73c; 0.34 GPU-h reserved): Qwen3-8B's 48 agreement probes in
  fp32. Cached and whole-prompt scoring agree to at most 0.00024 nats. Output in `/storage/ice1/2/1/gmat3/research/W8LM/diag_D1/`.
- Tests at the r1 tag: 37 passed (an `srun` CPU job).
- Submitted by `bash code/pace/research/W8LM_resubmit_D1.sh` from `/storage/ice1/2/1/gmat3/research/W8LM`, after
  reserving 0.75 GPU-h. Before submitting, the script printed the SHA-256 of the reference hash list
  `run1/smoke_sha256_before_D1.txt`: 278dcd09a78479feee9ecf764c75e75bef67765c0d83fd1c55459f5f073da6e7.

| Job | What | Depends on | Limit | Result |
|---|---|---|---|---|
| 7703031 (W8LM-gate) | the gate on run1's outputs from 62a8381 (CPU) | none | 20 min | pass; run list qwen3-8b; outputs from 62a8381 accepted (only `wf/research/w8lm/gate.py` changed under `wf/`) |
| 7703032 (W8LM-main) | Qwen3-8B, one L40S, scoring budget 35 min | afterok 7703031 | 45 min | completed in 12 min 41 s; 1,000 primary pairs (10 blocks) and 500 raw pairs; scoring check passed |
| 7703033 (W8LM-ana) | `run1/analysis/` (CPU) | afterany both | 45 min | completed; smoke and prep files unchanged (`CONTENTS: unchanged`, `FILE LIST: unchanged`) |

Analysis outputs: `metrics.json` 47d868c8..., `report.md` 5fb53305... Results: [W8LM_results.md](W8LM_results.md).

## Inputs

Models (pinned snapshots in `/storage/ice1/2/1/gmat3/hfcache`): Qwen/Qwen3-8B b968826d, meta-llama/Llama-3.1-8B-Instruct
0e9e39f2, allenai/OLMo-2-1124-7B-Instruct 470b1fba, mistralai/Mistral-7B-Instruct-v0.3 c170c708. Probes: B's
`/storage/ice1/2/1/gmat3/research/B/probes/probes_LR9.jsonl` (the 1,200 LR9 `int` probes; B's probe file SHA-256
96bfef31...). Environment `/storage/ice1/2/1/gmat3/envs/serve2` (torch 2.14.1, transformers 5.23.0).

## Retry log

None.

## W8LMb (rules-free Qwen3-8B variant; tag `research-W8LMb-design-frozen-2026-12-12`, 3958202)

Design: [W8LMb_design.md](W8LMb_design.md); review: `review_W8LMb_2026-12-12.md`; results: [W8LMb_results.md](W8LMb_results.md).
Code is a separate checkout, `/storage/ice1/2/1/gmat3/research/W8LM/code_b`, at the tag; W8LM's `code` stays at r1. Tests at
3958202: 46 passed (`srun` CPU job). 0.5 GPU-h reserved before submission. Submitted with `bash code_b/pace/research/W8LMb_submit.sh`
into `run_b/`.

| Job | What | Depends on | Limit | Result |
|---|---|---|---|---|
| 7703350 (W8LMb-gpu) | prep, Qwen3-8B smoke with the rules-free prompt, gate, main (one L40S) | none | 30 min | 1 min 23 s; gate pass = false: Qwen not competent (settled AUC 0.742 < 0.75); the scorer-agreement check also failed (median 0.31 > 0.25, bf16 noise as in D1); main did no work |
| 7703351 (W8LMb-ana) | `run_b/analysis/` (CPU) | afterany 7703350 | 45 min | completed; outcome "not competent (failed: settled)"; checks: prompt hashes and oracle as expected |

Ledger: 0.47 of the 0.5 GPU-h released after the run.
