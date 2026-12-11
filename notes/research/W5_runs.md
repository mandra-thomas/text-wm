# W5: run record

Design: [W5_crosspolicy_design.md](W5_crosspolicy_design.md), frozen at tag `research-W5-design-frozen-2026-12-11` (commit 6b7b2c4).
Exploratory. No score existed when the chain was submitted.

## Inputs on ICE (`/storage/ice1/2/1/gmat3/research/W5/probes/`)

| File | SHA-256 |
|---|---|
| w5_probes_LR9.jsonl (3,300 queries) | 5ac4d80ab77f0f51479d104fd3f16fdb7d6fdafc9c30f21659b5a5d68f7bcdd7 |
| check_probes.jsonl (32) | 23da6a46d093a6154ee2f7f1f616e3260d5bb20d21eb8ce0b14e698386b2eceb |
| check_expected.jsonl (B's stored scores on them, 27 runs) | 6ecf182f3a521b6e7a9e81566a4492c4affb85012a75c44204119d1e9a224947 |
| B_adapters_ICE_sha256_2026-12-11.txt | 0c0d9429510295581ca7b8e10495aaa93773da9d7ff3f69dd7b1a617c5f79996 |

Base model: `allenai/OLMo-2-0425-1B`, revision a1847dff35000b4271fa70afc5db10fd29fedbdf. B's 27 LR9 adapters were restored by the
coordinator under `research/B/runs/` and verified by SHA-256.

## Jobs, submitted 2026-12-11 with `bash pace/research/W5_submit_chain.sh` from the checkout at the tag

| Job | What | Limit | Depends on |
|---|---|---|---|
| 7689221 | CPU tests on ICE at 6b365f0 (14 passed, 56 s) | 20 min | none |
| 7689340 | smoke and `gate.json` (GPU) | 13 min | none |
| 7689341 | rescore 27 B models (GPU) | 38 min | afterok 7689340, and the gate |
| 7689342 | train and score H4 seeds 0 to 2, M25 seed 0 (GPU) | 38 min | afterok 7689340, and the gate |
| 7689343 | train and score S5 seeds 0 to 2 (GPU) | 30 min | afterok 7689340, and the gate |
| 7689344 | analysis and automatic report (CPU) | 60 min | afterany 7689341, 7689342, 7689343, and the gate |

GPU limits total 119 minutes; 1.99 GPU-h reserved in the shared ledger. The cap leaves no room for a resubmission.

## Reading the outcome

- Report: `W5/analysis/W5_report.md`, with `W5_metrics.json` and `SHA256SUMS`.
- If `gate/gate.json` says `"pass": false`, the later jobs exit without work by design and the reservation should be released. The gate is not to be bypassed.
- If the smoke crashes, the later GPU jobs are cancelled by Slurm and the analysis exits without work.
- Archive: `W5/{analysis,rescore,train,smoke,gate,logs,probes}`. The seven new adapters (`train/*/seed*/adapter_final`, about 93 MB each) exist nowhere else.
