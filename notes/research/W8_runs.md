# W8: run record

Design: [W8_planner_design.md](W8_planner_design.md), frozen at tag `research-W8-design-frozen-2026-12-11` (commit 092bdd0).
Four reviews (two independent, two confirming) are in `review_W8_*_2026-12-11.md`. Before the freeze, no trained model's
prediction had been used in the planner, and no stored probe score had been read for this study.

## Jobs (ICE, account coc, QOS coc-ice, nice 600), submitted 2026-12-11

Submitted by `RUN_DIR=/storage/ice1/2/1/gmat3/research/W8/run1 bash code/pace/research/W8_submit_chain.sh` from
`/storage/ice1/2/1/gmat3/research/W8`, with `code` a clean checkout at the frozen tag. All outputs go to `run1/`.

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7689405 (W8-sim) | simulation: exact and planted predictors, reference episode sets (CPU) | none | 2 h |
| 7689406 (W8-off) | B's stored probe scores: placement and forecast (CPU) | none | 1 h |
| 7689407 (W8-smoke) | tests, then a small closed loop of P and PR seed 0 (CPU) | none | 2 h |
| 7689408 (W8-gate) | writes `run1/gate.json` (CPU) | afterany 7689405, 7689407 | 20 min |
| 7689409 (W8-lm) | closed loop of B's 15 models, 30 runs in `pace/research/W8_runlist.txt` (one GPU) | afterok 7689408, and `gate.json` passing at the frozen commit | 50 min |
| 7689410 (W8-ana) | `run1/analysis/`: metrics, report, checksums (CPU) | afterany all | 30 min |

GPU: one job, 0.84 GPU-h reserved in the shared ledger (cap 1). If the gate fails, 7689409 exits without using the GPU
(or never starts) and the reservation is to be released.

## Pre-freeze jobs (CPU; exact and planted predictors or the untrained base model only)

- 7688085 and 7688183: design simulations on earlier versions, superseded.
- 7688591: the scorer against one-sequence-at-a-time scoring on the untrained base model (agreement to 0.0001 nats).
- 7688592: the simulation quoted in the design note, section 6 (commit 0da3dc6).
- 7689220: the test suite at the revised code (39 passed, with torch).

## Inputs

B's 15 adapters (P, PR, Q, S, R; seeds 0 to 2; LR9; OLMo 2 1B base), restored by the coordinator to B's folder. Their
SHA-256 sums are in `pace/research/W8_adapter_sha256.txt`, taken from the archive's list, and checked by the gate and again
before every load. Base model `allenai/OLMo-2-0425-1B`, revision a1847dff. Environment
`/storage/ice1/2/1/gmat3/envs/train` (torch 2.14.1, transformers 5.23.0, peft 0.22.0).
