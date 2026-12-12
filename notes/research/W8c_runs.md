# W8c: run record

Design: [W8c_design.md](W8c_design.md), frozen at tag `FREEZE_TAG` (commit FREEZE_COMMIT). Two independent pre-freeze
reviews (`review_W8c_method_2026-12-12.md`, `review_W8c_implementation_2026-12-12.md`) and one confirming review
(`review_W8c_confirm_2026-12-12.md`) are saved verbatim. The symbolic job's node feature `cpu-amd` selects only the four AMD EPYC 7513 nodes (`sinfo`, 2026-12-12). Before the freeze, no trained model's prediction had been used by
either planner.

## Pre-freeze jobs (no trained model drives a planner)

| Job | What | Result |
|---|---|---|
| 7703994 (GPU, H100, 2 min 28 s) | the language-model predictor's throughput on the untrained base model, value-of-information planner, 60 episodes per role; B2's bf16 adapters P and PR seed 3 rescoring 300 B2 probes | about 1,440 sequences per second; 234 queries per episode; median difference from B2's stored scores 0, maximum 0.09 nats |
| 7703995 (CPU, Intel Xeon 6972P) | DR's rp1 seed 0 retrained with save_model true | not reproduced (median difference 0.25 nats, correlation 0.95) |
| 7704011 (CPU, AMD EPYC 7513, DR's node type) | DR's rp1 seed 0 and rm1 seed 7 retrained | reproduced exactly (maximum difference 0.0) |
| 7704029 | design simulation | out of memory (exact-posterior cache); superseded |
| 7704036 | design simulation (exact, perfect-learner and planted predictors) and B2 references; tests | section 8 of the design; 20 tests passed |
| 7704202 | partial-learner cells; tests | failed on a history impossible in the world (fixed before the freeze); 25 tests passed |
| 7704227 | partial-learner cells, after the fix | section 8 of the design |
| 7704228 | symbolic-loop dry run | cancelled (model list written wrongly) |
| 7704229 | symbolic-loop dry run on the two retrained DR models, 40 episodes, every unit and hybrid: errors and timing only, outputs deleted unread | no error; 5.2 s per model, about 1 GB of memory per worker: about 130 s per model at 1,000 episodes, about 25 minutes for 270 models on 24 cores |

The GPU reservation for 7703994 was 0.34 GPU-hours (ledger, W8c).

## Frozen chain

FILLED AT SUBMISSION
