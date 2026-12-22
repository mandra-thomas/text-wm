# EXP3 smoke record (runbook Section 3, design Section 6)

Date: 2026-12-22 (cluster clock 21-22 Dec EST). Run name: `main`. Execution tag: `research-EXP3-params-2026-12-22`
(commit 9f542e9; design freeze tag `research-EXP3-design-frozen-2026-12-22`). Addendum sha256 recorded by every job:
`1af918c4206ceb7fa4dbb28dd0e8f00dd39720a7a668e17363203073b9ae817e`.

The files here are the scorer's `smoke_<model>.json`, copied unchanged (sha256 checked against the cluster copies).
They hold counts, timing, gate booleans and violation gaps only. Nothing from `sealed/`, `smoke_gen_*.jsonl`,
`smoke_scores_*.jsonl` or any score summary was read or added; the score rows were only checked for finiteness
(40 rows per model, 560 numeric fields each, none non-finite).

| Model | Job | Card, node | G0 booleans | Consistency violations | Head check max / median (8 prompts) | s per query | s per reply |
|---|---|---|---|---|---|---|---|
| qwen3.5-9b | 7872486 | L40S, atl1-1-03-004-23-0 | all six true | none | 0.123 / 0.028 | 0.1359 | 0.7845 |
| qwen3-8b | 7872487 | L40S, atl1-1-03-004-25-0 | all six true | none | 0.223 / 0.049 | 0.0880 | 0.5455 |
| mistral-7b-v0.3 | 7872490 | L40S, atl1-1-03-004-25-0 | all six true | none | 0.069 / 0.034 | 0.0811 | 0.5573 |
| gemma4-31b-it | 7872491 | H200, atl1-1-03-018-2-0 | all six true | none | 0.086 / 0.048 | 0.2966 | 1.3943 |

The six G0 booleans are leakage, tokens, head, gen_consistency, tokens_whole_word and tail_consistent. Each smoke
scored 20 states, 40 queries and 100 replies (20 generation candidates). No near-tie (bf16) entries arose, because no
model had a consistency violation. All three jobs ran on the addendum's GPU type (L40S).

Reading: every included model passed G0; none is stopped. Pace, against the Section 3 counts (45,910 queries and
1,500 replies per model, Stage 1 and Stage 2 together), gives about 2.1 GPU-hours for qwen3.5-9b, 1.4 for qwen3-8b and
1.3 for mistral-7b-v0.3 including loading; times 1.3 this is about 6.1 GPU-hours for the three, inside `BUDGET_GPUH` = 18
with room for gemma4-31b-it.

gemma4-31b-it (H200, smoke job 7872491, added 2026-12-22 before its Stage 1): all six G0 booleans true, no
consistency violations, 20 states, 40 queries, 100 replies (20 generation candidates), model load 67.7 s; score rows
finite (40 rows, 560 numeric fields, none non-finite). Pace on the Section 3 counts gives about 4.7 GPU-hours including
loading, times 1.3 about 6.1; the four models together about 12.2 GPU-hours, inside `BUDGET_GPUH` = 18.

## Departure noted with the pre-freeze checks

The implementation report's check "one-pass equivalence with the study models" is covered by the G0 part of each
model's smoke run (the `gen_consistency` and `head` checks): a G0 failure stops the model before any Stage 1 score.
This reading is recorded in `EXP3_prefreeze_cluster_checks.md`; the design's test 5 (one-pass equivalence on the
small cached model) ran separately and passed before the freeze.

## Procedural deviation, 2026-12-22

Full runs (Stage 1) are submitted per model as each model's smoke passed, instead of after all four smoke runs; owner
decision of 22 Dec. No change to design, gates or analysis. gemma4-31b-it runs separately when its smoke passes, and
its smoke record is committed here before its Stage 1.
