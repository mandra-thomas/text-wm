# W8c: run record

Design: [W8c_design.md](W8c_design.md), frozen at tag `research-W8c-design-frozen-2026-12-12` (commit 24a8909). Two independent pre-freeze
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

Before the freeze, the final code passed 50 tests on ICE with torch (job 7704417).

## Frozen chain (ICE, account coc, QOS coc-ice, nice 300), submitted 2026-12-12

Submitted by `RUN_DIR=/storage/ice1/2/1/gmat3/research/W8c/run1 bash code/pace/research/W8c_submit_chain.sh` from
`/storage/ice1/2/1/gmat3/research/W8c`, with `code` a clean clone (from a git bundle) at the freeze tag. All outputs go to
`run1/`.

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7704427 (W8c-prep) | tests; B2 references; OLMo CPU smoke (P then PR seed 3, both configurations, adapter swap, hybrids); `run1/gate.json` (CPU, 24 cores) | none | 1 h 30 min |
| 7704428 (W8c-lm) | B2's 24 LR9 adapters (`pace/research/W8c_runlist.txt`, interleaved by seed), both planners, P's decomposition hybrids, then the analysis (one H100 or H200) | afterok 7704427, and `gate.json` passing at the frozen commit; deadline Dec 16 17:00 | 5 h (no new unit after 4 h 25 min) |
| 7704429 (W8c-sym) | DR's 150 runs retrained on DR's node type, DR references, 270 symbolic models' loops and hybrids, the analysis; then W6 references, the design simulation, the analysis again (CPU, 24 cores, `cpu-amd`) | afterok 7704427; deadline Dec 16 22:00 | 10 h |

**GPU:** one job, **5.0 GPU-hours reserved** in the shared ledger at submission (W8c total 5.34 of the cap of 6, including
the 0.34 of the pre-freeze check). If the gate fails, 7704428 exits without using the GPU (or never starts) and its
reservation is to be released. The GPU job is not retried automatically (design section 10).

**Analysis and report:** both 7704428 and 7704429 end with `wf.research.w8c.analysis`; each writes `run1/analysis_<job>/`
and replaces the files of `run1/analysis/` atomically, so the last to finish holds every part. `MODE=analysis` of
`W8c_cpu.sbatch` reruns it by hand if needed.

**Scratch:** expected under 1.5 GB in `research/W8c` (the dev folder holds the pre-freeze outputs, under 0.2 GB).

**Outcome of the first chain (2026-12-12).** 7704427 passed its tests (50) and wrote the B2 references, then hit its
1 h 30 min limit at 11:41 during the OLMo CPU smoke (TIMEOUT); 7704428 and 7704429 were cancelled by dependency before
starting. No GPU time was used and no planner outcome was read. Deviation W8c-D1 ([W8c_deviations.md](W8c_deviations.md))
moves the smoke and the gate to the start of the GPU job.

## Resubmission (the one allowed infrastructure retry), 2026-12-12

At `research-W8c-design-frozen-2026-12-12-r1` (commit 5acfd27), with
`RESUME=1 RUN_DIR=/storage/ice1/2/1/gmat3/research/W8c/run1 bash code/pace/research/W8c_submit_chain.sh`:

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7705319 (W8c-prep) | tests; B2 references (finished units reused) | none | 45 min |
| 7705320 (W8c-lm) | OLMo smoke and gate on the GPU, then, if `gate.json` passes, the 24 adapters, then the analysis | afterok 7705319; deadline Dec 16 17:00 | 5 h (no new unit after 4 h 25 min) |
| 7705321 (W8c-sym) | as before | afterok 7705319; deadline Dec 16 22:00; `cpu-amd` | 10 h |

The ledger reservation of 5.0 GPU-hours made at the first submission is kept for 7705320 (the first GPU job never
started). No further automatic retry.

## Not done (design section 11)

B7Bt's 7B models (no adapters kept); B2's PRm, S and Q (no adapters); a DR2 bridge (DR2's adapters may exist from late
Dec 12; the paired configuration for its 40 coupling-arm adapters would need about 4.7 GPU-hours against 0.66 left in the
cap: deferred, code ready); the value-of-information planner on W8's configuration for the symbolic models (about 13
CPU-hours of exact references; deferred).

## Outcome of the resubmitted chain (2026-12-12)

| Job | State | Elapsed | Node |
|---|---|---|---|
| 7705319 (W8c-prep) | COMPLETED | 2 min 3 s | CPU |
| 7705320 (W8c-lm) | COMPLETED | 3 h 36 min 23 s | one H200 |
| 7705321 (W8c-sym) | COMPLETED | 1 h 35 min 49 s | CPU, AMD EPYC 7513 |

The gate passed. All 72 OLMo units, 450 DR units and 360 W6 units finished; no unit was missing and the report lists no
problem. The final `run1/analysis/` was written by 7705320 at 15:29 (it finished after 7705321) and is copied unchanged
into [W8c_analysis/](W8c_analysis/). GPU use recorded in the ledger: 3.65 GPU-hours (including the pre-freeze check).
Scratch: 1.1 GB. Results: [W8c_results.md](W8c_results.md).
