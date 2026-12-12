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

## Status, 2026-12-11 06:50 EST

**Gate: passed** (`run1/gate.json`, all six criteria). Simulation (4 min 44 s), stored scores (24 s), smoke (3 min 18 s) and
gate (20 s) completed at the frozen commit. Rescored probes agreed with B's stored scores to a median of 0.013 nats (P)
and 0.011 (PR). Availability 89% to 90% of episodes; consequence 25% to 26%. The GPU job 7689409 is released and pending
on priority; **the three primary tests have no data yet.**

## Stored scores placed on the curves (exploratory; no reading of difference)

From the frozen analysis run on the CPU outputs alone (job 7689552, `run1/analysis_provisional_no_gpu/`, `metrics.json`
SHA-256 `cb38aa7c...`). LR9 probes with 3 to 5 steps of history; per seed (0, 1, 2).

| Arm | Mean success probability on settled-failing takes | Same, without the task line | Curve cost of the settled excess, points | Forecast cost, points (shared to independent errors) |
|---|---|---|---|---|
| P | 0.31, 0.19, 0.17 | 0.05, 0.02, 0.03 | 10.1, 3.6, 0.8 | 4.6 to 11.0; 4.1 to 9.5; 4.0 to 9.5 |
| R | 0.23, 0.19, 0.18 | 0.22, 0.18, 0.18 | 6.7, 4.8, 3.7 | 3.2 to 18.5; 1.6 to 9.5; 1.4 to 8.0 |
| Q | 0.08, 0.10, 0.08 | 0.05, 0.08, 0.06 | 2.3, 2.8, 2.1 | 10.0 to 11.6; 3.1 to 6.7; 3.7 to 6.4 |
| PR | 0.06, 0.03, 0.02 | 0.05, 0.02, 0.01 | 1.4, −0.1, −0.1 | 2.6 to 6.4; 0.5 to 2.0; 1.4 to 3.6 |
| S | 0.01, 0.03, 0.02 | 0.01, 0.02, 0.01 | −0.1, 0.1, −0.1 | 0.1 to 1.7; 0.0 to 0.8; 0.1 to 2.2 |

P asked without the task line has a forecast of 0.4 to 4.0 points. Two cautions.

- The two methods disagree about the route. The curve attributes P's cost to repeated settled-failing takes; the
  forecast, which keeps the spread of P's errors, has almost none (0.00 to 0.09 per episode) and gets its cost from committing too soon.
- Q's forecast overlaps P's, so the corrected arm is not forecast to plan clearly better, despite its lower mean excess.

Whether either method predicts measured costs is what the closed loop tests.

## Correction, 2026-12-11: how many more failed retries PR was trained on than P

The frozen design note (section 5.3) quotes 2 failed retries of the named object in P against 65 in PR, from a reviewer's
count of 4,000 episodes; the review and W8's first report turned that into "about 30 times". **That ratio is too high. At LR9, the
generator W8 uses, it is about 12 times** (10 to 14 by seed). Recounted over all 20,000 training episodes per seed, from B's own
random streams (`scripts/research/W8_retry_count.py`, ICE CPU job 7689640):

| Generator | P, seeds 0, 1, 2 | PR, seeds 0, 1, 2 | Ratio of means |
|---|---|---|---|
| LR9 | 26, 30, 38 | 372, 415, 377 | 12.4 |
| LR1 (not used by W8) | 49, 52, 70 | 272, 279, 273 | 4.8 |

- **Why the first count was off: sampling.** It rested on two events, in the first 4,000 episodes of seed 0. Other blocks
  of 4,000 in the three LR9 seeds contain 2 to 12. The reviewer's own replay draw is not the cause: a different draw
  changes PR's totals by 4% at most.
- **Which count is which.** The definition is the same as Workstream B2's: a take of the object the task names, from a box where that take
  already failed, not counted once the object is carried. B2's addendum gives the same means for B's seeds 0 to 2 (31
  and 388 at LR9, 57 and 275 at LR1). Its "5 to 14 times" covers both generators: about 5 at LR1, 12 to 14 at LR9, where its
  design note's 28 and 396 come from its new seeds.
- **What changes.** Nothing in the design. PR still saw far more failed retries than P, in every seed, while Q is trained on
  P's own episodes, so T2 keeps Q.

## Completion, 2026-12-11

GPU job 7689409 completed: one H200, 12 min 41 s (about 0.21 GPU-h; 0.84 reserved), all 30 runs done, every scoring check passed.
Analysis 7689410 completed. The automatic report, metrics and checksums are copied to `W8_analysis_run1/` (checksums
verified). Results: [W8_results.md](W8_results.md).

## W8b (post hoc), submitted 2026-12-12

Design: [W8b_design.md](W8b_design.md), frozen at `research-W8b-design-frozen-2026-12-12` (67946a8; see the correction below), after one independent
review (`review_W8b_2026-12-12.md`). ICE `code` is checked out at that tag. Submitted with
`RUN_DIR=/storage/ice1/2/1/gmat3/research/W8/run_w8b bash code/pace/research/W8b_submit_chain.sh`.

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7702430 (W8b-prep) | tests, fresh reference sets and controls, CPU smoke with divergence pass, W8's gate (CPU) | none | 1 h 30 min |
| 7702431 (W8b-lm) | 30 closed-loop runs and the divergence pass (one H100 or H200) | afterok 7702430, and `gate.json` passing at the commit | 35 min |
| 7702432 (W8b-ana) | `run_w8b/analysis/` (CPU) | afterany both | 20 min |

GPU: 0.58 GPU-h reserved under W8 in the ledger (W8 total 0.79 of 0.8). Release it if 7702431 never starts.

**Correction, 2026-12-12.** The freeze commit of W8b is **67946a8** (`67946a835...`), as the tag shows. "7946a83", written above
and in the submission message, was a copying error. The tag itself was always right.

**Completion, 2026-12-12.** 7702430 (3 min 13 s), 7702431 (one H100, 16 min 12 s, about 0.27 GPU-h of the 0.58 reserved) and
7702432 completed; gate passed; all 30 runs and all 15 divergence passes done. Report, metrics and checksums copied to
`W8b_analysis/` (checksums verified). Results: [W8b_results.md](W8b_results.md).
