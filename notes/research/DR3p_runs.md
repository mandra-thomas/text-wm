# DR3p run record

Every job, command and tag of DR3p, in order. No job below read any planner outcome of a DR3 model. Design:
[DR3p_design.md](DR3p_design.md).

## Before the freeze (2026-12-13)

| Job | Partition | Commit | What | Result |
|---|---|---|---|---|
| 7721699 | ice-cpu | a410cae | tests (8 passed, including the packed scorer against W8c's on a tiny Qwen3 with the real tokenizer); first design simulation (path measure) | done |
| 7721714 | ice-gpu, H200 | 99f7c4e | **timing smoke 1** (reserved 0.10 GPU-h by the coordinator): r0 seeds 1400 to 1405, neutral line only, no planner; swap, scoring check, packed scorer, W8c's scorer on 10 episodes, agreement | COMPLETED 0:03:45, **0.0625 GPU-h**; packed against W8c's scorer failed its pre-set tolerance (p95 0.23 against 0.10) |
| 7721782, 7721788 | ice-cpu | 5dd1b6d, 48284f9 | tests (9 passed each) | done |
| 7721794 | ice-gpu, H200 | 48284f9 | **timing smoke 2** (reserved 0.10 GPU-h): the same contrast-blind spec; float32 head; gather scorer; three-way agreement; phases; repeat; twice the token budget | COMPLETED 0:03:39, **0.061 GPU-h**; packed and gather agree with each other (p95 0.064) but not with W8c's scorer (p95 0.168, 0.161): W8c's scorer is used |
| 7721964 | ice-cpu | 8a2c8f9 | natural share of stratum T on 100,000 independent candidates (0.05518); design simulation with exact policy values | done |
| 7722025, 7722042 | ice-cpu | (dev) | power simulation (first and final versions; `DR3p_power.json` from 7722042) | done |
| 7722033 | ice-cpu | (dev) | per-episode SDs with exact policy values for the learners (`DR3p_episode_sds.json`) | done |
| 7722085 | ice-cpu | a697dea | tests (15 passed, torch tests included) | done |
| 7722092 | ice-cpu | a8e36f5 | end-to-end dry run | failed at once: `prepare` did not create its folder (fixed in c7f0969) |
| 7722097 | ice-cpu | c7f0969 | **end-to-end CPU dry run** of the minimal version (16 seeds x rm1, r0, rp1) with planted fake models in place of the adapters: prepare, gate A on the real DR3 files (metrics hash, competence, all 48 adapter hashes, episode hashes), the GPU unit's own `score_and_plan` for all 48 fake models, gate B's replay, the analysis and report | all steps passed: prepare 36 s, gate A 7 s, 48 fake units 16 s, analysis 34 s on 24 cores; the planted effects were read as planted (for example, deferral by the fake rm1); no problem listed |

| 7722164 | ice-cpu | 52f4c16 | after the implementation-review fixes: tests (19 passed, torch tests included); **end-to-end CPU dry run of the full version** (16 seeds x five arms, planted fake models); power simulation rerun (`DR3p_power.json`) | 19 tests passed; dry run of the full version (80 fake models): prepare 36 s, gate A 10 s (80 adapter hashes), units 22 s, gate B replay passed, analysis 49 s, no problem listed, dose family and shape readings computed (including a zero-spread shape read "not determined"); power rerun written to `DR3p_power.json` |

GPU use before the freeze: 0.123 GPU-h (both smokes), against the 0.20 reserved for them.

At the time of the dry runs: no freeze tag, no submission. The coordinator froze and submitted after the allocation
(below).

## Freeze, allocation and the full run (2026-12-13)

- **Freeze.** Tag `research-DR3p-design-frozen-2026-12-13` at c4983ef. No change after the freeze; no
  `DR3p_deviations.md`.
- **Allocation.** Full version (five coupling arms x seeds 1401 to 1416, 80 models), 3.92 GPU-h reserved for the GPU
  job plus the smokes' 0.1235 (ledger, 08:06, coordinator under the owner's delegation). Submitted with
  `pace/research/DR3p_submit.sh full` from the frozen ICE checkout (deadline 2026-12-16 12:00, nice 0,
  kill-on-invalid-dep).

| Job | Partition | Commit | What | Times (EST) | Result |
|---|---|---|---|---|---|
| 7722213 | ice-cpu, 24 cores | c4983ef | **prepare**: tests, `version.json` (full), runlist, 16 stratified LR1 episode sets (50 + 50), oracle, goal-free and perfect-learner references, `prep_ok.json` | 08:06:47 to 08:07:43 (0:00:56) | 19 tests passed; every set built (about 14 s each); `prep_ok.json` with `tests_passed: true` |
| 7722214 | ice-gpu, 1 H200 | c4983ef | **GPU**: backbone fetch with SHA-256 check (3.44 GB, 10.3 s); gate part A; 80 models in seed order, r0 first in each seed; gate part B after the first model | 10:55:37 to 13:32:57 (2:37:20 = **2.622 GPU-h**) | gate A passed on all five criteria (prep record, version and runlist, DR3 metrics SHA-256 and competence with no model not competent, all 80 adapter hashes, episode-set hashes); gate B passed at 11:00:48 (first model's scoring check median and p95 0.0 nats, Pearson 1.0000; exact replay with no mismatch; rate 877 seq/s against 292 needed for 8 seeds); **80 of 80 models done**, no seed stopped by the time guard, no `NOT_RUN.json`; every model's scoring check passed (median and p95 0.0 nats in all 80, largest single difference 0.250 nats, smallest Pearson 0.99997, largest absolute mean 0.0017); observation check better than constant in all 80; 114 to 121 s per model (mean 115.3 s), 54.0 to 60.1 s of scoring per line, 799 to 885 seq/s per line, swaps 0.51 to 0.89 s; output 145 MB |
| 7722215 | ice-cpu, 24 cores | c4983ef (run commit read from `prep_ok.json`: c4983ef) | **analysis**: 19 tests; policy values, hybrids, both families, report, `SHA256SUMS` | 13:32:59 to 13:36:41 (0:03:43) | 19 tests passed (150.6 s); no problem and no unused unit listed; `DR3p_metrics.json` 55f3a256..., `DR3p_report.md` e57e39b9... |

- **GPU total for DR3p:** 2.622 + 0.1235 (smokes, as booked per job; 0.1233 by elapsed time) = 2.746 GPU-h in the ledger
  (2.745 by elapsed time), against 3.92 + 0.1235 allocated. The ledger set
  DR3p's cap to the actual at 13:33 and released the rest (1.30 GPU-h of the main reservation).
- **Archive.** Copied off ICE to `text-wm-runs-archive/research_2026-12/DR3p/` (copy-off verified 3708 of 3708 files,
  13:48); `SHA256SUMS` of the analysis checked locally.
- **Results note:** [DR3p_results.md](DR3p_results.md), with its independent review
  [review_DR3p_results_2026-12-13.md](review_DR3p_results_2026-12-13.md).
