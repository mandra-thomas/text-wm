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

Not done: no freeze tag, no submission. The coordinator freezes and submits after the owner approves an allocation,
with `bash pace/research/DR3p_submit.sh minimal` or `... full` from the frozen ICE checkout.
