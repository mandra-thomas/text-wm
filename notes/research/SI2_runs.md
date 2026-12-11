# SI2: run record

Design: `SI2_design.md`. Reviews: `review_SI2_methods_2026-12-11.md`, `review_SI2_implementation_2026-12-11.md` (both of
version 1, 922d6e8), `review_SI2_confirming_2026-12-11.md` (of version 2, 3500660).

## Before the freeze (CPU only; no GPU job, no SI2 score)

| Job | What | Result |
|---|---|---|
| 7688144 | Dry run of version 1 | Its own test suite failed on one assertion, that a uniformly scaled natural arm must not be called selective. Not a fault of the test: both reviews then showed the same thing, and the estimand was replaced. Everything else passed |
| 7689646 | Error-rate simulation, version 2 | Error at most 1.8% at a nominal 5% on every null (superseded by 7690025, which includes the confirming review's change) |
| 7689723 | Dry run of version 2 (at d23c228) | Steps 1 to 6 passed; cancelled at step 7 to rerun at the commit to be tagged |
| 7690025 | Final calibration, and a test-only submission of a worker from a compute node | The submission was accepted (forecast start 13 December 02:30). No null above nominal: worst 4.3% at 5%, 0.9% at 1.25% (`si2_calibration.json`; design section 7) |
| 7690089 | Dry run at 290e3a8 | Cancelled at step 6: the diff review changed code |
| 7690188 | Dry run at 7274b99, the tagged code | All steps passed, including the real gate, release, worker and report scripts with a stand-in for sbatch |

A version-1 error-rate simulation ran on the laptop and was stopped with five of six cells done
(`si2_dryrun_2026-12/type1_v1_partial.log`): 7% and 14% errors at a nominal 5% in the cells with a moderate scaling.
