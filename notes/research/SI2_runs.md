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

## Freeze and submission (2026-12-11, about 08:00 EST)

- **Tag** `research-SI2-design-frozen-2026-12-11` (b05ee7c). Its code is identical to 7274b99, which dry run 7690188
  tested; only `notes/` differs. Clean ICE checkout at `/storage/ice1/2/1/gmat3/research/SI2/code`.
- **Probe file** `research/SI2/probes/probes_si2.jsonl`, SHA-256 `7ce1205f...`, equal to the committed expectation.
- **Ledger:** 9.83 GPU-hours reserved, the sum of the time limits of the start job and both workers.

| Job | Name | Stage | Limit | Depends on |
|---|---|---|---|---|
| 7690448 | SI2-start | GPU: smoke runs and gate, natural arm on seeds 0-2, stage-1 gate | 1:10 | none |
| 7690449 | SI2-release | CPU: submits the two workers if the stage-1 gate passed; always writes a report | 6:00 | afterany:7690448 |
| not yet submitted | SI2-B0, SI2-B1 | GPU workers; ids will be in `gates/submitted_B0.json` and `submitted_B1.json` | 4:20 each | submitted by 7690449 |

Command: `R=/storage/ice1/2/1/gmat3/research/SI2 bash pace/research/SI2_submit.sh`, from the checkout.

**If the study stops early,** release the unused part of the reservation: 8.67 hours if the stage-1 gate fails.

**Known limit:** the ICE environment has no matplotlib, so the report has tables and `SI2_curve.csv` but no figure. Run
`SI2_analysis.py` on the archived runs elsewhere to draw it.

