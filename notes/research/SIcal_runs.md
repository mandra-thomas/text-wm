# SIcal run record

Design: `SIcal_design.md` (version 2 with the confirming review's fixes). Reviews: `review_SIcal_method_2026-12-12.md`,
`review_SIcal_implementation_2026-12-12.md`, `review_SIcal_confirming_2026-12-12.md`. Owner away from 13 December:
"run to plan, rules only"; anything outside the frozen rules is logged here and the study stops.

## Dry run (CPU, before the tag)

CPU job 7704283 at 14125a6, `notes/research/sical_dryrun/dryrun.sbatch`: tests, probe files built on ICE and checked
against the frozen hashes, the runner on the real model in CPU smoke mode (`--dry-cpu`), its resume, the smoke gate, the
report on an empty layout, both job scripts with every run refused for lack of time, and the submission script in
DRYRUN mode. Result: pending.
