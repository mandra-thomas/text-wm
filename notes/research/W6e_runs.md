# W6e run record

Design: [W6e_design.md](W6e_design.md). **Post hoc:** designed after the results of W6, W6b and W6c. Review, with the
confirming pass, verbatim: [review_W6e_2026-12-12.md](review_W6e_2026-12-12.md). CPU only, 0 GPU-hours (no ledger
reservation).

## Before the freeze

- **Baseline** (W6c's archived scores, read only): `scripts/research/W6e_baseline.py`, run on the ICE login node on
  2026-12-12 (about 19 seconds); output `notes/research/W6e_baseline.json`; design section 8.
- **Pilot and tests, job 7704583** (commit 42d83cd, 2026-12-12 10:29 to 10:40 EST, one 24-core ice-cpu node). Tests: 26
  passed, 2 failed (planted-learner test code, fixed in bad8c41). Pilot: 4 starting models and 32 r46 runs (seeds 910 to
  913) all finished; dose 5 chosen by the rule (design section 9a). Output in `/storage/ice1/2/1/gmat3/research/W6/e/pilot/`
  (`pilot_dose.json`).
- **Tests, job 7704902** (commit bad8c41): 30 passed. **Job 7704941** (commit 7d9113f, the freeze candidate's code): 30
  passed.
- **Review:** one fresh reviewer, method and code (verdict on 42d83cd: not ready to freeze; fixed in bad8c41), and a
  confirming pass on bad8c41 (ready to freeze after the ICE tests and one wording fix, done in 7d9113f).

## Freeze and submission

FREEZE_PENDING
