# PB_SC run notes

| Job | What | Result |
|---|---|---|
| 7759933 | exact enumeration of all box-blind classes to five events | completed, 1 min 49 s, 24 cores; `tables5.pkl` SHA-256 789bb78be0f6315a4b41b1f57e52bf04f75adce42b97ea0cdb1591a50d048e6e |
| 7760049 | evaluation material (probes, held-out takes, planner episodes) and calibration on seed 690 | see the design, section 8 |
| 7782981 | frozen main (`research-PB-SC-frozen-2026-12-16`, `268334e`) | completed, 7 h 04 min 06 s, 24 cores; 968/968 runs, 0 errors, 0.330 GB; `COMPLETE_main`; analysis in `PB_SC_analysis/` (`metrics.json` SHA-256 `7e1822d28f667a34240966c7f30468b42d4dfefb4d680f01d71f5223225b1e57`) |

**Cleared on the cluster.** `exec/dev0`, a clone of this branch used for job 7759933 (code only, no results; the same
commit 9e8f7c2 is on GitHub), was deleted at 00:35 EST on 15 Dec *before* a copy-off had been run. The rule asks for a
verified copy-off first. Nothing was lost, and nothing else will be cleared without one.

**Process deviation (16 Dec 2026).** Because of the ICE outage at 07:00 EST on 16 Dec, the main run was frozen and
submitted without the planted-learner table (`planted.json` missing at freeze, so the design records it as not
assessable) and without independent design review. Run order is seed-major; walltime 8 h with a 45 minute stop margin.

**Score files.** Checksums of `out/runs`, `out/stage1` and `out/eval` are in `PB_SC_main_SHA256SUMS` (1,064 files).
The copy matches the cluster copy taken at 12:22 CET. The score files themselves are not in git.
`out/runs/ref/n20000_t2000/PR51.0000/seed707.npz` (104,960 bytes, SHA-256
`45f16badccb5a95ac9b5648fd2e3bfbf30915141e6092a73bfe5d6fd829ed821`) is one of the 968 paths in
`PB_SC_analysis/per_run.json` and does not reopen with NumPy on Python 3.14 (`BadZipFile`).
