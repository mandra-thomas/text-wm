# PB_SC run notes

| Job | What | Result |
|---|---|---|
| 7759933 | exact enumeration of all box-blind classes to five events | completed, 1 min 49 s, 24 cores; `tables5.pkl` SHA-256 789bb78be0f6315a4b41b1f57e52bf04f75adce42b97ea0cdb1591a50d048e6e |
| 7760049 | evaluation material (probes, held-out takes, planner episodes) and calibration on seed 690 | see the design, section 8 |

**Cleared on the cluster.** `exec/dev0`, a clone of this branch used for job 7759933 (code only, no results; the same
commit 9e8f7c2 is on GitHub), was deleted at 00:35 EST on 15 Dec *before* a copy-off had been run. The rule asks for a
verified copy-off first. Nothing was lost, and nothing else will be cleared without one.
