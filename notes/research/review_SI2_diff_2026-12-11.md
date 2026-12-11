# SI2 diff review, 3500660..290e3a8

**Verdict: fix first, but only text.** I found no code bug that can corrupt, double-submit or lose the run. Fix 1 to 3 before the tag; 4 to 7 are optional.

## Findings

**1. BLOCKER (already known to you). `CALIBRATION_PLACEHOLDER` is still in the note** (SI2_design.md:230), while section 12.3 row 1 says "Filled in". The new report text hard-codes the result ("about 90%", "little chance at half", SI2_analysis.py:75-77) before the four-part calibration (job 7690025) is in. *Fix:* fill 7.1 and 7.2; change those three lines if the final numbers differ.

**2. MAJOR. The nats part makes one genuinely selective arm impossible to confirm** (analysis2.py, `primary`; note section 7). That arm reads settled histories almost perfectly. Its probabilities then barely move with the line, but the gap in log odds survives.
*Verified* (`nats.py`, pilot predictions, 7 seeds, 25 studies, p ≤ 0.0125). Settled predictions moved 8 nats to the right side: dependence falls from about 0.19 to 0.0013, near-miss gain is fully kept, and the other three parts always pass. The whole test passes **0%**; without nats, 100%.
This is the intended exclusion of "reads better", but by the note's own estimand (exact conditional = zero dependence) that arm is right, and it is a likely way verdict supervision would succeed.
*Fix:* keep the test. Add to section 7 and to the report's "Limits": "An arm that removes the dependence by reading settled histories nearly perfectly cannot be confirmed; it reads 'removal ... probability scale only', which is not evidence against selectivity."

**3. MAJOR. The report can contradict itself when only the held-out set passes** (SI2_analysis.py:102-104). "The natural arm showed no dependence on the supported twins" prints whenever that set fails the gate, including when dependence is unresolved.
*Verified:* supported dependence 0.01, 0.05, 0.12 (mean 0.06) with held-out passing. The reading above says "neither shown nor excluded"; this sentence says "showed no dependence". Section 7's CON rule has the same wording.
*Fix:* "dependence on the supported twins was not shown at the gate, so the penalty may have had little to act on"; likewise in section 7.

**4. MINOR. Holm's family shrinks when a test is missing** (analysis2.py, `fam`). An undefined part is never dropped; the whole test leaves the family. Without NCON, AUX's first threshold went from 0.0125 to 0.025. *Fix:* use the planned size, arms × sets that passed, or state the rule in section 7.

**5. MINOR. "Scaling at its limit: not meaningful" still counts in p.** In `advantage`, the capped control always passed (control scaled to 0.02, arm to 0.4). Harmless: the scaled-natural part rejected 0%. *Fix:* say in the label that the scaled-natural comparison carries the test there.

**6. MINOR. After a pass, if both workers are cancelled by their deadline or killed, no report exists** (SI2_job.sbatch:88). *Fix:* call `report` unconditionally there.

**7. MINOR.** SI2_runs.md, job 7689723: "see below" points to nothing. Predictions clip at 1e-6, so a 14-nat shift passes the nats part by saturation; pilot maximum 6.3, so unlikely.

## Verified

- **Gate and order.** All 32 on/off combinations through JSON: pass exactly when it should; run lists disjoint, no duplicates, seeds from 3.
- **Release and submit.** Real scripts in a scratch clone, stub Slurm. No, corrupt or failed gate: exit 2, 1, 2, nothing submitted. All sbatch refused with the time cap hit: exit 1, `RELEASE_FAILED`, report written. Pass: exactly two workers; rerun adds none. Second sbatch refused: start cancelled, exit 1. Worker with a failed gate or no time: correct. Worst-case overrun of the 5.2 h cap stays under 6 h. Budget arithmetic at 15 minutes per run never binds before the time limit.
- **Report.** Thirteen outcome shapes, including every one you listed: no crash, every row matches its header. Full-size analysis takes about 20 s locally, against an 8-minute reserve.
- **Primary.** Removal, nats, signed and `sup_ne` match brute force on all 4,000 probes; sign right (positive = the arm's line effect is smaller). `sup_ne` stays out of the family. Readings follow section 7's order.
- 22 of 22 tests pass; probe SHA matches.

**Not verified:** anything on ICE; the figure (no matplotlib locally; failure is caught).
