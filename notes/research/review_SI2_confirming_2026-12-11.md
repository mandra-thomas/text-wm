# SI2 confirming review (version 2, commit 3500660)

**Verdict: freeze after the listed fixes (1 to 7; 8 to 13 optional).** The training loop, the statistics and the job control flow are sound, and I found no path that double-submits, runs after a failed gate, or goes materially past 10 GPU-hours. What remains is one unverified step on which the whole unattended chain depends (2), two cases where the report prints a reading the data do not support (3, 4), one set comparison that is confounded as written (5), a run order that gives up about a quarter of the confirmatory seeds (6), a contrast that silently disappears (7), and the unfilled section 7.1-7.2 (1). All are small edits; none touches training, probes or arms.

## Must fix before the tag

**1. BLOCKER. The note still holds `CALIBRATION_PLACEHOLDER`** (SI2_design.md:216). Partial results are on ICE (`dryrun/calib.json`, job 7689646, 44 cells when read). Every null rejects at most 1.8% at 0.05, so the error rate is fixed. Power at Holm's first step (0.0125), low noise, 5 and 7 seeds: 0.89 and 0.98 if the arm removes 90% of the dependence and keeps all legitimate use; 0.22 and 0.39 at 70%; 0.02 and 0.03 at 50%. At twice the noise and 5 seeds, 0.51 at 90%. *Fix:* fill in, and say plainly that "selective removal" is reachable only for an arm that removes roughly 70% or more at no cost (the pilot's SEL removed 61% and lost gain), and that all of this uses the pilot's dependence (0.19), which better support may shrink. The study is still worth its hours: stage 1 costs one, and a non-rejection still gets labelled advantages.

**2. MAJOR. `clean_env` strips `SLURM_CONF`, and nothing has yet shown that sbatch works without it** (SI2_release.py:34). ICE is configless (`enable_configless`, seen with scontrol), where compute nodes may find the controller through that variable. `squeue` runs with the full environment and only `sbatch` with the stripped one, so the symptom would be 60 failed submissions. The dry run's step 8 tests this, but it prints the return code without asserting it and then prints "DRY RUN OK" regardless; job 7689723 had not reached it when I finished. *Fix:* keep `SLURM_CONF` in `clean_env`; assert `returncode == 0` in step 8; do not tag until it passes.

**3. MAJOR. "Selective removal" can still be the headline for an arm that is not selective** (analysis2.py:270-272). An arm that only reads the settled history better, with its task effect in nats unchanged, passes the test. The calibration's "reading" null misses this because it gives the arm and its control identical treatment. For CON the control cannot protect: NCON is trained to suppress line use on open steps, so it loses near-miss gain by construction and the advantage over it is nearly free. Only the advantage over scaled N guards.
*Verified* (pilot matrices, 6 seeds, 60 studies, `cal.py`): settled predictions moved 4 nats to the correct side, NCON the same plus open-step line use cut to 0.4: rejects **37%** at 0.05. Control left unchanged (the worst case for AUX): **83%**. In 93% of studies removal in nats was not shown, so the existing label catches it, but only as a trailing clause after "selective removal of useful size".
*Fix:* print "selective removal" only if `removal_nats["ci90"][0] > 0`; otherwise "removal on the probability scale only, compatible with better reading of the settled history; not called selective". Say in section 7 that the advantage over NCON is weak evidence by construction.

**4. MAJOR. A failed gate prints wrong set readings** (analysis2.py:327-339). `set_readings` never checks `stage1["pass"]`.
*Verified:* competence failing with dependence 0.2 prints "interventions are tested on this set" for both sets, though none run. Competence failing with dependence 0.005 prints "no inappropriate dependence of useful size", the support-suffices finding, for an incompetent model. Section 7 row 1 says "not testable here". Plausible: the pilot's AUC was 0.926 to 0.944 against 0.90.
*Fix:* if any check other than existence failed, return "not testable here (stage-1 gate failed: <names>)" for both sets.

**5. MAJOR. Comparing the two sets confounds mechanism with contrast.** Aligned-against-neutral on the held-out twins is justified: I confirmed aligned and other are exactly equal there (near-misses 0.95, 0.95, neutral 0.70). But only 16% of CON's training pairs contrast aligned with neutral and 75% contrast aligned with other (seed 3 counts), and neutral lines are 10% of training. "Removal on supported, none on held-out" could therefore mean the aligned-neutral contrast was hardly trained, not "mechanism-specific rule".
*Fix:* also compute removal on the *supported* twins under aligned against neutral (the rows are already scored), and state in sections 3 and 7 that a mechanism-specific reading requires removal there.

**6. MAJOR. The run order spends confirmatory seeds on two-seed exploratory arms** (SI2_gate.py:70). NCON's extra text is 0.75 of the natural text (CON, AUX, SEL: 0.38), so I estimate a block at about 57 minutes. Three blocks take about 172; the four exploratory arms about 44; block 4 then starts near 217, and no run starts after 239. Result: AUX on 6 seeds, CON on 6 to 8, and a partly wasted fourth block. Putting block 4 first gives 8 and 8. In my simulation (70% removal) power at 0.0125 goes from 0.40 at 6 seeds to 0.55 at 8.
*Fix:* order `blk0, blk1, blk2, blk3, exp0, ...`. Also mix seed parity across workers (3,6,7,10,11 and 4,5,8,9,12): the informative code is set by seed parity, so now each worker, and its GPU, carries one code assignment, and losing a worker leaves only one.

**7. MAJOR. Arm-against-N contrasts vanish when the paired control is absent** (analysis2.py:349). `contrast` requires N, the arm and its control. If the supported set fails the gate, CON is run as exploratory without NCON, and no CON row is ever printed, contrary to section 7; nor is its promised label "penalty not exercised". SEL also vanishes if its controls are missing.
*Verified:* planted N, CON, SEL, RND: CON produces no key at all.
*Fix:* prepend `None` to each control list, e.g. `"CON": [None, "NCON"]`; print the label.

## Minor

**8.** Start deadline is 15 Dec 20:00 (SI2_submit.sh:22) but release stops at 12:00 that day, so a late start wastes 1.17 GPU-h: use 11:30. Worker deadline 16 Dec 20:00 allows starts until 15:40, past the program's noon cancellation: use 16:20.

**9.** Release prints no report when it ends with code 1 (retries exhausted, crash). Call `report` for any nonzero code. If `squeue` and `sbatch` hang, 60 tries at up to 13 minutes exceed the 6 h limit, so the job dies without `RELEASE_FAILED`: stop after 5 h of wall time. Write the gate and marker files atomically (SI2_gate.py:87); a truncated gate crashes the release.

**10.** SI2_submit.sh: if the second sbatch fails (50-job cap), the start job is left without a release job and its id is never printed. Check for two free slots first and echo `S` at once; on failure `scancel` it.

**11.** `alpha_at_cap` is never shown. When the control removes far more than the arm, the factor stops at 4 and that advantage is large and meaningless (planted: +0.046, p = 5e-21). Print it. The scaled-N test still guards.

**12.** Note and code differ: "learning the inference" is never printed (the AUC column exists); the full-reply readout and template-split results are only in the JSON; "weight 4 times the symmetric KL" is 4 times *half* the sum of both directions; 170 of the 400 held-out probes repeat another's history and query up to object names. State or add.

**13.** A coordinator's resubmission could reach about 10.1 GPU-hours (the guard counts 13 minutes a run; NCON may take 14 to 15). Use `EST_MIN=15`.

## Verified correct

- **Release.** Traced: start timeout, cancel or crash gives no gate, so exit 2, report, nothing submitted. sbatch accepted but reporting an error is found in the queue next round; the one hole (job starts and dies inside 5 minutes) costs almost nothing. squeue failure submits nothing. Killed and resubmitted release: marker or queue check, then DONE skips. The cluster's Python has the time zone. STAGE, PART and R are set correctly.
- **Bash** (run with stubs): crash, time refusal, budget refusal and retry behave as written under `set -euo pipefail`; the pre-flight loop and `VAR=x run` prefix work. Simultaneous reports are harmless.
- **Budget.** 9.83 h worst case in the normal path.
- **Analysis.** Signs, masks (800, 400, 400, 200), near-miss columns, jackknife, one shared factor, Holm, NaN handling, gate seeds excluded, reading order as in section 7. A uniform scaling gives advantage 0.
- **Methods points.** 2, 4, 5, 6, 8, 10 are fixed; 1 and 7 mostly (see 3, 12); 3 except for 7 above; 9 as proposed.
- **Near-misses.** Probe file rebuilt, SHA-256 matches; all 600 are open; exact answers 0.95 against about 0.71 (supported) and 0.70 (held-out); information values 0.055 and 0.059; replies balanced. Sound for both sets; the held-out ones match only the failure twins, as the note says.
- **Training code** (read; ICE dry run so far): gathered NLL equals B's, consistency matches brute force, N equals CON at weight 0 exactly, reload changes scores by at most 0.0007 nats. Counterfactual lines always change the goal relation; NCON contains CON's pairs and shares AUX's steps; support counts match the note within seed noise. 21 of 21 tests pass.

Not verified: GPU memory and run time, and dry-run steps 7 and 8. Scripts: `cal.py`, `e.py`, `p1.py`, `d1.py`, `flow.sh` in this folder.
