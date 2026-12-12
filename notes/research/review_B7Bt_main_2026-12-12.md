# Review of B7Bt stage B (main runs and analysis), 2026-12-12

**Scope.** I reviewed design sections 8 to 11, both job scripts, `scripts/research/B7Bt_analysis.py` and its tests. I also read the frozen B2 analysis and runner, B2's design (sections 4, 5 and 8 to 11) and B2's results. I did not run any tests. I read nothing under the B7Bt calibration folder and none of job 7702376's logs. On ICE I made two read-only checks. The first read the per-run competence flags of B2's 1B runs from B2's metrics file. The second recomputed the power table on the login node with B2's own power formula.

**Verdict: freeze after the listed fixes.** Nothing is wrong in the code that would produce wrong numbers. The dissociation readout matches the owner's definition, and the power table reproduces to two decimals. There are four major problems. One is in the design: as specified, the study would probably not reproduce B2's headline reading even if 7B behaved exactly like 1B. The other three are about how the jobs are wired, and they matter because the owner will be away and the rules must run unattended. All four can be fixed before the freeze without touching B2's frozen code.

---

## Major problems

### M1. On these six seeds, B2's frozen reading would not say "spread" for retries even at 1B

B2's design gives one reading per settlement type, the "joint reading", as the one to quote. For retries it says "spread" only if test 1 (P − PR) and test 4 (P − S) both meet four conditions. Condition 3 requires a 95% interval above zero in the seeds whose runs all learned the dynamics (in both worlds, for both arms of the test), and there must be at least four such seeds. In code this is `above()`, which returns False when the number of seeds is below `MIN_SEEDS = 4`.

I read B2's 1B per-run competence flags for seeds 3 to 8, the seeds B7Bt reuses. PR learned the dynamics in both worlds only in seeds 4 and 5. It failed at LR1 in seeds 3, 6, 7 and 8, and at LR9 in seed 8. B2's own competent-seed list for test 1 agrees: it contains seeds 4, 5, 9, 11, 13 and 14, so only two of the six seeds B7Bt uses.

So if B2's frozen analysis were run on B2's own 1B runs restricted to seeds 3 to 8:

- test 1 would read "a difference, not established as spread: fails holds in competent seeds";
- test 4 would still qualify, because S and P are competent in every seed;
- the joint retry reading would become "the combined difference against S replicates; not shown against PR, and not called spread".

Section 10 applies B2's outcome table as written. That row of the table reads like a partial failure to replicate: "it is not shown to come from how outcomes are linked to choices". A 7B model that behaves exactly like the 1B model would therefore be reported as a partial non-replication. The cause would be the seed count, not the model.

How likely is this at 7B? If PR's 1B competence rate held (half its seeds competent in both worlds), the chance of reaching four or more competent seeds out of six would be 22/64, about 0.34. Section 9 discusses only the power of the tests and never the chance of reaching the joint reading, which is the reading B2 says to quote.

**Fixes (no change to frozen code):**

- Before freezing, run B2's frozen analysis on B2's 1B runs restricted to seeds 3 to 8. This is CPU work of a few minutes on results already published. Record its joint readings and its key-control wording in the design as the like-for-like reference: "what this design says at 1B".
- Pre-specify that the replication question is answered at the level of the tests: tests 1 and 4, the key control, P's own effect, and registration. The joint reading is then compared with the 1B reference on seeds 3 to 8, not with B2's 12-seed reading.
- Pre-specify that when fewer than four competent seeds exist, B7Bt's added text reports condition 3 as "not computable (k competent seeds)". B2's report wording "fails" stays unchanged; this is added text only.
- Add the chance of reaching at least four competent seeds to section 9.

### M2. B2's competence screening gate is silently dropped

`run()` calls `A.analyse(root, probes_p, None)`. With no gate file, `readings_allowed` is always True.

In B2, failing the competence gate is described as "a scientific gate, never bypassed" (B2_design.md, section 10). The rule is: if fewer than half the usable runs of P, PR or S learned the dynamics, then no test carries a reading. B2 justifies this by saying that "a comparator that has mostly not learned the world makes the main contrast uninterpretable".

At 1B, PR passed this gate with 7 of 12 runs, the bare minimum. B7Bt's calibration gate checks competence only for arm S, in the LR9 world, at seed 900, so it says nothing about PR at 7B. This contradicts the claim of "B2's frozen analysis, unchanged".

**Fix:** compute `A.gate(A.collect_runs(root, probes, A.STAGE1_SEEDS, competence_only=True))` on the 7B folder (after setting `A.BASE`), write it to a file, and pass that file to `A.analyse`. B7Bt's seeds 3 to 8 are exactly B2's stage-1 seeds. Because Q is never trained, no seed can be complete, so the status will be either "incompetence failed" or "incomplete". The frozen `analyse` already treats "incomplete" as leaving readings to the four-seed minimum, so B2's competence rule is enforced unchanged. Add one sentence to the report saying that "incomplete" is there by design because Q was not trained. The alternative is to declare the gate dropped as a named deviation and give the reason.

### M3. The no-peeking rule and the resubmission rule conflict

B2 forbids submitting any training job after a contrast has been computed. The wrapper deliberately skips `training_may_continue`, which is correct because that function is 1B-specific (it lists Q and seeds 9 to 14). But nothing replaces it.

The analysis job runs as soon as the main job ends. If the main job dies from an infrastructure failure, all contrasts are computed at once. Section 8's "one resubmission for infrastructure failure" would then happen after the results have been seen.

**Fix:** choose one of the following and write it into section 8.

- No resubmission once the analysis job has run. With an afterany dependency this means, in practice, no resubmission at all.
- The wrapper refuses, writing nothing and exiting with a distinct code, unless one of these holds: all 44 runs are DONE; the main job reached its time limit; three runs failed; or 16 December 12:00 has passed. Add a `--final` flag as B2 has. Also state that a resubmission must fit the remaining cap, counting the hours actually used (B2's rule, missing here).

### M4. Job wiring is not specified or pinned for unattended running

- **Code version is not pinned.** Both scripts run from the shared checkout `$R/code`, which is currently at the stage-A tag. At that tag, `B7Bt_analysis.py` is the earlier draft (commit 5bcb4ec), which has no `--b2-root` option. If the checkout is not moved, the analysis job either crashes or runs the draft. Neither script checks which commit is checked out.
- **Moving the checkout during calibration has side effects.** `config.json` records `git_commit`. If the checkout moves while calibration is still running and calibration is then resubmitted, a half-finished rate stops with "config differs; refusing to mix runs".
- **Fix for both:** use a separate stage-B checkout at the stage-B freeze tag, or move `$R/code` only after job 7702376 has ended. In addition, make both scripts check that HEAD equals the stage-B tag's commit and exit otherwise.
- **The submission lines are not written down.** The main job needs `afterok:7702376` and the deadline. The analysis job must use **afterany** on the main job, not afterok. The main job exits 1 if any run failed, exits 5 after three failures, and may end in TIMEOUT. With afterok, any of these would block the analysis.
- **The path after an incomplete calibration is missing.** If calibration ends incomplete, its gate exits 2, the afterok is never satisfied, and the main job pends forever. The single allowed calibration resubmission gets a new job id, so the main job's dependency must be re-pointed (`scontrol update ... dependency=afterok:<new>`). The `--final` run of the gate must be made by hand before the main job starts. None of this is written down, and the owner will be away.
- **If calibration fails** (gate exit 1), the main and analysis jobs stay pending as "DependencyNeverSatisfied". They should be cancelled, and the fact recorded. Section 10's "the analysis job writes nothing" is true only because the job never runs.

### M5. The power section says less than it should

The table is correct. I recomputed it with B2's power formula and B2's 12-seed intervals:

- test 1: SD 0.87, power 0.92 at the strictest Holm step;
- test 4: SD 0.93, power 0.86;
- the key control at 4 seeds: power 0.94.

Three things are missing.

1. **"No difference" cannot be reached for tests 1 and 4.** The test standard deviation $\sigma$ is about 0.87 to 0.93 nats. The 90% interval half-width is

$$t_{0.95,5}\,\frac{\sigma}{\sqrt{6}} \approx 0.71 \text{ to } 0.77 \text{ nats},$$

which is far wider than the equivalence margin of ±0.25 nats. So the possible outcomes are "holds" or "not determined", never "does not hold at 7B". Say so plainly, as B2's own section 9 did.

2. **The sixth seed is at real risk.** 44 runs at 13.5 minutes take 594 minutes, against a 630-minute limit. At B's upper timing of 971 seconds, less whatever scoring time is saved, it is roughly 640 minutes. The figure of "13 to 14 minutes" is not derived. If seed 8 is lost, power falls to 0.74 for test 1 and 0.65 for test 4 at the strictest step. Report both.

3. **Using B2's observed 1B effect as the target is what B2's own section 9 called outcome-based selection.** It is defensible for a question of the form "does this specific estimate hold". But the design should name it as such and note that the 1B estimate may be optimistic for 7B.

---

## Answers to the four questions

**1. Is the frozen analysis really applied unchanged to the 7B folder?** Only `collect_runs` and `training_may_continue` read the folder constant `BASE`, and both read it at call time, so the patch works for `collect_runs`. The seed list 3 to 14 contains 3 to 8, and `MIN_SEEDS = 4` and Holm over 7 tests are unchanged. Test 7 enters Holm as 1.0, which is conservative and as frozen. `training_may_continue` is correctly unused (see M3). What is not unchanged is the dropped screening gate (M2). The leftover report text is listed among the minor points.

**2. Is the dissociation readout exactly the definition?** Yes. Registration is the open twin's neutral-line log-odds minus the settled probe's. The goal effect is the aligned line minus the other line on the settled probe. The thresholds are at least ln 2, more than 0.25, and an aligned-line probability above 0.5.

- Pairing is by `pair` within one run. The runner scores only its own world's probes (run.py line 184), and twin probes carry their settled partner's `b2_type`, so the pairing is correct.
- Each seed's value is the mean of its two worlds' shares. Arms and the P − PR and P − S contrasts use seed-level t intervals.
- The planted test is real. It checks the type filter (other types are planted at zero), the registration condition (the `settled_level=-2.4` case) and the probability condition (goal effect 2.0). It does not isolate the goal-effect condition, check world-specific averaging, check P − S, or check mispairing (all twins look alike).

**3. Job logic.** The order (seeds 3 to 7, then PRm 3 to 6, then seed 8), the in-place retry (the runner resumes or retrains cleanly), the stop after three failures, the gate-file check and the arithmetic (1.25 + 10.5 = 11.75, within the 12-hour cap) are all correct. The problems are listed in M3, M4 and M5.

**4. Design.** The claim that "nothing depends on stage A except the learning rate" holds for the code: stage B also depends on stage A's pass, which is trivial. The readings can be made uninterpretable mainly by M1, and secondarily by M2.

---

## Minor points

- The report text still has B2 leftovers: "Screening gate: not found"; "Design: `B2_design.md` … `B2_metrics.json` in this folder"; "B2 uses new probes, new seeds" in the section on Workstream B; "Four training sets … Q"; and a half-way table that is entirely n/a. Add one sentence in the additions section that corrects or explains these.
- Section 10 says readings involving an unstable arm are "provisional", but the report never uses that word, and the key control carries no flag for an unstable PRm run.
- `dissociation()` ignores whether a run is valid (two-candidate probability mass, non-finite scores), unlike the primary tests. A NaN score is silently counted as "not dissociated".
- The 1B dissociation uses seeds 3 to 14, against 3 to 8 at 7B. Also print the 1B value on seeds 3 to 8, so the two are like for like.
- `stable_seeds` in `run()` actually holds all seeds; rename it.
- Slurm's `--deadline` removes a job that cannot *finish* by the deadline. With a 10:30 limit, a deadline of 16 December 12:00 means the job must start by about 01:30 that day, not "start by 12:00". The directive is also not in the script.
- Section 8 should say "before any stage-A result was seen" rather than "existed", because calibration may finish before the freeze.
- The docstring cites "section 7" and the analysis script's comment cites "section 9"; both should cite section 8.

**Verdict: freeze after the listed fixes** (M1 to M5; the minor points are optional).
