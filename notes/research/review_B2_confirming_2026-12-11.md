# Confirming review of B2 (before the freeze), commit 1f6dd13

**Verdict: freeze after the listed fixes.** Nothing is FATAL. Three points are MAJOR. All three can be fixed with a few lines of text and analysis code. None touches the probes, the training arms, the training code or the runs. The exposure table in section 4 (`@@EXPOSURE@@`) must also be filled before the freeze.

**How this was checked.** I read the design, both earlier reviews, the B2 code, the Slurm scripts, the tests, the frozen house modules, the addendum and its JSON files. I ran only one-line reads of JSON. I did not rerun the tests, rebuild the probe file or rerun the exposure count.

## MAJOR

### M1. The analysis job computes goal effects in cases where more training is still allowed
**Where.** `B2_submit_chain.sh` (analysis is `afterany:$S2`); `B2_analysis.py`, `analyse()` (status "incomplete" keeps readings); design section 10.

**Why.** Section 10 promises that nobody computes a goal effect until stage 2 has ended or the gate has stopped the study. The chain breaks this in two cases:
- **Gate status "incomplete", or the gate job crashes.** The gate exits 1 (or fails), Slurm cancels stage 2, and the analysis starts at once. It writes the full report and prints the primary readings. Yet section 10 allows a resubmission after "incomplete", then a second gate, then six more seeds. Stage 2 would be decided after the effects were seen.
- **Stage 2 crashes or times out.** The analysis runs, and section 10 still allows one resubmission afterwards.

The resubmission is a person's choice, so this is a real route to continuing after looking.

**Fix.**
1. In `analyse` mode, if the gate status is neither `pass` nor `competence failed`, print "incomplete: no analysis" and exit non-zero without computing anything, unless a `--final` flag is given. This costs nothing in an unattended run, because a resubmission needs a person anyway.
2. Add to section 10: "Once the analysis has computed a contrast, no training job is submitted or resubmitted."
3. Adjust `test_report_on_an_empty_folder`, which relies on the present behaviour.

### M2. The key control says nothing about locked probes, and "attributed to the information structure" claims more than it shows
**Where.** Design sections 5 and 11; `key_control()` and the report's key-control section.

**Why.**
- **Locked (test 2).** PRm changes only episodes that take the goal object twice from one box. It is not built to change how often lock reports precede a take, and section 3 says exposure predicts nothing for locked probes. So P − PRm is nearly P − PR rerun with training noise. It will "agree" almost automatically whenever test 2 is positive, and the report will print "attributed to the information structure: the exposure-matched control agrees". That is a stamp, not a test.
- **Retry (test 1).** Section 4 lists other things P − PR does not hold fixed (lower take success, continuing as if a failed take had succeeded) and says readings will *never* say "the information alone". PRm leaves those in place. "Attributed to the information structure" is then read as exactly the forbidden claim.

**Fix.**
1. Define it once in section 5: "*Attributed* means only that the difference is not explained by the number of failed retries of the goal object. The other differences listed in section 4 remain, and are themselves consequences of unlinking actions from layouts."
2. Change the positive message to: "not explained by retry exposure: the matched control agrees".
3. For `locked`, print: "PRm does not change exposure to lock reports, so this control is uninformative here". Make the same change in section 11's "Tests 2, 5 spread" row.

### M3. The report prints "spread" where section 11 withholds it
**Where.** `spread_claims()` and `report()`; section 11, rows 1 to 4 and 6.

**Why.** Section 11 decides by *pairs*. "Test 1 spread, test 4 not" must be "not called spread in the summary, whatever the key control says". The code judges each test alone, so in that case it prints in bold "Test 1 (…): spread to settled outcomes of this type". The joint reading, which is the confirmatory conclusion, appears nowhere. An automatic report should not print a claim that the design withholds.

**Fix.** After the per-test lines, print one joint line per type (retry: tests 1 and 4; locked: 2 and 5):
- both spread: "spread against both comparators";
- only one: "the comparators disagree: not called spread" (or the section 11 wording for "test 4 only");
- neither: "no claim".

Add one test.

## MINOR

### Design and statistics
1. **The gate can stop the study on a known behaviour of PR.** In B, one PR seed in three failed to learn the dynamics, in both worlds. If that rate holds, PR falls below half competent with about 7% to 10% probability. Stage 2 is then cancelled and tests 4 to 6 lose their readings too, although they do not involve PR. State this, or void only the tests that use the failing arm.
2. **The registration bar is necessary, not sufficient.** Halving the odds can still leave the model at 0.04 where the truth is 0. Add: "meeting the bar shows that the evidence is used, not that the model treats the case as decided." It can also be met for the wrong reason in two ways:
   - The locked twin says "unlocked". A model that only reacts to *that* word passes.
   - The measure is a mean of log-odds. Length-1 retry probes alone (30 of 150) could carry it.

   Print the registration by length band and its median, as description. No rule need change.
3. **Twin wording.** For retry and carried, the twin changes the *action line* as well as the observation (a take from another box). Say "only the settling step", not "only the settling observation".
4. **PRm's keep share uses realised counts.** It depends on replay outcomes in aggregate, so "never by what happened on replay" is true per episode but not literally exact. The bias is of order one over the number of retries and negligible. One sentence suffices.
5. **Exposure counts are thin.** Section 3's table was counted on 6,000 episodes and scaled; P's "7" at LR9 rests on two events. Say so, or replace it with the six-seed counts. The numbers "7 against 80" are also hard-coded in the report.
6. **Section 13 arithmetic.** 48 seeds cost about 47 GPU-hours on an L40S; 36 hours is the cost of the 36 *additional* seeds.

### Report and runs
7. With missing data, the report prints "signs differ: do not generalise" although no signs exist.
8. A difference inside the margin can still get a positive key-control message. Skip it when `also_within_margin`.
9. "The two bands are printed for every test" is true for tests 1 to 6 only.
10. The response table says implementation m4 (a written resubmission procedure) was adopted, but there is no such procedure and no `B2_runs.md`. Add it, including: remove `JOBS`; do not move the checkout, since an unfinished run refuses a new commit.
11. If readings are withheld, `B2_metrics.json` still holds the positive `says` strings. Blank them as well.
12. `LINES` is a special bash variable name. It is safe here (non-interactive, and no external command runs between building and using it), but rename it.

### Addendum
13. Three numbers are in neither JSON file: PR's own retry effect (−0.10 to +0.19), Q's LR9 seed-1 excess (−0.21), and the exact 4.57. I derived 4.57 by hand and it is right for both worlds. Add a source for the other two, or remove them.
14. "Matches the value computed exactly (4.57)" holds at LR1. At LR9 the interval (4.63 to 4.97) excludes it. Say "close to".
15. "PR should show a negative excess. Neither holds" is slightly too strong: at LR9 with an empty history PR is negative in all three seeds (−0.14 to −0.32). It is small against 4.8 and does not change the conclusion; mention it.
16. Test 8: "it could not have shown whether a principle transfers" assumes arm C does not read locks. The addendum itself lists C as not checked. Say "may not have been able to".
17. The table's PR locked minimum at LR1 is 0.045, not 0.046.

## Answers to the seven questions

**1. Were the first reviews' points fixed?** Yes, apart from the remainders above.

| Earlier point | State |
|---|---|
| Method F1 (locked not settled for the model) | Fixed in text and code: twins, registration, condition 4 |
| Method F2 / Implementation M3 (competence rule vacuous) | Fixed: sighting criterion, same for all arms, removes no run |
| Method M1 (exposure) | Fixed, except the over-claim in M2 above |
| Method M2, M3, M4, M7 | Fixed |
| Method M5 (outcome table) | Text fixed; joint rule not in code (M3 above) |
| Method M6 (infrastructure against science) | Fixed, but the new status opens the peeking route (M1 above) |
| Implementation M1, M2, M4, M5 | Fixed |

**2. Twins.** Correctly built. A twin that is still settled, or has probability zero, is redrawn, so every twin is unsettled, and its settled partner is usually settled by one cause only. The queried take, task lines and history length are identical. Goal effects never enter the registration measure. Condition 4 can fail because the *comparator* does not register, which is conservative, and the report prints each arm's value.

**3. PRm.** The exact reference is interventional. Each replay layout is drawn independently of the actions given the task, and selection uses only task and actions, so the success probability given the task, the actions and the replayed history is unchanged. B's PR stream is reproduced exactly: same seeds, same order of draws, and a test compares the text. Replacements come from the same player, conditioned on no repeat, and are replayed. The attribution rule is coded as written and can only withhold a claim. Its meaning needs M2.

**4. Gate and Slurm.**
- The gate computes only finite scores, reply probability and neutral-line sighting success. Nothing else prints or stores a goal effect during training.
- Exit codes and dependencies work in every case traced (smoke fails, a stage times out, the gate fails, a deadline passes). The exception is M1.
- The deadlines equal start-by-12:00 plus each limit.

**5. Run script.**
- The read loop, the in-place retry and the three-failure stop are correct under `set -euo pipefail`. Python's input is redirected, so it cannot eat the list.
- Both smoke resume paths work. `--stop-before-scoring` is excluded from the stored configuration, so the comparison passes.
- Time, from B's per-run L40S timings: smoke about 15 of 30 minutes (my estimate); stage 1 about 220 of 250; stage 2 about 355 of 395. Only if *every* run took 8.7 minutes would a stage-1 job lose one or two PRm runs, and stage 2 the last runs of seed 14. Neither breaks a minimum.

**6. Report.** I found no crash with zero runs, one seed, no PRm, or stage 2 cancelled. What it wrongly prints or omits is in M2 and M3.

**7. Addendum.** It is clearly labelled post hoc and changes no reading. The numbers I compared match the JSON, apart from minor points 13 to 17. Its answer on unsettled probes is **sound**: the excess is present, and largest, with an empty history, where no retry is possible; it comes from P; and it survives removing the PR seed that failed to learn.

## To do before the freeze
1. M1: the analysis refuses to run on an incomplete gate; "no training after a contrast" rule.
2. M2: reword "attributed"; mark the control uninformative for locked probes.
3. M3: joint reading per type in the report, with a test.
4. Fill the exposure table, and confirm that PRm's count of failed goal retries is close to P's in every seed.

The minor points are optional, though 2, 5, 10 and 13 are worth the few minutes. No further review is needed if only these changes are made and the tests pass.
