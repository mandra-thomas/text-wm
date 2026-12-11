# W8 planner study: confirming methodological review

**Date.** 2026-12-11. **Reviewed.** The revised design note (working tree on top of 0da3dc6), the W8 code at 0da3dc6, and the
design-stage simulation. No stored model score was opened; nothing was read from the run archive.

**Verdict: freeze, once the four SHOULD-FIX items below are edited into the note.** All four blocking findings are
resolved and I found no new one. The items are wording and reading rules. None needs a new run or another review.

## 1. The four blocking findings

| Finding | Status | What remains |
|---|---|---|
| 1. PR as control | Resolved | T2 now uses Q, whose training histories match P's, and counts only retries and locked boxes. See S1 and S2. |
| 2. Go/no-go rule | Resolved | The vacuous and underpowered conditions are gone and each failure has its own reading. See S1 and S3. |
| 3. Detectability table | Resolved | Independent errors are used. Its values are lower than my hand calculation because the outcome is now expected success (per-episode spread 0.13 to 0.19, not 0.5). |
| 4. Contradictory readings; task line untested | Resolved | T3 tests the task line. One small inconsistency remains (M1 below). |

## 2. Remaining SHOULD-FIX items

**S1. A null is read as "no cost" even when the control fails.** The control check guards only "T1 worse". If PR is also
a poor model here, P and PR can both lose many points and T1 reads "no difference" (explanation C). T2 and T3 can be null
in the same way. Yet section 9 then says "no cost above 2 points in this planner", and section 8 step 1 says the bias
"costs nothing". Step 1 also counts "T1 better" or "T3 better" as a reason to continue.

*Fix.* Add a section 9 row, "T1 no difference, control check fails: uninformative". Change the all-null reading to "no
difference above the margins between these models", with P's own cost against the exact planner beside it. In step 1, stop if no test
is worse *or* not determined, and say that a null with a failed control check is not a finding that the bias is free.

**S2. T2 worse does not by itself show optimism.** A noisier predictor also retries more. Raising a planted predictor's
error from 1 to 2 nats, with no excess, adds 0.075 strict settled-failing takes per episode (1,000 episodes), above the
0.05 margin. Q's labels have no sampling noise, so a smaller error spread in Q is likely. Section 9 says "learned optimism".

*Fix.* Read T2 worse as "P's predictions on settled failures reach decisions". Call it optimism only if P's mean log-odds on
settled queries exceeds Q's in every seed; the analysis already records this. Replace "removes it" with "reduces it". Add
the missing "T2 better" row, and a sentence on T2's precision, since section 5.3 covers only the cost tests.

**S3. The consequence gate turns on the assumed floor, and is undefined where section 8 uses it.** In the simulation, the
same 2-nat excess adds a strict take in 26% of episodes with a 2% floor and 3.4% with a 0.5% floor, either side of the
10% rule. Section 8 step 2 applies it in ALFWorld, where there are no exact probabilities and no floor, and calls it a
CPU check although it needs the agent's own episodes.

*Fix.* State the floor and noise in section 7, and that both exposure gates were already seen to pass on these episode
sets, so they are consistency checks. For step 2, define it on a logged agent run: the share of episodes in which adding
2 nats to the world model's own scores on determined failures changes the chosen action to one of them. Also say that
ALFWorld's existing agent failed the nearest available measure (41% and 39%), so the present status is NO-GO.

**S4. "T1's expected size is about 6 points" is still stated as fact.** That is a *perfect* learner's cost. Section 2
quotes B's far weaker length-matched value, but the precision paragraph ignores it.

*Fix.* Write "if the trained models matched a perfect learner, about 6 points; B's results at these history lengths suggest
it may be smaller", and point at the 3-point row.

## 3. The parts you asked about

- **T2 against Q.** Sound. P and Q give settled takes the same label, so a difference has to be learned from the uncertain
  takes. See S2 for the reading.
- **T3.** Sound as a statement about these models. It does not show that *privileged training* makes the task line
  costly, because no other arm is run without the line. Say so, or run PR without it if time allows. Also state that all
  three tests share the same three P runs, so one unusual P seed moves all of them.
- **Expected success.** Sound: the predictor sees only the history, so the sum is unbiased now that the probabilities are
  exact. I reproduced the precision table at a spread of 0.18. If the models' errors are larger (0.26), the 3-point, no-seed-spread
  cell falls from 88% to 64%.
- **2-point margin.** Acceptable and justified.
- **T1 by looks.** The discriminator holds. With planted level optimism the cost is flat across zero to three looks (5.7,
  7.2, 7.6, 7.6 points), and with noise alone it shows no decline (8.8, 9.0, 6.6, 11.5). The three-look cell has few episodes.
- **Section 8.** Workable after S1 and S3.

## 4. Section 12

The declined suggestions are reasonably declined. Three entries overstate:

- **M5.** "The simulation shows it differs little" is not true of level optimism: 6.2 points at threshold 0.5 against 4.2
  at 0.7. Give the budget as the reason.
- **M8, M9, M12** are partly adopted; S4, S1 with S2, and S3 complete them.

## 5. MINOR

- **M1.** Explanation A1 predicts "no difference" for R, but a perfect learner of R's data costs 2.1 points. Say "near
  zero (2 points at most)".
- **M2.** Section 8 says each step is cheaper than the next, but step 3 needs agent episodes and step 4 only the house.
- **M3.** Step 4's failure reading, "does not reach decisions", should be "costs less than 3 points or is uncertain".
