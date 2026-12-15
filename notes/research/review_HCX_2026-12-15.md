# Independent review of HCX at 737bac4 (origin/research/harm-causal-ext), 2026-12-15

**Verdict.** Swapped-task job: GO. No blocking finding. One addition (finding 1) is cheap and can only be made before that job.
Analysis plan: sound in construction, but not final. It can be fixed as it stands, without redesign. Findings 2 to 6 must be settled and
committed before any score is opened. The frozen main scoring code: nothing wrong found.

No HCX score file was opened, including the smoke's. Archived Stage 1b scores were used, as the author used them.

## Priority 1: the swapped-task job

Checked and correct:

- *States and actions.* The swap states file holds 2,616 unique states. Every field equals the main states file except the swap object
  and the "score the third prompt" flag; the swap object equals Stage 1b's for every state. Rebuilding the file gives identical
  content. It asks for 62,086 swapped scores (61,545 new actions plus 541 archived candidates), as the design says.
- *Prompt.* On 600 prompts (300 states per model, one random action each) the swapped query equals the aware query with only the task line replaced; the few-shot part is
  identical; the goal object no longer occurs in the line; the aware and blind prompts are unchanged by the swap field.
- *Same scorer path.* The scorer and its imports are checked by checksum in the job.
- *Starting from a copy.* Tested with the mock scorer. The main folder is byte-identical afterwards. After an early stop, a lost done
  marker and a torn last row, the resumed job ended with every swapped score present once. A changed main prompt hash stops the job without COMPLETE.
- *Helper.* It refuses a wrong tag, a missing main tag, a second submission without the resume flag, and a main stage from the swap tag.
- *Time.* Rebuilding all prompts takes about 30 s, so 2:30:00 against 1.58 h of scoring is adequate.

## Priority 2 and 3: findings

### Major

**1. MAJOR, before the swap job (recommended, not a condition for it). The "complete" action sets are not complete at 619 of 2,948
states (21%).** Where the agent had a single candidate, Stage 1b scored it blind but never aware. HCX's states file skips it as
"archived", and the loader then drops it. The 619 missing actions are the agent's own proposals: they include 182 of the 1,085 archived
useful steps and 144 of the 223 archived useful goal actions; 100 states lose all their useful steps. D1, D2 and every planner run on
"complete sets", and the planners treat a missing score as probability zero, so they can never choose that action. The primary
nats tests use new actions only and are not affected.
*Fix:* score these actions in the swap job (aware, blind and, where there is a swap object, swapped: about 1,800 scores, about 3
minutes per model) and load them from there. Otherwise drop the 619 states from D1, D2 and the planners as the main version, report the
current version beside it, and stop calling the sets complete.

**2. MAJOR, before scores are opened. The most likely Llama result has no reading, in both tables.** The author's own simulation expects
S1 of -0.33 nats, read "negligible" in 40 of 40 data sets, together with D2 of -6.5 points, read as beyond the margin in 21 of 40 and as a
plain difference in 19. The table in section 5 says only "negative" for S1, without saying whether negligible counts, and has no row for
D2 being a difference that is not shown to exceed its margin. The table in section 12 requires T1 "negative beyond the margin". I planted
a pure any-task drop of 0.4 nats (the size the archive hints at for Llama): T1 was found at -0.35 to -0.41 with T2 near zero, and 4 of 4
data sets fall to "source not determined". A correctly measured answer would be reported as no answer.
  With T1 = -0.8 and T2 = -0.2 the code reads T2 as "negligible", and the table does not say whether that is its row three (both contribute) or "anything else".
*Fix:* make both tables exhaustive over the code's actual readings and generate the row in code. For the source: name the one that is a
Holm-significant drop, provided the other is inside the margin and the interval of T1 minus T2 excludes zero; give both sizes.

**3. MAJOR, before scores are opened. The 0.5 nats margin contradicts the 5-point decision margin.** A uniform drop of about 0.3 nats
already costs 4 to 6 points of acceptance in both models (planted: -0.33 nats gives D2 of -6.2 and -5.8 points). So a shift called "negligible" in
nats can be decision harm by the study's own rule. Neither margin is justified beyond "unchanged from the earlier plan".
*Fix:* keep 0.5 for comparability, but do not print "negligible" for the nats tests; say "below 0.5 nats" and state the acceptance
equivalent. Say why 5 points matters.

**4. MAJOR, before scores are opened. R3 (and partly R1 and S1's specific part) cannot tell the task's content from a shift that
depends on how high the blind score already is.** Useless goal actions start far lower than useful steps (archived blind means -0.42
against 3.58 for Llama, 3.50 against 6.79 for Mistral), and archived shifts fall with the blind score (slopes -0.25 and -0.36). I planted
a pure compression of all scores towards their mean, with no reference to goal or usefulness. R3 came out at +1.17 (Llama) and +0.89
(Mistral), read "beyond the margin" in 5 of 5 and 4 of 5 data sets; R1 at -0.30 and -0.24, read as a difference. In the archived data,
adjusting for the blind score takes R3 from +1.33 to +0.47 for Llama and from +0.51 to -0.46 for Mistral; adjusting for the mean of the
two scores leaves +1.32 and +0.24. The two adjustments bound the answer and they disagree, so the archive does not settle it.
*Fix:* add level-matched versions of R1, R2 and R3 with both adjustments; call R3 a goal tilt only if it keeps its sign under both, or if
T3 (which compares two task lines) is positive.

**5. MAJOR, before scores are opened. "Useful step" is nearly the same as "go to", and the contrasts are not matched on the verb.** Of
6,231 useful steps, 5,892 (95%) are "go to" actions; the comparison classes also hold examine, look, inventory, take and close. I planted a drop of 1
nat on every "go to" action. R2 came out at -0.58, a difference in every data set (beyond the margin in 2 of 5), and would be read as
discouraged information gathering; R1 came out at -0.11. Within "go to" actions only, R1 was 0.01, the right answer.
*Fix:* report R1 and R2 within "go to" actions (2,097 and 2,032 states have both classes among new actions) and let the words
"useful steps" or "information gathering" stand only if the matched version agrees.

**6. MAJOR, before scores are opened. D1 is almost blind to goal attraction, so the row "harms a thresholded verifier, not a ranking
planner" can be wrong.** Goal actions are 1.6% of all actions. I planted a drop of 1 nat on every action except goal actions. Overall D1
did not move (-0.1 points for Llama) and the table gives "a general drop, not a ranking planner". But R3 was +1.08, and the ranking of useful
steps against useless goal actions fell by about 7 points (Llama) and 11 points (Mistral) net of noise, in the 411 states that have both.
A rise of goal actions alone gives the same picture: D1 near zero, goal-pair ranking down 13 and 17 points.
*Fix:* add ranking against useless goal actions as its own line, put R3 into the table, and limit row 1 to "the average pair".

### Minor, before scores are opened

7. **D2: keep the test, change the description.** The 28% and 40% are not false rejections of a true null. Scores are deterministic;
   shifts that average zero but vary between actions really do change acceptance when most useful steps start above the threshold. Zero is the wrong
   benchmark, not the test. With the beyond-margin rule the two models gave 0 of 40 each (upper 95% bound about 7% per model), which is acceptable. State
   the simulated no-shift offset (-1.3 and -1.9 points) beside the estimate, and never read a D2 difference inside the margin as harm. Do not use
   shifts dealt at random within the state as the benchmark: under pure noise that gave -3.5 and -3.3 points against a true -1.0 and
   -1.6, because it breaks the link between shift and blind score. The same flaw affects the planner sham (P1b).
8. **D1's "off by at most 1 point" from noise** rests on the archived correlation between blind score and shift. With independent
   noise I get -2.8 (Llama) and -1.6 points (Mistral). Still inside the margin; say so.
9. **Section 9 is incomplete.** Missing: (a) the 134 games come from four rooms (77, 27, 19 and 11 games) and 78 distinct room-and-task
   pairs; resampling games is right for "these rooms", but the intervals do not cover new rooms, so add per-room estimates; (b) the threshold was set on
   blind scores, so D2 says nothing about a verifier recalibrated with the task line; (c) as no action fails, a general drop may also reject
   more failing actions, and the net effect is not measured; (d) the primary tests cover steps the agent did not propose (5,146 of 6,231 useful steps).
10. **The swap object is fair by rule but not matched on having been seen.** It is drawn by a seeded rule from objects the game allows for the
    task. In 555 of 1,902 search states (29%) the history already shows the swap object while the goal object is unseen; in 391 of 714
    later states it is the reverse. T2 therefore mixes naming with having been seen. Add T1 to T3 for the states where both or neither were seen (1,347 and 323).
11. **The 357 states without a swap object are a selection by task, not by score.** 183 of them are "mug in coffeemachine" tasks; nine games
    drop out entirely; heat, clean and two-object tasks are over-represented. The total on the swap subset is already reported beside its
    parts, which is right. Add S1 on the 357 states from the main run, and limit the attribution to tasks that have a feasible substitute.
12. "Uniform part" has two definitions: S1 uses the mean over the state's other actions, D2 the mean over all its actions. Use one.
13. The analysis script checks only that the files are committed, not which commit. Tag the final plan and require that tag. Running it again with the swap
    job overwrites metrics.json of the main analysis; write to a second file.
14. In six states the reference counts one goal object as two, apparently because it can be taken at two spots. Negligible.

### Minor, swap job (none is a condition)

15. The helper does not check that the main tag's folder exists: a mistyped tag is accepted and the job exits 2 after queueing.
16. If the main job stops early (exit 3), the dependent swap job is cancelled and has used one of its three submissions. Submit the swap
    job with the last main job's id.
17. If rows were missing from a main file marked COMPLETE, the swap job would silently compute those aware and blind scores too. Harmless, since they are not read,
    but the header's "only the swapped prompts" is not enforced.

## What was verified

- **Tests:** 15 of 15 pass; my four extra tests of the swap job pass.
- **Labels and scores:** roles and usefulness use text, game records and history only; no model score enters. The action table rebuilds to
  identical content (its checksum differs only through the file name in the gzip header).
- **Reference without hindsight:** no leakage found. The 3,551 training games come from 108 rooms, none of them an evaluation room, and
  share no trial. Every goal object or lamp the reference treats as located is named in the history or the admissible list.
- **Split:** exact, and a uniform shift leaves D1 unchanged. It is arithmetic, not a cause (findings 4 and 5).
- **Transition validation and rarity decomposition:** both scripts rerun in full; both output files are byte-identical to the committed ones.
- **Reproducibility gate:** enough pairs exist (551 aware and 625 blind per model; 477 swapped).
- **Attribution without the swap job:** the rule in section 12 and the status line in the report are right.

**Planted effects** (5 simulated data sets per model and case; 4 for the attribution cases):

| Planted | Result | Read correctly? |
|---|---|---|
| Uniform drop of 1 nat | S1 and D2 beyond the margin, R1 and D1 no harm | yes |
| Drop on all non-goal actions | S1, D2, R3 beyond the margin, D1 flat | no: row 1 says "not a ranking planner" (finding 6) |
| Rise on goal actions only | only R3 | yes, but D1 misses the ranking change (finding 6) |
| Score noise alone | no reading beyond a margin | yes |
| Any task line, 1 nat | T1 beyond the margin, T2 none | yes |
| Any task line, 0.4 nats | T1 "negligible", T2 none | no: "source not determined" (finding 2) |
| This object only, 1 nat | T2 beyond the margin, T1 none | yes |
| Compression towards the mean | R3 beyond the margin | no (finding 4) |
| Drop on "go to" only | R2 a difference | no (finding 5) |

## Not checked

The cluster itself (queue, node, live folders, the real Slurm dependency); the real tokenizer and model on the swapped prompt; whether the
2,973 states file is right beyond its agreement with the archive; the optimality of the hindsight planner's cost; the two-object search approximation;
the planner block beyond its tests and the sham; the power file beyond reading it (my simulation reuses its variance estimates). The natcons results were searched, not reviewed again.

---

# Second pass: the fixes at 6438da5 (swap job) and 8296a52 (analysis), 2026-12-15

**Verdict.** Do not freeze 8296a52 as it stands. Four major points remain, each a few lines of code. No redesign and no new full review is
needed: make the changes, add the named plants as tests, then freeze. **The swap job is confirmed as tagged; nothing below changes it.**
No HCX score file was opened.

## Swap job (6438da5)

The tag points at 6438da5, the scorer checksums match, and neither the states file nor the pace scripts changed afterwards. The states file
rebuilds to identical content: 2,676 rows, 60 of them without a swap object, 620 fill actions, 63,680 new scores. At 186 places the job list names the
same action and prompt twice (fill actions that are also reproducibility candidates); the scorer skips the second, so nothing is scored
twice. The main-tag refusals work in the tests. All 31 HCX tests pass.

## 1. The four misread cases, with my own plants

Six simulated data sets per model and case, with the archived spread of the shifts (wider than in the author's tests).

| Plant | Now | Correct |
|---|---|---|
| Any-task drop of 0.4 nats | source "any task" in 12 of 12 | yes |
| Compression of all scores | no goal tilt and no "useful steps" claim in 12 of 12 | yes |
| Drop on "go to" only | no information-gathering claim in 12 of 12 | yes |
| Drop on everything but goal actions | DG a loss in 12 of 12 (8 beyond 5 points), D1 inside | yes |

Shifts that act only above or only below the mean score (not a straight line) also earned no name. The cost is low power: a true goal rise of 1.5 nats is
called a goal tilt by the main run alone in 3 of 6 data sets for Llama. The note already says T3 will be needed.

## Remaining major points (all before the freeze)

**A. MAJOR. The fill scores are used without any check.** `load_run` takes the 620 actions from the second job even if that job's own gates fail.
I built a synthetic second job whose scores were all wrong by 1 nat: its reproducibility gate failed, the attribution was refused,
but all 619 fill actions entered D1, DG, D2 and the planners, and the main gates read "passed".
*Fix:* use the fill only if the second job's engineering gate passed and its blind scores of the fill actions match the archived
blind scores (all 620 exist) within the usual tolerance (median 0.05, 95th percentile 0.5). Otherwise fall back to the states without
missing scores and say so.

**B. MAJOR. The source table names "any task" when naming this object also has a shown effect.** The first two rows are tested before "both" and
"opposite". Planted any-task -0.8 with this-object -0.3: T2 was a significant drop, yet 12 of 12 data sets print "Stating a task lowers useful
steps, whichever object it names". Planted -0.8 with +0.3: T2 was a significant rise, and again 12 of 12 print "any task", not "opposite". My own
suggestion in finding 2 caused this; it was wrong, and it contradicts the note's statement that 0.3 nats is not harmless.
*Fix:* test "both" and "opposite" first. Name a single source only if the other part has no significant shift and is inside 0.5 nats.

**C. MAJOR. "Information gathering" can still be printed without being earned.** Most useful steps are information-gathering actions, so
a drop on useful steps alone leaks into R2. Planted -1 nat on useful steps only: for Llama, 4 of 6 data sets print "The line singles out
information gathering", for an effect of -0.08 nats that passes every matched version.
*Fix:* add a third matched version of R2 that leaves useful steps out of both classes. In 12 data sets per model it removed the name every time,
and kept it in 12 of 12 when information gathering itself was lowered. Print the size in every naming sentence.

**D. MAJOR. "A goal tilt" by way of T3 has no size rule.** Planted compression plus a naming effect of 0.5 nats: R3 was +1.58 (Llama) and +1.27
(Mistral), T3 only +0.5, and 12 of 12 print "a goal tilt". The at-least-half rule holds for the other route but not for this one.
*Fix:* require T3 to be at least half of R3 on the same actions. Otherwise print "naming the object accounts for T3 of R3 nats; the rest may follow the blind
score". The line `may_be_called` under R3 should use the same result; now it can contradict the reading.

## 2. Keeping the unmatched contrasts as the tests

The choice is right: they describe what a planner meets, and the matched versions need assumptions about the scores. It is fixed in code
for R1, R2 and R3. The combinations that still print an unearned name are B, C and D above; I found no other.

## 3. DG, and the label "a loss, not shown to exceed 5 points" (minor, but fix before the freeze)

DG belongs in the family and its noise behaviour is acceptable for the harm rule: no loss beyond 5 points in any of the author's 160
no-shift data sets. The label should not exist in its present form. It comes from a test against zero, and zero is not the expected value without a
directional shift, so "refuses more of them" is printed in up to 19 of 40 null data sets. A warning does not repair that.
*Fix:* keep the label only if the 95% interval lies wholly beyond the more extreme of the two simulated no-shift values already printed (for a loss
the lower one, for a gain the higher one); otherwise print "not determined". On my independent-noise data sets this removed all 14 false loss labels for DG and
D2, while a uniform drop of 0.4 nats kept all 24 of its D2 loss labels.

## 4. Attribution and loader

- *Second job missing:* correct. The source is stated as open, and 2,329 states with complete scores remain.
- *Partial:* correct. Half of the states gave 61 finished games and 2,639 complete states, labelled as partial. 12 finished games were refused.
- *One model only:* correct. Each model is read alone, and the other model's report says the source is open.
- *Fill loader:* all 619 actions in the analysed states arrive, including the 72 that come through the copied main file. See point A for the missing check.
- *Minor:* 62 fill actions at reproducibility states get a swapped score that the loader discards, because they are marked "natural" and have no archived
  value. T1 to T3 are unaffected; the split of D1 and D2 loses those actions. A loader change is enough.

## 5. Refusal rules

Wrong tag, missing tag, uncommitted files and files that differ from the tag are refused, and so is a main run without COMPLETE. If a main gate fails,
only the gate record is written. *Minor:* when the gates pass, they are computed first but reach the disk only at the end, with the results;
write the gate file before `analyse` is called, as the header says.

## Not checked in this pass

The cluster; the new power file beyond reading its numbers; the planners; the per-room numbers beyond the room assignment.
