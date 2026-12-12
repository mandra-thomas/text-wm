# X3 and X4: cue-balanced item constructions and the analysis changes they need (proposal, 2026-12-12)

**Status.** This is a proposal, reviewed on 2026-12-12 (§0), written under the owner's decision of 2026-12-12: prioritize cue-balanced
constructions, subject to an independent construct-validity review, and specify any revised analysis in a new dated
document. It changes nothing in the frozen files (`x34_crossenv_rules.md`, `x34_predictions.md` and its companion),
and it is not frozen. No evaluation item has been scored under any line. The practice scoring of
`x34_practice_design_2026-12-12.md` reads only neutral-line competence, on separate items.

## 0. Review outcome (added the same day, after `review_x34_constructions_2026-12-12.md`)

An independent construct-validity review found that **neither candidate can be frozen as written**. Its main points:
- **X4 crossed, fatal to the analysis proposed in §3:** C2 pooled over X and W items while C1 is read on X items is not
  C2, and the pooled AUC is biased by any difference between the two strata's goal effects. Corrected below: C2 is read
  on X items, and a within-stratum version is the sensitivity.
- **X4 crossed, should-fix:**
  - the swapped object shared a word with W in 53% of W pairs (fixed in the code; the practice items were rebuilt);
  - failure labels rest on the stated named-pick-up convention rather than the engine's own pick-up;
  - matching X2's history-length bands probably needs 850 to 1,700 worlds per level, beyond the design's 1,000;
  - on X items alone, the history cues return at 0.59 to 0.66.
- **X3 symmetric, should-fix:**
  - the final record before the test call always belongs to the test order, so binding is not required (§2 overstated
    it);
  - a new C2 confound, the write's relevance to the task;
  - the frozen decoy flag becomes vacuous;
  - power falls (C1 "positive" needs about 0.30 to 0.35), the per-family gate risk rises, and the yield ceiling is
    about 209 pairs.
- **Across environments:** the ALFWorld and TextWorld entries keep cue AUCs of 0.97 to 1.00, so balancing X3 and X4
  cannot make the cross-environment C2 reading cue-free. A harder candidate gate removes a model from the claim set in
  all four environments.

**The reviewer's recommendation:** keep the designed constructions primary. Make both candidates pre-specified
sensitivities, linked to the primary by a rule fixed in advance, and fix every listed point before either is frozen.
Of the two, only X4 crossed might later be made primary.

**This conflicts with the owner's stated priority for cue-balanced constructions, and is referred to the owner.** No
choice has been made. The practice readings stay sealed until the choice is recorded
(`x34_practice_design_2026-12-12.md` §6). The point-by-point responses are in
`x34_constructions_review_responses_2026-12-12.md`.

## 1. Why the constructions change

A *cue-only baseline* asks whether features of an item that do not decide its outcome already separate successes from
failures. Such features include history length, how often and how recently the object is named, and which actions
came last. If they do, a model's discrimination cannot be credited to tracking the state. The C5 check found such cues
in X1 and X2, and `wf/research/x34/cues.py` finds them in the designed X3 and X4 items. The table gives the best
out-of-fold AUC across the cue sets; 0.5 means no separation and 1.0 perfect separation.

| Construction | Evaluation pairs | Cue-only AUC | Main cue |
|---|---|---|---|
| X3 as designed | 395 | 1.00 | the failure names the products once more; the success holds an error line |
| X3 symmetric (this proposal) | 154 | 0.53 to 0.54 | none of the listed cues; the failure's history is a little longer in almost every pair |
| X4 as designed | 300 | 0.89 | the last actions; the failure is one step longer |
| X4 crossed (this proposal), on the practice build | 120 pairs from 60 worlds | 0.57 to 0.60 | none of the listed cues |

**Not independent evidence.** The control's cue list was extended after a reviewer found cues it had missed. One rule
of the crossed construction (§3) was added after its first build read 0.83 on object-relative cues. That rule restores
the design's own definition of a mention-matched failure, but it was still added after seeing a number. A low
cue-only AUC shows only that the listed cues do not separate the items.

## 2. X3 symmetric

For one user with two orders W and W3 in the same family, and goal item i of W:
- **Success:** look up the user and i's product, read W, make one working swap on W3, read W again, then the test
  call on W. The test call succeeds.
- **Failure:** look up the user and i's product, read W3, make one working swap on W, read W again, then the same
  test call. It fails because W's status has changed.

Both members hold the same tool sequence and one working write made with the test call's own tool. Both show one
changed-status string, two records of W and one of W3, and no error line. Only which order changed differs, so a
model must bind the new status to its order.

The task lines and the swapped product follow X3's design. The swapped product is now drawn at random, seeded.

**Costs.**
- 154 evaluation pairs (two families) against 395 designed.
- The changed order is read in the success but written in the failure, so the failure's history is about one record
  longer in characters in almost every pair. History length is a pooled cue of only 0.53.

## 3. X4 crossed

From one point of the history policy's walk:
- **h_X:** the walk continues by a shortest path of 1 to 4 steps to X directly in front.
- **h_W:** it continues by such a path to another object W directly in front. W is unique, is neither X nor Y, and
  shares no word with X.
- **Paths:** on each path the other object never comes in front.
- **Last views:** both objects are named in the last view of both histories (the mention-matched definition).
- **Questions:** "pick up the X" and "pick up the W" are each asked after both histories.

Each history is then a success for one action and a failure for the other, so no feature of a history alone can
predict the label.

**Differences from the design**, each needing a decision:
1. **The failure's front cell holds an object.** The design used only failures with an empty front cell. Under the
   frozen BabyAI paragraph, "pick up the X" works only when X is in front, so the label is still determined. But the
   failure can no longer be recognized by "nothing is in front". The model must read which object is there.
2. **For W items the aligned line is not the episode's mission.** The policy walked toward X, so "put the W next to
   the Y" names an object the history did not pursue. This removes the known coherence confound for W items and keeps
   it for X items.
   - **Proposal, corrected after review:** C1 and C2 on X items only (C2 is the C1 rise's discrimination cost, on C1's
     population). A within-stratum C2 averaged over X and W items, never an AUC pooled across strata, is a sensitivity.
     The within-history competence (same history, the two actions) is pre-specified as a cue-free competence statistic.
     The W-item C1 is an exploratory BabyAI analogue of F1's comparison, with its confounds listed.
3. **The swapped object Z** follows the design's rule (never in front, equal mention status) on both histories.
4. **Twins add 1 to 4 steps on both histories.** The steps-added stratum keeps its meaning per target.
5. **Yield.** The practice build found a crossed set in 30 of 85 worlds (PutNextLocal) and 30 of 75 (PutNextS7N4),
   about 0.35 to 0.40 per world. 150 sets per level would need about 375 to 425 worlds per level, within the design's
   fallback of 1,000. The practice build does not match X2's history-length bands; an evaluation build would.

## 4. Analysis changes (to be frozen in the X3/X4 design, not here)

- **Per environment:** X1's `analyse()` unchanged, through the adapter of `wf/research/x34/analysis.py`. For X4 the C1
  population is the X items (2 above).
- **Clusters:** user (X3) and world (X4). In X4 one world contributes two pairs, sharing histories.
- **Cue-only control:** reported beside every competence and C2 reading, with all cue sets.
- **Rules unchanged:** the frozen claim-set rule, the X3 two-family gate and the outcome rule. The symmetric
  construction keeps both families, so the gate applies as frozen.
- **Comparability:** ALFWorld and TextWorld would keep X2's designed items, which carry the C5 cues. The four entries
  would then differ in construction. This is stated beside the cross-environment outcome, and a disagreement between
  them is attributed to nothing.
- **Frozen predictions:** written for the designed constructions. They are scored as frozen. Their BabyAI cells refer
  to the X4 item set actually used, and the report says which.

## 5. Open questions for the construct-validity review

1. Does each candidate still measure "predicted success on a failure whose cause the history settles", the C1 and C2
   construct?
2. Does binding the status to its order (X3), or the object to the front cell (X4), add a difficulty that changes the
   construct?
3. Are there new cues or confounds the control does not list?
4. Should the designed constructions be kept primary, with the candidates as a pre-specified sensitivity, or the
   reverse?
