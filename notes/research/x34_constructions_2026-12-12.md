# X3 and X4: cue-balanced item constructions and the analysis changes they need (proposal, 2026-12-12)

**Status.** This is a proposal, written under the owner's decision of 2026-12-12: prioritize cue-balanced
constructions, subject to an independent construct-validity review, and specify any revised analysis in a new dated
document. It changes nothing in the frozen files (`x34_crossenv_rules.md`, `x34_predictions.md` and its companion),
and it is not frozen. No evaluation item has been scored under any line. The practice scoring of
`x34_practice_design_2026-12-12.md` reads only neutral-line competence, on separate items.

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
   - **Proposal:** C1 on X items only (the mission line, as everywhere else). C2 and competence on X and W items
     pooled, where the construction's balance holds. The W-item C1 is a pre-specified, exploratory coherence contrast.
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
