# Response to the independent review of the PB-COR results note (2026-12-22)

Review: `notes/research/review_PB_COR_results_2026-12-22.md` (commit 291429c). Revised note:
`notes/research/PB_COR_results.md`; line numbers below refer to the revised note. No frozen reading, label, design text,
frozen code or cluster file was changed. Every number added in the revision was computed by the exploratory script
(`notes/research/PB_COR_analysis/exploratory/pbcor_exploratory_split.py`, new section 6, which imports the frozen analysis's
own `load`, `stats_of`, `arm_parts`, `classify`, `p_greater` and `p_within`), is written under
`exploratory.json["posthoc_review_2026-12-22"]`, and is labelled post hoc. Sections 1 to 5 of `exploratory.json` are
unchanged (checked key by key against the committed file); the recomputed per-condition readings equal the frozen ones for
all 24 conditions. `exploratory/SHA256SUMS` was regenerated; the frozen `SHA256SUMS` still verifies.

A summary of what the study shows, what it does not show and the exploratory findings now opens the note (lines 12 to 40).

## Major findings

**M1 (held).** Verified: observational soft targets pass four informative-world parts with p 0.0048, 2.6e-22, 1.7e-07 and
1e-06, and the uninformative accuracy parts with p 0.0025 and 0.00019; the planted rates list "partial (direction only)" only
for the uninformative world. The chance attribution is removed. The note now reports a finite-learner accuracy gain that
removes none of the inappropriate share, says that the derivation did not predict the reading, and adds one finding the
review did not make: the positive selectivity contrast comes from the statistic, because the matched factor is 1.03 (an
enlargement), so the rival is worse than ordinary training (+0.030, +0.011 to +0.049) while the condition's own group error
equals ordinary training's (+0.007, −0.021 to +0.035). Lines 380 to 399; summary item (3), line 36.

**M2 (partly held).** Verified the per-kind values and sign counts. The pooled pass does rest on locked boxes: by kind, the
equivalence part holds for all three kinds (p at most 4.3e-04) and the contrast holds on locked boxes only (p 4e-12; retries
0.99; seen elsewhere 0.24). The note now scopes the pass as "within 0.25 nats of zero on every kind, and below ordinary
training on locked boxes only" (lines 304 to 313). One part does not hold as worded. In the uninformative world the
exact-weights model is not "worse on retries" in the sense of being further from zero: its retry effect is +0.05 (−0.003 to
+0.11), inside the margin and nearer zero than ordinary training's −0.19 (−0.39 to +0.01). The signed contrast reverses
because ordinary training's retry effect is slightly negative. The note says "above it, in signed terms, on retries" for both
worlds and states that the retry effect is large, outside the margin, only in the informative world (lines 315 to 326, 433 to
445). The uninformative settled-take regret (1.53 against 0.75 points) is added to P4 (line 352) without a causal link to
retries.

**M3 (held).** Verified: ordinary minus exact −0.16 (−0.35 to +0.03), 11 of 26 seeds positive. Now "not shown to be smaller
... the point estimate is larger (+0.49 against +0.34), but the interval does not establish that direction" (lines 315 to 318);
the kind-level statements, which the intervals do establish, follow.

**M4 (held).** Verified the within-kind contrasts and added post hoc tests: one-sided p 0.23, 0.078 and 0.014 for the three
weightings; paired differences put each about 0.08 below the same-information player and about 0.04 below observational soft
targets (intervals below zero), and not distinguishable from the penalty. (The review's "below the penalty" holds for point
estimates only; the note does not claim it.) The matched factors show what the frozen selectivity reflects: the weights scale
ordinary training's take effects by about 0.4 and its look effects by about 1.3, as the clean-data models do (0.26 and 1.46).
The summary (lines 14 to 24) and P1 (lines 210 to 223) now say that "selective" here means moving dependence from takes to
looks as a correct model does, and that it does not mean correcting the pattern within a kind; the scope (informative world,
one learner, one world family, hidden information needed) is stated in the same paragraph.

**M5 (held).** Verified: inappropriate share 1.07 against 0.92 (difference +0.15, +0.11 to +0.18), legitimate share 0.66,
divergence 0.114 against 0.098, settled effect 1.82 against 0.40, and the same direction in the uninformative world. "As the
identification argument predicts" is replaced by a paragraph saying that the model got worse on every measure, which the
derivation did not predict; the gradient-clipping interaction is labelled a hypothesis (lines 269 to 280).

**M6 (held).** Verified on the frozen `classify`: for the randomized line, neutral-line divergence 0.069 against 0.032
(p 1.2e-19), overall divergence 0.098 against 0.098 (p 0.48), Brier lower (p 0.013). Section 2 now defines the label "loss of
competence" (neutral-line divergence significantly worse than ordinary training's and not both accuracy measures better) and
the per-model competence rule (neutral-line divergence on uncertain takes at most half a base-rate predictor's and level area
under the curve at least 0.9, in 75% of seeds), and says they are different rules (lines 136 to 154). Section 3 and P2 point to
the definitions (lines 169, 256 to 259).

**M7 (held).** Verified: area under the curve 0.77 (0.76 to 0.78) for the lead, no seed at 0.90; P4 now gives it next to the
result, with ordinary training's 0.88, which also falls short of 0.90 in 21 of 26 seeds (a point the review did not make), and
the uninformative values (lines 340 to 347). "The planner gains from the removal of the inappropriate part" is replaced by what
is established (lower information regret in both worlds), and the attribution to the removed share is labelled a hypothesis
among three untested differences (lines 358 to 362).

## Minor findings

- **m1 (agree).** The tagged-mixing reading is quoted verbatim with its bracket, and the bracket explained (line 246).
- **m2 (agree).** Recomputed post hoc with the unweighted mean: the review's values reproduce, and every per-condition reading
  in both worlds is unchanged. Logged as a deviation of the code from the design text in `PB_COR_runs.md` (new 22 Dec entry);
  the code is unchanged. Note line 490 and issue 6 (line 549).
- **m3 (partly agree).** The untested equality is replaced by "similar fractions (point estimates; no test compares the two
  reductions)", with kept fractions 35% and 33%, 24% and 26% (line 262). The review's last clause, that both shares match their
  perfect learners' values, holds for the inappropriate shares (0.33 against 0.345; 0.22 against 0.232) but not for the
  legitimate shares (0.28, 0.26 to 0.30, against 0.390; 0.23, 0.21 to 0.24, against 0.277); the note says so.
- **m4 (agree).** The retry effect is described as indistinguishable from zero and floor-dependent; "opposite sign" is removed
  from section 6 and issue 5 (lines 433 to 438, 546).
- **m5 (agree).** The reference is given: 0.27 below the exact value of 1 and 0.12 (0.06 to 0.18) below ordinary training's 0.85,
  about 14% (line 252).
- **m6 (agree).** All four versions are given in a table with the reading of which is best by which measure (lines 401 to 414).
- **m7 (agree).** Reworded and all three keys cited (line 201).
- **m8 (agree).** "Is present without the task line; this does not show that the task line contributes nothing" (line 471).
- **m9 (agree).** The caveat lists all clipping shares (line 507), and P2 uses the transcript-only share (line 278).
- **m10 (agree).** The five partition parts and the split of wrong information are listed (line 131).
- **m11 (agree).** Labels and the test structure are defined in section 2 (lines 136 to 154).

## Runs record

`notes/research/PB_COR_runs.md`, entry of 22 Dec: "646 of 676" and "30 unfinished" corrected to 645 and 31, with the evidence
(archived unit records: job 7875131 on 645 units, 7879260 on 31; resubmission log "41 to run", 10 preparation and 31 condition
units). The rest of the entry is unchanged. The note's provenance section and issue 4 say the record is corrected.

## Response to confirming review

All findings of the confirming review of 2026-12-22 are accepted. Line numbers refer to the note after this revision. Every
number added is taken from `metrics.json` or `exploratory.json`; no analysis was added and no frozen reading or label changed.

- **R1 (agree).** "More accurate" is qualified as "over the three lines together (under the neutral line alone they are less
  accurate: divergence 0.060, 0.050 and 0.052 against 0.032; post hoc)" (lines 17-19). "They cut it on take questions and
  enlarge it on look questions" is labelled "(post hoc)" (lines 21-22). "The one passing unit is below ordinary training on
  locked boxes only" is labelled "(post hoc)" (line 31).
- **n1 (agree).** "Does not differ" is replaced by "is not shown to differ", with the interval and the note that it does not
  exclude an own improvement of nearly the whole contrast of 0.023; the sentence adds that the factor exceeds 1 because the
  legitimate share is larger (+0.098) at an unchanged inappropriate share, so the statistic works as defined (lines 397-402).
- **n2 (agree).** The selectivity-contrast definition adds: "It can also be positive when the matched rival is an enlargement
  of the ordinary model rather than a shrink (section 5)" (lines 120-121).
- **n3 (agree).** Observational soft targets are described as a condition "whose within-kind value is itself raised by an
  enlarging rival (its take factor is 1.04; section 5)" (lines 220-222).
- **n4 (agree).** "Lie near" is replaced by "lie slightly below [...] by about 0.02, and both intervals exclude the derived
  values", with randomized line 0.326 (0.310 to 0.341) against 0.345 and penalty 0.217 (0.210 to 0.223) against 0.232
  (lines 268-270).
- **n5 (agree).** "Every measure" becomes "every probe measure" in section 4 and in summary item (2); section 4 adds the
  planner values (information regret 9.03 against 9.09 and 4.62 against 4.66 points; premature-take regret 2.04 against 2.38)
  (lines 38, 276-278).
- **n6 (agree).** The retry direction is removed: neither retry effect is distinguishable from zero on its own (ordinary
  −0.19, −0.39 to +0.01; exact weights +0.05, −0.003 to +0.11), only their difference is (lines 315-317).
- **n7 (agree).** The value list names all three conditions: same-information player 0.012, replay 0.024, interventional
  soft targets 0.009 (lines 494-495).
- **n8 (agree).** "As a correct model does" becomes "as models trained on correct targets do" (lines 224-225), and "A correct
  model enlarges [...]" becomes "Models trained on correct targets enlarge [...]" (lines 499-500). The same wording in the
  summary ("the way a correct model does") is changed in the same way (line 21).
