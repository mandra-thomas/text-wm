# Response to the independent review of PB-E3.0 and PB-E3b-0 (2026-12-22)

The review is saved verbatim in [review_PB_E3_2026-12-22.md](review_PB_E3_2026-12-22.md). All findings were accepted.
Every number the reviewer computed was reproduced by the revised scripts before it was quoted.

| Finding | Severity | Response | Where |
|---|---|---|---|
| 1. Arm (a) also differs in exploration rate; its higher R misread | blocking | Accepted. Matched-exploration control added to the predictions script (R 0.264 overall, 0.230 on lengths 1 to 5, reproducing the reviewer's values); premise point 3, the explanation, the posterior ranges (both task lines) and the E3a needs rewritten; plain-words description of arm (a) amended. The rule verdict for arm (a) as defined is unchanged (it was defined before computation). | record sections 1, 2, 4.3, 5 |
| 2. "Computed after the push" asserted, not evidenced | major | Accepted. Status lines now state what git shows (order of commits and push times) and that the rest rests on the author's account; the forward reference to the E3b-0 note is disclosed. | record status line, section 6; reanalysis status |
| 3. Absolute reading conflicts with the plan's signed E3b gate | major | Accepted. Section 3 now states that under the plan's signed gate arm (b) fails and under this record's absolute reading it passes, that a step arm can no longer separate source inference from local treatment, and that the choice is the owner's. Section 0's interpretive paragraph is marked as this record's addition. | record sections 0, 3 |
| 4. Tagged arm pass uninformative; leakage scale | minor | Accepted. Marked "not informative"; exact R at 0.5%, 1%, 2% added (0.066, 0.114, 0.183) and the E3e margin note restated on that scale. | record sections 2, 3, 5 |
| 5. Posterior description one-sided | minor | Accepted, within finding 1's rewrite. | record section 2 |
| 6. Monte Carlo: one-step only, small counts | minor | Accepted. Groups now need expected success and failure counts of at least 5; a per-sample check on three-step histories added (own-formula z 0.26 to 1.67; other formula directional z −25.7 and +53.5). | `pb_e3_mc_check.py`, record section 2 |
| 7. Stored-reference check not independent | minor | Accepted; labelled a consistency check. | record section 2 |
| 8. Reanalysis lacks the probe hash check | minor | Accepted; assertion added. Output unchanged apart from the new fields. | `pb_e3b0_reanalysis.py` |
| 9. "Indistinguishable from zero" wording | minor | Accepted; reworded. | reanalysis section 3 |
| 10. Within-length regression; shortfall argued in R | minor | Accepted. Fixed-length regression and R by length added to the script and the note (reviewer's values reproduced); the caveat narrowed. | reanalysis sections 3, 4 |
| 11. Wording | minor | Accepted (H-local phrasing, section 4 heading, exploration mismatch named). | both notes |
