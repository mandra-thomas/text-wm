# Confirming check of the revised X3/X4 design (branch research/X34-design at 8ab365b)

## Confirming check (2026-12-08), summary of findings as relayed by the coordinator

The reviewer's verbatim text was not found on disk; the reviewer's scratch directory
(`review_x34/v2/` in the session scratchpad) holds only rerun logs and outputs (`babyai_v2.log`,
`babyai_v2_rerun.json`, `tau_v2.log`, `tau_v2_rerun.json`). What follows is a faithful summary of the findings as the
coordinator relayed them.

**Verdict.** B1, B3 and most should-fix items of the first review are resolved; B2 and B4 only partly. The stage is
buildable.

**Urgent, before any X2 score is read** (X2's smoke and full run were queued):
1. Freeze the cross-environment rules under their own annotated tag: the action-rules paragraphs (after points 3 to 5),
   the claim-set and outcome rules (§6.3–6.4), and the rules-stated arm's definition. The arm is scored on X2's frozen
   items, so unless these are frozen before X2's results are read, its readings cannot be called confirmatory. If the
   paragraph fixes take time, freeze §6.3–6.4 and the arm first and the paragraphs before X2's full run; X2's smoke
   reads no contrast and does not count.
2. Add a dated companion file to the predictions, named as the frozen file allows, tagged before any X2 score. It must:
   credit the account only on the conditional size and ordering predictions, scoring the label table for calibration
   only; define a no-moderator baseline for the binary predictions; score "BabyAI below the same model's ALFWorld"
   against the rules-stated ALFWorld arm, not X2's frozen reading; map the new outcome labels ("shift on average, not in
   every model", the "single model:" prefix); define the ordering when BabyAI is unreadable or the claim set is empty;
   replace the half-hit tie rule with something proper under Brier scoring; note that the ordering cannot separate the
   familiarity account from "BabyAI is the easiest determination"; and fix the incoherence between the claim-set table
   and the per-cell gate probabilities.

**Design fixes:**
3. The rule paragraphs must cover the preconditions of every action in the items and examples (TextWorld close,
   examine, look; every action in ALFWorld's S episodes), or the coverage rule must be narrowed explicitly.
4. BabyAI's paragraph should be a semantic rule ("only the object in the cell directly in front can be picked up"), not
   the literal "listed at '1 step forward'" recipe. ALFWorld's "move X to R" needs R open. Add an engine audit: every
   stated rule's prediction must equal the engine outcome on every history step and test action, in every environment.
5. State beside any comparison with X1 that the cross-environment claim is about acting under stated rules.
6. X3 length: do not pad. Pre-specify two descriptive checks: C2 recomputed with the decoy-write twin as the success
   member, and the slope of the per-item goal effect on history tokens. If the decoy contrast's C2 direction differs
   from the primary's, report X3's C2 as length- or write-sensitive.
7. The decoy twin stays descriptive. Pre-specify the flag "binding of status to the order not shown" for a claim-set
   model whose neutral-line AUC of decoy against failure is below 0.70.
8. Implement the max(1, q) floor in `outcome_k`, with a unit test of the identical-estimates scenario.
9. X4 world counts: raise to 300 (minimal) and 600 (full) per level, or state a fallback rule. The builder must enforce
   "Z never in the cell in front".
10. ScienceWorld: add that it passed both 300-item thresholds and failed only the three-class diversity rule.
11. X3 per-user cap: use a seeded draw before building, not the first orders by id; note that the sizing extrapolates to
    a larger design.

**`generalization_strategy.md`:**
12. Criterion (a): define the core grid by a rule; list the cells already read, including OLMo-2 negative in raw
    transcripts at every stage (Workstream C), since a grid that silently excludes them would be selection by known
    effect. Replace "positive wherever determined" with at least one determined positive cell per level of each factor
    plus a cap on the undetermined share. Replace the per-factor Hartung–Knapp requirement, unreachable with two levels
    (t = 12.71), with something attainable, or state that it is unattainable and drop it. Give the probability the
    frozen predictions assign to a claim set of three or more models.
13. Criterion (b) is in practice reachable only through negative readings; say so.
14. Add a precedence rule for (b) against (e) (the OLMo lineage could satisfy both), and a row "grid not covered:
    boundary conditions only" for the likeliest realistic outcome (one model positive, the others undetermined or
    failing gates).
15. TextCraft round 3 is interim (3 of 6 models filed); relabel it as interim, not confirmatory.
16. Small corrections: option A's cost is 18 to 34 GPU-h, as in the design; the rules-stated arm is in §3.1, not §4.5.

**Point 15 was checked and is incorrect.** The reviewer read the superseded interim note. The final round 3 results are
on main at 25a3e21 (`notes/textcraft_r3_results.md`, "final, 2026-11-27"), which replaces the interim reading of
2026-11-25. Round 3 stays confirmatory, described with its final verdicts: core family, the penalty's replication
partial (supported for Ministral-3-8B, rejected for Qwen3.5-9B, inconclusive for Gemma 4 12B); extension family,
rejected (Qwen3.8-27B and Gemma 4 31B have the penalty above zero); the older-against-newer Gemma pair differs (the
penalty is gone).

**One further correction to point 10, from the committed yield report.** The ScienceWorld probe passed both 300-item
thresholds (719 items; 326 with a valid swap) and the four-family threshold, and failed two rules, not one: the
three-class diversity rule and the 70% valid-swap rule (45.3%; `sciworld_yield_report_2026-11-20.json`, fields
`PASS_3_classes_ge_10pct` and `PASS_70pct_swap`, both false). The design note states both.

No further review is needed for these responses unless they depart from the points above. The responses are listed in
`x34_design.md` §15.

## Coordinator check of tag precedence (2026-12-08 03:25 EST)

Checked on ICE with `sacct` and a file search under `research/X2/`. No X2 GPU job has ever started: 7612890 and 7612891 were cancelled before they started, and the only X2 jobs that ran were CPU builds and dry runs (7606461, 7606574, 7608963, 7633589 failed, and 7633786, the raw-transcript dry run). No X2 score file exists. Both tags placed at 03:21–03:22 EST (`research-X34-crossenv-rules-frozen-2026-12-08`, `research-X34-predictions-companion-frozen-2026-12-08`) therefore precede any X2 score, and so does the earlier predictions tag.
