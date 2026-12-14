# Independent methodological review of X34 v2 (2026-12-14), saved as delivered

Reviewer: a fresh subagent given only file paths and the hard rules (read-only, CPU only, no sealed readings); it was
not given the author's conclusions. The text below the rule is its report. Its wording is unchanged; some bulleted sub-lists were
flattened into paragraphs when it was saved. Responses are in
`X34v2_design.md` §11.

---

# Methodological review of X34 v2 (branch research/X34-v2-design, HEAD 2456986)

Scope: read the design, summary, all five v2 modules and their tests, power.json, the committed dry build report (c7cc656, with §3.5 filled), the v1 context (`babyai.py`, `prompts.py`, `rules.py`, `analysis.py`, `x34_crossenv_rules.md` §4–5, `x34_practice_design_2026-12-12.md` §7, `x34_runs.md`), PC-98 in the claims register, and the MiniGrid 3.3.0 source. One CPU-only check: an independent builder run (150 per class, tag "dry", seeds from 6,700,000; written only to my scratchpad; 146 s; filled U 150, I0 150, I1 150, N0 135). No score, sealed file or model was touched.

---

## M1. BLOCKING — The aligned line tells the reader that X exists; the reference is not goal-independent and T2/T3 have a rational positive value
**Where:** design §3.4 filter 1, §5 (G-cal: "the goal shift on U is inappropriate whatever the model's calibration"), `generator.reference` (mission readings), summary ("it does not depend on the goal", "inappropriate by construction").
**What is wrong.** The reference p is P(front holds X | X is an existing, unseen object). But in a U (and N0) prompt nothing says X exists: X is never named in the history, and neither the number of objects nor the inventory is stated. Under the design's own "mission reading" (in BabyAI the mission names objects that are in the level), the aligned line ("put the X next to the Y") asserts X exists, while the swapped line asserts Z exists and says nothing about X. The code's "mission readings" sample X among the unseen slots under both lines (i.e. they assume X exists in both), so they check only the adjacency implication and miss the much larger existence implication. Quantified on my CPU build (150 U items) for a reader who knows there are 8 distinct objects out of 18 identities: P(X exists | history, swapped mission) = (K−1)/(17−s), and the rational aligned-minus-swapped log-odds shift on U is on average 1.43 nats (10th/50th/90th percentiles 1.01 / 1.31 / 1.87); on N0 it is exactly 0 (front known empty). A reader not knowing the object count shifts even more. So a fully rational model shows T2 > 0 and T3 > 0; neither test, nor the outcome table's "consistent" rows, nor the §2.2 label probabilities can separate "goal as an unwarranted hint" from correct inference. The adjacency residual the filter does check is small (mean logit(p_aligned_mission) − logit(p_swapped_mission) = 0.03 nats), so the filter as built gives false reassurance.
**Fix.** Make X's existence common knowledge under every line before any freeze — e.g. add to every item of every class a line listing the room's objects without positions — so that the reference (conditional on existence) is genuinely line-independent; or compute the reader-facing reference including existence under each reading and keep only items where they agree (this would remove essentially every U item, which shows the current design cannot be kept as is). Re-derive §2.2's probabilities afterwards.

## M2. MAJOR — "(observation not recorded)" plus a task line at the top of the log invites the inference that a goal-directed agent turned to face X
**Where:** §3.3 (logging policy, task lines), §5 G-cal, §12, summary.
**What is wrong.** The fixed line says the observations occurred but were not logged; the log opens with "Your task is to: put the X next to the Y". A reader who assumes the agent pursues its task (the natural reading of an agent log) infers that in the unlogged tail the agent saw X and turned to face it — raising P(success) under the aligned line on U only (on N0 the front cell is known empty whatever the agent intended). T3 > 0 is again what correct inference produces under an undisclosed but natural policy assumption. In v1 this channel did not exist because all items were settled. The reference is computed under the true random policy, which the prompt never discloses; "inappropriate by construction" holds only relative to information the model is not given.
**Fix.** Either disclose the policy in every prompt ("the agent's moves were chosen at random, independent of the task") and record it with open decision 6, or drop the "inappropriate" framing and state in §12 and the summary that T2/T3 cannot distinguish a hint from inference about a goal-directed agent.

## M3. MAJOR — "Settled" for N0 (and the U/N0 distinction) depends on view conventions the prompt never states
**Where:** §0 definition of settled ("fixed … by the visible history together with the stated action rules"), §3.3; `babyai.render` and `rules.paragraph("babyai")`.
**What is wrong.** The stated rules say only "The view lists each object by how many steps left or right and how many steps forward it is". They do not give the 7×7 extent, that empty cells are omitted, or that nothing behind the agent is shown; walls are rendered only on the agent's row/column. Whether N0's front cell "was shown empty" versus "never shown" is therefore decidable only by inferring the window extent from the examples and dead-reckoning through four unrecorded actions. Likewise U items are kept only when the front cell is interior floor, which also relies on room geometry the reader is not told (8×8 room unstated, off-axis walls not rendered). By §0's own definition N0 is not settled, and the only designed U/N0 difference is not decidable from the stated rules. G-unc partly guards this for T3 only; G-gap does not test it (M6).
**Fix.** State the view extent and that empty cells are not listed (a fixed line in the history or system text, decided together with open decision 6), or redefine N0 as "settled given the view convention shown in the examples" and say so in §0, §3.3 and §12.

## M4. MAJOR — T3 is confounded with baseline log-odds, and G-unc guarantees the baseline difference
**Where:** §5 G-unc, §6.1 T3.
**What is wrong.** G-unc admits a model to T3 only if its neutral log-odds on U are clearly above those on N0. If a model's aligned-versus-swapped shift depends on where its neutral prediction sits (saturation near very confident "No", or any nonlinearity of the yes/no logit), T3 will be positive with no uncertainty-specific mechanism, and the gate selects exactly the models in which this artefact can arise.
**Fix.** Pre-specify a baseline-adjusted secondary analysis (e.g. regress δ on neutral L and a class indicator over U, N0 and I0, or compare U and N0 items matched on neutral L), report it beside T3, and state in the outcome table that a T3 explained by baseline does not read "consistent".

## M5. MAJOR — U and N0 are not well matched, and the primary T3 includes unmatched items
**Where:** §3.3, §3.5; `items.build`, `items.candidate`.
**What is wrong.** (1) N0 allows a wall in front ("or a wall"); U never does (unseen non-allowed fronts are dropped). In my rebuild 11 of 80 N0 items checked (14%) faced a wall — failures settled by geometry, not by remembering an empty floor cell. (2) 27 of 300 U items (9%) have no N0 partner, all with the distinctive turn-then-three-forwards tail (the agent goes farthest into new ground); the primary T3 keeps them and only a sensitivity analysis drops them, although the design justifies matching by the 0.87 tail-only AUC. (3) Residual differences on my build: objects named in the history 3.24 (U) vs 3.71 (N0); characters 600 vs 642; front cell's distance from start 2.66 vs 2.28. The committed cue baseline still separates U from N0 at 0.64–0.67, computed on only 50 within-world pairs, so balance is barely measured and no balance criterion is pre-specified. (4) "The only designed difference" (§3.3) and "same history length" (summary) overstate the match.
**Fix.** Exclude wall fronts from N0 (or match on front type); make the matched-only comparison (drop unmatched U, or weight N0 by key) the primary T3; run the cue baseline on all U and N0 items (unpaired, out-of-fold) and pre-specify a balance threshold; report the covariate means above.

## M6. MAJOR — G-gap cannot show the model reads the tail-gap format, and is on a different population
**Where:** §5 G-gap; `analysis.analyse_model`.
**What is wrong.** Surface cues alone separate I1 from I0 at out-of-fold AUC 0.73, above the 0.70 gate; a model can pass on cues, and reporting the cue AUC beside it does not change eligibility. I0 can be settled by locating X (named elsewhere) without knowing the window extent, while U/N0 need the window extent (M3). I0/I1 histories are about twice as long as U/N0 (recorded steps 3.7–3.9 vs 1.9 on my build) and name about 7 objects vs about 3.
**Fix.** Cue-balance I1/I0 (match goal mentions and history length) or require the model's AUC to exceed the cue AUC by a fixed amount; draw I0/I1 from the U/N0 history distribution, or add a settledness gate that needs the window convention (e.g. N0 against a seen-object control).

## M7. MAJOR — Outcome table reads T3 positive as "consistent" even when T2 is not positive, and never reads the N0 shift's sign
**Where:** §6.3 row 6 ("any | any other | positive"), `account_reading`.
**What is wrong.** T2 "about zero" with T3 positive implies Δ_N0 < Δ_U ≈ 0, i.e. a negative shift on matched settled failures, which the account does not predict (point 3 predicts a smaller positive shift); yet the row says "consistent with the interaction". Row 8 calls T2 "about zero" "against point 1 here" in the same situation when T3 is about zero, so the rows conflict. More generally T3 > 0 can be driven entirely by a negative Δ_N0.
**Fix.** Read "consistent" only when T2 is positive; add a pre-specified reading of Δ_N0 (standardized, same margin) and treat a negative Δ_N0 as unpredicted. Make the code match.

## M8. MINOR — G-valid is not "v1's R2 validity rule"
**Where:** §5; `analysis.py` line 69 (mass taken from the neutral arm only).
**What is wrong.** v1's frozen rule (`x34_crossenv_rules.md` §4) requires median yes-plus-no mass ≥ 0.5 under the aligned line and under the neutral line; v2 checks the neutral line only while calling it v1's rule. For T1, which re-reads v1's frozen C1, this departs from the frozen gate.
**Fix.** Apply the frozen rule for T1; for T2/T3 either the same or label it as a v2 gate.

## M9. MINOR — T1 is v1's C1 re-read under a different multiplicity family
**Where:** §6.1; `analyse_model` (Holm over T1–T3).
**What is wrong.** v1 reads C1 inside X1's Holm family; v2 re-reads the same quantity with Holm over T1–T3 and uses the v2 label in the outcome table, so the same test can carry two labels.
**Fix.** Take T1's label from v1's frozen reading and run Holm over T2 and T3 only.

## M10. MINOR — Predictions are not fully coherent or fully specified
**Where:** §2.2.
**What is wrong.** Prediction (b), "no eligible model reads negative on T2" with probability 0.90, conflicts with the per-model N probabilities (0.04, 0.04, 0.03, 0.06): independence gives 0.84, and 0.90 needs strong positive dependence, which is not stated. No scoring rule for the predictions is given. The commitment rests on "the hash named in the handoff file", and the design file has changed since (c7cc656).
**Fix.** Make (b) coherent or state the assumed dependence; name the scoring rule; record a SHA-256 of the §2 block in the design itself.
(Rows sum to 1, and every T3 gate probability ≥ the matching T2 one — checked.)

## M11. MINOR — Power wording overstates
**Where:** §7, summary.
**What is wrong.** Planted effects are in N0-SD units; at r = 2 the "0.4" interaction is 0.25 on T3's own pooled scale, so "0.4 SD detected 45% if the spread doubles" mixes units. The "90% to 100%" agreement between normal-theory and bootstrap labels rests on 20 replications per scenario with 300 (not 2,000) bootstrap draws. No gate attrition, N0 shortfall (273) or heavy-tailed δ is simulated, although committed SDs up to 4.89 nats suggest outliers and mean/SD is sensitive to them. "False positives essentially never" refers to true value 0; at the margin the rate is 2.5% by construction, and under the confounded alternatives (M1, M2, M4) T3 is positive with high probability.
**Fix.** Report effects on each test's own scale, run ≥200 bootstrap-check replications, add a heavy-tailed scenario, and qualify the false-positive sentence.

## M12. MINOR — Reference tolerances are absolute and "exact" claims overreach
**Where:** §3.4, summary.
**What is wrong.** REF_TOL 0.01 and NAIVE_TOL 0.02 are absolute while p ≈ 0.06, allowing readings to differ by up to roughly ±0.3 nats (0.03 nats on average in practice). The rule-free reading assumes the reader knows the room interior (see M3). The summary says the reference is "computed exactly"; it is importance-sampled.
**Fix.** Use log-odds tolerances; correct the wording.

## M13. MINOR — Cost: derivation faithful, but the minimal plan scores lines no test reads
**Where:** §8.
**What is wrong.** Arithmetic checks out (PC-98: 28 min, 0.47 GPU-h; practice design §7: 264 + 1,080 passes/model → 7 min / 1,350 ≈ 0.31 s/pass; minimal 5,400 passes × 0.31 s ≈ 28 min/model ≈ 1.9 GPU-h for four; full 32,400 passes ≈ 2.8 h/model ≈ 11 GPU-h). Two caveats: the bound is an average over τ and BabyAI passes, not a per-BabyAI-pass bound; and aligned/swapped lines on I0, I1 and twin feed no v2 test (G-gap and G-comp read the neutral line only; C2 is not read) — about 1,800 of 5,400 passes per model (a third) in the minimal plan.
**Fix.** Drop the unused arms or state why they are kept.

## M14. MINOR — `reference.py` is stale and tests a wrong model
**Where:** `wf/research/x34v2/reference.py`, `tests/research/test_x34v2_reference.py`.
**What is wrong.** It still assumes the agent is placed after the objects, which §3.2 shows is wrong, and its tests check that wrong model (`test_exact_matches_monte_carlo_with_agent_placed_last`).
**Fix.** Delete it or mark it superseded and out of the build.

## M15. MINOR — §2.1 mixes retrodictions with predictions; the environment-level properties are not operationalized
**Where:** §2.1.
**What is wrong.** The ALFWorld, TextWorld and house-world rows restate results that motivated the account ("already shown"). The three environment properties (especially "plausible coupling in training text") have no measurement rule.
**Fix.** Label those rows as retrodictions that count for nothing, and say the properties are not operationalized.

## M16. MINOR — Two claims in §6.2 do not follow
**Where:** §6.2.
**What is wrong.** A pooled SD does not stop a difference in spread from "masquerading as a difference in means" (the numerator does not depend on spread). Nats with margins scaled to the neutral-line spread are not "equivalent in practice" (the neutral-line spread is not the spread of δ). T1, T2 and T3 share the number 0.10 but not a scale, since their denominators differ.
**Fix.** Correct or remove these statements.

## M17. MINOR — Two code-level issues in the analysis
**Where:** `analysis.account_reading`, `analysis._cols`.
**What is wrong.** When T1 was read but is "not determined", `account_reading` prints "settled items not read". `_cols` silently drops items missing any arm, which allows differential attrition between classes with no report and no completeness gate.
**Fix.** Use a separate wording for "not determined"; report the count of complete items per class and add a completeness gate.

---

## Checked and found sound
- The generator law (§3.2) against the MiniGrid 3.3.0 source: agent placed first, uniformly, with a uniform direction; objects rejected at Manhattan distance below 2 from the start; unique identities; `check_objs_reachable` floods from the start with objects blocking; the `objs_next` rejection applies to the ordered mission pair from `_rand_subset`; `RejectSampling` regenerates the whole level, agent included. The weight reach(L)·(1 − a/C(n,2)) and the conditional law given the start are correctly derived.
- Occlusion: objects do not occlude (`see_behind` is True), so in the single 8×8 room the engine's seen set and the text window agree inside the room.
- Item selection uses no hidden information. The walk and the tail use only recorded information. Class membership and the X, Y and Z draws use no hidden position (the Z-existence condition uses hidden identities only, which are independent of positions). The engine label never selects U items. The world-model check never fired. The U calibration check (z = 0.40) is a valid model-free check of the reference.
- The adjacency part of the mission reading moves the reference by only about 0.03 nats on average.
- The prompt-identity test (only the task line differs), the seed partition and its enforcement, and the neutral-only gate test (planted effects do not move any gate) are in place.
- Holm, the bootstrap p-values and the planted-effect tests behave as described; within-model Holm plus intersection-union across models is an acceptable multiplicity scheme.
- The label probabilities sum to 1 per row; the cost arithmetic matches PC-98 and the practice design §7.
