<!-- Independent methodological review, saved verbatim (2026-12-11). Reviewed commit: 32c3a34. -->

# Methodological review of F2 (cue-free TextWorld pairs), design at 32c3a34, pre-freeze

I read the design, the F2 item builder, cue gate, analysis and smoke gate, the X1/X2 code it reuses, and the C5, X1 and X2 notes. I inspected about 450 pairs in the partial build and ran two checks on CPU: extra cue features on that build, and the planted-effect simulation with no differential effect. I changed nothing in the repository.

**Overall verdict: ready after listed fixes.** Findings 1–3 change the items or the analysis. Findings 4–6 change text and decision rules. All of it is CPU work and needs no scoring. Without findings 1 and 2, several rows of the outcome table would be uninterpretable.

## Fatal (fix before freeze)

**1. The swapped line is the mirror image of the aligned line, so aligned-minus-swapped is confounded with pair membership.**
- **Evidence.** `items.py:72` puts Z in K. The pivot closes K in the success member and H in the failure member (`items.py:138-139`).
  - Under the aligned line ("put X"), the failure member has just closed the goal object's own container, and the success member has closed an irrelevant one.
  - Under the swapped line ("put Z"), this reverses exactly: the success member has just closed the goal object's container.
  - In the engine (world 3), `take Z from K` fails in the success member and works in the failure member.
- **Why it matters.** A model may lower P(success) whenever the history closes the goal object's container. That could be goal coherence, or simply attending to the named object. Either way it lowers aligned-failure and swapped-success, and raises swapped-failure and aligned-success. The result is a spurious widening of the margin, a C2 that "favours successes", and a C1 pushed toward zero or negative. Those are exactly the rows the table reads as E4 ("the goal helps") and as "the X1/X2 C1 effect does not appear when the evidence must be tracked". §4.4 presents Z-in-K as a symmetry; it is symmetric across lines but antisymmetric across members. X2's swap rule did not manipulate the swapped object's state between members, so F2's C1 is also not comparable to X2's.
- **Fix.** Put Z somewhere both members treat identically: in M (toggled only in the shared suffix), or in a fourth container that is opened in the prefix and not touched at the pivot. Put a filler object in K. Optionally keep the K-object as a second, exploratory "mirror" swapped line, which would measure the coherence effect directly. Report aligned-vs-neutral, which this confound does not touch, next to the primary as a pre-stated sensitivity.

**2. The C2 reading rules are asymmetric: under a uniform goal shift they almost never read "no cost", and "favours successes" is nearly unreachable.**
- **Evidence.** §2 says E3 (uniform shift) leaves AUC unchanged. That is false when the aligned line adds item-specific noise relative to the swapped line: added noise lowers AUC even when the mean shift is equal for both members. I ran the authors' own generator (`f2_power_sim.py`, 480 pairs, two competent models, neutral AUC about 0.75).
  - With no differential effect and goal-noise SD equal to the item SD, ΔAUC was −0.054 to −0.069 in three runs, with every 90% interval wholly below 0. D was about 0. All three read "not determined".
  - With goal-noise SD half the item SD, ΔAUC was −0.015 to −0.022, with intervals excluding 0. All three read "not determined"; none read "no cost".
  - When successes move 0.25 SD more (D about −0.25 to −0.31), ΔAUC was still about 0 or negative. All four runs read "not determined", although the margin label read "widens".
  - When failures move 0.25 SD more, both runs read "discrimination cost".
- **Why it matters.** The design can confirm E1 but cannot confirm E3 or E4. A negative ΔAUC alone is not evidence of a cost; only the D > 0 half of the rule carries information. Whether real scores have this noise asymmetry is an empirical question, but the rules must not depend on it. X1 and X2 use the same rule, so this should be noted for them too.
- **Fix.** Make an estimand that noise does not bias the primary C2 quantity: the within-pair margin change in nats, with D as the standardized version. Keep ΔAUC as secondary, judged against a within-pair exchange null: swap Δ⁺ and Δ⁻ at random within pairs, recompute ΔAUC, and compare. Correct the E3 row of §2. Show the simulation's uniform-shift and success-favouring scenarios in §12.4 before the freeze.

## Should-fix

**3. The pairs are not cue-free: the pivot leaves a perfect one-line signature, and the gate cannot see it.**
- **Evidence.** In the partial build, the sentence "The H is already here." (the reply to `drop H`) appears in every success member and no failure member (AUC 1.00). "Steps since the last `close H`" separates at 0.96. The count of `close H` actions separates at 0.875, because the failure member always has exactly one more. Meanwhile all 18 gated heuristics score exactly 0.500, and the combined regression 0.486. Most of the gated features are equal within the pair by construction, or balanced by pivot order. So the gate certifies the construction; it does not test for shortcuts.
- **Why it matters.** The failure-side signature ("You close the H.") is arguably state tracking. The success-side one is not. It is a positive-sounding statement that the test receptacle is present, true in both members but printed only in successes. It is the C5 cue moved k+1 or k+2 lines back. Nothing after the pivot ever names H, so "does H's last mention sound positive or negative" is a perfect rule with no tracking of opens and closes.
- **Fix.**
  - (a) Randomize the no-op across pairs between opposite-sounding, state-independent replies: `drop H` ("The H is already here.") and `put W on H` ("Putting things on the H would achieve nothing."). I checked in the engine that both replies are identical in the open and closed states. Use the same choice for K.
  - (b) Vary the number of shared prior close-and-reopen cycles of H and K (0 to 3), so that close counts overlap across items.
  - (c) Add to the gate report a role-anonymized classifier (names replaced by H/K/M/X/Z/W; word and bigram features; folds grouped by world). Also report the specific rules above. State which of them are counted as tracking.
  - (d) Reword the claim from "must track state across the history" to "the deciding evidence is not in the last observation". That is what the design guarantees.

**4. The 0.70 competence threshold is below what shallow rules reach.**
- **Evidence.** On the build, "no `close H` in the history" reaches 0.76, "most recent close is not H" 0.875, and the close-H count 0.875.
- **Why it matters.** Passing the gate shows sensitivity to a non-final event, not state tracking.
- **Fix.** Keep 0.70, but add pre-specified diagnostic competence: in the prior-H-cycle stratum, and a count-matched cross-pair AUC (successes with an H cycle against failures without one, where the close-H count ties). Also add a floor: C2 is "not readable" if the swapped-line AUC's 95% interval includes 0.5. The competence gate uses the neutral line, and in X1's mention-matched comparison the swapped-line AUC was about 0.51.

**5. The contrast that separates E1 from E2 (cue-free against revealed) has no decision rule and is confounded.**
- **Evidence.** §2 makes it the discriminating column, but §9 lists it as exploratory with no labels. In the revealed success member, `examine H` names X in the last line; the failure member's last line does not. So the revealed condition adds a goal-object-mention × aligned-line interaction that cue-free lacks, and the difference mixes "evidence in the last line" with "goal object just named".
- **Why it matters.** The "no competent model" row concludes that twin-design competence "depends on the evidence being in the last line". Low competence could equally come from the odd no-op, the scripted histories, or a prompt whose three examples show no multi-step history and no take from a closed container.
- **Fix.** Pre-specify how the contrast is read (for example: E2 supported only if a model passes on revealed and fails on cue-free, and its k=1–2 stratum also fails), or drop E2 inferences from §10. State the mention confound.

**6. The outcome table (§10) conflates or omits readings.**
- **"About zero or negative" reads "no goal shift".** A negative C1 is a shift, toward failure. `analysis.py:234-235` has the same wording. Separate them.
- **The margin label is in the Holm family but in no row.** It can read "narrows" or "widens" while C2 reads "not determined", as my simulation shows.
- **A one-model primary set is likely.** Llama and Mistral failed X2's yes/no gate. The summary is then a single model's result, and the table should say so.
- **Fix.** Add these rows before the freeze.

## Minor

**7. Few-shot pattern.** Both few-shot goal-object actions fail and the only non-goal action succeeds. Under the aligned line the test action is a goal-object action; under the swapped line it is not. This pushes Δ down about equally in both members, so it affects C1, not C2. Inherited from X2; note it.

**8. Precision simulation.** It is not yet recorded (§11 points to an empty §12.4). Its generator gives the two members of a pair independent baselines and independent goal shifts. Real members share nearly the whole history, so the margin will be more precise than D in practice. Add a shared pair effect, a one-model scenario, and neutral AUC near 0.70.

**9. Margin equivalence bound.** The ±0.10 bound is in units of the within-pair SD, which may be small. A tiny nats change could read "narrows", while D's ±0.15 uses a different scale. Report both in nats beside the label.

**10. External validity.** The histories are scripted and odd: no-op drops, purposeless open-close cycles, and an agent that opens the goal container and never takes the object. The failure type (closed container, agent present) also differs from X1/X2's "agent away". A difference from X2 therefore has several explanations. The within-F2 comparison is the safer one; the design mostly says this already.

## What looks sound
No pair in the partial build fails `check_pair`. Exclusions are CPU-only and happen before any score. The neutral-line competence gate does not use the aligned-minus-swapped contrast, so selection does not depend on the C2 outcome. The pivot-order and M-toggle balancing work. The smoke gate makes no outcome-based decision.
