# Adversarial review: `notes/research/paperA_gap_audit.md` (branch research/paperA-gap-audit, 3423a89)

*Saved verbatim. One independent reviewer, given file paths only (the audit, the claims register, the status and
coverage notes, the results notes, run records and in-progress designs), not the audit author's reasoning. Responses
are in section 8 of the audit.*

## What I checked

I read the whole audit. I checked its numbers against these sources:
- the claims register (CE-1 to CE-43; PC-25, 28, 46, 48, 52, 53, 57, 58, 61 to 69, 86, 95, 101, 103, 105, 108, 109, 110; K-2, K-12, K-13; Labels and counts)
- `a1prime_check.md` and `coverage_audit_2026-12-14.md`
- on origin/main: `rq2_results.md`, `deviations.md` (Pilot A), `GUIDE.md` (§2.1, §3.1, §3.2, grid), `families_waveb_design.md` §12 to §13, `families_waveb_results.md`, `exploratory_results.md`, `reproducing.md`, README
- the run records: `x2_design.md` §10, `x2_runs.md`, `x2_results.md`, `F3_belief_runs.md`, `T_stages_runs.md`, `x34_runs.md`
- `natcons_design.md` §3.1, §7.3, §8; `X34v2_design.md` §4, §8; `ESv2_design.md`

I recomputed every per-experiment and tier figure in §6.

Most quotations are accurate, and most of the §6 arithmetic reproduces. That includes A at 0.87 (1.62), B at 0.71 (1.25), C at 0.54 (0.94), F at 0.46 (0.80), the minimal tier at 5.77 (9.81), the preferred tier at 25.99 (46.75), the expanded tier at 65.8 (132.2), and the expanded D row at 9.49 (18.68), which I rebuilt from implied counts. The audit contains no venue names, submission plans or personal details.

The serious problems are elsewhere:
- one design's power analysis is read backwards;
- the budget logic relies on hours that end with ICE;
- an existing result that bears directly on experiment C is left out;
- one mislabelled statistic reverses its meaning;
- the breadth and size claims are stronger than the register allows;
- experiments B and C, ranked first and second, would not decide their objections as specified.

## Findings

### 1. Blocking: the natural-consequence design's power analysis is read backwards

**Location.**
- Claim 7, "Answered?": "the natural-consequence design's minimal decision-level plan (5.6 GPU-h central, 11.9 cap) is the GPU stage. A success-level natural test needs about 800 games by that design's own power analysis".
- §6.2 E; §6.5 item 4: "the only route to a decision-level statement about natural agents".
- §6.5 item 6: "a success-level natural consequence test that its own design expects to need 800 games".
- §7 item 5.

**What is wrong.** The design says the opposite on both counts:
- The 400-game minimal plan is likely to stop at its exposure gate.
- The decision-level test needs the full plan's 800 games.
- A representative success-level test is "not realistic at any affordable size".

So the audit funds as "the GPU stage" a plan its own design calls underpowered. It also sends the 800-game requirement to the wrong outcome.

**Evidence.** `natcons_design.md` (origin/research/natural-consequence-design, 80eb553):
- §8: "by section 7.3 a 400-game representative arm is likely to stop at G4 under the conservative bound. The design's own reading is therefore that **the decision-level representative test needs the full plan's 800 games**".
- §7.3: "a representative decision-level test is realistic **only with about 800 fresh games and only if most of the agent's failing goal-object proposals are settled** … A representative **success** test is not realistic at any affordable size".

**Fix.**
- Restate E as follows. First, the CPU stage, which measures the settled share from the archived Option C records (the design's own first step). Second, a decision-level GPU stage that needs the full plan's 800 games: 20.6 central, 59.5 cap.
- Drop the claim that the 5.6-hour minimal plan yields a decision-level statement.
- Say that success-level consequences are measurable only in the stress arm.
- Move the E increment in §6.5 and §6.3, and re-rank §7 item 5 with this cost.

### 2. Blocking: the §6.4 to §6.5 budget relies on hours that end with ICE and are already spoken for

**Location.**
- §6.5 item 1: "First 7.3 GPU-h (the unallocated hours): the minimal tier at central rates".
- §6.5 item 2: "Plus the 5.0 reserve (12.3 in all)".
- Recommendation: "An extra allocation of about **20 GPU-h** beyond the current 12.3".
- §0: "The minimal GPU plan … costs about 5.8 GPU-h".

**What is wrong.**
- §6.4 itself says nothing is designed or frozen, that ICE ends December 17, and that "anything after that date needs a new allocation, which is not authorized". So the 7.3 unallocated hours and the 5.0 reserve cannot fund any Paper A experiment.
- The coverage audit also assigns the 7.3 hours to pipelines already in progress: X34-v2, T3 power, the τ uncertain class and ES-v2. Yet BabyAI (G) is counted again inside the preferred tier.
- Releasing the reserve needs an owner decision, which the audit does not state.

**Evidence.**
- `coverage_audit_2026-12-14.md`, "Compute facts": "Unallocated 7.3 GPU-h; contingency reserve 5.0 (untouched). Anything beyond needs an owner decision".
- Same file, "Work started today": X34-v2 GPU pipeline, T3 power, τ uncertain class, ES-v2; "GPU submissions follow each pipeline's review and smoke".
- `X34v2_design.md` §8: "Any run needs the owner's approval and an allocation".

**Fix.**
- Express every increment as a new allocation starting from zero: preferred tier about 26 central and 47 upper; minimal about 6 and 10.
- State that the current 7.3 and 5.0 are unusable for Paper A before the cutoff and are already committed elsewhere.
- Remove G from the Paper A tiers, or mark it "funded by X34-v2, if run".
- Rewrite the Recommendation as "about N GPU-h of new allocation".

### 3. Blocking: the Bayesian house's informativeness result is left out, and experiment C would largely repeat it

**Location.**
- Claim 2, "Strongest objection": "whether their goal effect scales with informativeness … The Bayesian house's goal-versus-matched-tag contrast, which would have separated the two, was 'not assessable'".
- "Answered? No."
- §7 item 2: "If the goal effect scales with the goal's stated informativeness …".
- `paperA-legit-semantic` flag 3.

**What is wrong.** The Bayesian house already tested whether the goal effect grows with the stated informativeness, in the same two prompted models. It did not.
- The announced slope was +0.06 (−0.01 to +0.13) for Qwen and +0.02 (−0.01 to +0.04) for Llama, both "not rejected".
- The results note concludes that both models "use the task's or tag's stated informativeness hardly at all".

That result bears directly on the rational-hint versus content-blind question that C is ranked second to decide, and it points toward content-blind. It is subject to the house's failed reply-readout gates and to "not detected" not meaning zero. The audit cites only the goal-minus-tag contrast.

**Evidence.**
- `bayesenv_results.md` (main): table row "Announced slope … +0.06 [−0.01, +0.13] | not rejected | +0.02 [−0.01, +0.04]".
- Same note: "The effect does not grow with the generator's informativeness … it reads as a constant".
- Same note, §"Weak use of stated evidence".
- Register CE-23: "announced slope not detected (0.06, 0.02)".
- README Bayesian row: "the task's stated informativeness hardly at all".

**Fix.**
- Cite the announced slope in Claim 2 and change "Answered? No" to "partly: within the house's validity limits, the effect does not scale with stated informativeness".
- Rewrite C's purpose as what it adds beyond the house: a validated readout, a positive control of matched strength, ALFWorld and TextWorld formats, and settled cells. Adjust its rank to its marginal information.

### 4. Blocking: E's application share is mislabelled as a mediation share

**Location.** Claim 5, "Evidence": "E's mediation share 0.912 after a forced correct fact (PC-25) had almost no power (PC-28)".

**What is wrong.** 0.912 is E's **application share**, the fraction of the goal effect that remains after the deciding fact is forced correct ("kept"). The **mediated share** is 0.023. As written, the sentence says the reverse of the finding.

**Evidence.**
- Register PC-25: "application share 0.912 (0.829 to 1.010), 'kept', flagged fragile".
- PC-28: "Mediated share 0.023 (0.015 to 0.033) plain".
- K-12 ("Against"): "an application share of 0.91 remains (PC-25)".

**Fix.** Use: "After a forced correct statement of the deciding fact, an application share of 0.912 (0.83 to 1.01) of Qwen's effect remains (PC-25); the mediated share is 0.023 and the mediated and excess shares have almost no power in Qwen's regime (PC-28)."

### 5. Blocking: the breadth claims are stronger than the register allows

**Location.**
- §0: "for every competent model on the mean".
- Claim 1, "Evidence": "positive mean in every competent model".
- Claim 1, "Scales": "Log-odds: holds everywhere it was measured in ALFWorld and TextWorld".

**What is wrong.**
- K-2 limits "every competent model" to the mean **on the yes/no readout**. On the two-candidate readout Qwen3.8-27B is −0.02 nats (−0.08 to +0.03), and it is 13 of 14 models.
- On X1's ALFWorld items, OLMo's two-candidate effect is 0.09 nats, "not determined".
- In TextWorld, two of four models are degenerate and not readable.
- So "holds everywhere it was measured" is false on the log-odds scale. Claim 6 itself quotes the −0.02.

**Evidence.**
- K-2: "Every competent model tested has a positive mean effect on the yes/no readout … the two-candidate effect is positive in 13 of 14 … Qwen3.8-27B −0.02 nats".
- PC-48: "R1 … OLMo 0.09 (0.09), not determined".
- PC-52: Mistral and Llama degenerate.

**Fix.** Use: "positive mean on the yes/no readout in every competent ALFWorld model; positive on the two-candidate readout in 13 of 14 (Qwen3.8-27B about zero); OLMo's two-candidate effect on X1 not determined; in TextWorld two of four models readable." Apply the same wording in §0.

### 6. Blocking: the size and reasoning objection leaves out Qwen3-32B and mixes two standardizations

**Location.**
- Claim 6, "Strongest objection": "Newer and larger models have smaller standardized yes/no effects (Qwen3.8-27B 0.25, Gemma 4 31B 0.20, wave B's own standardization …); reasoning lowers Qwen3-8B's standardized effect to 0.25".
- §7 item 4: "(wave B's 0.20 to 0.25 and the thinking probe's 0.25 point that way)".
- §6.2 D, which proposes Qwen3-32B.

**What is wrong.**
1. Qwen3-32B, a large model, already has a large effect on the RQ2 items. Its standardized two-candidate effect is 0.86. It answers Yes on 11.6% of failures under the aligned task against 3.8% swapped. So the evidence does not support "larger", only "newer". D's Qwen3-32B arm largely re-measures a model already scored.
2. The two 0.25 values are on different scales:
   - Wave B's standardization divides by the SD of swapped-task scores, which CE-5 warns is not the item-shift standardization used elsewhere.
   - The thinking probe's 0.25 is item-shift standardized and partly reflects trace-sampling noise. Its reading is "not determined", and the nats show no reduction.
   Presenting them together as "point that way" reads a "not determined" result as directional and conflates the scales.
3. The thinking probe's lift over the neutral line is unchanged by reasoning (9.0 against 8.6 nats). The aligned-minus-swapped fall comes from the swapped line's lift doubling. That bears on what D's reasoning arm would measure.

**Evidence.**
- CE-9: "standardized with block 0.90, 1.02, 0.96, 0.86" (4B to 32B).
- CE-7: "Qwen3-32B answers Yes on 11.6% … against 3.8%".
- CE-5: "wave B's standardization is not the item-shift standardization used elsewhere".
- CE-27: "not determined".
- `exploratory_results.md` §2: "the aligned task raises L about equally: 9.0 nats with reasoning and 8.6 without. The swapped task's lift doubles".

**Fix.**
- State the objection as "newer models", with Qwen3-32B as the counterexample at size.
- Compare only within one standardization.
- Drop "point that way".
- Pick D's large models by a rule that adds information: models not yet scored, or a size ladder within one newer family.
- Have D report the aligned-minus-neutral and swapped-minus-neutral lifts as well as aligned minus swapped.

### 7. Blocking: experiment B, ranked first, would not decide between override and hint as specified

**Location.**
- §6.2 B.
- Claim 1 and Claim 4, "Minimal decisive experiment: experiment B".
- §7 item 1: "if it persists there, the strongest thesis, override of registered evidence (reading 1), becomes claimable … Nothing else in the record can decide between them."
- Flags for `research/paperA-state-belief`.

**What is wrong.**
1. **Registering a location fact is not registering the deciding conclusion.** F3b found chat Qwen reporting the agent elsewhere while, under the *neutral* line, predicting success at 0.61 and 0.89 on those same failures. A model can register the location and still not apply the precondition. That is a form of reading 2. B's "registered" items would contain such cases, and a persisting goal effect there would not show override. B needs a neutral-line consistency gate (the model predicts failure under the neutral line on items where it reports the deciding fact) or an elicited rule-application question. That gate must be measured with a readout separate from the outcome contrast, to avoid regression-to-the-mean artifacts.
2. **Persistence would not separate reading 1 from reading 3.** A content-blind boost also persists on registered items. The audit's three readings are not mutually exclusive and may differ by model. B can only say "survives registration". Telling override apart from a content-blind boost needs C's arms.
3. **Competence risk.** Flag 2 requires a cue-free last observation at every distance. Under exactly that condition F2 found no competent model at distances 4 to 10 (AUC 0.49 to 0.54). On the raw history, W3's Qwen located the agent correctly on 2% of failures. With 200 failures per condition, the registered subset at long distances may be a handful of items. No power analysis or minimum registered count is given, and no fallback reading ("not assessable") is stated.
4. **The minimal tier runs B in one engine** and does not say which. Flag 3 says the ALFWorld-format arm is needed because CE-18 points the other way. If the minimal run is TextWorld, it cannot address the CE-18 against W3 contradiction (§4.9) that motivates B.
5. **Belief under the aligned line is post-treatment.** Registration should be defined from the neutral line, without the action shown.

**Evidence.**
- PC-67: "under the neutral line, on failures where Qwen is near-certain the agent is elsewhere, its mean predicted success is 0.61 and 0.89".
- PC-65: "no competent model", AUC 0.49 to 0.54.
- PC-63: "location answer is right on 2% of failures on the raw history".
- CE-18: "the yes/no knowledge questions are weak measures"; rule question correct on 9% of items (`exploratory_results.md` §5).

**Fix.**
- Define registration as reporting the deciding fact plus a consistent neutral-line prediction, measured by an independent readout.
- Add a pre-specified minimum registered count and a power simulation based on W3's and F2's registration rates.
- Name ALFWorld format as the minimal-tier engine.
- State the "not assessable" outcome and its likelihood.
- Change §7 item 1's conclusion to "persistence is consistent with override or a content-blind boost; C separates them".
- Acknowledge that W3 and CE-18 already supply manipulated-registration evidence, so B's marginal value lies mainly in the item-level pairing.

### 8. Blocking: the failure-specificity objection is missing from the claims about existence and inappropriateness

**Location.** Claims 1 and 2, "Strongest objection" and "Answered?"; §0's three readings.

**What is wrong.** A careful reviewer's first objection to "inappropriate" is that the task line lifts working and failing goal-object actions alike. The register makes this a core claim: K-6, "Failure-specificity is established in no environment".
- ALFWorld: 37 matched successes, Qwen 10.3 nats (CE-10).
- τ-bench: the working witness moves more (CE-34, fail minus witness −5.47).
- F2: failures and successes move alike (13.0 and 13.0 nats).
- PC-58: for Qwen, a near-uniform shift with no AUC change.

If the effect is a uniform goal-object prior, the "inappropriate" claim reduces to miscalibration on settled outcomes, and its decision cost depends on thresholds. The audit mentions uniform shifts only in Claim 7 and in flag 6.

**Evidence.** Register K-6 (Part 0); CE-10; CE-34; PC-65 ("in nats failures and successes move alike"); PC-58.

**Fix.**
- Add K-6 as a named objection to Claims 1 and 2, with the evidence above.
- State which existing or proposed design answers it: A's cue-balanced twins and B's matched successes. Both carry the F2 competence risk.
- Make the paper's claim explicitly about settled outcomes of either sign, not failures alone.

### 9. Blocking: experiment C is underspecified, under-counted and not shown to have power

**Location.** §6.2 C: "per item R2 under ten lines … Per model 16,000 passes"; Claim 2: "A ratio of large effects is much better powered than the Bayesian house's absolute 0.1-nat target."

**What is wrong.**
1. **The pass count is too low.** Each control arm needs its own aligned-versus-swapped pair to give a goal effect within the arm. Examples: goal role at equal words (X2N's template pairs), existence stated in both lines (exploratory §3), ignore-instruction with its baseline, and provenance crossed with the line. Ten single lines give one prompt per control, not a contrast. The pass count, and so the cost, is roughly halved.
2. **The ratio estimand is undefined in the settled cells.** It is "announced-random effect over informative effect against a normative fraction of zero". But in settled cells the normative goal effect is zero under both conditions, so the ratio is zero over zero. The test also needs a null of one (content-blind) as well as zero (rational).
3. **The announcement sentence is uncontrolled.** "Announced random" adds a sentence, so a length- and position-matched non-informative announcement is needed. That was CE-22's problem with shared wording effects.
4. **"Much better powered" has no simulation behind it.** The project's own record contains an undetermined ratio of about 1-nat effects: W2s2's kept fraction 0.56 (0.33 to 1.00), "not determined". Llama's denominators are small (announced effect 0.42).
5. **The positive-control strength is not anchored.** The matched-strength evidence sentence should be tied to the measured slopes of 0.21 and 0.16 (CE-23), which predict weak use.

**Evidence.** CE-22, CE-23; PC-110; GUIDE §3.1 (extra-mention lines are pairs); `exploratory_results.md` §3.

**Fix.**
- List the lines as pairs, recount passes and cost.
- Define the ratio only in open cells, and read settled cells as override contrasts.
- Add a matched non-informative announcement.
- Give a power simulation for the ratio with Fieller intervals, per model.
- Fix model selection and readout validation as gates.

### 10. Non-blocking: the normative goal effect is defined for location only, and its extension is unspecified

**Location.**
- §1: "under a stated relaxation … it becomes the location-given-existence index of the A1′ check".
- §5 item 1: "Extend A1′ … to every RQ2 item type … including the existence term".

**What is wrong.**
1. Under A1′'s relaxation, with existence not stated (as in RQ2), the legitimate effect is the **total** index: location-given-existence plus existence. Location alone applies only once existence is settled. The existence index has median 0, mean +0.08 and a 95th percentile of about 0.78.
2. The index is type-level and ignores the history. It is therefore the legitimate effect for a predictor that does *not* track the state. For a state-tracking predictor on observation-settled items it is zero. The audit should say both references sit far below the observed effects, and which reading each reference answers.
3. A1′ §5 point 5 says that for move, heat, cool and clean failures the task's placement information bears "only indirectly". So "extend to every item type" needs its own model, not just A1′'s q-statistics.

**Evidence.** `a1prime_check.md` §1 (decomposition), §4 (three indices; "total is the sum"), table row "All 2,449 take items … Existence: median 0.00; mean +0.08", §5 points 2 and 5.

**Fix.** Define the reference as the total index when existence is unstated. Report both references (non-tracking generator-aware, and tracking). Specify the model for non-take items or restrict the comparison to take items.

### 11. Non-blocking: the probability-scale comparison is mismatched and the decision scale mixes readouts

**Location.** Claim 1, "Scales": "Δp about 1.4 points at history lengths 1 and more; RQ2 secondary), while Llama-3.1-8B's is 16.4 points. Decision: Qwen3-8B moves 0.2% … Mistral-7B 37.5%".

**What is wrong.**
- The text compares Qwen's later-step subset with Llama's overall figure. Qwen's overall probability shift is 5.9 points, and at step 0 it is 42 points. Llama's is 13 to 18 points at every length.
- The probability figures come from the two-candidate readout and the decision figures from yes/no; the text does not say so.
- It leaves out Llama, the second reference model, at 16.5%.
- "Invisible" overstates 1.4 points.

**Evidence.** `rq2_results.md` §"Secondary measures" table and the paragraph "By history length … Δp is 42 pp … about 1.4 pp … Llama … 13 to 18 pp"; CE-7.

**Fix.** Give Qwen's overall 5.9, step 0 at 42 and later steps at 1.4, against Llama's 16.4 overall. Label the readout for each scale. Add Llama's 16.5%.

### 12. Non-blocking: the 2×2 decomposition, which reverses the sign of the goal-role part, is left out

**Location.** Claim 3, "Strongest objection": "the goal-role part is negative for Qwen (−0.99 nats, −1.42 to −0.55) and about a third for Llama (CE-15)".

**What is wrong.** CE-15's 2×2 decomposition gives the opposite signs: goal-directed Qwen +0.72 (0.05 to 1.38) and Llama −0.18 (−0.31 to −0.05). The register notes that the two decompositions disagree. Quoting only one makes the objection look cleaner than the record.

**Evidence.** CE-15 numbers and scope line.

**Fix.** Quote both decompositions and state that ALFWorld's sign of the goal-role part depends on the decomposition.

### 13. Non-blocking: F1 is misquoted, and a pooled reading is attributed to both models

**Location.**
- Claim 1, second objection: "the effect is largest when the history fits neither line".
- Claim 3: "Not coherence (F1, PC-64)".

**What is wrong.**
- The largest condition is "other" (2.27), not "neither" (2.13).
- The line-fit share of −0.37 is "carried by OLMo alone"; Qwen's is −0.03, "not material", and Qwen's own reading is `own_object_lowers`. This is the pooled-means trap the register warns about.

**Evidence.** PC-64.

**Fix.** Use "largest when the history pursues the other line's object; the fit effect is OLMo's alone (Qwen not material)".

### 14. Non-blocking: "no study pairs registration with the goal effect" drops K-13's qualifier

**Location.** §0: "No study pairs, on the same items in an off-the-shelf model, a passed registration gate on the deciding fact with the goal effect."

**What is wrong.**
- K-13's statement is limited to deciding facts the model "has to infer from the history". W3's OLMo, given the deciding conditions, answers the location question correctly on every failure and keeps a residual (probability shift 0.027, "present"). The audit itself cites that residual as support for reading 1 in the same section.
- W3's Llama (secondary, fails X2's gate) flips 23% of failures under the aligned line when the deciding conditions are stated. That is relevant and not cited.

**Evidence.** K-13 claim text; PC-63.

**Fix.** Add "that it has to infer from the history", and cite W3's OLMo and Llama cases with their caveats.

### 15. Non-blocking: the consequence objection misses the step-0 link and overstates exposure

**Location.**
- Claim 7, "Evidence" and "Strongest objection".
- §0: "meets that situation in about 3% to 4% of states".

**What is wrong.**
- Stage 1a's +19.5-point harm is "mostly at step 0" and about doubled by the think block (71.6 against 38.8 points at step 0). A natural agent never meets settled goal-object failures at step 0 (CE-39, CE-43). The strongest constructed-menu result sits exactly where natural exposure is zero. That is a sharper objection than the one stated.
- Option C's 3.0% counts "all failing, settled or not". The settled share is unmeasured, so this is an upper bound.
- The DR3p +2.50 figure is quoted without the register's fragility caveat (92% of first decisions within 0.25 nat of switching).

**Evidence.** GUIDE §8 (Stage 1a "mostly at step 0"); deviations (Stage 1a step-0 harm 38.8 against 71.6); CE-39; `natcons_design.md` §3.1 ("0.35 (all failing, settled or not)"); K-9 sixth update.

**Fix.** Add the step-0 point. Label the Option C rate as an upper bound. Attach the fragility caveat to DR3p.

### 16. Non-blocking: W8LM is omitted as prompted-model evidence on legitimate versus excess dependence

**Location.**
- §0: "No study puts legitimate and inappropriate goal dependence on one platform with an exact normative reference and a positive control."
- Claim 2, "Scales": "No probability, decision or regret evidence for inappropriateness exists outside the house-world training studies."

**What is wrong.** W8LM ran an off-the-shelf Qwen3-8B with the house rules stated, which gives an exact reference. On the planner's scale, 0.46 of the line's 0.60-nat shift on live takes is justified by the stated rules. The settled-failure shift is 0.26 nats, and no settled decision crosses 0.5. That is one prompted model, exploratory, on one platform with legitimate and excess parts separated. It is relevant to gap 3 and to how large the inappropriate part is once rules are stated. The Bayesian house also had exact posteriors and evidence-use slopes acting as a weak positive control.

**Evidence.** PC-86 numbers and caveats.

**Fix.** Cite W8LM in Claim 2 and gap 3 as partial, one-model, exploratory evidence. Rephrase the "no study" sentence as "no study with validated readouts, a matched-strength positive control and adequate power".

### 17. Non-blocking: the throughput table presents bounds and ambiguous records as measured central rates

**Location.**
- §6.1: "Two rates have no committed measurement: greedy generation …"; the X34 and wave A rows.
- The central rate: "0.11 s".

**What is wrong.**
1. `reproducing.md` records `rq1_score` at about 2.5 GPU-h per eighth, about 20 GPU-h in total. That job includes the 68,340 written predictions (CE-12), which gives a committed upper bound of about 1.05 s per generation including its scoring passes. The record exists and should be used to bound the 0.45 and 0.9 s estimates.
2. The X34 practice rate is an upper bound that includes loading, averaged over τ and BabyAI. X34-v2 §8 says so. The audit uses it to set G's "central".
3. The wave A source says "Qwen3-32B about 3 h 50 min on an A100-80GB (two shards)" without saying whether that is per shard. The wave B rescore estimate for the same job is "4–8 GPU-hours". So 0.315 s is the optimistic reading, not a measured central value. The same applies to Qwen3-8B's "about 1 h (two shards)".
4. Gemma 4 31B used two cards only because the float32 attention-check copy needs about 125 GB. Its bf16 weights (62.6 GB) fit one A100-80GB. Doubling its cost presupposes repeating that check.
5. The central 0.11 s lies below the measured wave A rates for two of the four preferred-tier A models: Mistral 0.14 s and Gemma-2-9B 0.15 s.
6. The units differ across rows: X2 per scored record, T per item, X34 including loading.

**Evidence.** `reproducing.md` lines 187 and 241; `X34v2_design.md` §8 ("at most 0.31 seconds per pass … an upper bound that includes model loading"); `families_waveb_design.md` §12 line 320 and the rescore table ("4–8 GPU-hours"); `families_waveb_results.md` ("split over two cards … because its float32 copy needs about 125 GB").

**Fix.**
- Mark 0.315 s as a lower-end interpretation, and use the measured per-model rates for Mistral and Gemma.
- Bound generation with the `rq1_score` record.
- Cost Gemma 4 31B on one card unless the float32 check is required.
- Label the X34 rate as an upper bound.

### 18. Non-blocking: small arithmetic and costing inconsistencies

**Location.** §6.3 rows "D, large models (R2) … 2.85 (4.51)", "G, BabyAI full instead of minimal | 6.30 (6.40)", "G, τ-bench … 5.20 (5.80)", and the expanded D row.

**What is wrong.**
1. **D large models.** With the stated 0.2 GPU-h smoke, Qwen3-32B is 0.851 (1.403) and Gemma two-card is 1.702 (2.805). The total is 2.75 (4.41), not 2.85 (4.51). The table implies a 0.3 smoke that §6.1 does not state.
2. **BabyAI full increment.** It does not reproduce from X34-v2 §8. Full is 4.7 (T1 scored) to 7.1 (T1 unscored) plus smoke; minimal is 0.8 to 1.2 plus smoke. So the increment is about 3.9 to 5.9, not 6.30 (6.40). The audit also uses the T1-scored-or-not scenario as if it were rate uncertainty.
3. **Inconsistent "central" rule.** τ's central (5.20) is a midpoint, while BabyAI minimal's central (1.10) is a lower bound.
4. **Expanded D row.** It shows no counts, although the Status line promises shown arithmetic. I could reproduce 9.49 (18.68) only by inferring 8,400 two-candidate passes and 3,000 generations per model at 3.8 times the generation rate.
5. **"Four model-engine units".** For B and C this is ambiguous: two new models in both engines plus the second engine for the first two models would be six units.

**Fix.** State the smoke assumption, recompute G from §8's numbers, use one central rule, show counts for every row, and spell out the units.

### 19. Non-blocking: tier composition does not follow the ranking or the "core objections" claim

**Location.** §0: "The minimal GPU plan that addresses the core objections"; §6.3 minimal tier; §7.

**What is wrong.**
- The minimal tier funds F, which is not in the ranked list, and excludes D and E, ranked fourth and fifth. So the Claim 6 and Claim 7 objections are not addressed at minimal.
- F re-runs factors already varied: example sets and the ignore note in CE-13, and position in FM.
- F omits the factor with the largest known effect: the template and think block, about half of Qwen's nats (CE-2), together with FM's plain-text wrapper.
- F has no smoke, although FM showed format variants can break competence.

**Evidence.** CE-2, CE-13, PC-69.

**Fix.** Justify F's place or replace it with a template/think-block arm. Add a smoke. Change §0 to say which objections the minimal tier addresses.

### 20. Non-blocking: experiment A's comparison is confounded by item mix, and existing data partly answer coherence

**Location.** Claim 1, second objection; §6.2 A; §7 item 3: "A null or much smaller effect with goal-blind histories would make the preregistered result partly a policy-coherence effect".

**What is wrong.**
1. **Item mix.** Changing the history-generating policy changes the item mix: the step-0 share, action types and determination reasons. Qwen's effect is 10.99 nats at step 0 against 3.3 to 3.6 later, so a smaller pooled effect could come from mix alone. A must stratify or reweight to RQ2's composition before attributing any difference to coherence.
2. **Coherence is already partly answerable.** RQ2's 514 step-0 items have no history at all, and the population already excludes histories that act on the goal or swap object (`history_goal_agnostic`). The step-0 effect in models without a think block (CE-3) can be read on CPU before A runs.
3. **Generated predictions.** They are planned on failures only, so the accuracy and discrimination of generated predictions cannot be assessed.
4. **Cue-balanced twins.** These risk F2's "no competent model" outcome. A fallback reading is needed.

**Evidence.** CE-3; GUIDE §2.1 ("history does not act on the goal or swap object"); PC-65.

**Fix.** Pre-specify composition matching, add generations on successes, state the competence fallback, and add the step-0 CPU check to §5.

### 21. Non-blocking: §5 misses a CPU analysis that partly answers gap 1, and the table overstates

**Location.** §3 table, gap 1: "No: distances 1 and 2 never measured"; §5.

**What is wrong.**
- RQ2's per-item inputs are public and record each item's `determination_reason` and history. The goal effect by distance to the deciding observation, and by visible-observation versus rule-applied settlement (flag 4), can be computed on CPU from stored scores before B is designed.
- X1's and X2's twins carry the success evidence in the last observation, so distance-1 success evidence has been measured, though confounded (C5). "Never measured" is too strong.

**Evidence.** Register "Could not verify": "only RQ2's per-item inputs are public"; `deviations.md` decision 6 (`by_reason` splits); PC-61.

**Fix.** Add this CPU item to §5. Reword gap 1 as "not measured with the cue removed".

### 22. Non-blocking: wording that overstates or understates the sources

**Location and problem.**
1. Claim 2: "Qwen's effect is untouched by an instruction to ignore the goal (removes 9%; CE-13)". A removal of 9% (7% to 12%) is not "untouched".
2. §4.1: "three few-shot example sets give similar effects (CE-13)". Qwen's sets give 6.10, 8.71 and 6.20 nats; the second is 43% larger.
3. Claim 3: W2s and W2s2 are cited as evidence for a mention objection about prompted models without saying they are fine-tuned 1B models trained without a task line. PC-95 is post hoc, and W2s2's mention share is exploratory with no test.
4. The 4.4 table's state-tracking row lists only F2 and T, while the claim rests mainly on W3 (frozen exploratory) and F3b (post hoc).

**Fix.** Use "barely reduced (9%)"; "the effect stays above the threshold under all three sets (6.1 to 8.7 nats)"; add the fine-tuned caveat; add W3 and F3b to the table.

### 23. Non-blocking: two listed sources are not engaged

**Location.** §3 and §4.

**What is wrong.**
1. ES-v2 (origin/research/ES-v2-design) is an in-progress design on graded evidence strength and legitimate versus coupled arms (37 to 72 GPU-h). It bears on gaps 1 and 3, even though it uses fine-tuned models, and the audit never mentions it.
2. The aligned-versus-swapped contrast mixes an aligned boost with a swapped-line component. The swapped line is not neutral: GUIDE §3.2's relevance penalty, and the swapped lift that doubles under reasoning. A reviewer would ask for the aligned-minus-neutral and swapped-minus-neutral decomposition. §4.2 does not raise it.

**Fix.** Add one line placing ES-v2 relative to Paper A (outside scope, like §4.8). Add the decomposition to §4.2 and to the readouts of A and D.

### 24. Non-blocking: gap 7 is read as agreement between readouts rather than predictive validity

**Location.** §3 table, gap 7; §6.2 A, "whether generated predictions move with the log-odds item by item".

**What is wrong.** Agreement between the log-odds sign and the written text is a construct-validity check of the readout. Predictive validity also requires three things: the accuracy and calibration of generated predictions against the true outcomes, whether the goal shift in generated predictions predicts downstream decisions, and whether the generated shift is item-wise the same as the log-odds shift. Pilot A's 91% and 65% figures are about the sign of L on determined failures, before the parser fixes, on train games.

**Fix.** List the three components and say which A measures.

### 25. Non-blocking: formatting rule violations

**Location.**
- §1 bullet (line 82): "the mean of $\Delta_i$ over the SD of $\Delta_i$".
- Line 83 bullet: "$L_i$".
- §5 numbered item 1 (line 507): "$\Delta_i$ with $\Delta^{\text{legit}}_i$".
- Line 122: plain-text "Δp".

**What is wrong.** The project rule keeps LaTeX and math symbols out of bullets and lists, and wants math in LaTeX in prose.

**Fix.** Move the standardized-effect definition to a display equation in prose after the list, and describe it in words inside the bullet. Do the same for §5 item 1. Write the probability change as LaTeX in prose.

## Overall verdict

The audit is a serious, mostly well-sourced document. Its quotations from the register and results notes are largely accurate, its four-scale framing is right, and the §6 arithmetic reproduces except for the small items in finding 18. It is not ready as a basis for allocating compute or ranking experiments. Five errors change conclusions:
- It reads the natural-consequence design's power analysis backwards (finding 1).
- It builds the allocation case on hours that end with ICE and are already committed (finding 2).
- It leaves out the Bayesian house's informativeness slope, which partly answers the question experiment C is ranked second to decide (finding 3).
- It mislabels E's application share as a mediation share (finding 4).
- It states breadth and size claims more strongly than the register allows (findings 5 and 6).

The top two experiments would not decide their objections as specified. B conflates registering a fact with applying a rule and risks F2's competence failure. C under-counts its paired contrasts and gives no power analysis for its ratio. Failure-specificity (K-6), the register's core qualifier on "inappropriate", is missing from the claims about existence and inappropriateness.

With these fixed, the ranked list should probably still put a registration-paired test and a legitimate-versus-inappropriate test first. They should be redesigned as described, the budget should be restated as a new allocation, and the CPU-first items (the total-index normative comparison, the distance split from RQ2's public items, the step-0 coherence check and E's CPU stage) should come before any GPU request.
