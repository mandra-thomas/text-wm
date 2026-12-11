**Verdict.** Fit to freeze only after fixes. I found no fatal flaw in the items, scorer or leakage controls. Two things would corrupt the headline readings as written. First, the matched control is not "identical except one value": its few-shot examples teach a different rule. Second, the outcome table turns nats ratios into mechanism claims that saturation, blocks that shrink the effect by themselves, or a generic yes-shift would equally produce. Both are cheap to fix. I rendered the prompts and used only X2's stored raw-history scores.

1. **BLOCKING. Fm/Km/Qm are biased controls, not neutral ones.**
   - *Wrong:* `prompts.py` `messages()` masks the examples too, so treatment and control differ in four places. This contradicts design §6 ("differs from the treatment only by that one value") and §8. In Fm, the only example without an explicit "no" reads "(not stated), yes, yes → You take the pencil". Every Fm item block is exactly "(not stated), yes, yes" (331/331). So Fm demonstrates "location not stated + yes + yes → success". In F, no example has location "no" as the only failing condition.
   - *Why:* E_Fm is measured at an induced success-leaning operating point. It is not "the effect without the information", so κ_F can move in either direction.
   - *Fix:* keep identical, unmasked examples in treatment and control, so prompts differ in one value. Replace the put example with a take example failing on location alone. Report neutral-line log-odds at F and Fm as an operating-point check.

2. **BLOCKING. The mask is itself a retrieval cue, and the table ignores it.**
   - *Wrong:* "the box is in the room the agent is in: (not stated)" tells the model which variable to check. Km's header is also false ("everything the history above shows" followed by "(not stated)").
   - *Why:* retrieval failure may already be cured in Fm, giving κ_F near 1, which §6 reads as "outcome-level bias". Block dilution, the CE-13 puzzle W3 exists to resolve, shows up only in β, which is secondary and absent from the table. With β_F = 0.3 and κ_F = 1, the table says "supplying the deciding facts does not remove the effect", although 70% went. Total dilution is coded "not read".
   - *Fix:* pre-specify a joint (β_F, κ_F) table. "Kept" may support outcome-level bias only if β_F is also "kept". Rename κ to "incremental effect of the value". Add a control that omits the location line, or states a location fact about an irrelevant receptacle.

3. **BLOCKING. Nats ratios are confounded with saturation for Qwen.**
   - *Wrong:* Qwen's raw log-odds are bistable. On failures, the aligned 10/50/90% quantiles are −17.5 / 2.3 / 23.3. 14.5% of failures are below −16 on both lines and 9.7% above +16 on both. The mean effect is about 20 nats when the neutral score is within ±10, but 7 nats below −20. Shifting X2's stored scores down uniformly and clipping at ±23.5 gives an apparent κ of 0.77 (shift −10) or 0.51 (shift −20), with no change in the goal effect.
   - *Why:* this reads "partly kept", hence "part of the effect is about missing or unused state".
   - *Fix:* require agreement with a decision-scale quantity (P(Yes) shift and share flipping to success, with direction). Report effect against neutral score. Drop the mixture interpretation of "partly kept". Conversely, "kept" with essentially no flips must not be called an intact outcome bias. OLMo does not saturate, but has few flips available (10.9% versus 3.3% "Yes").

4. **BLOCKING. d_F cannot do its job in the table.**
   - *Wrong:* d_F is blind to proportional shrinkage (shared brief). If stating the facts leaves 10% of every g, d_F stays at about 1.2–1.3, "present". The most plausible removal result is therefore (removed, present), which has no row. Rows 1–2 require "removed + not determined". Also, `zone()` labels any value below 0.25 "removed", including a reversal.
   - *Fix:* replace d_F with E_F/E_L0 or the probability-shift residual, add the missing rows, and split off a "reversed" zone.

5. **BLOCKING for the "outcome-level bias" reading. No generic-yes or belief control at F.**
   - *Wrong:* this reading is reached by elimination. Alternatives not excluded: the task line pushes "Yes" on any question, or makes the model disbelieve the stated location. E's PC-29 reports an aligned-minus-swapped shift of +8.98 nats on "is the action written in English?" for Qwen with the think block, W3's format.
   - *Fix:* at F and Fm, score the location probe and one placebo yes/no question under aligned and swapped lines on failures (about 2,650 prompts per model). F3 does not supply blocks, so this is not duplication. Make room by cutting P or Fonly. Otherwise weaken the wording to "task line shifts the yes/no answer". Delete §1's "only a training-side change would fix it".

6. **SHOULD-FIX. The manipulation check and failure-mode labels are unsupported.**
   - *Wrong:* I computed the cue-only AUC as exactly 1.00 (cue in 331/331 twins, 0/331 failures). So probe AUC ≥ 0.80 cannot justify "state recovered". Probe AUC at F ≥ 0.90 cannot show the block was read; the raw history may already give it. At F the probe nearly copies a block line. Items are constant at F (failures always no/yes/yes; twins yes/yes/yes), so "any no → No" scores perfectly. "Applied" is therefore not rule use.
   - *Fix:* score the probe at Fm/Km and require F to beat Fm, plus failure-side accuracy. AUC is also threshold-blind, so a model saying "Yes" to everything can pass. Rename labels to "probe answer discriminates (cue-confounded)" and "prediction follows the stated no". Apply probe-mass checks, which are computed but unused in `failure_modes` and the κ_F gate. A pass on Q, which has no yes/no words, is a better application test; require κ_Q's reading to agree.

7. **SHOULD-FIX. The claim set truncates the hypothesis.** Gating on raw-history AUC ≥ 0.70 admits only models whose answers already discriminate, so "information loss" is nearly excluded in advance. Not outcome selection, but the conclusion must say "among models already discriminating at raw history". Also state that all items are one failure type (`take`, agent elsewhere).

8. **SHOULD-FIX. §1–2 state E selectively.** The "nine tenths" is Qwen plain text. For W3's format (empty think block), E reports 0.69 (0.56 against the direct effect), "partly kept", and the goal moving the stated fact toward the enabling state by 1.8 nats, account "both" (PC-27). That weakens the "unresolved inconsistency" and makes a retrieval or belief component a live prior. "In the one model where that could be read" is also wrong in that arm. CE-18 additionally found the full effect where the model answered the state question correctly; cite it, as it bears on information loss.

9. **SHOULD-FIX. Power is overstated.** `w3_power.py` sets E_Fm = the raw effect with no noise, tests only zone centres, and takes a 99.17% interval from 500 resamples (about 2 per tail). If the block dilutes the effect to 30%, as CE-13 suggests, half-width grows to roughly 0.4 and the 0.5-wide zones are unreadable. Simulate β of 0.3 and 0.6, noise in both arms, κ near 0.25/0.75, and saturation. Raise the final bootstrap to at least 10,000 (2,000 gives about 8 per tail).

10. **SHOULD-FIX. Multiplicity.** `primary_level` uses complete claim models, so a missing model loosens the interval. Fix it at 6. Drop the Holm p-values: they test different hypotheses (κ < 1, not the zones), include cells read as "not read", and print 0.

11. **MINOR. Rule wording.** "Succeeds only if" is necessary, not sufficient; use "if and only if". FR has no masked control.

12. **MINOR. P against K.** P introduces the swapped object for the 108/331 items whose history never names it, so ρ_P mixes "privileged information" with mention. Split by `swap_mentioned`.

13. **MINOR. Known subset.** It conditions on a noisy, cue-driven probe sign; call it descriptive.

14. **MINOR. Reproduction wording.** §2 says "exactly" and §9 "0.05 nats". Stored log-odds are quantised at 0.0625–0.125, so 0.05 means identical. Say so.
