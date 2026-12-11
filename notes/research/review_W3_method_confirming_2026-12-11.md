**Verdict: fit to freeze after item 1.** It adds rows to the interpretation table and must be in place before data. No further review is needed if you adopt it as written. Checked at 60cc42c.

**Blocking findings 1–5**
- **1 resolved.** On all 662 items, F/Fm, F/Fi, K/Km and Q/Qm prompts differ in exactly one line. "window" never appears outside the placebo question. Fi is identical within all 331 pairs.
- **2 resolved.** The block share is in both the table and `account`.
- **3 partly resolved**; see item 1.
- **4 resolved**, except that `PS_F` is never used by `account`.
- **5 resolved**, except for the wording in item 3.

**Remaining**

1. **BLOCKING: scale disagreement is the likely outcome and has no row.** I pushed all X2 raw-history scores down uniformly, leaving the goal effect in log-odds untouched.
   - *OLMo:* a push of −2 gives a nats share of 1.00, a probability share of 0.28 and a P(Yes) shift of 0.017; −4 gives 1.00, 0.04 and 0.003. The report prints only "not determined", although the informative statement is already measured.
   - *Qwen:* clipped at ±25, a push of −20 gives 0.55 and 0.65, so both scales say "partly kept" from level alone. Agreement therefore does not remove saturation.
   - The simulation's "wrong label in none" misses this: F and Fm share the same level there, and nothing is clipped.
   - *Fix:* when κ_F's labels disagree and `PS_F` is "negligible", print "the task line no longer moves the predicted probability; whether it still moves the log-odds is shown separately". When they disagree and `PS_F` is "present", print "a residual remains; its share depends on the scale". Append to "partly kept" that a uniform drop in the answers can also produce it, citing the neutral log-odds at F and Fm. State the simulation's limit in section 6.

2. **SHOULD-FIX: Fi's "no" is not irrelevant.** It sits under "Conditions for this action", and the examples show that any "no" means failure. Predicting failure from it is sensible rule use, so "the word, not the condition, is read" is unjustified. Fi also lowers failures' answers, so it may leave no effect to divide by.
   - *Fix:* rename the label "any unmet listed line lowers predicted success". Call Fi "matched 'no' line". Replace `controls_agree=False` by "not informative" when κ_Fi is "not read". When κ_F is "removed" or "partly kept" and κ_Fi is "kept", print that a "no" in the list, not the location, may produce the change. In 105/331 failures the named receptacle is in the agent's current room; mention this in section 11.

3. **SHOULD-FIX: "specific to the outcome question" can come from a floor.** Both probes have strongly "No" answers at F, where shifts compress.
   - *Fix:* print "no shift above a quarter of the effect was detected on two other questions", and report both questions' mean log-odds. Keep "moves with the line" as it is.

4. **MINOR.** `kappa_K` is primary but absent from the table; say it is reported alone. The block-share "kept" includes amplification (above 1.25); print the estimate. `probe_drop_F` is computed but never reported; report it.

**Your two answered points**
- *Keeping X2's examples:* acceptable. The masking bias was the problem, and it is gone.
- *Reporting κ_Q rather than requiring agreement:* acceptable, because Q does require an extra comparison. But print κ_Q on the interpretation line whenever κ_F is "removed" or "partly kept". It is the only treatment without yes/no words, so it bears directly on item 2.
