<!-- Independent method review of FM at commit bd61103, verbatim. Response: FM_design.md section 13.3. -->

# Adversarial methodological review of FM (commit bd61103)

"Checked" = I computed it from the archived X2 TextWorld items and scores, or ran the committed simulator in memory. Nothing was edited or scored.

## BLOCKING

**1. The claim set is nearly predetermined, and one failed plain cell voids all three factors (§5, §6.2, §6.4).**
- S1 is X2's own cell, and the identity check requires it to reproduce X2. Llama (99.7% "Yes" on failures) and Mistral (100%) therefore fail S1, so the claim set is at most {Qwen, OLMo}.
- OLMo is fragile. The gate's "Yes" shares use an absolute L > 0 cut-off, and plain cells read different tokens (" Yes"/" No"). Checked: in X2's cell OLMo says Yes to 5.4% of failures and 23.6% of twins. A constant offset of −0.5 nats takes twins to 3% (fail); +2 takes failures to 99% (fail). Its AUC is unchanged by either.
- In plain cells the system text and all three examples call for an observation, never Yes/No, so the mass criterion may fail too.
- Every contrast needs all four cells, so losing the plain cells also loses B and C. The rule then refuses expansion, although the four chat cells (S1, S4, F2, F3) form a clean B×C factorial.

*Fix:*
- (a) State that the claim set is at most two models and Llama/Mistral are exploratory.
- (b) Pre-specify a fallback: if a model passes S1 and S4 but not S2/S3, run F2 and F3 and read B and C within chat, labelled exploratory.
- (c) Record the per-cell median mass at the smoke, with a pre-set rule for what a low value triggers.
- (d) Report which criterion failed. Add a sensitivity claim set using AUC and mass only, so a calibration offset is not called lost competence.

**2. The simulation's lowest cross-cell correlation may be too high, and the one-model null is close to unobtainable (§6.5, §13.1).**
- ρ is tried only at 0.5–0.95. Checked: across the only two formats already scored on these items (X2 chat yes/no and X2-D1 transcript full score), per-item goal effects correlate 0.01 (Qwen) and −0.11 (OLMo). The readout also differs, so this does not estimate FM's ρ, but 0.5 is not a safe floor.
- Checked with the committed simulator (80 replications, 500 draws). Two models: a true null reads "no material effect" in 26% at ρ = 0 and 50% at ρ = 0.25. One model: 0% and 1%; a true −0.20 reads "lowers" in 50% and 58%.
- It also assumes equal SD in every cell, cell noise independent within worlds, and no gate failures.

*Fix:* add ρ = 0 and 0.25, unequal SDs and world-clustered noise. State before the freeze that a one-model null is expected to read "not determined". Do not widen the margin after data.

**3. Factor C is confounded with the few-shot examples (§3.1, §7).** All three examples have zero turns, so their task line is always immediately before "Action:", at both levels of C. Two consequences:
- C = end makes the query match the examples' layout; C = top does not.
- Two of the three examples are "task line names X, action names X → You can't see any such thing." At C = end, the aligned query copies that failing pattern. "C lowers" can therefore be example-copying, not goal framing.

Also, C = end places a line between the last observation (the state evidence) and the action, so "C raises" can be weakened evidence rather than salience. It also changes when the task appears to have been given.

*Fix:* add these to §2 and §7, and drop the one-to-one mapping to explanations 4 and 5. If budget allows, add an exploratory zero-example S1 against chat/none/end pair for Qwen.

**4. For Qwen, A is "template plus empty think block" (§3.2, §7).** This is probably the only robust claim-set model. The wrapper contrast removes the block, whose effect on nats is known (CE-2). Q1 covers one of the two chat cells, so A cannot be recomputed without the block.

*Fix:* add Q4 (S4 without the block, about 3 min) and pre-specify A for Qwen with both chat cells block-free as a sensitivity. List what else A changes: answer tokens, Mistral's system text (last user turn in chat, top of document in plain), and any text Llama's template adds.

**5. Attribution can mislead (§6.4, `analysis.attribution`).**
- Screening estimates A − BC and the fold-over A + BC. With screening 0.30 and fold-over 0, A = 0.15 and BC = −0.15, yet the rule returns "main effect" because that branch is tested first.
- The stage-2 claim set needs eight cells. If OLMo drops, a two-model screening reading is attributed using Qwen alone.
- For "model-dependent" screening readings, the pooled sign it uses is meaningless.
- The interaction branch does not check that the sign matches the alias.

*Fix:* report A and BC with intervals side by side. Say "main effect" only if the main effect reaches the margin and the aliased interaction is within it; add "both". Compute on the stage-1 claim set, else "not determined (claim set changed)". Attribute model-dependent readings per model.

**6. The items are not pinned (§4, §13).** §4 says the build counts are in section 13, but they are absent. The job reads the SHA-256 from a file beside the items, so the tag does not fix them.

*Fix:* build before the freeze, record counts, drops and SHA-256 in §13, and have the job compare against the committed value.

## SHOULD-FIX

**7. The blocked-move twin is not cue-matched, and swapped-object cues are unbalanced (§4, §8.2).** C5's four cues cover only the goal object X. Checked on 331 pairs:
- The failure's last observation names the *swapped* object in 105 pairs (32%). The blocked twin's cannot, so count and recency differ there, and this bears directly on the swapped-line AUC in ΔAUC. It names the task's target receptacle in 125 pairs.
- "north"/"south" and "can't go that way" occur in no existing history, so each would identify blocked twins perfectly.
- "You can't go that way." resembles the failure reply quoted in the question ("You can't see any such thing.") and may prime No.

The expected 0.5 is true by construction, so it is not a test.

*Fix:* add swapped-object and target cues, direction, and "can't" to `cue.py`. Pre-specify C2 on the roughly 226 pairs whose failure does not end by naming the swapped object. Describe C2 as a one-step "did the last move succeed" test, never "cue-free state reading".

**8. The gate certifies less than "competent" implies (§6.2).** Cues alone reach AUC 1.0 on its twins. Keeping it for X2 comparability is defensible, but "competent" should read "separates X2's twins". *Fix:* report the blocked-twin gate beside it as a sensitivity claim set, and word readings "among models passing in all four formats".

**9. A d_z contrast mixes mean and spread, and explanation 6 has no reading (§2, §6.3).** Forward passes are deterministic, so the SD is between-item heterogeneity (Qwen: mean 13.5, SD 10.4 nats). A format that makes items more uniform raises d_z with no larger goal shift. The flag fires only when another scale moves significantly the *opposite* way, so "d_z up, nats flat" and "nats halved, d_z flat" (the CE-2 pattern) both pass unflagged.

*Fix:* per model, report log-ratios of mean and SD. Flag "standardized only" when no raw scale agrees in direction with its interval off zero, and "scale only" for the reverse. "Format invariance" must say "on the standardized scale". Nats across A compare different token pairs, so do not lean on them.

**10. The pooled reading hides one-model effects (§6.3).** Checked: effects of +0.4 and 0 (ρ = 0.8) read "raises" in 57 of 60 replications. *Fix:* add "driven by [model]" whenever per-model labels differ; drop "pooled" for a one-model claim set; state that intervals are over worlds for fixed models.

**11. "Small rise (below margin)" over-claims (§6.3, §7, `report.py`).** An estimate of 0.14 with interval 0.02 to 0.30 gets this label, then "smaller than 0.15: not a material moderator". Likewise "raises" does not show an effect of at least 0.15. *Fix:* reword to "a rise, not shown to reach or to stay below the margin"; reserve "not material" for "within margin".

**12. Interpretation sentences over-claim (§7, `report.py`).**
- A, null: "the X2-D1 difference must come from…" does not follow. FM tests A only under the yes/no readout with instructions and examples; A could matter under X2-D1's readout, and the reading is A − BC.
- A, lowers: "part of the X2-D1 difference is the template" has the same problem.
- B: blank lines also isolate the task line as its own paragraph, a salience change opposing explanation 3.
- All null: the four contrasts' worth of evidence supports "these four rendered formats agree", not invariance to the factors.

**13. The information check is a round trip and its full run is not recorded (§3.4).** `parse.py` inverts `render.py`'s conventions on the query history only; examples, instruction and question are not covered, and it restores the canonical order, so it cannot see what C changes. Only a synthetic-item test calls it; I found no committed script or output for "all 662 items", and blocked twins are not in that count. *Fix:* commit the script and record for all items, and call it "same history lines, recoverable".

## MINOR

**14.** The all-null "would have to cancel almost exactly" argument assumes A ≠ BC. The full factorial fits the cap, so consider expanding in every case where some model passes, removing a fork.

**15.** Raise and lower are complementary, so nine is conservative; one Holm family with two alphas (0.025, 0.05) is non-standard. Use three two-sided tests plus three equivalence tests, and (k+1)/(B+1) for bootstrap p.

**16.** Q1 reads Yes/No where Qwen may prefer to open a think block; report its mass beside any comparison.

**17.** The AUC-against-C1 correlation over four cells is uninformative; drop it.

**18.** The design says L40S only; `score.py` and `gate.py` accept A40, where the identity check is not gated. Align them.

## Verdict

**Not ready to freeze; ready after fixes 1–6.** The structure is sound: X2's cell is inside the design, the gate uses the neutral line, and nulls are kept. But the likely outcome is a one-model (Qwen) reading in which A includes the think block, C has an example-copying alternative, and nulls are mostly undecidable unless ρ is high. Findings 1–6 need mainly rule and wording changes plus one 3-minute cell; dropping Llama and Mistral from the expansion would free about 25 GPU-minutes.

