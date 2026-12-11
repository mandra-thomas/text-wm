<!-- Confirming methodological check of FM at commit d431208, verbatim. Response: FM_design.md section 13.3. -->

# Confirming check of FM at d431208

"Checked" = computed from archived X2 scores or with the simulator in memory.

## The 18 findings

- **1. Claim set and fallback:** resolved; fixing it created N3.
- **2. Simulation:** partly. ρ = 0 and 0.25, world-clustered noise and the one-model statement are in; unequal SDs are not, and §13.1 is pending, as agreed.
- **3. Factor C and examples:** partly (N4).
- **4. Think block:** resolved.
- **5. Attribution:** resolved. A clear main effect beside a same-signed interaction reads "not determined"; the side-by-side values show it.
- **6. Items pinned:** resolved. §4 cites a section 13.2 that does not exist.
- **7. Blocked twin:** partly. §4 still says the twin has "the same surface cues" and that the pair differ "only" in the state evidence, just before the paragraph that denies it. Delete those sentences.
- **8. Gate wording:** resolved.
- **9. Mean against spread:** resolved (see N5).
- **10. Pooled reading hides one model:** partly (N2).
- **11. Margin wording:** resolved.
- **12. Interpretations:** resolved except the all-null sentence (N1).
- **13. Information check:** resolved.
- **14. Expansion when all null:** not adopted; acceptable after N1 and N2.
- **15. Test family:** resolved. One mismatch: the code can read "no material effect" when the 95% interval excludes zero but the adjusted p is not below 0.05; §6.3 says the interval includes zero. Align the text.
- **16, 17, 18:** resolved.

## New problems

**N1. SHOULD-FIX: the all-null sentence is false as arithmetic (§7, `report.py`).** "The formats scored here agree within the margin" does not follow. S2 and S1 differ in two factors, so their difference is Δ_A + Δ_B; with each contrast inside 0.15, two formats can differ by up to 0.30. This wording came from my review and I was wrong. *Fix:* "each of the three contrasts is within the margin; two formats can still differ by up to twice that", or report the six pairwise differences.

**N2. SHOULD-FIX: a pooled null can hide one model's effect and block the expansion (§6.3, §6.4).** "Driven by" fires only on raises or lowers. Checked, at ρ = 0.8 with true effects +0.20 and −0.05: a null reading ("no material effect" or "rise within margin") in 35 of 80 replications. Nothing then flags the first model, and if all factors read null, no expansion runs. *Fix:* when any claim-set model's own 95% interval excludes zero with an estimate of at least 0.15, flag a non-raising or non-lowering reading "hides a [model] effect", and count it non-null for expansion.

**N3. SHOULD-FIX: the "AUC and answer mass only" set admits Llama and Mistral.** Checked: in X2's cell both pass it (AUC 0.72 and 0.87, mass near 1) while answering Yes to essentially every failure. This contradicts "at most two models", and stage 2 does not score them, so the set changes between stages. I suggested this set. *Fix:* restrict it to Qwen and OLMo, or report it per model at stage 1 only, with that stated.

**N4. SHOULD-FIX: Z2 − Z1 has no like-for-like comparator or reading rule.** Factor C at stage 1 mixes wrappers and carries an alias. The matching contrast with examples is F3 − S1, scored only after expansion. *Fix:* score F3 for Qwen in stage 1 (about 3 min), and pre-specify (F3 − S1) − (Z2 − Z1) with its interval. Otherwise say the pair is uninterpretable without expansion.

**N5. MINOR: "scale only" has no size threshold.** Any raw-scale interval off zero triggers it, over two scales per model and three factors. Show the size, and discount nats for A.

**N6. MINOR: the identity tolerance (0.25 nats) nearly equals OLMo's mean effect (0.30).** Add a mean-absolute-difference limit, for example 0.10.

## The three departures

**(1) Dropping Llama and Mistral from stage 2: agree.** It rests on neutral-line gate results known before FM, not on an effect. Checked: 99.7% and 100% of their failures sit above +0.25 nats, so the identity tolerance cannot rescue them.

**(2) No expansion when all null: acceptable, not ideal.** Nulls get less scrutiny than effects, although the budget allows more. With N1's wording and N2's trigger the claim is narrow enough.

**(3) Keeping C2 as exploratory: acceptable, but stop using X1's labels.** "Discrimination cost" and "favours successes" import the reading §4 disclaims. Report ΔAUC and intervals, call it "telling a failed last move from a successful one", and drop the "blocked twins also told apart" claim set's implied extra rigour: it is confounded by different cues, not fewer.

## Verdict

**No BLOCKING problems. Ready to freeze after N1 to N4 and the updated §13.1.**

