# F3: confirming methods check (2026-12-11), verbatim

The methods reviewer, on the revision at 872cf5b, before any F3 score. Responses: `F3_belief_design.md` section 12.1.

---

# Confirming methodological check of F3 at 872cf5b

Read-only, and no F3 score exists. I reran planted worlds through the new `analysis.py` on X2's real pairs (Holm over six like cells, 1 to 3 seeds, 1,000 draws). The F3 tests give 31 passed and 1 skipped (torch not installed) with the real item files. Scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/` (`confirm.py`, `fixcheck.py`).

## Status of the first review

| Finding | Status |
|---|---|
| B1 product cap | **Resolved.** The same worlds with the other probes at +3, +10 and +25 now give E1 of 0.00 (no direct shift) and 0.42 (4-nat direct shift) at every level. |
| B2 saturation | **Partly.** Moderate saturation is caught by the twofold rule. The rule is waived when E2 is "residual remains", and E2 can be falsely so (N1). |
| B3 coherent read as rational | **Resolved.** |
| B4 account table | **Mostly.** It is now one deterministic mapping, but section 2 says distortion predicts E2 above its bound while the table grants distortion without it (N1). |
| S1, S2, S3, S4, S8 | **Resolved.** |
| S5 baseline incoherence | **Partly** (N3). |
| S6 generic lean | **Partly** (N4). |
| S7 simulation | **Mostly.** It has no world where success sits at a different level from location, so it misses N1. |

The additive rule, the location-only gap and scoring twins on fewer units hold up; I have no finding on them.

## BLOCKING

**N1. E2 can read "residual remains" in a belief-only world, and that switches off the exchange-rate protection.**
Location: 5.3, 6; `account()`, first branch.

Section 5.3 says the bound holds "whatever the exchange rate" and that saturation "cannot create a false residual". The bound assumes the success and location answers are calibrated to each other as probabilities, which 5.2 says they are not. If success sits higher than location or is more compressed, a shift that runs wholly through belief crosses the probability scale's middle while location stays below 0.10. I suggested the probability scale in B2 and missed this.

All worlds below are belief-only (no direct shift). Labels were the same in all three seeds:

| Planted world (TextWorld) | E1 | E2 | Reading given |
|---|---|---|---|
| success = 0.7 × location + 8 | 0.00 | 0.50, residual remains | mixed evidence |
| success = 0.7 × location + 11, location flattens at 12 nats | 0.45, not rate-robust | 0.67, residual remains | **mixed: the prediction moves beyond the belief** |
| success = 0.12 × location (gap 16 nats), location flattens at 4 nats | 0.78, rate-robust | 0.14, residual remains | **distortion account supported, no qualifier** |

The first two worlds are not exotic for Qwen. On X2's stored scores (positive wording), its mean neutral P(success) on failures is 0.36 in TextWorld and 0.83 in ALFWorld, and the task-line probability shift is already 0.29 and 0.28. If Qwen's location answers are competent, E2 will probably read "residual remains" in those cells. The twofold rule would then protect nothing exactly where it is needed.

The twofold rule alone does not bound saturation either. With E2 inside its bound, a belief-only world with location flattening at 6 nats read "distortion account supported" in 2 of 3 TextWorld seeds, and at 8 nats in 1 of 3 ALFWorld seeds. Section 10's "never rate-robustly and never on E2" holds only for the worlds simulated there.

Fix:
1. **Require both** a rate-robust E1 and E2 "residual remains" for "distortion account supported" and for "mixed". One alone reads "beyond belief, not established" and names the missing part. This matches section 2.
2. **Restrict E2's subset** to failures that are also coherent under the neutral line (predicted success at most 0.10). E2 then asks whether the task line makes a coherent prediction incoherent. This empties the subset in the third world ("not readable") and leaves about 198 Qwen TextWorld, 46 Qwen ALFWorld and at most 3 OLMo failures before the location condition. Co-report the current version.
3. **Reword 5.3 and section 10:** E2 shows that the prediction contradicts the model's stated probability, not that the shift bypasses belief. Add the worlds above to the simulation.

What remains after the fix: saturation worse than twofold together with a success offset can still read as distortion (0.7 × location + 8, flattening at 6). State that as a limitation.

## SHOULD-FIX

**N2. "Within what the belief allows" over-claims.** E2 bounds a shift, not a level: predicted success of 0.9 under both lines gives a shift of 0 and earns this label. Section 10 also gives it to a pure 6-nat distortion in 5 of 5 seeds. Rename it "no probability shift above 0.10", and say it supports neither account.

**N3. Qualifiers can contradict the headline.** A cell can read "distortion account supported" and be qualified as "accounted for by the model's belief about the game's rules", or as already ignoring the location belief with no object named. The baseline check also counts only answers above even odds, so the third world above (neutral P(success) about 0.28 where belief allows 0.10) was not flagged. Fix: either qualifier downgrades the reading to "beyond the elicited state belief; cause not isolated", and the baseline check uses the 0.10 bound (mean neutral P(success) on near-certain failures).

**N4. The "here" control is weak evidence of absence.** Its answer is true and stated in the last observation, so it will sit near the ceiling, where an upward lean cannot show. It also qualifies only belief-consistent cells, though "mixed" equally relies on the location shift being real. Fix: apply it to every cell whose belief moves toward the enabling state, and report it as "uninformative" when most neutral "here" answers lie beyond 15 nats.

**N5. Dropping a failed containment probe biases toward distortion.** Containment is the rational account's most natural route. If that probe fails its gate, its shift leaves the belief side and E1 rises, with no flag. Fix: a cell that drops containment cannot read "distortion account supported" or "mixed"; qualify it "containment belief not measured".

**N6. Belief "unchanged" is not relative to the shift.** The margin is 0.10 of the location gap. With a success shift of 0.21, a belief carrying about 40% of it was labelled "unchanged", which opens the distortion row. Fix: use 0.25 × the success shift, or drop that route and keep the share's lower bound above 0.75.

## Verdict

**Freeze after named fixes: N1 is required; N2 to N6 are short rule or wording changes to make in the same pass.** None changes the prompts, scored units or cost. I do not need another full review if N1's three parts are implemented and its planted worlds are added as tests.
