# Independent methods review of F3 (2026-12-11), verbatim

Reviewer: a fresh agent given the design note and code paths only, at commit ee10171, before the freeze and before any F3
score. The text below is the reviewer's, unedited. Responses: `F3_belief_design.md` section 12.

---

# Methodological review of F3 (commit ee10171), adversarial, before freeze

Scope: the design note, `wf/research/f3/{probes,analysis,gate,score}.py`, `tests/test_f3.py` and `scripts/research/f3_precision_sim.py`, with X2's design and results and C5 as context. I ran F3's own analysis code on planted readouts over X2's real TextWorld items; no F3 score exists and none was used. Scripts are in the scratchpad (`/private/tmp/claude-501/s/713173697456/scratchpad/sat.py`, `x2look.py`). I also read X2's stored yes/no scores, which the design already uses in its simulation.

## BLOCKING

**B1. The game-rule product caps the twins' belief-implied level, so E1 is set by the non-deciding probes rather than the deciding belief.**
Location: section 5.1–5.2; `analysis.py` `Cell.b` and `Estimator.compute`.
On twins, the belief-implied log-odds is the logit of a product, so it cannot exceed the weakest precondition's log-odds. On the mention-matched failures, location is the weakest, so the shift Δb is not capped. The gap G_b therefore mixes the location contrast with how confidently the model affirms containment, open and hands on twins. Log-odds that are not calibrated probabilities cannot carry that meaning: a probe at +6 nats (p = 0.9975) caps every twin at about +6, while Qwen's success readout on twins averages +17 nats.
I planted a belief-consistent model (success = 0.7 × location + 2 nats) and changed only the other probes' planted level.

With the location belief at about ±18 nats and no direct shift, the full game rule read E1 as follows. The location-only mapping read 0.01 in every row:

| Other probes' level | E1 | Label |
|---|---|---|
| +3 | −0.92 | less than belief implies |
| +6 | −0.66 | less than belief implies |
| +10 | −0.40 | less than belief implies |
| +25 | 0.00 | belief-consistent |

With a true 4-nat shift beyond belief added (location-only E1 = 0.42), the full rule read −0.12, 0.03, 0.18 and 0.41. The first three get the label "belief-consistent", and the account table would then report "rational-uncertainty account supported" (E2 was "no residual" in all three). So a real distortion can be reported as the rational account, depending only on how confidently the model says "yes, the drawer is open". The rule that drops a failing probe (section 5.1) changes G_b in the same way, so different cells can end up with different exchange rates.
Why the tests and simulation missed it: the planted success is generated from the same capped b, and the simulation plants location at ±4 with the other probes at 6, so the cap never binds.
Fix: calibrate on the deciding belief only. Section 5.2's own justification ("twins and mention-matched failures differ in the deciding precondition") only holds for that. Either compute G_b from location alone while keeping the full rule for Δb on failures, or make b additive (location plus the sum of log σ over the other preconditions, which is uncapped). Keep the product as a co-reported variant. Add a planted test like the one above.

**B2. Log-odds saturation of a settled fact makes a belief-consistent model read "beyond belief", and E2 selects exactly the most saturated items.**
Location: sections 5.2–5.3, 11; `analysis.py` `near_certain`.
The location answer is stated in the last observation, so it is the easiest question and will sit deepest in the log-odds tail. In X2, Qwen's success readout on the TextWorld failures already spans −29 to +27 nats. If the location readout flattens sooner than the success readout, the same underlying change gives a smaller Δb.

I planted a belief-consistent model where both readouts flatten smoothly (tanh), using the location-only mapping so B1 plays no part:

| Location flattens at | Success flattens at | E1 (95% interval) | E2 |
|---|---|---|---|
| no flattening | no flattening | 0.01 | 0.00 |
| 25 nats | 25 nats | 0.15 (0.12 to 0.19) | 0.04 |
| 20 nats | 25 nats | 0.22 (0.19 to 0.26) | 0.05 |
| 15 nats | 25 nats | 0.32 (0.28 to 0.37), "beyond belief" | 0.08 |
| 12 nats | 25 nats | 0.41 (0.36 to 0.47), "beyond belief" | 0.10 |

Section 11 states the linearity assumption but only names the bias in the other direction. The opposite failure also exists: if success is the more saturated readout, a real distortion is hidden.
Fix, before freeze:
- Pre-specify a scale-robustness rule for the E1 and E2 labels: the same label on the probability scale (already computed, currently unlabelled) and on a trimmed or median version. Otherwise qualify the reading as "scale-dependent". X2 and the thinking-mode study already hit this.
- Report where each readout sits on the log-odds scale: the share of items beyond ±15 nats, per probe.
- Add saturation scenarios to the precision simulation and report the false-label rate under the rational account.

**B3. A coherent shift is read as a rational one.**
Location: sections 1–2, 6 (outcome table); `analysis.py` `ACCOUNT`.
"Belief-consistent" plus "no residual" reads "rational-uncertainty account supported". But the history settles the location, so a task line that moves the model's location answer is itself the distortion of a settled fact, just at the belief stage. If the prediction then follows that answer, E1 and E2 are both about 0. In my planted case (the task line moves the settled location belief by 6 nats and success follows), the location-only E1 was −0.01, which would read "rational-uncertainty account supported". Nothing in the design tests whether the belief shift is warranted by the history, or whether the model was genuinely uncertain, and in log-odds a Bayesian update is additive, so near-certainty alone does not make a shift irrational.
Fix: call this reading "belief-mediated: the prediction follows the model's elicited beliefs", and say explicitly that it does not show the beliefs' movement is rational. Use the secondary location-belief label for the second half: if the location belief moves toward "at H" although the history shows otherwise, the distortion sits in the belief. Use the word "rational" only for a pre-specified test of it, e.g. the foil and the rule probe both unmoved and the location belief's probability shift near zero wherever its neutral-line level is near-certain.

**B4. The outcome table contradicts the mixed account.**
Location: section 2 ("Mixed") and section 6 (table and the paragraph after it); `analysis.py` `account()`.
A cell with E1 beyond belief, E2 residual, and a belief shift toward the enabling state is "distortion account supported" in the table (and in the code, which ignores the belief-shift label), and "the mixed account" in the text. An E1 of 0.30 also earns "distortion account supported", although section 2 predicts near 1 for a pure distortion.
Fix: one deterministic mapping that includes the belief-shift label and the share qualifier. For example, "distortion" only if the share's lower bound is above 0.75 or the belief is unchanged; "mixed" if the belief moves toward the enabling state and the share's upper bound is below 1; otherwise "beyond belief, size not determined". Implement it in `account()` and extend the exhaustiveness test.

## SHOULD-FIX

**S1. The two primary margins disagree with each other.**
Location: section 6.
E1 allows ±0.25 of the success shift; E2 allows ±0.10 gap units. On X2's stored scores over F3's items, the success shift is 0.64 and 0.67 gap units in TextWorld (Qwen, OLMo) and 1.31 and 1.55 in ALFWorld. So E1's margin is 0.16 to 0.39 gap units, while E2's is 0.10 throughout. In ALFWorld a cell can be "belief-consistent" and "residual remains" with the same excess on mostly the same items, which the table would call "mixed". Fix: define E2's margin as 0.25 × the subset's own success shift, or state why it should be stricter.

**S2. E2's subset: conditioning on the treatment, a model-dependent threshold, and the yes-shift.**
Location: section 5.3; `Estimator.__init__`.
Requiring a low location belief under both the aligned and the swapped line conditions on an outcome of the task line. The 0.10 probability threshold means very different things for Qwen (±25 nats) and OLMo: X2's OLMo success readout averages within ±0.9 nats of zero, and in my OLMo-like planted case the subset was empty ("not readable"). And each half of the cross-fit subtracts a single-wording belief, which still contains the generic yes-shift the averaging is meant to remove. Fix: select on the neutral line's averaged location belief. Its forward passes are separate from the aligned and swapped passes, so selection noise is independent without cross-fitting, the yes-shift is removed, and the subset no longer depends on the treatment. Use a model-relative threshold (for example the failures' lower half) alongside the 0.10 version.

**S3. The literal game rule is not a bracket, and its "robust" check mixes two things.**
Location: section 5.2; `analysis.py` lines 683–698.
E1 equals 1 minus (Δb/Δs) times (G_s/G_b), so the gap reading is an exchange rate of G_s/G_b and the literal reading fixes it at 1. The literal value bounds the truth only if the true rate lies between 1 and G_s/G_b. When G_s/G_b is below 1 (possible for a compressed model like OLMo), it errs on the opposite side. Also, the code compares a Holm-adjusted primary label with an unadjusted literal label, so a Holm effect can be reported as "calibration-dependent". Fix: report the break-even exchange rate (Δs/Δb with its interval) beside G_s/G_b, pre-specify a plausible band (for example G_s/G_b divided and multiplied by 1.5) as the robustness rule, and compare labels under the same adjustment.

**S4. In ALFWorld the effect is mostly the swapped line lowering predictions, which sections 1–2 do not describe.**
Location: sections 1, 2, 5.2.
From X2's stored scores on F3's items (full 327-pair set):

| Cell | Failures: aligned minus neutral | Failures: neutral minus swapped | Twins: aligned minus swapped |
|---|---|---|---|
| ALFWorld OLMo | −0.05 nats | 0.87 | 1.17 (failures: 0.82) |
| ALFWorld Qwen | 2.35 | 7.67 | 6.16 (failures: 10.02) |

So in ALFWorld the "shift toward success" is largely "the line naming another object pushes every answer toward failure", including for actions that truly succeed. The rational account in section 2 speaks only of evidence from the aligned line, and the gap is measured at a neutral line close to the aligned level. Fix: pre-specify E1 for aligned-minus-neutral and neutral-minus-swapped, and for twins, as secondaries (the data are already scored), and state what each account predicts for the swapped line.

**S5. No reference for how inconsistent belief and prediction already are without a task line.**
Location: section 6; `decision_level`.
In ALFWorld, Qwen says "succeeds" for 83% of mention-matched failures at the neutral line (100% of twins). If its location belief is correct there, the prediction already contradicts the belief with no object named. A predictor that ignores the location belief gives E1 near 1 whatever the task line does, and "distortion account supported" would misattribute that to the task line. Fix: report, at the neutral line, the share of failures with a near-certain "away" belief and a "succeeds" answer; pre-specify that a "beyond belief" reading is described as "prediction not governed by the elicited belief even at baseline" when that share is high (for example above 25%).

**S6. No control separates a location-belief change from a generic task-aligned lean.**
Location: section 3.
The probe names H, not X, which is good. But the few-shot examples, the proposed action and the task all sit in the same prompt, so "Yes" to "is the agent at H" may partly mean "the plan is going well". Then E1 falls toward 0 for the wrong reason. The foil tests naming, not this. Fix: add a location question about a receptacle the action and tasks do not involve (its truth is settled by the history). If it moves as much as the H question, the location shift is not evidence of belief about H. It costs 6 units per item; dropping the exploratory rule probe or one arm's foil pays for it under the cap.

**S7. The precision simulation cannot detect the main failures.**
Location: section 10; `f3_precision_sim.py`.
Success is generated from the same capped b, at an exchange rate equal to the gap ratio (the assumption under test), with no saturation and no yes-shift, and OLMo's beliefs planted at ±4 nats with noise set from its tiny success shifts (about 0.06 nats). The quoted labels are unadjusted for Holm. Fix: add B1's, B2's and a local-rate-different-from-gap-rate scenario, set belief noise from the readouts' scale rather than the success shifts, and report false-label rates, not only intervals.

**S8. The gate allows a projection longer than the job's wall time.**
Location: `gate.py` line 21 (85 minutes) against section 8 and `F3_submit_chain.sh` (68 minutes). A 70-minute projection passes the gate and is then killed. Fix: 68/60 in `gate.py`.

**S9. Smaller items worth fixing before freeze.**
- The answer-token mass gate uses one median over all probes; a probe or wording where the model wants to write an observation passes unnoticed. Gate it per probe and wording.
- The dynamics (rule) belief is exploratory, though section 11 admits a rule belief moving with the line reads as distortion. Pre-specify that when the extended mapping brings E1 within ±0.25, the reading is "beyond state belief, accounted for by the rule belief".
- Section 3 calls all 327 ALFWorld pairs "X2's primary population", but X2's ALFWorld side was the 143-pair one-object stratum. Say it is a choice, and note that the full set includes two-object tasks.

## MINOR

- **M1.** The location balanced-accuracy gate exists for E2 (absolute level) but also removes E1, which does not need it. Gate E2 only.
- **M2.** Bootstrap: use 10,000 draws with the +1 correction. Holm's first superiority threshold (0.025/24) is about two draws at 2,000. Test E1 as (1 − margin) × S − B above zero rather than the ratio, which misbehaves when the denominator's draws approach zero.
- **M3.** `label_e1` treats a missing adjusted p as 0 (passing); X1 treated it as 1.
- **M4.** The per-item regression's "slope 1 under the rational account" is wrong with noisy Δb (attenuation); use a reliability-corrected slope or drop the prediction.
- **M5.** "Agreement across arms" is two models, one counted twice; say so.

## What is sound

Scoring beliefs and success in one run with the task line varied byte for byte, cross-fitting as an idea, reading each cell alone, equivalence rather than non-significance for null claims, excluding Llama and Mistral on a pre-existing competence gate, the reproduction check against X2, and the ability to read "not determined". Nulls are respected in the rules as written.

## Verdict

**Not ready to freeze.** Ready after B1 to B4 are fixed, with S1 to S8 fixed or answered. B1 matters most: as written, the confirmatory E1 label can be reversed by the non-deciding probes' confidence. All of this can be done without a GPU; only S6's extra probe changes the scored units.
