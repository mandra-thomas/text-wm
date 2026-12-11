# Independent methodological review of SYN version 3 (commit 77d5a1d), 2026-12-11

Reviewer: a fresh general-purpose agent, briefed with the design note and code paths only. Verbatim below; the response table is at the end.

---

# Methodological review of the synthetic-worlds design, version 3 (commit 77d5a1d)

I read the design note, the earlier review, the pilot note and the code. I built the main and pilot item sets, computed extra surface features on them, and ran the repository's own analysis code on planted scores. I did not edit the repository or submit anything. All 34 tests in `tests/test_syn.py` and `tests/test_syn_analysis.py` pass. Scratch scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/review_syn3_method/`.

## Verdict

**Do not freeze yet. Two findings must be fixed first. Both are CPU work (roughly half a day), and the first changes the pilot's items, so it must be done before the pilot runs.**

- **B1.** At both depths, the final state of the decoy box always equals the right answer. The competence gate therefore cannot certify that a model tracks the holder. It also cannot certify that the D0 cells need no rule application, which is the premise of the depth contrast.
- **B2.** The confidence-stratified depth contrast (D|b) is biased toward the "reasoning budget" account. Planted scores in which the goal effect depended only on the model's uncertainty were read as "budget consistent, uncertainty contradicted".

With those fixed, the three kinds of cause (environmental dynamics, agent intentions, prior knowledge) can be estimated separately in the main blocks. Section 1.11's audit is correct as far as it goes. I checked these points on the built items:
- Within every cell, events touch the aligned and the swapped object's boxes equally often.
- No agent action names either object outside the policy block.
- The swapped box's final state is unrelated to the label (AUC 0.50).

The release rule does not depend on any outcome. The unresolved weaknesses are in how F and D are interpreted (S1, S2) and in the policy block (S4).

## BLOCKING

### B1. The decoy's final state always equals the answer, so the gate and the depth contrast are not identified (world.py `segment`, lines 346–355)

**What happens.** In every pair the decoy B is shown with the opposite flag word from the holder H. At D0 the event switches B. At D2 the event switches H. After the event, B and H therefore always agree, at both depths. Over all 810 design-block pairs per depth, the 720 replication pairs, the 1,620 policy pairs and the 540 pilot pairs (`feat.py`):

| Rule a model could use instead of tracking the holder | D0 AUC | D2 AUC |
|---|---|---|
| The decoy's final state | 1.00 | 1.00 |
| Take the first box named in the last event and flip its shown word | 1.00 | 1.00 |
| The majority state of boxes at the current place, after events | 1.00 | 1.00 |
| The swapped object's box's final state | 0.50 | 0.50 |

**Why it matters.**
- A model that tracks events but confuses the holder with the decoy still passes every cell. So does one that answers by the state of the box that changed last, a recency strategy that is plausible for language models. The gate's surface-rule audit does not include these rules.
- For such a model, D0 also needs one rule application. The depth contrast then no longer varies what it claims to vary, and neither do the confirmatory verdicts (budget, uncertainty) that rest on it.
- The event order is also fixed: at D2 the holder is always named first and the swapped object's box second.

**Fix.** Either:
- **(a)** Make D0's events touch two start-place boxes (A0 and A1), never B. The decoy-confusion model then fails D0 and is caught.
- **(b)** Preferred. Make D0's events name the same two boxes as D2 (H and E) with an inert word defined in the rules, for example "Box H rattles. Box E rattles." with the rule sentence "'Box <box> rattles.' means that nothing about the box changed." D0 and D2 would then differ in one word, with the same boxes named. This also removes the confound "at D2 only, the event names the action's box and the goal object's box just before the action".

In either case, draw the order of the two named boxes per skeleton, add these rules to `shortcut_features` and the dry run, and rebuild and refreeze the items before the pilot.

### B2. Thirds leave too much confounding in D|b, which favours "reasoning budget" (analysis.py `depth_within_strata`)

**What happens.** D2 failures are less certain than D0 failures. Within a third of the pooled confidence scores, D2 failures still sit higher than D0 failures. If the goal effect depends only on uncertainty, D|b then stays above 1 instead of returning to 1. The rule requiring at least 10 failures per third and depth does not prevent this.

**Evidence.** I ran `wf.research.syn.analysis` at main size on planted scores in which the goal effect depends only on the model's uncertainty, with two models. The true D|b is therefore 1.

| Separation between depths (smallest count in a third) | Raw D | D\|b, 95% interval | Reading |
|---|---|---|---|
| Moderate (36 of 360) | 2.53 | 1.21 (1.17 to 1.26), "above" | budget consistent, uncertainty contradicted (wrong) |
| Larger (22 of 360) | 3.71 | 1.33 (1.26 to 1.40), "above" | budget consistent, uncertainty contradicted (wrong) |
| Three other settings | 2.4 to 2.9 | 1.15 to 1.18, "equal" | correct, but biased |

The existing test (`test_planted_uncertainty_signature`) does not catch this. In its scenario the thirds contain zero failures at one depth, so D|b reads "too sparse" and the test passes without testing the estimator. Section 5.2's claim that a wrong account reads consistent in at most 1.5% of runs does not model this bias.

**Fix.** Two estimators cut the bias to 0.98–1.04 on the same planted scores (`fixdb.py`):
- match each D2 failure to the nearest D0 failure of the same model (and family) on neutral log-odds, within 0.2 standard deviations; or
- use ten strata restricted to the range where both depths have failures.

Add a test that plants uncertainty-only effects with overlapping confidence and requires D|b not to read "above". Re-run `syn_readsim` with the chosen estimator.

## SHOULD-FIX

### S1. "Reasoning budget" is not separated from "the display misleads" (section 3.6)

D2 failures are exactly the items where the shown word says the box is reachable; D0 failures are those where it says it is not. A D2 failure and a D0 success twin have the same display. An account in which the goal makes the model lean on the display would also raise D, and D|b.

D3 (two switches, so the display is right again, but two updates are needed) separates the two, but it is only in the full version. **Fix:** add D3 for the familiar and arbitrary families to main, at about 5,400 more passes (about 12%). Alternatively, reword the verdict to "the goal effect grows when the shown state must be reversed".

### S2. The family contrast (F) is confounded with confidence, and the few-shot pattern may interact with it

- **Confidence.** The gate requires an AUC of at least 0.80, not equal competence. If the models are less sure under arbitrary rules, the uncertainty account predicts F above and plausibility predicts F below. The two can cancel and read "equal", which contradicts plausibility. The table gives the uncertainty account no prediction for F. **Fix:** report F within matched confidence (the B2 estimator), and let the plausibility verdict use it.
- **Few-shot pattern.** Both examples that take the task's object fail, and the only non-goal take succeeds. Under the aligned line the action looks like the failures; under the swapped line it looks like the success. This pulls the goal effect down, probably more where the model is unsure (arbitrary rules, D2). The neutral-line sensitivity covers only familiar D0, so it cannot see this. **Fix:** score the failures of the other three primary cells with the neutral-line example set, aligned and swapped lines only. That is about 1,620 more passes (3.6%).

### S3. The reading rules (analysis.py)

- **D and D|b can rest on different models.** D|b drops any model whose strata are too sparse; D keeps all of them. Budget and uncertainty are decided by comparing the two. **Fix:** recompute D on D|b's models for that verdict.
- **Pooled labels can hide opposite per-model results.** Models' ratios on opposite sides of the reference are only flagged. **Fix:** if two claim-set models' 95% intervals lie on opposite sides of the reference, the account reads "heterogeneous", not "consistent" or "contradicted".
- **The X2N replication depends on D2 competence.** Its C1 gate uses the family-and-depth claim set, which requires D2. If no model passes D2, the D0-only naming and desirability replication is silently unread. **Fix:** gate the replication on C1 over its own D0 claim set.

### S4. The history-policy block does not test pursuit (section 1.12)

The X-directed step is "take the X from box B / Nothing happens.", one or two lines before the probe "take the X from box H". It is a visible failure of the probe's own object and verb. It has the same form as few-shot example 3 (a goal take from a box that does not hold it, which fails). And it is not a coherent pursuit, because X is visibly in H. The Z-directed step has none of these properties relative to the probe. The "coherence interaction" therefore mixes pursuit with a recent failure of the same action, and possibly a shifted baseline. The note's "cannot separate pursuit from mention" understates this.

**Fix:** use a directed step that does not repeat the probe, for example a failed "put the X (or Z) in box B". Or state the interpretation as "effect of a recent failed attempt at the named object". Also report which models pass the familiar and arbitrary D0 gates beside these numbers, since policy cells are not gated.

### S5. Minimal size and the release rule

- Section 3.10 makes everything at minimal size beyond the direction of F and D exploratory. The code still prints account verdicts with a "confirmatory" column. **Fix:** have the report label them exploratory when the version is minimal.
- The release rule has no outcome dependence, but "the unallocated pool can cover" is judged by whoever keeps the ledger, at an unstated time, after the pilot table is visible. **Fix:** evaluate it at the gate's completion and commit the ledger snapshot with the decision.

## MINOR

- **M1. The adversarial subset is not only pairs where proximity misleads.** About 22% of D0 pairs are ties, which count as adversarial though proximity is uninformative there. Ties are broken alphabetically. The gate's purpose is not harmed, but the description should say "misleads or ties".
- **M2. The anchor has unexplained events.** Without rules, "Box B switches." has no common-sense meaning, so the anchor is not "decided by common sense alone, as in ALFWorld". Say so, or use a plain wait.
- **M3. The X2N comparison mixes vocabularies.** X2N's "not separated" means "some account untested", this design's "undecided". A string comparison would report "differs" for the same result. Compare account statuses only.
- **M4. Incomplete runs.** Section 8 says scores are used "only as far as each cell is complete"; the code uses any scored item. The analysis also runs after any job outcome, before a possible retry. Mark it preliminary until the retry is settled.
- **M5. Fixed examples.** All familiar items share at most two example sets. The skeleton bootstrap does not cover that choice, so F is conditional on it.
- **M6.** In 13 of 270 other-directed histories, the agent already holds O1. Harmless.
- **M7.** Section 5.2's claim that no size can establish the uncertainty account is an assumption. In the planted runs, D|b read "equal" with narrow intervals when confidence overlapped.

## Answers to the brief's questions

1. **Separability.** Yes for the main blocks once B1 is fixed. The policy block does not isolate the history's intention (S4). The uncrossed pairs are stated honestly.
2. **The gate.** The thresholds, the adversarial subset, pooling over namings and the two-model rule are reasonable for a viability check. The gate is not adequate as built, because three decoy or recency rules pass it perfectly (B1). It also does not certify that competence is equal between the cells being compared (S2).
3. **The confirmatory family and table.** The Holm, equivalence and unstable-denominator rules are sound. D|b is not (B2). The reading rules need S3. I found no outcome-dependent choice beyond S5.
4. **The two-box events and policy block.** The events fix the version-2 coupling but introduce B1. The policy block introduces S4.
5. **Power.** F and D are powered as stated. The main D|b problem is bias, not sparse strata. Re-run the power simulation after B2.
6. **Note against code.** The mismatches affecting validity are B1 (the surface-rule table), B2 (the 1.5% claim), S5 and M4.

---

# Response (2026-12-11, before the freeze; no score exists)

| Finding | Response | Where |
|---|---|---|
| B1 decoy's final state equals the answer | Fixed with the preferred option extended to all three boxes of the place: at D0 they rattle (defined as changing nothing), at D2 they switch; the order is drawn per skeleton. The decoy's final state is now the opposite of the answer at both depths, the swapped box's is unrelated (AUC 0.50), and no surface rule exceeds 0.70 at both depths. The decoy and event-position rules are in `shortcut_features` and a test; items rebuilt | design 1.3, 1.11; `world.segment`, `items.shortcut_features` |
| B2 thirds bias D\|b upwards | Replaced by ten confidence bins per family inside the range where both depths have failures, overlap weights, at least 60 matched failures. On planted uncertainty-only scores the estimate is 1.00 to 1.04 in six settings where raw D is 1.5 to 3.5; on a planted ratio of 1.6 it is 1.61. A test plants uncertainty-only effects with overlap and requires "equal". The old outcome simulation's D\|b rows are marked superseded by `syn_matchsim.py`, which runs the real analysis | design 3.4, 5.2; `analysis.confidence_matched` |
| S1 budget not separated from "the display misleads" | Both: D3 for both primary families is in the main item set (3 yes/no passes; 3,240 passes), and the budget verdict is worded "grows when the shown state must be reversed" | design 1.3, 3.9 |
| S2 F confounded with confidence; few-shot pattern | F\|b (matched on confidence) is a pre-specified sensitivity and qualifies the plausibility verdict when its label differs; the neutral-example sensitivity covers the failures of all four confirmatory cells, aligned and swapped | design 3.4; `prompts.arms` |
| S3 reading rules | Budget and uncertainty read D on D\|b's own models; a "heterogeneous" label when two claim-set models' intervals lie on opposite sides of the reference; the replication has its own D0 C1 gate | design 3.5, 3.8 |
| S4 policy block | The directed step is now a failed "put the X (or Z) in box D", which does not repeat the probe; the interpretation is restated; the D0 gates are reported beside it | design 1.12 |
| S5 minimal size; release rule | The report labels account verdicts exploratory at the minimal size; the release rule is evaluated once, when the gate finishes, with the ledger status recorded | design 8 |
| M1 ties in the adversarial subset | Stated ("misleads or ties": no more than in the failure) | design 3.3 |
| M2 anchor's unexplained events | The anchor's event is now "rattles", whose ordinary meaning is that nothing changes | design 1.3 |
| M3 X2N vocabulary | Account statuses only are compared | design 3.7 |
| M4 incomplete runs | Banner at the top of the report; text corrected | design 8 |
| M5 fixed examples | Stated as a limit | design 7 |
| M6 held object | Accepted, harmless (the other-directed step now fails because the agent is not at box D) | — |
| M7 uncertainty account | Statement superseded by the check in 5.2 | design 5.2 |
