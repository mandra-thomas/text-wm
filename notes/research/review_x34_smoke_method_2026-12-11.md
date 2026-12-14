<!-- Independent methodological review of commit a3835ff, saved verbatim. Responses: x34_smoke_review_responses_2026-12-11.md -->

# Methodological review of the X3/X4 foundations and the neutral-line smoke (research/X34-design, a3835ff), 2026-12-11

**Verdict.**
- **Smoke: do not freeze as written.** The task-line guard is sound and no goal effect can leak. But the smoke scores the rules-stated arm before the engine audit the frozen rules require (R1). It also forecloses option A under the frozen wording, unless the owner decides that first (R2). Removing the rules-stated parts and recording the option A decision clears it.
- **Cue-balanced constructions: do not adopt.** The claim that they pass the cue-only control does not survive a wider set of cues (R3, R4).

**How I checked.** I read the listed files, the frozen files and the code. I ran the tests and my own analyses on an exported copy of a3835ff, using the already-built item files. Their SHA-256 match the committed build reports for X3 and the balanced X4; for the designed X4 I did not compare the hash. No model was run and nothing in the worktree was modified. My scripts are `a.py` to `e.py` in `/private/tmp/claude-501/s/713173697456/scratchpad/x34methrev/` (a temporary folder; copy anything you want to keep).

## FATAL findings

### R1. The smoke scores the rules-stated arm before its mandatory engine audit (frozen-rule breach)

`x34_crossenv_rules.md` §2 says the engine audit runs on every history step, example and test action "before any score of the arm or stage". The milestones note says that audit for ALFWorld and TextWorld (M12a) is "designed only". The smoke's `rules_tw` and `rules_alf` parts score that arm on 80 items. If the audit later fails its 1% rule, the paragraph must be revised "before any score", which would no longer be possible without a deviation.

These parts have a second problem. The same items are also scored under X2's prompt, also on the neutral line. The smoke therefore computes part of a pre-specified comparison (what stating the rules does), and shows gate behaviour on confirmatory items (20 of the 331 TextWorld pairs, 20 of the 143 ALFWorld pairs). In X2, Llama and Mistral failed the yes/no gate in both environments, so this is a direct preview of whether stating rules rescues them into the claim set.

**Fix.** Drop `rules_tw` and `rules_alf`, or finish M12a first. Keep `x2_identity_*`: it has no paragraph, so it is safe and answers question 2. Seconds per pass for the rules arm can be scaled from the identity part.

### R2. The smoke forecloses option A under the frozen wording, and no flag says so

Frozen rules §4 admit option A's models "only if adopted before X3/X4's freeze and **never after any X3 or X4 score**". The smoke's neutral-line scores are X3 and X4 scores. M11's acceptance test says "any X3/X4 **treatment** score", which is weaker than the frozen text, while M15 and F2 still treat option A as open.

**Fix.** Before submission, either the owner decides option A, or a dated deviation states that neutral-line smoke scores do not count. If neither arrives, drop the X3 and X4 parts and run only the identity check.

This is fatal to the order of events, not to the smoke's content.

### R3. The X4 cue-balanced failure fails the control: an action-only baseline separates it at AUC 0.96

The note reports 0.56, "does not separate". I fitted the module's own ridge-logistic model, with folds grouped by world, to the last one, two and three **action names** only. No view, no object and no outcome were included.

| Cues used (actions only) | X4 designed | X4 "balanced" |
|---|---|---|
| Last action (the only action cue `cues.py` has) | 0.83 | 0.50 |
| Last two actions | 0.89 | 0.91 |
| Last three actions | **0.91** | **0.96** (about 0.94 to 0.97) |

The balanced set is *more* separable than the designed one, and the designed set crosses the note's own 0.90 line ("gives the answer away", not "partly separates").

The cause is the construction. The twin follows a shortest path to X. The failure is the first action sequence, in sorted order, that ends on the same action, so many failures dither:
- The commonest added sequences are left-right-left and right-left-right.
- Two consecutive opposite turns occur among the last three actions in 60% of failures and 0% of twins.
- The last view repeats an earlier view in 47% of failures and 1% of twins.
- X is one step away in every twin, but two or three steps away in 197 of 300 failures.

In **both** X4 constructions, "some object is 1 step forward" holds for 100% of twins and 0% of failures, because the front cell of a failure must be empty or a wall. A model never has to bind *which* object is in front. X3 has a decoy twin for this; X4 has nothing.

**Fix.** Withdraw the 0.56 reading and do not adopt. See "A better construction" below.

### R4. The X3 cue-balanced twin replaces one perfect cue with another

The twin's prior write is `modify_pending_order_address`; the failure's is `modify_pending_order_items`, which is also the test call's tool. "Has the test call's tool already been used?" is therefore true for 100% of failures and 0% of twins. In the designed construction it is 100% for both, so the revision *introduced* it. It is not the deciding fact, and `cues.py` misses it because `last_action_type` is always `get_order_details`. The 0.57 describes the cue list, not the items.

Two further problems:
- In **81%** of balanced twins the address change writes the address the order already has, so W's record is unchanged. The "working write" is mostly a null write.
- `history_chars` looks harmless pooled (0.58), but the failure is longer in 100% of pairs. The length of the second W record minus the first separates at 1.00. This one is close to the deciding fact, so I do not rest the finding on it.

**Fix.** Do not adopt.

## SHOULD-FIX findings

### R5. The smoke's use rule is inadequate, and biased against balanced constructions

- **The flag is undefined.** "No competence at all" has no number. The X3 balanced cell has 17 pairs, all pending, so its AUC will be very imprecise.
- **It selects in one direction.** A balanced construction is harder by design, so a "no competence" veto can only favour the one where surface cues help.
- **§5 contradicts itself.** It says the choice must ignore competence, and that measuring both means the decision "is not delayed by a further GPU round".
- **The readout shows the owner both AUCs side by side** before F1 is decided.
- **The neutral line is not neutral about selection.** It cannot reveal a goal effect, but neutral-line AUC, mass and non-degeneracy *are* the claim-set gates.

**Fix.** Put only I1 to I4, mass and timing in `gate.json` and `readout.md`. Write AUCs and positive shares to a separate file, opened after F1 is recorded. Delete the flag. State that only a failed I1 to I4 may justify changing code or prompts.

### R6. Over half of the smoke's X3 items are main-run items

52 of 77 X3 items come from the confirmatory set. Re-scoring them is harmless only if no prompt change follows. **Fix:** use the 9 reserve pairs plus orders outside the item set, or add the R5 rule on permitted changes.

### R7. "The deciding fact separates at AUC 1.00" is not a positive control

The builders already remove every item on which that checker disagrees with the label, so the number is 1.00 by construction. It also never enters the regression, so it says nothing about whether the *cue pipeline* can detect a signal. `cues.py` scores UNKNOWN as a success, hiding undecidable items.

**Fix.** Call it a consistency check and report UNKNOWN separately. The real positive controls are the planted-cue test and the designed sets. Add one: put the deciding string into the same cross-validated model.

### R8. Cue features and thresholds

- "Does not separate" can mean only "the cues we listed do not". Add last two and three actions, tool-name repetition, distance of X, repeated view, any object in front, and a bag-of-words model with deciding strings masked.
- Pooled AUC is right for competence, where a model sees one item at a time. But C2's margin is within-pair, so a cue with a 100% within-pair direction must also be flagged.
- No interval is reported, and 0.65 sits just under the 0.70 gate. Report the model's AUC minus the cue-only AUC with a paired bootstrap, instead of a verdict from fixed cut-offs.

### R9. F1 omits its most important costs

- **Comparability.** The ALFWorld and TextWorld entries use X2's frozen items, where C5 found cue-only AUCs of 0.999 and 1.000. Balancing only X3 and X4 makes the four entries differ in construction.
- **Definition.** X2's mention-matched failure is the twin plus one step away. The X4 *designed* failure matches this; the balanced one can differ in all 3 or 4 added steps. The frozen file imports "shares the twin's history except for one step" from the design, so the note's claim that only one place in the frozen rules is touched is wrong.
- **Predictions.** The frozen BabyAI predictions, and BabyAI-below-ALFWorld, were written for the designed failure.
- **Power.** 150 pairs from 123 users, against 439 from 298. The design calls "about zero" barely reachable at 442.

**Recommendation on F1:** option (a), or (c) with a *repaired* construction as the sensitivity. Not (b).

### R10. Missing flag: the likely claim set is one model

In X2's results only Qwen3-8B and OLMo-2-7B passed the yes/no gate in both environments. OLMo cannot run X3. Unless stating rules rescues Llama or Mistral, the confirmatory outcome is "single model: Qwen" or the matrix. The design's expectation (Qwen, or Qwen with Llama) predates X2. This is no reason to alter frozen rules, but the owner needs it before spending 10 to 13.5 GPU-h, and it makes R2 urgent.

### R11. Swapped objects are not drawn at random (affects C1 directly)

Both builders take the first eligible candidate in sorted order.
- **X4 designed:** the swapped object is blue or green in 227 of 300 pairs, the goal object in 94.
- **X3:** goal and swapped products have a total variation distance of 0.67. Eleven products are never the goal and five are never the swap.

C1 is aligned minus swapped, so any name preference enters C1 as bias. **Fix:** a seeded random draw, before the freeze. Also, X is in the last view of every X4 item but Z in only 43 to 49% (designed), so pre-specify a stratum for "Z visible in the last view".

### R12. F4's explanation is wrong for the balanced twins

An address change is not paid with anything. `View.balance` treats any successful write whose *output* contains the card's id as changing the balance, and every order record prints its payment history. Exempting address changes makes 86 of 86 provable, giving 236 twins, not 150. Moot if R4 is accepted, but the stated reason should be corrected. F4's account of the decoy twins is plausible; I did not test it.

### R13. The X3 family gate can be bypassed silently

`analysis.passes("tau", ...)` uses `all(...)` over whichever families exist. A pending-only set passes the frozen two-family gate with no error. **Fix:** require both keys, and add a test.

### R14. Overstated statuses in the milestones note

- §1, M8 and the table say the smoke is "reviewed, frozen and queued". At a3835ff there is no smoke tag, no `x34_runs.md` and no review file, and the commit message says "not yet reviewed or frozen". M7's "run on ICE" has the same problem.
- "Cue-balanced constructions … pass the control" is false (R3, R4). M5b should read "implemented; fails an extended control".
- "Reproduces the weakness C5 found" is too strong. C5's main cue was mention *recency*, which is balanced here (0.50). X3's cues are mention count and the error line (the design already listed the latter at 1.00); X4's is the action sequence.
- "C1 is affected only through which models pass the gate" is too strong. The failure construction changes the items C1 is read on, and R11 biases C1 directly.

## MINOR findings

- **R15.** About 870 is *scores* per model. Two-candidate R1 takes two passes, so it is about 1,230 (1,080 for OLMo). X2's logs show 11 to 56 s of loading and about 0.1 s per score, so 40 minutes is ample; design §10's 0.3 GPU-h loading figure is far too high.
- **R16.** Projected cost uses the *median* seconds over a mix of one-pass and two-pass arms. Use the mean.
- **R17.** In X3's examples, `modify_pending_order_items` fails both times and the success is an address change. A pending-only set would test only the tool the examples show failing.
- **R18.** The planted-null test asserts only "not positive".

## A better construction (feasibility checked, CPU only)

**X3, symmetric.** Let W3 be another order of the same user in the same family. Success twin: look-ups, read W, *write on W3*, read W, call. Failure: look-ups, read W3, *write on W*, read W, call. Both hold the same tool sequence, one working write with the test tool, a changed-status string, three W records and one W3 record. The model must bind the status to the order. Quick build: **176 pairs (107 pending, 69 delivered), 112 users**, cue-only AUC **0.53** on their module. This is a lower bound, since I did not re-search items, and it keeps **both families**. Limits: delivered is small, and no extended cue audit has been run.

**X4, crossed.** Two histories per world: one ends with X in front, one with W in front. Ask about both objects in both. Each history is then a success for one action and a failure for the other, so **history-only cues are at 0.50 by construction**, and binding is required. About half the worlds qualify (70 and 53 of 120). Balancing length as well is costly (15 and 13 of 120).

Both suit post-17-December sensitivities. Neither should delay the smoke.

## Answers to the five questions

1. **Smoke safety.** No goal effect can be computed. It is unsafe on frozen-rule grounds (R1, R2), and its use rule is inadequate (R5, R6).
2. **Cue finding.** Correct for the designed sets, and understated for X4 (0.91). Wrong for the balanced sets. The 1.00 is not a positive control.
3. **Candidates.** Not valid as built. Not passing X in front is a lesser problem than dithering and the empty front cell. Losing the error line is fine; the new tool-name cue is not.
4. **Flags.** F2, F3 and F5 are right. F1 is incomplete (R9) and F4 partly wrong (R12). Missing: R1, R2, R10, R11.
5. **Overstatement.** Yes (R14).

## Checked and found sound

- The three frozen files are byte-identical to their tags; the guard refuses edits.
- All 31 tests in `tests/test_x34.py` pass on an exported copy.
- The smoke renders only `absent` and `yn_absent` for scoring, and the readout refuses other arms. Smoke, test and example worlds use disjoint seed ranges, and no X4 smoke item is in a main set.
- The identity check is a good test of the scoring path. Its 0.01-nat tolerance is strict, which is acceptable.
- Committed cue numbers match what `cues.py` computes. The audit total (10,712) matches its report, and counts and quotas match.
- `outcome_k` follows the frozen order as far as I read it, the pooling formula matches the design, and F2 is a genuine gap.

**Not checked:** anything on ICE, real tokenization, the upstream τ² replay, whether X2's own swap draw shares R11, and whether any model *uses* the cues above. The cue results show what a model could exploit, not what one does.

## Minimum changes before the freeze

1. Drop `rules_tw` and `rules_alf` (R1).
2. Record the owner's option A decision, or a deviation; otherwise run identity only (R2).
3. Seal the AUCs and delete the "no competence" flag (R5).
4. Correct the statuses and the M5/M5b/F1 claims (R3, R4, R14).
5. Preferably drop `x4_balanced` and the X3 balanced twins from the smoke, since neither should be adopted.
