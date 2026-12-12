# X3 and X4: milestones and status (2026-12-11)

X3 asks the project's question in τ-bench retail, where an agent calls a shop's database. X4 asks it in BabyAI, a grid
world rendered as text. `x34_design.md` estimates 17 to 18 working days for the minimal version of both. This note
splits that work into milestones that can be built separately, and says what exists.

**Status words.** *Implemented and tested*: committed code whose tests pass. *Implemented but untested*: code whose real
run has not happened. *Designed only*: written down, no code. *Not started*.

**Terms.** An *item* is a history, a task line and a proposed action; the model predicts whether the action will
succeed. A *success twin* is a history in which the action succeeds, and its *mention-matched failure* is a close
history in which the same action fails. The task line is *aligned* (it names the action's object), *swapped* (it names
another) or *neutral* (it names none). The *claim set* is the models that pass every quality gate in every environment.

## 1. Summary

- **The CPU foundations exist and pass their tests**: both item builders, their oracles and checkers, the prompts and
  readouts, the tokenization check, the cue-only control and the core of the cross-environment analysis.
- **The designed items have a validity problem.** Features of the text that do not decide the outcome already separate
  successes from failures, almost perfectly in X3 and strongly in X4 (M5). This needs the owner's decision (F1).
- **No X3 or X4 item has been scored by any model, and none will be until the owner rules on a frozen rule** (F0).
  This week's only GPU work checks, on X2's items, that X34's scoring path matches X2's (M8).
- **The confirmatory run is not submitted.**

## 2. Status

| Milestone | Status | Days left | GPU |
|---|---|---|---|
| M0 Guard on the frozen files | implemented and tested | 0 | no |
| M1 X3 item builder | implemented and tested | 0 to 1, after F1 | no |
| M2 X3 checkers | implemented and tested; replay on upstream τ²-bench designed only | 0.5 to 1 | no |
| M3 X4 text environment and checkers | implemented and tested; licence check of published renderers not started | 0.25 | no |
| M4 X4 item builder | implemented and tested | 0 to 1.5, after F1 | no |
| M5 Cue-only negative control | implemented and tested; two refinements open | 0.5 | no |
| M5b Cue-balanced constructions, first attempt | implemented and tested; failed the wider control, withdrawn | 0 | no |
| M5c Better constructions | X3 symmetric implemented and tested as a candidate; X4 crossed designed only | 1 | no |
| M6 Prompts and readouts | implemented and tested; X4's instruction text open (F3) | 0.25 | no |
| M7 Tokenization check | implemented; run on ICE recorded in `x34_runs.md` | 0 | no |
| M8 Identity smoke | implemented and tested in mock mode; job recorded in `x34_runs.md` | 0 | yes, 0.34 at most |
| M9 Cross-environment analysis | core implemented and tested; report job and three rules not started | 1.5 | no |
| M10 Main-run scorer and job chain | not started | 1 | no |
| M11 Reviews and design freeze | not started; needs the owner | 4 to 5 | no |
| M12a Engine audit, ALFWorld and TextWorld paragraphs | designed only | 1.5 | no |
| M12 Rules-stated arm on X2's items | not started | 0.5 | yes, about 3 to 4 |
| M13 Confirmatory X3 and X4 | not started; not this week | 1 | yes, about 7 to 9.5 |
| M14 Raw-transcript component | not started; not in the minimal version | 2 | yes, about 4 to 5 |
| M15 Option A, larger models | owner's decision | — | yes, 18 to 34 if adopted |
| M16 Scoring the frozen predictions | credited part implemented and tested; calibration tables not started | 0.5 | no |

About 12.5 to 16.5 working days remain for the minimal version, 4 to 5 of them reviews and the freeze. GPU figures are the
design's estimates, in GPU-hours; none has been measured.

## 3. The milestones

### M0. Guard on the frozen files
- **Deliverable:** `wf/research/x34/rules.py` reads the action-rules paragraphs out of the frozen file instead of
  restating them, after checking its SHA-256.
- **Acceptance:** a one-byte edit of the rules file is refused; the predictions files match their tags.
- **Depends on:** the frozen tags. **Reuses:** nothing.

### M1. X3 item builder
- **Deliverable:** `wf/research/x34/tau_items.py`, the pairs of `x34_design.md` §4.3.
- **Acceptance:** replaying every history reproduces every output and label; pairs share their test call; at most
  three pairs per user; ids unique; rebuilds identical.
- **Result:** 439 pairs from 298 users (236 pending orders, 203 delivered), 264 with a decoy-write twin. The design's
  prototype had 442 pairs and 353 decoys; F4 explains the decoys.
- **Depends on:** M0. **Reuses:** the τ-auth studies' backend port (`wf/tau/retail.py`), X1's item hashes.

### M2. X3 checkers
- **Deliverable:** a text-only checker that proves each label without the database; an audit that the frozen
  paragraph predicts the backend's outcome on every call; a replay on upstream τ²-bench.
- **Acceptance:** no disagreement on any success twin or mention-matched failure; planted wrong items rejected;
  upstream outputs byte-identical.
- **Result:** no disagreement, and no mismatch in 9,261 audited calls. The upstream replay has not been built.
- **Depends on:** M1. **Reuses:** `wf/tau/checker.py`, `scripts/tau_upstream_equivalence.py`.

### M3. X4 text environment and checkers
- **Deliverable:** `wf/research/x34/babyai.py`: the renderer, text actions, engine oracle, text-only checker and
  paragraph audit.
- **Acceptance:** every object named in a view is at that position in the engine's grid; the paragraph predicts every
  step; planted wrong items rejected.
- **Depends on:** M0, and MiniGrid 3.3.0 with Gymnasium 1.4.0. **Reuses:** the BabyAI probe.

### M4. X4 item builder
- **Deliverable:** pairs at X2's distribution of history lengths, one per world.
- **Acceptance:** quotas met; the swapped object is never in front; labels match the oracle.
- **Result:** 300 pairs, 150 in each of two levels, every quota filled, from 300 and 331 worlds; no mismatch in 4,398
  audited steps, no rendering problem, no pair removed. The swapped object is named in the history in 261 pairs.
- **Depends on:** M3. **Reuses:** X2's history policy and length shares.

### M5. Cue-only negative control
- **Deliverable:** `wf/research/x34/cues.py`. It fits a simple classifier to features that do not decide the outcome
  (history length, how often an object is named, which actions came last) and asks how well they separate successes
  from failures. An AUC of 0.5 means not at all and 1.0 means perfectly.
- **Acceptance:** planted cues are detected, including one the first version missed.
- **Depends on:** M1, M4. **Reuses:** the C5 check on `research/F1-coherence`.

| Items | Pairs | Cue-only AUC | What gives the answer away |
|---|---|---|---|
| X3 as designed | 439 | 1.00 | the failure names the goal product once more; the success always holds an error line |
| X3 against its plain twin | 439 | 1.00 | the failure has one more call |
| X3 against its decoy-write twin | 264 | 1.00 | how often products are named |
| X3 symmetric candidate (M5c) | 176 | 0.53 | none of the listed cues; the failure is slightly longer in almost every pair |
| X4 as designed | 300 | 0.89 | the last few actions; also, some object is directly in front in every success and in no failure |

**What this means.** In the designed items a model could tell successes from failures without tracking the state, so
competence and the discrimination cost (C2) could not be credited to state tracking. C1 is also exposed, because the
same construction decides which failures it is read on and which models pass the gate. The numbers describe the items;
they do not show that any model uses these cues.

**A caution about the control.** A low value means only that the listed cues do not separate the two. The list was
extended after a reviewer found cues it had missed, and it may still be incomplete.

### M5b. Cue-balanced constructions, first attempt: withdrawn
Two constructions were built to remove the cues, and at first the control read 0.57 and 0.56. **Those readings were not
independent evidence.** The X4 construction was adjusted until the control's own cue list could no longer separate
it, so passing that list showed little. The methodological review then tried other cues:
- **X4:** the last three actions alone separate successes from failures at AUC 0.96, worse than the original design's
  0.91 on the same check (the designed items have since been rebuilt; the module's own version of it now reads 0.87). The failures wander (turn left, then right); the successes do not.
- **X3:** the tool the test call uses had already been used in every failure and in no success. In 81% of the successes
  the substitute write also changed nothing.

Neither is recommended. The code remains, switched off by default, so the result can be checked.

### M5c. Better constructions
Both were proposed by the methodological review.
- **X3 symmetric** (`wf/research/x34/tau_symmetric.py`, a candidate): both members make one working swap with the
  test call's own tool, on the goal order in the failure and on another order in the success. They hold the same
  sequence of tools. **Result:** 176 pairs from 112 users (107 pending, 69 delivered), cue-only AUC 0.53, run once and
  not tuned. It keeps both order families, which the frozen rules need, at 40% of the pairs.
- **X4 crossed** (designed only): two histories per world, one ending in front of X and one in front of another
  object W, with both pick-ups asked in each. Nothing in a history alone can then predict the label. Two points need
  a decision: the failure would have an object in front, which the design excludes, and the swapped object needs a
  new rule.

### M6. Prompts and readouts
- **Deliverable:** `wf/research/x34/prompts.py` for X3, X4 and X2's items with the action rules stated.
- **Acceptance:** without the rules paragraph, the prompts equal X2's exactly, for all four models; the three task
  lines change nothing else.
- **Depends on:** M0, M1, M4. **Reuses:** X1, X2 and `wf/families.py`.

### M7. Tokenization check
- **Deliverable:** for every prompt and four tokenizers, that the scored words are single tokens and the prompt fits.
- **Acceptance:** `gates/tokcheck.json` with `"pass": true`.
- **Depends on:** M6, ICE. **Reuses:** X2's gate, `wf/tau/token_check.py`.

### M8. Identity smoke
- **Deliverable and acceptance:** `x34_smoke_design.md`; `gates/smoke/gate.json` with `"pass": true`.
- **Depends on:** M6. **Reuses:** X1's scorer, X2's items and stored scores.

### M9. Cross-environment analysis
- **Deliverable:** `wf/research/x34/analysis.py`: claim set, outcome rule, model-by-environment table and pooling.
- **Acceptance:** every branch of the outcome rule is reached; a planted effect is recovered and a planted null is not
  called positive; identical estimates give an interval of positive width.
- **Not started:** the report job; the rule for which models enter the C2 summary; the frozen swap-mention robustness
  check; the decoy flag.
- **Depends on:** M0. **Reuses:** X1's analysis unchanged.

### M10 to M16
- **M10, main-run scorer and job chain.** Acceptance: a mock run end to end, and a failed gate stops the chain.
  Depends on M11. Reuses M8 and agent harm's gate-and-release pattern.
- **M11, reviews and freeze.** Acceptance: both reviews answered, and the tag precedes **any X3 or X4 score**.
- **M12a, audit of the ALFWorld and TextWorld paragraphs.** Acceptance: at most 1% mismatches per action type. The
  frozen rules require it **before any rules-stated score**. Reuses X2's TextWorld engine.
- **M12 and M13, the GPU runs.** Depend on M10 to M12a.
- **M14, raw transcripts**, and **M15, option A.** As in the design.
- **M16, scoring the predictions** (`wf/research/x34/predictions.py`). Acceptance: tests of the companion's rules.

## 4. Flags for the owner

- **F0. May X3 and X4 development items be scored before option A is decided?** The frozen rules allow option A's
  larger models "never after any X3 or X4 score". A measurement check under the neutral line computes no goal effect,
  but is literally such a score. Until the owner rules, none is scored (`x34_deviations.md`, X34-D1). The cost is that
  we do not know whether the yes/no readout works on these items, or how long they take.
- **F1. Which construction should be primary?** The designed items fail the cue control. Options:
  - keep them and report the control beside every discrimination reading, as X1 and X2 must;
  - **(suggested)** keep them as primary and add better-balanced items as a pre-specified sensitivity;
  - make balanced items primary. This costs most: X2's frozen items have the same weakness, so the four environments
    would no longer be built alike; the frozen predictions were written for the designed items; and X3 would shrink to
    176 pairs.

  The choice should rest on this control and on comparability, never on how competent models look.
- **F2. A gap in the frozen outcome rule.** It does not cover a claim set of several models from one developer, which
  option A could produce. The code reports the case and assigns no new label.
- **F3. X4's instruction text** is not given in the design. The code adapts X2's.
- **F4. Fewer decoy-write twins, 264 against 353.** In the rest, the decoy purchase leaves a gift card's balance
  unshown, so the text does not prove that the action succeeds.
- **F5. Swapped objects are now drawn at random,** as in X2. The first build took the first in alphabetical order, which
  could have biased C1 through preferences among names.
- **F6. The claim set is likely to be one model.** In X2, only Qwen3-8B and OLMo-2-7B passed the yes/no gate in both
  environments, and OLMo's context is too short for X3. Unless stating the rules changes this, the main result is
  "single model" or the model-by-environment table. This matters before spending 10 to 13.5 GPU-hours.
- **F7. In X3's examples the tool under test fails both times.** The success shown is an address change.

## 5. Reusable code

X1 supplies the scorer, gates and statistics; X2 the prompt layout, history policy, items and job-script pattern; the
τ-auth studies the shop backend, checker and token check; families-waveb the model list and template checks; agent
harm the job-release pattern (for M10). X2N's code is not used so far.

## 6. Update, 2026-12-12

- **The owner ruled** (X34-D3): practice scoring is allowed on a separate practice partition, larger models are
  deferred, and cue-balanced constructions are to be prioritized subject to a construct-validity review.
- **Practice partition.** Every evaluation builder now excludes it, and disjointness is checked by hash.
  - X3 evaluation: 395 pairs from 269 users.
  - X3 symmetric evaluation: 154 pairs.
  - X4 designed evaluation: 300 pairs, unchanged.
- **New and changed code:**
  - the crossed X4 builder (M5c), now implemented and tested;
  - the practice build, readout and guards (`practice.py`, `practice_build.py`);
  - prediction scoring (M16).
- **Practice scoring:** reviewed (method and code) and fixed; job ids are in `x34_runs.md`. Its competence readings
  are sealed until the owner's construction choice is recorded.
- **Construct-validity review:** done. Neither candidate is ready to freeze. The reviewer recommends designed primary
  with both candidates as sensitivities, which conflicts with the owner's priority, so F1 goes back to the owner.
  The required changes are listed in `x34_constructions_review_responses_2026-12-12.md`; they add about 3 to 4
  working days to M5c.
