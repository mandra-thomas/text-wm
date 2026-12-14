# Paper A, state tracking and belief: what existing results already answer (2026-12-14)

Purpose: before building anything, check each question of the two requested studies against the program's existing
results, so that only what is missing is built. Sources are the claims register
(`notes/research/claims_register_2026-12.md`, sixth update, 8239ef4, on `research/post-course-2026-12`), the status
note `status_2026-12-13.md`, the coverage audit `coverage_audit_2026-12-14.md`, and each study's results note on its own
branch (commit given). Entry codes (PC-n, K-n, CE-n) are the register's.

## 0. Which earlier experiment the owner means

"Tested evidence 4 to 10 steps back and no model was competent" is **F2** (PC-65; `notes/research/F2_results.md` and
`F2_cuefree_design.md` @ `research/F2-cuefree`, c9d7ec2; frozen tag `research-F2-design-frozen-2026-12-11`, 95eaf9d).
F2 built 480 TextWorld success/failure pairs in X2's wrapper: in the failure the agent closes the container that holds
the object, in the success it closes another one, then 3 to 8 identical steps follow before the test action
`take X from H`. Before scoring, 25 surface heuristics and their out-of-fold logistic combination gave an AUC of exactly
0.500 on these pairs (the cue gate, `wf/research/f2/cues.py`). Under the neutral task line the four anchor models reached
AUC 0.495 to 0.543 (gate 0.70), so the pre-specified reading was "no competent model". Its own limits list three things
this new work must change: the histories were odd (no-op steps such as "drop chest"), no prompt example showed a history,
and distances below 4 steps were never tested.

T (PC-68, `research/T-stages`, f43c345) found the same for raw-transcript checkpoints on cue-balanced pairs, and C5 (PC-61)
showed that X1's and X2's success twins are separated by surface cues alone (AUC 0.97 to 1.00), so X1/X2 competence means
"reads the last observation", not state tracking.

## 1. Study 1 questions: graded evidence registration and state tracking

### 1.1 Does registration decline with evidence distance, and from where?

**Existing.** Only two points of the ladder exist, from F2 on the same items: evidence in the last step ("revealed",
AUC 0.95 to 0.96 for Qwen3-8B and OLMo-2, but confounded with a cue because the last observation names the object in
successes only) and evidence 4 to 10 steps back (AUC 0.49 to 0.54 for all four). Within F2's range the AUC did not change
with distance (Qwen 0.55, 0.54, 0.54 for 3-4, 5-6, 7-8 shared steps). SYN (PC-82, `research/synthetic-tsys`, 818b2c6):
under printed rules no model applies a printed state-change event (AUC 0.08 to 0.30).

**Missing.** A cue-balanced ladder at 1, 2, 4 and 8 steps on the same items; the point where registration is lost is
unknown (between "last step, with a cue" and "4 steps back, no cue"). Nothing has been measured in natural histories
(F2's were scripted with no-ops). No stronger model has been tested on cue-balanced state tracking at all.

### 1.2 Does stating the deciding condition make the models competent?

**Existing.** W3 (PC-63, `research/W3-oracle-info`, 11eb7db), on X2's TextWorld failures whose deciding fact is the agent's
location: with the deciding conditions stated as yes/no facts, Qwen3-8B's location answer is right on all failures and its
outcome-specific goal effect is "removed" (keeps 0.14 of its nats, the rest matches a placebo question); OLMo-2 keeps a
small residual (probability shift 0.027). The register's mechanism entries (CE-18, ALFWorld) show stating the facts removes
25% of Qwen's and 2% of Llama's effect in a different format; E (PC-25) shows most of Qwen's effect survives a forced
correct fact (application share 0.91).

**Missing.** A stated-fact condition on the same cue-balanced items as the distance ladder (W3's items are cue-separable
twins of a different failure type, agent elsewhere); and the stated condition for the stronger models. W3 says the
statement helps Qwen; it does not say how far back the model loses the same fact when it must find it in the history.

### 1.3 One-step inference

**Existing.** W3's exploratory ladder (raw history, structured state, sufficient statistics, deciding conditions): Qwen's
location answer is right on 2%, 8%, 61% and 100% of failures; "sufficient statistics" (facts from which the location
follows in one step) is the nearest existing inference condition. SYN's printed-event cell is an inference the models fail.

**Missing.** A one-step inference condition matched to the stated condition (same words, one inference instead of the
fact), on the same items as the ladder.

### 1.4 Does the goal effect grow where registration fails (the hint account)?

**Existing, across studies only.** F2: a large aligned-line shift on failures the models do not register (standardized
0.69 to 1.80), with successes moving alike. W3: for Qwen, the effect disappears once the fact is stated. K-12 and K-13
assemble this as "the task line acts as a hint where the model has not established the deciding fact", but no study
varied registration within items and read the goal effect along it, and no pre-specified test of the hint account exists.
DK (PC-90, `research/DK-dissociation`, 1e8e78e) found item-level dissociation (registered and still flipped) only in
house-world models fine-tuned on privileged data, not in pretrained models used off the shelf.

**Missing.** The within-item test: the same items at several registration levels, with the goal effect read at each
level, and predictions written before data.

### 1.5 Cue balance, practice partition and competence gates

**Existing tools.** F2's cue gate (25 heuristics plus their combination; positive controls) and the C5 rule. X34 (PC-98)
introduced a practice partition disjoint from evaluation with competence readings sealed. F2 computed its gate on the
evaluation items themselves.

**Missing.** A practice partition for TextWorld state tracking with gates computed on practice items, neutral line only,
before any evaluation score.

## 2. Study 2 questions: belief consistency

### 2.1 Action-free state queries and forced choice

**Existing.** F3 (PC-66, `research/F3-belief`, 52c48f4): yes/no location questions asked after the action line failed every
competence gate. F3b (PC-67, same branch, post hoc): asked to choose between two places with no action shown, chat Qwen3-8B
picks the right place on failures (1.00 TextWorld, 0.99 ALFWorld); OLMo-2 is "mixed" (follows the last place named);
plain-text Qwen is "mixed" in ALFWorld. These are location facts on X2's cue-separable items.

**Missing.** Forced-choice state queries on container state (open or closed), on cue-balanced items, at several
evidence distances, for the anchor panel and the stronger models.

### 2.2 Balanced question polarity

**Existing.** F3 used a positive and a reversed wording and found OLMo's answer flips with the wording (AUC 0.76 against
0.44); E's polarity gate (PC-30) failed for Llama (47.7% correct on the reversed question). So yes/no state questions are
known to carry a yes-bias that a single wording cannot separate from belief.

**Missing.** A polarity-balanced yes/no state readout combined with forced choice on the same items, so that a belief
is read only where both agree.

### 2.3 Action-conditioned queries (presupposition)

**Existing.** F3b: showing the action reverses Qwen's location answer on failures (accuracy 0.19 and 0.12 with the action
against 1.00 and 0.99 without); naming the action's place last explains part of it for OLMo, little for Qwen. This is the
presupposition effect, established for location on X2's items for Qwen and OLMo.

**Missing.** The same contrast for container state on cue-balanced items, with the goal line crossed (does the aligned
line add to the presupposition?), and for other models.

### 2.4 Logical inference from the state to the outcome

**Existing.** F3b's E1/E2 (chat Qwen): under the neutral line, on failures where Qwen is near-certain the agent is elsewhere,
its predicted success is already 0.61 (TextWorld) and 0.89 (ALFWorld), so its outcome prediction ignores a state it can
report; the pre-specified reading of the residual was "not supported". W3 reads this as a failure between retrieval and
application. No study asked the inference step separately (state given, outcome asked without the specific action and
without the goal object).

**Missing.** An inference query that isolates "from the believed state to the outcome" from the action's presupposition
and from the goal line.

### 2.5 Separating registration, inference, presupposition and residual distortion

**Existing.** No study separates the four on the same items. F3b separates registration from presupposition (location,
Qwen and OLMo); W3 and E address application of a stated or forced fact; the residual (belief right, outcome still moved
by the goal) was not readable in F3b because the neutral-line prediction already ignored the belief.

**Missing.** All four measured on the same histories, per model, with a decision rule fixed before data.

## 3. Verdicts

| Question | Verdict | Existing evidence |
|---|---|---|
| Registration by distance (1, 2, 4, 8 steps) | missing, except two endpoints | F2 (PC-65), T (PC-68), SYN (PC-82) |
| Stated deciding condition | partial (other failure type, Qwen and OLMo only) | W3 (PC-63), CE-18, E (PC-25) |
| One-step inference | partial (W3's sufficient statistics, exploratory) | W3, SYN |
| Goal effect along registration (hint account) | missing as a test; suggested by assembled entries | F2, W3, K-12, K-13 |
| Practice partition with gates before evaluation | missing for state tracking | X34 practice (PC-98) |
| Action-free forced-choice state query | partial (location; Qwen chat only passes) | F3b (PC-67) |
| Polarity-balanced state query | missing (known yes-bias) | F3, E (PC-30) |
| Action-conditioned query (presupposition) | partial (location; Qwen, OLMo) | F3b |
| Inference query, state to outcome | missing | F3b E1/E2 (indirect) |
| Four-way decomposition on the same items | missing | none |
| Stronger models (Qwen3.5-9B, Qwen3.8-27B, Gemma-4-31B) on any of the above | missing | wave B scored only ALFWorld goal effects |

## 4. What is therefore built (and what is not)

Built: one item set (TextWorld, X2's engine and wrapper, F2's cue-gate method) with a polarity-balanced container-state
design, natural intervening actions, a disjoint practice partition, and six conditions per world (deciding fact stated,
one-step inference, evidence 1, 2, 4 and 8 steps back); outcome queries under aligned, swapped and neutral lines (Study 1);
and on the same histories forced-choice, polarity-balanced, action-conditioned and inference state queries (Study 2).
Design and predictions: `paperA_state_belief_design.md`.

Not built, because existing results answer them: the location presupposition effect in Qwen (F3b), the "revealed"
last-observation competence of Qwen and OLMo (F2), the surface-cue explanation of X1/X2 competence (C5). These are cited,
not re-run. ALFWorld is not used: no cue-balanced ALFWorld construction exists and its engine cannot be scripted with the
same control.
