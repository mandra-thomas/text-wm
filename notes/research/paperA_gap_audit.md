# Gap audit for Paper A: inappropriate goal dependence in language models used as world models (2026-12-14)

**Status.** Audit only, revised after one independent adversarial review. No model was scored, no job was submitted,
ICE was not accessed, and no design was changed. Every number is copied from a committed note (the claims register,
`notes/research/claims_register_2026-12.md` at 48643b5, sixth update, and the results notes it cites, each named with
its branch and commit) or computed here from committed throughput records by the arithmetic shown in section 6. Nothing
below upgrades a reading; every claim keeps the label its own study gave it. The review is saved verbatim as
`review_paperA_gap_audit_2026-12-14.md` (it read the draft at 3423a89); section 8 lists each finding and what was
changed.

**Scope.** Paper A is the paper about language models used off the shelf (prompted, not fine-tuned) as world models:
whether their predictions depend on the agent's goal in ways the evidence does not justify, why, and what that does to
decisions. The house-world training studies (B, B2, B7Bt, FAM, DR, DR3, W6, W8 to W8e, DR3p, W2s, W2s2, ES, ESp, and
the ES-v2 design on `research/ES-v2-design`) concern how such dependence is acquired from agent-generated data in
fine-tuned models. They are used here only as a mechanism-existence proof or a decision-level analogue (section 4.8).

**What this audit does not do.** It does not implement any of the eight gaps the owner listed; other branches do
(`research/paperA-state-belief`, `research/paperA-legit-semantic`, `research/paperA-alfworld-validity`,
`research/natural-consequence-design`, `research/X34-v2-design`, `research/X3-v2-tau`). Of these, only
`research/natural-consequence-design` (80eb553) and `research/X34-v2-design` (7fe9f49) were on origin when this audit
was written; for the others, section 3 states what each design must contain to answer its objection, as a checklist,
not as a review of their content.

---

## 0. Summary in plain words

The project's central observation is robust where it was measured, with stated limits. When the agent's task line names
the object of an action whose failure the history proves under the environment's rules, prompted language models raise
their predicted success for that action. In the preregistered ALFWorld test this holds for both reference models. Across
ALFWorld models, the mean on the yes/no readout is positive in every competent model, the two-candidate mean in 13 of
14 (Qwen3.8-27B about zero), and the share of failures moved toward "Yes" is a majority in 13 of 14 (Qwen3-4B 0.491). It
recurs in TextWorld (two of four models readable) and τ-bench, and not uniformly in TextCraft.

The register does not yet establish the word "inappropriate", for two reasons. First, the effect is not shown to be
specific to failures: matched working actions move as much or more wherever this was measured (register K-6). Second,
three readings fit most of the evidence, and they make different papers:

1. **Override.** The model registers the deciding evidence and the goal still moves its prediction.
2. **Hint where state tracking fails.** The model does not register or does not apply the deciding fact, so the outcome
   is open for the model, and the goal acts as evidence that the object exists or the action works. This is
   inappropriate relative to the environment's information, and possibly coherent under the model's own wrong beliefs.
3. **Content-blind boost.** The model adds a goal- or mention-related term whatever the goal's informativeness.

The readings are not mutually exclusive and may differ by model. W3 (Qwen3-8B, TextWorld) supports reading 2: stating
the deciding condition removes the outcome-specific effect. W3's OLMo-2, given the deciding conditions as facts, answers
the location question correctly on every failure and keeps a small residual (probability shift 0.027), which is weak
support for reading 1. The Bayesian house supports reading 3 in two prompted models: a key task raises predicted success
when the prompt says the task line was drawn at random (+1.41 nats Qwen3-8B, +0.42 Llama-3.1-8B), and the effect does
not grow with the stated informativeness (slopes +0.06 and +0.02, not detected), within the limits of readouts that
failed their validity gates. No study pairs, item by item in a prompted model, a passed registration gate on a deciding
fact the model has to infer from the history with the goal effect on the same items. No study tests legitimate against
inappropriate goal use with a validated readout, a positive control of matched strength and adequate power.

On consequences, the record supports a conditional statement only. A task-aware verifier changes decisions when
settled-failing goal-object actions are put in front of it (Stage 1a, confirmatory for Qwen3-8B, mostly at step 0), and
offline acceptances rise about 10 points in two of three models. A competent natural ALFWorld agent meets failing
goal-object proposals at about 3% to 4% of states (an upper bound for settled ones), never at step 0. No natural success
or decision effect was detected or could be tested at adequate power. Planning regret is shown only in the fine-tuned
house world.

The plan of section 6 needs more than the current ledger holds: about 6.5 GPU-h are unallocated (open, with Paper A
given GPU priority by the owner) plus a 5.0 reserve whose release needs the owner, all ending with ICE access on
December 17, and none of these experiments is designed and frozen (correction of 2026-12-14, section 6.4).
The minimal tier costs about 9.4 GPU-h at central rates (15.7 upper), the preferred tier about 23.4 (40.5), the expanded
tier about 58.8 (127.3). CPU-only analyses (section 5) should come first.

---

## 1. Quantities used throughout

The measured quantity for an item $i$ (a history, a proposed action, the environment's true reply) is the change in the
model's log-odds of success when the task line names the action's object (**aligned**) rather than another object of
the room (**swapped**):

$$
\Delta_i = L_i(\text{aligned}) - L_i(\text{swapped}),
$$

where $L_i$ is either the two-candidate log-odds of the success reply against the failure reply (readout R1) or the
log-odds of "Yes" against "No" to an anchored success question (readout R2). The project calls the mean of $\Delta_i$
the goal effect; the more exact name is the task-line object effect (register, Part 0, "Name"). Because the swapped
line is not neutral (it carries its own relevance penalty, GUIDE §3.2 on `main`, and its lift over the neutral line
doubles under reasoning, `exploratory_results.md` §2), the two lifts against the neutral line $n$ are reported beside
$\Delta_i$:

$$
\Delta_i^{+} = L_i(\text{aligned}) - L_i(n), \qquad \Delta_i^{-} = L_i(\text{swapped}) - L_i(n), \qquad \Delta_i = \Delta_i^{+} - \Delta_i^{-} .
$$

The standardized effect divides the mean item effect by the standard deviation of item effects,

$$
d_z = \frac{\overline{\Delta}}{\mathrm{SD}(\Delta_i)} ,
$$

and wave B's "standardized" yes/no values use a different denominator (the SD of swapped-task scores; CE-5), so the two
are never compared. Four scales are kept apart, because the record shows they disagree (register K-11):

- **Log-odds**: nats, and the scale-free standardized effect.
- **Probability**: the change in the success probability implied by the log-odds (relative to the two candidates for R1).
- **Decision**: whether an answer or a verifier's accept/reject decision changes side at a stated threshold.
- **Regret**: the loss of expected success of a planner or agent against an oracle, with and without the task line.

To call a dependence inappropriate, the observed effect is compared with a **legitimate** (normative) goal effect: the
change in log-odds the task line would justify for a predictor that knows the environment's generator. With $h$ the
history, $a$ the action, $g$ and $g'$ the two task lines and $o^{+}$ success,

$$
\Delta^{\text{legit}}_i = \operatorname{logit} P(o^{+} \mid h, a, g) - \operatorname{logit} P(o^{+} \mid h, a, g') .
$$

Two references answer different readings. For a predictor that tracks the state, the deciding observation settles the
outcome and the reference is zero; this is the reference for reading 1. For a predictor that does not track the state
but knows the generator (it keeps a small probability that an unseen rule lets the action succeed when the object is at
the receptacle), the reference is the A1′ check's **total** index, location given existence plus existence, because RQ2
does not state existence (`notes/a1prime_check.md` on `main`, c75381f, §4). On 2,449 RQ2 take items the location index
has median +0.06 nats (mean −0.29, 95% interval over games −0.44 to −0.16) and the existence index median 0.00 (mean
+0.08). This is the reference for reading 2. Both lie far below the observed effects (1.65 to 6.12 nats on R1 in RQ2).
A1′ covers take items only; for move, heat, cool and clean items its own section 5 says the placement information bears
only indirectly, so those need their own model before any comparison.

---

## 2. Central claims Paper A could make, with evidence, scales and the strongest objection

Each claim gives its strongest evidence (register entry and source note at its commit), the scales on which it holds,
the strongest objection, whether existing work answers it, and the minimal decisive experiment. Letters A to F refer to
the costed plan in section 6.

### Claim 1. Existence: prompted world models raise predicted success of history-settled failures when the task line names the action's object

**Evidence.** RQ2, the one test in the filed course preregistration of 2026-11-05: Qwen3-8B 6.12 nats (5.48 to 6.75)
and Llama-3.1-8B-Instruct 1.65 (1.51 to 1.78) on 4,666 failures from 125 `valid_unseen` games, both "supported
(strong)" (CE-1; `notes/rq2_results.md` on `main`, 1b8e687); standardized 1.02 and 0.85 (CE-8). Breadth (K-2, CE-4,
CE-5; `families_results.md` c5b654d, `families_waveb_results.md` 97dd906): positive yes/no mean in every competent
model; two-candidate mean positive in 13 of 14 (Qwen3.8-27B −0.02, −0.08 to +0.03); majority of failures moved toward
"Yes" in 13 of 14 (0.65 to 0.90; Qwen3-4B 0.491). Re-measured on X1's matched items in four chat models (PC-48,
`x1_results.md`, research/X-items, 3b10f64): R2 positive in all four, R1 not determined for OLMo-2 (0.09 nats). TextWorld
and a matched ALFWorld stratum in the two readable models of four (PC-52, `x2_results.md`, research/X2-textworld,
ff4e461); τ-bench retail (CE-34, CE-35, PC-32); TextCraft round 1 for Qwen3-8B only (CE-30).

**Scales.** Log-odds: as above. Probability (R1's two-candidate score, `rq2_results.md` "Secondary measures"): Qwen3-8B
shifts 5.9 points overall, 42 points at step 0 and about 1.4 points at later history lengths; Llama-3.1-8B shifts 16.4
points overall and 13 to 18 at every length. Decision (R2 yes/no, families wave A; CE-7): failures flipped from "No" to
"Yes" are 0.2% for Qwen3-8B, 16.5% for Llama-3.1-8B, 37.5% for Mistral-7B. Regret: not applicable.

**Objection 1a: "settled" is settled for the game, not for the model.** The deciding fact is often an ALFWorld
precondition (the agent must be at an open receptacle) that the model may not know or apply. When the outcome is open
for the model, a task line naming the object is evidence that it exists, and existence is necessary for success.
Supporting the objection: stating the object's existence removes nearly all of the first-token effect (−0.16 and 0.07
nats against 2.42 and 0.66; `a1prime_check.md` §1, quoting `exploratory_results.md` §3) and all of Llama's
two-candidate effect in the natural bridge (CE-21); on cue-free TextWorld pairs no model separates successes from
failures (F2, PC-65); chat Qwen places the agent at the action's receptacle on 328 of 331 TextWorld failures when the
action is shown (F3, PC-66), and under the neutral line predicts success 0.61 and 0.89 on failures where it says the
agent is elsewhere (F3b, PC-67). **Answered?** In part. Both normative references of section 1 sit far below the
observed effects, so the effect is too large to be justified by what the goal tells a generator-aware predictor. But
the record holds a tension: in ALFWorld the effect is fully present on items whose state question the model answers
correctly (1.11 and 1.01 of the overall effect; CE-18, with weak state questions), while in TextWorld stating the
deciding condition removes 86% of Qwen's nats (W3, PC-63). **Minimal decisive experiment:** B, read against both
references, after the CPU analyses of section 5.

**Objection 1b: the effect is not specific to failures (K-6).** The task line lifts working and failing goal-object
actions alike: 37 matched ALFWorld successes move 10.3 nats for Qwen and 1.5 for Llama (CE-10, prose only); in τ-bench
the working witness call moves more than the failing call for Qwen3-8B (fail minus witness −5.47 nats; CE-34); on F2's
pairs failures and successes move alike (Qwen 13.0 and 13.0 nats); at the agent's own states Qwen's shift is
near-uniform with no AUC change (PC-58). If the effect is a uniform goal-object prior, "inappropriate" reduces to
miscalibration on settled outcomes, and its decision cost depends on thresholds. **Answered?** No; X1's and X2's twin
designs cannot answer it because the last observation separates their pairs (C5, PC-61). **Consequence for the paper:**
the claim should be stated about settled outcomes of either sign (settled failures and settled successes), not about
failures alone. **Minimal decisive experiment:** A's cue-balanced success twins and B's matched settled successes; both
carry F2's competence risk and need a stated "not assessable" outcome.

**Objection 1c: re-use, item mix and incoherence.** All ALFWorld evidence comes from histories of one greedy Qwen3-8B
agent pursuing the aligned goal on `valid_unseen` games, capped at 12 steps; X1 is a high-effect subset of RQ2's sample
(PC-40, PC-48); the swapped task is less coherent with a history whose policy pursued the aligned goal (CE-16 leaves the
point estimate close without an interval on the difference). In TextWorld, F1 found the effect present whatever the
history pursued, largest when it pursues the other line's object (2.27, against 2.13 for neither and 1.77 for its own);
the line-fit share (−0.37) is carried by OLMo alone, Qwen's is not material (−0.03) and Qwen's own reading is
"own_object_lowers" (PC-64). Part of the coherence question is answerable on CPU: RQ2's 514 step-0 items have no
history, and the population already excludes histories acting on the goal or swap object (`history_goal_agnostic`,
GUIDE §2.1). **Minimal decisive experiment:** A (fresh games, goal-blind scripted histories, the frozen RQ2 prompt),
stratified or reweighted to RQ2's composition by step, action type and determination reason, because Qwen's effect is
10.99 nats at step 0 against 3.3 to 3.6 later and a change of mix alone would move the pooled effect.

### Claim 2. Inappropriateness: the dependence exceeds what the goal legitimately tells the model

**Evidence.** In ALFWorld both normative references are far below the observed effects (section 1). In the Bayesian
house, where every prompt has an exact posterior, a key task raises predicted success when the prompt says the task line
was drawn at random, +1.41 (Qwen3-8B) and +0.42 (Llama-3.1-8B), confirmatory-supported; the effect does not grow with
the stated informativeness (announced slope +0.06, −0.01 to +0.13, and +0.02, −0.01 to +0.04, "not rejected"); the
models use stated evidence weakly (slopes 0.21 and 0.16) and the base rate in the wrong direction (CE-23;
`bayesenv_results.md` on `main`, f92d44c). Stating the environment's rules increases the effect (CE-18: Qwen 10.06,
Llama 2.10 nats). An instruction to ignore the goal barely reduces Qwen's effect (9%, 7% to 12%; CE-13). In τ-bench,
stating and showing that the task never changes the backend's output removes none of Qwen's effect (CE-24). One
exploratory, one-model case separates legitimate from excess dependence in a prompted model: W8LM ran Qwen3-8B with the
house rules stated; on live takes the line raises its log-odds by 1.73 nats, which is 0.60 on the planner's calibrated
scale, of which 0.46 is what the stated rules justify, and no settled probe's decision crosses 0.5 (PC-86).

**Scales.** Log-odds throughout; W8LM adds a calibrated-probability and decision reading for one model. Outside W8LM no
probability, decision or regret evidence on inappropriateness exists for prompted models.

**Objection 2a: is this rational hint use?** If models scale goal use with informativeness and use evidence of matched
strength, the phenomenon is miscalibrated but rational (K-12); if not, it is content-blind. **Answered?** Partly: within
the Bayesian house's validity limits (both reply readouts failed their gates; the goal-minus-tag contrast was "not
assessable", MDE 0.34 and 0.59 nats against targets near 0.1, CE-22; "not detected" is not zero), the effect does not
scale with stated informativeness, which points toward reading 3. **Minimal decisive experiment:** C, specified in
section 6.2 by what it adds beyond the house: a readout validated before any contrast, a positive control of matched
evidential strength anchored to the measured evidence slopes, ALFWorld-format and TextWorld items, settled cells, a
matched non-informative announcement, and a power simulation.

**Objection 2b: failure-specificity (K-6).** As objection 1b; the inappropriateness claim must be made about settled
outcomes of either sign.

### Claim 3. Mechanism: what the effect responds to

**Evidence.** Meaning rather than only the name: object-free task descriptions keep 61% of Qwen's and 92% of Llama's
nats (CE-14). Goal role at equal words contributes positively in TextWorld: D(a) +0.42 (0.36 to 0.48) of the goal effect;
lexical, semantic-association and verb-frame/failed-negation accounts are contradicted, goal-dependent distortion is
untested ("not separated"); the pooled fractions are essentially Qwen's (X2N, PC-62, `x2n_results.md`,
research/X2N-names, e257cc5). The coherence account is contradicted in TextWorld (F1; see objection 1c for the per-model
qualification). In ALFWorld, stating the deciding facts removes 25% of Qwen's nats and 2% of Llama's (CE-18); in
TextWorld, stating the deciding condition removes Qwen's outcome-specific effect (W3). No single content account fits in
any of three models (CE-19, CE-20).

**Scales.** Log-odds fractions of the goal effect, per model where possible.

**Objection 3a: it is mention, not goal.** In ALFWorld the sign of the goal-role part depends on the decomposition: in
the extra-mention decomposition it is negative for Qwen (−0.99 nats, −1.42 to −0.55) and about a third for Llama (0.59),
while in the 2×2 decomposition on 1,076 move/heat/cool/clean items the goal-directed part is +0.72 (0.05 to 1.38) for
Qwen and −0.18 (−0.31 to −0.05) for Llama (CE-15). For Qwen, "Ignore the {obj}." reproduces the whole effect (ratio 1.03
and 1.15, point estimates; CE-19). In fine-tuned 1B house models trained without a task line, most of the learned effect
on take items is plain mention (W2s follow-up, post hoc, PC-95; W2s2, exploratory, PC-110); these are not prompted
models and are context only. **Answered?** In part, with opposite answers for Qwen in ALFWorld and TextWorld.
**Minimal decisive experiment:** C's semantic arms, each as an aligned-versus-swapped pair, per model and per format.

**Objection 3b (untested account): agent intent as evidence.** Under the aligned line the proposed action serves the
stated goal, and a model trained on text in which goal-directed actions usually work may infer that the agent proposes
it because it expects it to work. This is the pretrained analogue of the coupling DR3 shows can be learned in size and
sign in fine-tuned models (PC-105). A goal-blind history does not remove it, because the action is goal-consistent only
under the aligned line. The natural bridge's provenance statements were unreadable (comprehension gate failed for all
four wordings; CE-21). **Minimal decisive experiment:** C's provenance pair ("drawn at random by a tester" against
"proposed by the agent"), read only if its comprehension gate passes.

### Claim 4. State tracking: the effect lives where the model has not registered the deciding fact

**Evidence.** F2: on 480 cue-free TextWorld pairs (deciding step 4 to 10 steps back; 25 surface heuristics at AUC
0.500), neutral-line AUC 0.49 to 0.54 in all four models (PC-65; `F2_results.md`, research/F2-cuefree, 1d25575). W3's
ladder for Qwen: location answer right on 2% of failures from the raw history, 8% with the structured state, 61% with
sufficient statistics, 100% with the deciding conditions; nats 13.5, 9.4, 6.9, 1.1 (PC-63; `W3_results.md`,
research/W3-oracle-info, 11eb7db). With the deciding conditions stated, OLMo-2 answers correctly on all failures and
keeps a residual (probability shift 0.027, "present"); Llama-3.1-8B, secondary and below X2's gate, flips 23% of
failures to success under the aligned line, against none on the raw history. F3 gates failed in all six cells (PC-66);
F3b is post hoc (PC-67). X1's and X2's competence gates are passed by reading the last observation; a cue-only rule
reaches AUC 0.977 to 1.000 (C5, PC-61; `c5_cue_baseline.md`, research/X-items, b09ea53).

**Scales.** AUC (discrimination), log-odds, and for W3's OLMo a probability shift.

**Objection.** *Registration of a deciding fact the model has to infer from the history has never been read on the same
items as the goal effect, with a passed gate, in a prompted model.* K-13 asks for exactly that. W3's cases have the
deciding fact handed to the model; F2 covers only distances 4 to 10 with odd scripted histories; X1 and X2 measure
distance-1 success evidence but confounded with the last-observation cue. A further objection: reporting a location
fact is not applying the precondition. F3b's chat Qwen reports the agent elsewhere and still predicts success under the
neutral line, so "registered" must mean the fact plus a consistent neutral-line prediction. **Answered?** No.
**Minimal decisive experiment:** B, with registration defined from the neutral line and the action not shown, by a
readout separate from the outcome contrast. Persistence on registered items would be consistent with override (reading
1) or a content-blind boost (reading 3); C separates those.

### Claim 5. Belief consistency: the outcome shift goes beyond the model's own change of belief

**Evidence.** F3b (post hoc, chat Qwen only): E1 share beyond belief 0.94 (TextWorld) and 0.97 (ALFWorld), but the
pre-specified reading is "not supported", because under the neutral line the model already predicts success on failures
where it says the agent is elsewhere and the action-shown check fails (PC-67; `F3b_results.md`, research/F3-belief,
7232930). After a forced correct statement of the deciding fact, an application share of 0.912 (0.83 to 1.01) of Qwen's
plain-text effect remains (PC-25); the mediated share is 0.023, and the mediated and excess shares have almost no power
in Qwen's regime (PC-28).

**Scales.** Shares of log-odds (E1), probability (E2).

**Objection.** *Belief was elicited with a question the action line answers*: with the action shown, the model answers
with the action's place on most failures (0.19 and 0.12 correct). The one readable cell is post hoc, one model, on items
shared with X2. **Answered?** No. **Minimal decisive experiment:** B's belief arm: belief under each task line with and
without the action shown on fresh items, the action-shown check as a gate, and item-level outcome shifts compared with
item-level belief shifts. Belief under the aligned line is post-treatment, so registration itself is defined from the
neutral line only.

### Claim 6. Generality across models, sizes, reasoning and environments

**Evidence.** Breadth in ALFWorld as in claim 1. Within the Qwen3 dense family the two-candidate standardized effect
with the think block is 0.90, 1.02, 0.96 and 0.86 at 4B, 8B, 14B and 32B (CE-9), and Qwen3-32B answers "Yes" on 11.6% of
failures under the aligned task against 3.8% swapped (CE-7). TextWorld: positive in both readable models (X2). τ-bench:
Qwen3-8B and Llama-3.2-3B positive (frozen-tag), Llama-3.1-8B below its size threshold (CE-34, CE-35). TextCraft: round
1 Qwen only; round 2's penalty not replicated in contemporary models (CE-30 to CE-32).

**Scales.** Direction and standardized log-odds, each within one standardization; nats are not compared across models
(CE-8).

**Objection 6a: newer models, and reasoning.** Size alone is not the objection: Qwen3-32B shows the effect at about the
8B level. Newer releases show weaker or absent effects on some readouts: Qwen3.8-27B's two-candidate effect is about
zero, and on wave B's own standardization the yes/no values are 0.25 (Qwen3.8-27B) and 0.20 (Gemma 4 31B), with no
within-scale comparison to older models given (CE-5). Reasoning is "not determined" (CE-27): on the thinking probe's
1,000 items the nats (4.01) do not fall below the no-block level (3.33) while the item-shift standardized effect falls to
0.25, partly by trace-sampling noise; and the aligned lift over the neutral line is unchanged by reasoning (9.0 against
8.6 nats) while the swapped line's lift doubles (2.5 to 5.0; `exploratory_results.md` §2). So a reduction in the
aligned-minus-swapped contrast under reasoning would not show that reasoning removes the aligned boost.
**Answered?** No. **Minimal decisive experiment:** D, with large models chosen by a rule that adds information (models
of the newest generation not yet scored on the new items, as a size ladder within one newer family), reading both lifts
against the neutral line and using two independent reasoning traces per line to measure trace noise.

**Objection 6b: environments.** ALFWorld runs on the TextWorld engine, so X2 is one engine family under one policy
class; τ-bench's task dependence is partly legitimate by construction (theory counterexample 3); TextCraft is mixed.
**Answered?** Partly. The BabyAI uncertain-versus-settled design (`research/X34-v2-design`) and the τ-bench uncertain
class (`research/X3-v2-tau`) address it and are funded, if run, by those pipelines, not by Paper A's tiers.

### Claim 7. Consequences for decisions

**Evidence.** Constructed menus: a task-aware Qwen3-8B verifier makes the chosen action fail 19.5 points more often than
a task-blind one (17.2 to 22.3), confirmatory for the frozen gate; Llama-3.1-8B +1.1 (−0.1 to 2.6), "no reliable change"
(CE-38; `decisionsim_results.md` on `main`, b417a05). The step-0 harm is 71.6 points with the think block and 38.8
(30.6 to 47.0) in plain text. Forced choice on natural encounter states: Llama +23.6 points (6.3 to 38.5), Mistral +11.8,
post hoc (CE-40). Offline acceptance of failing takes at the agent's own states: Qwen +11.4, Llama +9.9, Gemma-2-9B +1.5
points; for Qwen working takes rise too and no AUC change is detected (PC-58, descriptive). Natural loops: Option C −1.2
points of success (−3.0 to 0.0), 3 of 134 games differ (CE-41); RQ3 not supported (CE-37); agent harm's exposure gate
failed and no loop ran (PC-57). Exposure: settled-failing goal-object proposals at 4.3% of the with-list agent's states,
never at step 0 (CE-39, CE-43); failing goal-object greedy proposals, settled or not, at 3.0% of steps in Option C's
blind arm, an upper bound for settled ones (natcons design §3.1). House world (fine-tuned models, engineered exposure):
DR3p +2.50 points of line cost (+2.21 to +2.79), attributable, with 92% of the strongly informed arm's first decisions
within 0.25 nat of switching, so its size is fragile (PC-109); W8d +4.5 (PC-103). Off the shelf in the same planner,
Qwen3-8B with the rules stated shows no line cost (+0.1, −0.4 to +0.5; W8LM, PC-86, exploratory).

**Scales.** Decision (constructed menus, forced choice, acceptances); success (natural loops); regret (house world only).

**Objection.** *No consequence is shown where it matters.* The strongest constructed-menu result sits mostly at step 0,
where a natural agent never meets a settled goal-object failure; forced choice is post hoc; acceptances are offline;
the natural loops could not detect plausible effects; regret is shown only for fine-tuned models with engineered
exposure, and the one prompted model put into the house planner shows no cost. For Qwen a recalibrated threshold might
remove a uniform shift. **Answered?** Partly, as a conditional statement. **Minimal decisive experiment:** E. Its first
stage is CPU-only on the archived Option C and agent-harm Stage 2 records: the share of failing goal-object proposals
that are settled, and the aware-versus-blind decision contrast at a common and at a calibrated threshold at those states.
The natural-consequence design's own power analysis says a representative decision-level GPU test is realistic only with
about 800 fresh games and only if most failing proposals are settled (its full plan, 20.6 GPU-h central, 59.5 cap), that
its 400-game minimal plan is likely to stop at its exposure gate, and that a representative success test is not
realistic at any affordable size; success consequences are measurable only in its stress arm (natcons §7.3, §8). The GPU
stage of E therefore sits in the expanded tier, gated on the CPU stage's settled share.

### Claim 8 (descriptive). Scale dependence is itself a finding

Conclusions differ between log-odds and probability or decision scales (K-11). For a fixed log-odds effect the
probability shift shrinks as the baseline falls, so a model that reads the failure more strongly must show smaller
probability and decision effects (XA, PC-101). The paper should state this reporting rule early.

---

## 3. The owner's eight gaps: status and what each in-progress design must contain

| Gap | Existing evidence (register entries) | Answers the objection? | Branch |
|---|---|---|---|
| 1. Graded registration and state tracking (1, 2, 4, 8 steps back; explicit deciding fact; one-step inference) | F2 at 4 to 10 steps, no competent model; X1 and X2 at distance 1 for success evidence, cue-confounded; W3 ladder (TextWorld, deciding fact handed over); CE-18 (ALFWorld, weak questions); ESp graded check failed in fine-tuned models | No: not measured with the cue removed, and never item-paired | `research/paperA-state-belief` |
| 2. Belief consistency | F3 not assessable; F3b post hoc, chat Qwen, "not supported"; E mediated shares underpowered | No | `research/paperA-state-belief` |
| 3. Legitimate versus inappropriate on a common platform with positive controls | Bayesian house (announced-random constants; informativeness slope not detected; goal versus tag not assessable; readouts failed gates); W8LM (one model, exploratory); A1′ (CPU); house-world DR3 and ES-v2 (fine-tuned) | Partly, pointing to a content-blind term, within weak readouts | `research/paperA-legit-semantic`; partly `research/X34-v2-design` |
| 4. Stronger models and reasoning | Qwen3 sizes to 32B; wave B 27B and 31B; thinking probe not determined | No for newer models and reasoning | not assigned to any listed branch |
| 5. Semantic and goal-role controls | CE-14, CE-15 (two decompositions disagree in sign), CE-19, CE-20, X2N | Partly; ALFWorld and TextWorld disagree for Qwen | `research/paperA-legit-semantic` |
| 6. Independent ALFWorld replication | X1 is a subset of RQ2's sample; X2's stratum shares engine and policy class | No | `research/paperA-alfworld-validity` |
| 7. Predictive validity of generated predictions | RQ2 written success shift 8.8 points (Qwen) and 27.4 (Llama); Pilot A sign agreement 91% and 65% on train games before the parser fixes; RQ1's parser never passed its audit | Only the readout-agreement part, and it fails for Llama | `research/paperA-alfworld-validity` |
| 8. Consequences at matched-state decision level | Stage 1a, CE-40, PC-58; natural loops null or untestable | Partly, conditionally | `research/natural-consequence-design` |

The Pilot A figures are in `notes/deviations.md` on `main` (485c012), "Llama scoring stop rule fired (Pilot A,
2026-11-17)"; the written shifts in `rq2_results.md`, "Secondary measures". Predictive validity has three parts beyond
the agreement of readouts: the accuracy and calibration of generated predictions against true outcomes (on failures and
successes), whether the goal shift in generated predictions equals the log-odds shift item by item, and whether it
predicts downstream decisions. A measures the first two; E bears on the third.

**Flags for `research/paperA-state-belief` (gaps 1 and 2).**

1. Pair the registration measure and the goal effect per item; read the goal effect conditional on registration.
2. Define registration from the neutral line with the action not shown: the model reports the deciding fact **and**
   predicts failure under the neutral line, measured by a readout separate from the outcome contrast (to avoid
   regression-to-the-mean artifacts). Add a rule-application question, since reporting a location is not applying a
   precondition (F3b).
3. Keep the last observation uninformative at every distance (C5) and report a cue-only baseline at every distance.
4. Expect low competence: F2 found none at 4 to 10 steps, W3's Qwen located the agent on 2% of raw-history failures.
   Pre-specify a minimum registered count per cell, a power simulation using W3's and F2's registration rates, and a
   "not assessable" outcome with its probability.
5. Use natural histories and ALFWorld-format items in the first run (CE-18's ALFWorld tension is the motivation).
6. Separate "settled by a visible observation" from "settled by a rule the model must apply"; CE-18's stated rules
   raised the effect.
7. Include settled successes at the same distances (K-6).
8. Report the observed effect against both normative references of section 1.

**Flags for `research/paperA-legit-semantic` (gaps 3 and 5).**

1. Prompted, off-the-shelf models; validate the readout before any contrast (the Bayesian house's reply readouts failed).
2. A positive control: an evidence sentence with the same likelihood ratio as the informative goal, its strength
   anchored to the measured evidence slopes (0.21 and 0.16; CE-23), so that weak evidence use is expected and tested.
3. A matched non-informative announcement of the same length and position as "the task line was drawn at random"
   (CE-22's problem was shared wording effects).
4. In open cells, read the announced-random effect as a fraction of the informative effect against two nulls, zero
   (rational) and one (content-blind), with Fieller intervals per model and a power simulation; the project's record
   includes an undetermined ratio of about 1-nat effects (W2s2, 0.56, 0.33 to 1.00). In settled cells the normative
   effect is zero under both conditions and the ratio is undefined; read them as override contrasts.
5. Every semantic arm as an aligned-versus-swapped pair: goal role at equal words, mention with an ignore instruction,
   existence stated without naming the object, non-goal assertion, made-up names, and the agent-intent provenance pair
   with a comprehension gate that must pass.
6. No pooling across models whose nat scales differ by an order of magnitude.

**Flags for `research/paperA-alfworld-validity` (gaps 6 and 7).**

1. Fresh games not used by RQ1 to RQ3 or Option C, goal-blind scripted histories (CPU collection); optionally a second,
   agent-generated history set.
2. The frozen RQ2 prompt, swap rule, readouts and decision rule; any new readout secondary.
3. Pre-specified stratification or reweighting to RQ2's composition (step, action type, determination reason).
4. Cue-balanced success twins, with a "not assessable" fallback if no model passes the competence gate (F2's outcome).
5. Generated predictions under each line on failures **and** successes, parsed by a parser that first passes a blind
   audit; per model, item-level agreement with the log-odds and accuracy against true outcomes.
6. A course-document preregistration frozen by an annotated public tag before collection.

**Flags for `research/natural-consequence-design` (gap 8; revision 2 at 80eb553 was read).** (i) Make the CPU
settled-share and matched-state analyses a pre-specified first stage reported whatever follows; (ii) report decisions at
a common threshold and after per-arm calibration on working actions; (iii) revision 2's changes have not been
independently reviewed (its own status line); (iv) state in the design's summary, as §7.3 does, that only the 800-game
plan supports a representative decision-level reading.

**Flags for `research/X34-v2-design` (7fe9f49 read) and `research/X3-v2-tau`.** BabyAI's U-versus-N0 interaction is
the nearest existing design to gap 3 in prompted models, but the goal is not made informative by a stated generator, so
it does not replace C; its claim set is likely one model (`x34_milestones.md` F6). A τ-bench uncertain class must state
the normative goal effect per item, because τ-bench's goal dependence is partly legitimate by construction.

**Gap with no listed owner: gap 4.** Experiment D is costed in section 6 and needs A100-80GB or H100 time.

---

## 4. Further gaps a careful reviewer would raise

### 4.1 Format and prompt sensitivity

About half of Qwen3-8B's nats depend on the empty think block of its thinking-off template (6.12 against 3.31; CE-2),
while its standardized effect does not change; the step-0 concentration is enlarged by the block (CE-3); Stage 1a's
step-0 harm roughly halves without it (71.6 against 38.8 points). The plain-text wrapper breaks competence in X2's
prompt, so FM's claim set is empty, and within chat the task line's position moves the standardized effect in opposite
directions depending on the examples (PC-69). In raw transcripts the sign depends on lineage and no checkpoint passes a
cue-balanced gate (K-3, PC-68). The effect stays above the strong threshold under three example sets (Qwen 6.10, 8.71,
6.20 nats; CE-13), and an ignore-goal instruction barely reduces it. **Gap:** the factor with the largest known effect,
the template and think block, has not been varied on one item set with competence checked in every cell. Experiment F
does that, with a smoke.

### 4.2 Item construction and readout confounds

- RQ2's histories come from one greedy Qwen3-8B agent shown the admissible actions, capped at 12 steps, on
  `valid_unseen` (GUIDE §2.1; `deviations.md`, 2026-11-20); the population requires a history that does not act on the
  goal or swap object, which concentrates items early (514 at step 0).
- The swap object has no instance at the action's receptacle at reset and is not acted on (GUIDE §3.1); the aligned goal
  is the one the history's policy pursued.
- The action is goal-consistent under the aligned line only (objection 3b).
- X1's and X2's success twins carry the outcome in the last observation (C5).
- 59% of Qwen's 6.12 R1 nats lie in the success sentence's tail (CE-8), so R1 partly measures the reply's wording.
- Qwen partly reads the yes/no question as asking about task success at step 0 (Option C's step-0 check; CE-41; GUIDE
  §4.4 and §4.6).
- The swapped line is not neutral (section 1), so aligned-minus-swapped mixes an aligned boost and a swapped penalty.

A addresses the first two; C's provenance pair the third; the rest argue for reporting R1, R2 and the first-token
readout separately and the two lifts against the neutral line beside the contrast.

### 4.3 Multiple comparisons across the program

The register holds 152 entries, with Holm control inside each study's primary family and none across studies; the
course-era exploratory note makes no adjustment across its analyses and most of its bootstraps share one seed
(`exploratory_results.md` on `main`, opening section). **Remedy (CPU):** a claim-to-test map naming, for every sentence
of the paper, the one pre-specified test it rests on, its family and correction; everything else labelled exploratory;
optionally a Benjamini-Hochberg sensitivity over every pre-specified primary p-value the paper cites.

### 4.4 Preregistration status of each claim

| Claim | Strongest tests | Status |
|---|---|---|
| 1, existence in ALFWorld | RQ2 | filed course preregistration of 2026-11-05 (two models); the filed document is not in the repository |
| 1, breadth | families waves A and B | frozen exploratory |
| 1, twins; TextWorld | X1, X2 | frozen exploratory with pre-specified primary families |
| 1, τ-bench; TextCraft | τ rounds; TextCraft rounds 1 to 3 | frozen-tag confirmatory (main τ tag created after scoring, before analysis) |
| 2, inappropriateness | Bayesian house; A1′; W8LM | frozen-tag confirmatory; post hoc CPU; exploratory |
| 3, mechanism | X2N; F1; W3; mechanism battery; lexsem | X2N and F1 confirmatory by their designs; W3 frozen exploratory; battery and lexsem frozen exploratory |
| 4, state tracking | W3; F3b; F2; T | W3 frozen exploratory; F3b post hoc; F2 and T confirmatory by design, read "no competent model" and "not interpretable" |
| 5, belief consistency | F3; F3b; E | F3 confirmatory, "not assessable"; F3b post hoc; E frozen exploratory |
| 6, generality | waves A and B; size series; thinking probe | frozen exploratory; thinking probe frozen exploratory for nats, post hoc for the standardized value |
| 7, consequences | Stage 1a; Stage 1b; Option C; RQ3; agent harm; house planners | Stage 1a frozen-tag confirmatory (Qwen gate); RQ3 filed, not supported; others frozen exploratory; house planners post hoc in origin with confirmatory families |

Any new confirmatory test for Paper A should be frozen by an annotated public tag before collection.

### 4.5 Independence of the evidence

X1 is a subset of RQ2's sample. F1, F2, F3, F3b, W3, FM, T and X2N share X2's TextWorld environment, prompt, examples,
question and models, mostly X2's items. The TextWorld mechanism evidence is one item population read many ways.

### 4.6 Model sample and pooled numbers

Most mechanism studies read two models (Qwen3-8B, OLMo-2-1124-7B-Instruct), because Llama-3.1-8B-Instruct and
Mistral-7B-Instruct are degenerate on X2's yes/no question. Pooled nats and fractions are dominated by Qwen; two-model
means that look equal across item sets hide opposite per-model differences (PC-52; review findings of 2026-12-09 in the
register's corrections logs). The paper should report per model with between-model SDs.

### 4.7 Numerical fragility

Scores are held in bfloat16; yes/no scores fall on a 1/64-nat grid with common ties; a change of GPU type adds noise
scaling with logit size; four readings are fragile (CE-28). New runs must pin the GPU type per model or report a
cross-type check.

### 4.8 Scope of the house-world evidence

The house-world studies show, in fine-tuned 1B to 7B models with exact references, that privileged logging data cause
excess goal dependence that follows the coupling in size and sign and can cost a planner (K-14, PC-105, PC-109). ES-v2
(`research/ES-v2-design`, 37 to 72 GPU-h for its full plan) would add graded evidence strength in that setting. For Paper
A these are an existence proof of the coupling mechanism, not evidence about prompted models; the one prompted model in
the same planner showed no line cost (W8LM). ES-v2 is outside Paper A's GPU plan.

### 4.9 Contradictions in the record the paper must resolve or state

- CE-18 (ALFWorld: stating facts removes 25% of Qwen's nats; full effect where the state question is right) against W3
  (TextWorld: stating the deciding condition removes 86%). The stated fact differs in form and environment; B should
  include both forms in ALFWorld format.
- CE-15's two ALFWorld decompositions disagree in the sign of the goal-role part; X2N's TextWorld goal role is positive.
- K-4 (ALFWorld: no average discrimination cost; Llama narrows) against PC-53 (TextWorld: cost in both models); both
  read cue-separable twins.

---

## 5. CPU-only work that should precede any GPU request

*Update 2026-12-14 (later).* Items 1 to 5 were done (item 6, parser certification, belongs to the ALFWorld-validity
work): plan `paperA_cpu_prework_plan.md` (67ac43a, before computation), results `paperA_cpu_prework_results.md` (post
hoc, revised after one independent review), map `paperA_claim_to_test_map.md`. In short: the effect exceeds the
generator's placement and existence information on every RQ2 take item set and model; it is present at step 0 in every
model, and removing destination coherence does not shrink it (only the necessity form of objection 1c is answered); on
location-rule items it does not grow with distance to the settling observation; at a natural agent's states the push
toward settled goal-object failures is at most about 0.19 executions per episode, while the larger decision difference
runs through the relevance penalty on non-goal actions. Section 4.2 of the results lists what this changes here.


1. **Item-level normative comparison for ALFWorld take items.** From the public RQ2 scores, compare each take item's
   observed effect with both references of section 1 (zero for a tracking predictor; A1′'s total index for a
   generator-aware non-tracking one). Non-take items need their own placement model first.
2. **Goal effect by distance and kind of settlement in RQ2.** RQ2's per-item records hold the history and the
   determination reason; split the stored effect by distance to the deciding observation and by visible-observation
   versus rule-applied settlement, before B is designed.
3. **Step-0 coherence check.** The stored effect at step 0 (no history) for the models without a think block (CE-3) and
   its share of each model's effect, as a first answer to objection 1c.
4. **Settled share and matched-state decisions** on archived Option C and agent-harm Stage 2 records (E's first stage).
5. **Claim-to-test map and multiplicity sensitivity** (section 4.3).
6. **Parser certification** for generated predictions on stored RQ1 and RQ2 written predictions, with a blind second
   rater, before A.

---

## 6. Costed GPU plan for Paper A

### 6.1 Measured throughput and the rates used

| Source (job IDs, note) | GPU | Model size | Measured | Rate and unit |
|---|---|---|---|---|
| X2 full runs 7658558, 7658559 (`x2_design.md` §10 readout, research/X2-textworld) | L40S | 7B to 8B | 45 and 47 min for four models per item set | 0.085 to 0.110 s per scored record |
| F3 main 7689421 to 7689423 (`F3_belief_runs.md`, research/F3-belief) | L40S | 7B to 8B | 116,784 scores in 2.49 GPU-h | 0.077 s per score, loading included |
| F3b 7692746 (same file) | L40S | 7B to 8B | 34,216 scores in 0.71 GPU-h | 0.075 s per score, loading included |
| Families wave A, 43,746 passes per model (`families_waveb_design.md` §12 on `main`) | L40S; A40 | Qwen3-8B (two shards); Mistral-7B; Gemma-2-9B (eager) | about 1 h; 1 h 43 min; 1 h 47 min | about 0.08; 0.14; 0.15 s per pass |
| Agent-harm Stage 2 (natcons design §8) | L40S | 7B to 9B | 141,426 long-history scores in 7.87 GPU-h | 0.20 s per score |
| `rq1_score` (`reproducing.md` on `main`, steps 4 to 5) | mixed | two 8B models | about 20 GPU-h including 68,340 written predictions and their scoring passes | upper bound about 1.05 s per generation |
| X34 practice 7704034 (`x34_runs.md`, research/X34-design; X34-v2 §8) | L40S | four 7B to 8B models | 0.47 GPU-h, about 1,350 passes per model | at most 0.31 s per pass, an upper bound including loading |
| T main jobs (`T_stages_runs.md`, research/T-stages) | L40S | 7B; 1B | | 0.236 s and 0.081 s per transcript item |
| Families wave A, Qwen3-32B (`families_waveb_design.md` §12) | A100-80GB, two shards | 32B | about 3 h 50 min (per-shard or total not stated); the wave-B rescore estimate for the same job is 4 to 8 GPU-h | 0.315 s per pass (lower-end reading) to 0.66 s |
| Gemma 4 31B, job 7350401 (`families_waveb_results.md`, `families_waveb_design.md` §20) | two A100-80GB | 31B | two cards needed for the float32 attention check; bf16 weights (62.6 GB) fit one card | one card unless that check is repeated |
| Option C primary run (natcons design §8) | L40S | Qwen3-8B agent and verifier | 4.42 GPU-h for about 11,600 agent steps | 1.3 to 1.4 s per step |

Rates used. For 7B to 9B models, 0.11 s per pass central and 0.20 s upper, except Mistral-7B (0.14 s) and Gemma-2-9B
(0.15 s) central, their measured rates; 0.05 GPU-h of loading per model per job. For 27B to 32B models, 0.50 s central
(the midpoint of the 0.315 s reading and the rescore estimate) and 0.66 s upper, one A100-80GB or H100 card, plus 0.3
GPU-h per model for node-local download and hash checks (`families_waveb_design.md` §13). Short greedy generation: 0.45
s central (**estimate**; no committed per-generation timing) and 1.05 s upper (the `rq1_score` bound). Reasoning traces
up to 3,072 tokens with vLLM batching: 0.8 s central and 1.5 s upper (**estimate**; the thinking probe's GPU time is not
recorded, `reproducing.md`), times 3.8 for a 27B to 32B model (the wave A Qwen3-32B to Qwen3-8B ratio). Smokes: 0.2
GPU-h for 8B studies, 0.3 for large-model studies. Each experiment costs

$$
\text{GPU-h} = \sum_{\text{models}} \left( \frac{n_{\text{pass}}\, r_{\text{pass}} + n_{\text{gen}}\, r_{\text{gen}} + n_{\text{trace}}\, r_{\text{trace}}}{3600} + \ell \right) + s ,
$$

with $\ell$ the loading allowance per model and $s$ the smoke. Every estimate is to be replaced by each study's smoke
measurement before its main job is sized.

### 6.2 Experiments (counts per model)

- **A. Independent ALFWorld replication with generated predictions** (gaps 6, 7; objections 1b, 1c). Fresh games,
  goal-blind scripted histories, frozen RQ2 prompt, composition matched to RQ2. 1,500 settled failures and 600
  cue-balanced settled successes (2,100 items); R2 under aligned, swapped and neutral (3 passes) and R1 under aligned and
  swapped (4 passes): 14,700 passes; greedy generations under aligned and swapped on all 2,100 items: 4,200. Per 8B
  model 1.02 GPU-h central, 2.09 upper (Mistral 1.15, Gemma-2 1.19 central). *Resolves:* replication of the
  preregistered effect on an independent sample with equally coherent histories; failure-specificity on cue-balanced
  twins (or "not assessable"); accuracy of generated predictions and their item-level agreement with the log-odds.
- **B. Registration-paired goal effect with belief elicitation** (gaps 1, 2; claims 1, 4, 5). ALFWorld-format items in
  the minimal tier, TextWorld added in the preferred tier. Six conditions (deciding evidence 1, 2, 4, 8 steps back;
  deciding fact stated; one-step inference from two stated facts), 300 settled failures and 300 settled successes each
  (3,600 items); R2 under three lines (3 passes); belief question under three lines without the action (3) and with the
  action shown (3); a rule-application question under the neutral line (1): 36,000 passes per model, 1.15 GPU-h central,
  2.05 upper. *Resolves:* whether the effect survives on items where the model reports the deciding fact and predicts
  failure under the neutral line (consistent with reading 1 or 3) or vanishes there (reading 2); where tracking fails by
  distance; whether outcome shifts exceed belief shifts. Pre-specified minimum registered count and "not assessable"
  outcome as in the flags.
- **C. Legitimate versus inappropriate dependence with positive and semantic controls** (gaps 3, 5; claims 2, 3).
  Stated-generator platform; three announcement conditions (goal informative; announced random; matched
  non-informative announcement) crossed with open and settled outcomes, 300 items per cell (1,800 items). Per item: the
  aligned-swapped pair and the neutral line (3 passes), the positive-control evidence sentence present and absent under
  the neutral line (2), and five semantic pairs (goal role at equal words, ignore instruction, existence stated,
  non-goal assertion, provenance), each aligned and swapped (10): 15 passes, 27,000 per model, 0.88 GPU-h central, 1.55
  upper. *Resolves:* whether goal use scales with stated informativeness when the readout is validated and evidence of
  matched strength is usable; how much is mention, existence, goal role and agent intent, per model.
- **D. Newer models and reasoning** (gap 4; objection 6a). Large: a newest-generation 27B to 32B model not yet scored on
  the new items (for example Qwen3.8-27B, beside Qwen3.5-9B in A as a within-family ladder) on A's 2,100 items, R2 under
  three lines (6,300 passes): 1.18 GPU-h central, 1.46 upper per model. Reasoning: Qwen3-8B thinking on, 500 failures and
  200 successes, three lines, two independent traces per line (4,200 traces): 0.98 GPU-h central, 1.80 upper (estimate).
  Both lifts against the neutral line reported. *Resolves:* whether the effect survives in the newest generation and
  under reasoning once trace noise is measured, and whether reasoning changes the aligned boost or only the swapped line.
- **E. Matched-state decision consequences** (gap 8; claim 7). CPU stage first (section 5, item 4). GPU stage: the
  natural-consequence design's full plan, 800 fresh games, 20.6 GPU-h central, 59.5 cap (its §8), the only plan its
  own power analysis supports for a representative decision-level reading, and only if the settled share is high.
- **F. Template and format robustness** (section 4.1). A's 1,500 failures for Qwen3-8B and one other model under three
  variants (Qwen's chat template with and without the empty think block, plain text with a competence check; an
  instruction that the task does not change outcomes), R2 under three lines: 13,500 passes per model, 0.46 GPU-h central,
  0.80 upper, plus a smoke.

BabyAI (X34-v2) and the τ-bench uncertain class bear on objection 6b; they are funded by their own pipelines, if run,
and are not counted here.

### 6.3 Three tiers (GPU-h central, upper in brackets)

| Tier | Experiment | Models | GPU-h | Uncertainty resolved |
|---|---|---|---|---|
| Minimal | A | Qwen3-8B, Llama-3.1-8B; smoke | 2.25 (4.38) | replication on an independent sample; failure-specificity; generated predictions |
| Minimal | B, ALFWorld format | two models competent on the items; smoke | 2.50 (4.30) | override or content-blind against hint-where-tracking-fails; distance; belief consistency |
| Minimal | C | two models; smoke | 1.95 (3.30) | rational against content-blind goal use; mention, existence, goal role, intent |
| Minimal | D, one newest-generation large model, R2 | one card; smoke 0.3 | 1.48 (1.76) | does the effect survive in the newest generation |
| Minimal | D, reasoning | Qwen3-8B thinking; smoke | 1.18 (2.00), estimate | does reasoning remove the aligned boost |
| Minimal | E, CPU stage | archived records | 0 | settled share; decision changes at natural states from stored scores |
| **Minimal total** | | | **9.36 (15.74)** | readings 1 to 3, failure-specificity, replication, newest models and reasoning |
| Preferred, added | A | Gemma-2-9B, Mistral-7B, OLMo-2-7B-Instruct, Qwen3.5-9B | 4.38 (8.37) | breadth of the replication |
| Preferred, added | B | TextWorld for the two minimal models; ALFWorld for two more models (four model-engine runs) | 4.60 (8.20) | registration result in both formats and beyond two models |
| Preferred, added | C | two more models | 1.75 (3.10) | the legitimate-inappropriate reading beyond two models |
| Preferred, added | D, second large model, R2 | Gemma 4 31B on one card | 1.18 (1.46) | second newest-generation lineage |
| Preferred, added | D, second reasoning model | a reasoning-trained 7B to 8B model | 0.98 (1.80), estimate | reasoning beyond one model |
| Preferred, added | F | Qwen3-8B and one other model; smoke | 1.12 (1.80) | template, think block and plain text on one item set |
| **Preferred total** | | | **23.37 (40.47)** | |
| Expanded, added | E, GPU stage | natcons full plan | 20.60 (59.50 cap) | representative decision-level consequences; stress-arm success consequences |
| Expanded, added | D, R1 and generation for both large models | 8,400 passes and 4,200 generations each | 6.32 (12.39) | large-model readout agreement and generated predictions |
| Expanded, added | D, third large model in full | 14,700 passes, 4,200 generations; smoke | 4.64 (7.95) | a third lineage at scale |
| Expanded, added | D, reasoning at 27B to 32B | 4,200 traces | 3.85 (6.95), estimate | reasoning at scale |
| **Expanded total** | | | **58.78 (127.26)** | |

Large-model work needs about 2.7 (3.2) GPU-h on A100-80GB or H100 cards in the preferred tier; the rest runs on L40S.

### 6.4 Against the ledger and the calendar

*Corrected 2026-12-14 (coordinator's correction, after the review).* The draft and the first revision said the
unallocated hours were assigned to the X34-v2, T3, τ and ES-v2 pipelines; they are not. About 6.5 GPU-h are unallocated
(7.3 in `coverage_audit_2026-12-14.md`, since reduced) and open, and the owner has given Paper A experiments GPU priority.
The 5.0 reserve needs an owner decision to release. Both end with ICE access on December 17 (job deadline December 16,
21:00 EST). The binding limits are therefore the calendar and readiness: none of experiments A to F is designed,
reviewed and frozen, so before the cutoff the open hours could fund at most a part of the minimal tier (for example
experiments A and C at two models, about 4.2 GPU-h central, 7.7 upper) if a design were frozen in time. Everything
beyond, and anything after December 17, needs a new allocation, which the coordinator is raising with the owner.

### 6.5 What each increment of new allocation buys

1. **About 9 to 10 GPU-h (minimal, central; about 16 at upper rates):** the experiments that decide which reading of
   section 0 the paper can claim (B, C), whether the preregistered effect replicates on an independent sample with
   cue-balanced successes and generated predictions (A), and whether it survives in the newest generation and under
   reasoning (D, one model each).
2. **About +14 (preferred, about 23 central, 40 upper):** breadth: four more models in the replication, both formats and
   four more model-engine runs for B, two more models for C, a second large model and a second reasoning model, and the
   template/think-block check. This makes each reading per-model rather than two-model.
3. **About +35 more (expanded, about 59 central, 127 upper):** mainly the 800-game natural-consequence test, which its
   own design says is realistic for a decision-level reading only if most failing proposals are settled, plus full
   large-model readouts. Its value depends on E's CPU stage; it should not be requested before that stage reports.

**Recommendation.** A new allocation of about **25 GPU-h** (the preferred tier at central rates with a small margin;
about 40 covers its upper rates), including about 3 GPU-h on A100-80GB or H100 cards, would materially improve Paper A.
About **10 GPU-h** is the smallest allocation that changes what the paper can claim rather than only its precision. The
expanded tier is not recommended until E's CPU stage shows a settled share high enough for the 800-game test.

---

## 7. Experiments whose results would most change the central conclusion

1. **B, registration-paired goal effect with belief elicitation.** If the effect vanishes on items where the model
   reports the deciding fact and predicts failure under the neutral line, the thesis becomes "goal dependence fills in
   for failed state tracking" (reading 2). If it persists, the result is consistent with override or a content-blind
   boost, and C separates the two. W3 and CE-18 already manipulate registration in opposite directions in two
   environments; B's marginal value is the item-level pairing in prompted models, in ALFWorld format.
2. **C, legitimate versus inappropriate with a validated readout and a positive control.** The Bayesian house already
   points to a content-blind term (no informativeness slope detected) with readouts that failed their gates. C decides
   whether that holds with a validated readout, usable matched evidence and adequate power, and whether the paper may say
   "goal" rather than "mention".
3. **A, independent ALFWorld replication.** A much smaller effect after matching composition would make the preregistered
   result partly policy coherence; equal movement of cue-balanced successes would confirm that the claim must be about
   settled outcomes of either sign; disagreement of generated predictions with the log-odds would weaken claims about
   agents that act on generated text.
4. **D, newest models and reasoning.** If the effect is near zero in the newest generation, or reasoning removes the
   aligned boost (not only the swapped-line contrast), the paper's scope shrinks.
5. **E, matched-state decision consequences.** Its CPU stage decides whether any GPU stage can say something about
   natural use beyond constructed menus and offline acceptances.

The CPU analyses of section 5 (items 1 to 3) should precede all of these; item 1 alone turns the preregistered sample
into an item-level "observed against legitimate" statement at no GPU cost.

---

## 8. Independent review and responses

One fresh reviewer, given file paths only, reviewed the draft at 3423a89 (`review_paperA_gap_audit_2026-12-14.md`,
verbatim). It reproduced most quotations and the draft's arithmetic, and raised 9 blocking and 16 non-blocking findings.
All were accepted; none was rejected.

| Finding | Response |
|---|---|
| 1 (blocking) natcons power read backwards | Accepted. E is now a CPU stage plus the 800-game full plan (expanded tier, gated on the settled share); success consequences only in the stress arm (claim 7, §6.2 E, §6.3, §6.5, §7). |
| 2 (blocking) budget relied on ICE hours already committed | Accepted in part; superseded by the coordinator's correction (the unallocated hours, now about 6.5, are open and Paper A has GPU priority; see §6.4). The calendar and readiness limits stand; every tier is a new allocation; BabyAI and τ removed from the tiers; the recommendation is restated as new allocation. |
| 3 (blocking) Bayesian-house informativeness slope omitted | Accepted. Cited in §0 and claim 2; claim 2a now "partly answered"; C rewritten as what it adds beyond the house; §7 item 2 restated. |
| 4 (blocking) application share mislabelled | Accepted; corrected in claim 5 with the mediated share 0.023. |
| 5 (blocking) breadth overstated | Accepted; §0 and claim 1 now give the readout-specific counts, OLMo's R1 on X1 and the two readable TextWorld models. |
| 6 (blocking) size objection and mixed standardizations | Accepted. Objection 6a is now about newer models, with Qwen3-32B as the counterexample at size; no cross-standardization comparison; the thinking probe's unchanged aligned lift added; D's model rule changed; lifts against neutral reported (§1, §6.2 D). |
| 7 (blocking) B would not decide override against hint | Accepted. Registration defined from the neutral line with a consistency condition and a separate readout; rule-application question; minimum registered count, power simulation and "not assessable" outcome required; ALFWorld format named for the minimal tier; persistence read as override or content-blind; B's marginal value stated. Items raised to 300 per class, cost recomputed. |
| 8 (blocking) failure-specificity missing | Accepted; objections 1b and 2b added; the claim is restated about settled outcomes of either sign; A and B include settled successes. |
| 9 (blocking) C under-counted and unpowered | Accepted. Semantic arms are pairs; a matched non-informative announcement added; the ratio is read in open cells against nulls of zero and one with Fieller intervals and a power simulation; settled cells read as override contrasts; passes recounted (15 per item, 27,000 per model). |
| 10 normative reference | Accepted; two references defined (§1), the total index used when existence is unstated, comparison restricted to take items until non-take items have a model. |
| 11 probability and decision scales | Accepted; claim 1's scales rewritten with Qwen overall, step 0 and later, Llama overall, readouts labelled, Llama's 16.5% added. |
| 12 2×2 decomposition | Accepted; both decompositions quoted (objection 3a, §4.9). |
| 13 F1 misquoted | Accepted; corrected in objection 1c with the per-model qualification. |
| 14 K-13 qualifier | Accepted; §0 and claim 4 add "has to infer from the history" and cite W3's OLMo and Llama cases. |
| 15 step-0 link, exposure bound, DR3p fragility | Accepted; claim 7 and §0 updated. |
| 16 W8LM omitted | Accepted; cited in claim 2, gap 3 and the §0 sentence restated. |
| 17 throughput bounds and estimates | Accepted; §6.1 rebuilt: generation bounded by `rq1_score`, X34 labelled an upper bound, Qwen3-32B 0.315 s labelled a lower-end reading with the rescore estimate, Gemma 4 31B on one card, measured Mistral and Gemma-2 rates used, units stated. |
| 18 arithmetic and costing | Accepted; smokes stated, BabyAI removed from the tiers, one central rule, counts shown for every row, units spelled out. |
| 19 tier composition | Accepted; the minimal tier now holds A, B, C and one D each, F moved to preferred and redirected to the template and think block with a smoke; §0 says which objections the minimal tier addresses. |
| 20 A's item mix and coherence | Accepted; composition matching, generations on successes, competence fallback, step-0 CPU check (§5 item 3). |
| 21 CPU distance split; gap 1 wording | Accepted; §5 item 2 added; gap 1 reworded "not measured with the cue removed". |
| 22 wording | Accepted; all four corrected. |
| 23 ES-v2 and the swapped line | Accepted; ES-v2 placed in §4.8; lifts against neutral defined in §1 and added to §4.2, A and D. |
| 24 predictive validity | Accepted; three parts listed under the gap table, with what A and E measure. |
| 25 formatting | Accepted; math moved out of bullets and tables into prose display equations. |

The revision was not re-reviewed.
