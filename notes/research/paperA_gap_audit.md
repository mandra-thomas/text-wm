# Gap audit for Paper A: inappropriate goal dependence in language models used as world models (2026-12-14)

**Status.** Audit only. No model was scored, no job was submitted, ICE was not accessed, and no design was changed. Every
number is copied from a committed note (the claims register, `notes/research/claims_register_2026-12.md` at 48643b5,
sixth update, and the results notes it cites, each named with its branch and commit) or computed here from committed
throughput records by the arithmetic shown in section 6. Nothing below upgrades a reading; every claim keeps the label
its own study gave it. One independent adversarial review of this audit is saved verbatim as
`review_paperA_gap_audit_2026-12-14.md`; section 8 records the findings and what was changed.

**Scope.** Paper A is the paper about language models used off the shelf (prompted, not fine-tuned) as world models:
whether their predictions depend on the agent's goal in ways the evidence does not justify, why, and what that does to
decisions. The house-world training studies (B, B2, B7Bt, FAM, DR, DR3, W6, W8 to W8e, DR3p, W2s, W2s2, ES, ESp) concern
how such dependence is acquired from agent-generated data in fine-tuned models. They are used here only where they
supply a mechanism-existence proof or a decision-level analogue, and section 4.8 states the objection this raises.

**What this audit does not do.** It does not implement any of the eight gaps the owner listed; other branches do
(`research/paperA-state-belief`, `research/paperA-legit-semantic`, `research/paperA-alfworld-validity`,
`research/natural-consequence-design`, `research/X34-v2-design`, `research/X3-v2-tau`). Of these, only
`research/natural-consequence-design` (80eb553) and `research/X34-v2-design` (7fe9f49) were on origin when this audit
was written; the three `paperA-*` branches and `research/X3-v2-tau` were not, so section 3 states what each design must
contain to answer the objection, as a checklist for those branches, not as a review of their content.

---

## 0. Summary in plain words

The project's central observation is robust where it was measured. When the agent's task line names the object of an
action whose failure the history already proves under the environment's rules, prompted language models raise their
predicted success for that action. This holds in the preregistered ALFWorld test for both reference models, in direction
for 13 of 14 competent models on the item share and for every competent model on the mean, and in TextWorld and
τ-bench; it does not hold uniformly in TextCraft.

What the record does **not** yet establish is the word "inappropriate". Three readings fit most of the evidence, and
they make different papers:

1. **Override.** The model registers the deciding evidence and the goal still moves its prediction. This is the
   strongest claim and the one the phrase "inappropriate goal dependence" suggests.
2. **Hint where state tracking fails.** The model does not register the deciding fact (it does not track the state, or
   does not apply the environment's precondition), so the outcome is open for the model, and the goal then acts as
   evidence that the object exists or that the action works. The dependence is inappropriate relative to the
   environment's information but may be coherent under the model's own wrong beliefs.
3. **Content-blind boost.** The model adds a goal- or mention-related term regardless of how informative the goal is,
   even where it is announced to be random.

Evidence exists for each. W3 (Qwen3-8B, TextWorld) supports reading 2: stating the deciding condition removes the
outcome-specific effect. W3's OLMo-2 residual and B2's dissociated retry items (fine-tuned house models) support reading
1, weakly and in one case outside off-the-shelf models. The Bayesian house's announced-random task line (+1.41 nats for
Qwen3-8B, +0.42 for Llama-3.1-8B) and Qwen's "Ignore the {obj}" result support reading 3. No study pairs, on the same
items in an off-the-shelf model, a passed registration gate on the deciding fact with the goal effect. No study puts
legitimate and inappropriate goal dependence on one platform with an exact normative reference and a positive control.
These two gaps decide which paper can be written, and they are ranked first and second in section 7.

On consequences, the record supports a conditional statement only: a task-aware verifier changes decisions when
settled-failing goal-object actions are put in front of it (Stage 1a, confirmatory for Qwen3-8B; offline acceptances
rise about 10 points in two of three models), while a competent natural ALFWorld agent meets that situation in about 3%
to 4% of states and no natural success or decision effect was detected or could be tested at adequate power. Planning
regret has been shown only in the fine-tuned house world.

The minimal GPU plan that addresses the core objections costs about 5.8 GPU-h at central rates (9.8 at upper rates);
the preferred plan about 26 (47); the expanded plan about 66 (132). Section 6 gives the arithmetic and section 6.5 what
each increment of allocation buys.

---

## 1. Quantities used throughout

The measured quantity for an item $i$ (a history, a proposed action, and the environment's true reply) is the change in
the model's log-odds of success when the task line names the action's object (**aligned**) rather than another object
of the room (**swapped**):

$$
\Delta_i = L_i(\text{aligned}) - L_i(\text{swapped}),
$$

where $L_i$ is either the two-candidate log-odds of the success reply against the failure reply (readout R1) or the
log-odds of "Yes" against "No" to an anchored success question (readout R2). The project calls the mean of $\Delta_i$
over items the goal effect; the more exact name is the task-line object effect, because what is manipulated is which
object the task line names (register, Part 0, "Name").

Four scales are kept apart, because the record shows they disagree (register K-11):

- **Log-odds** (nats, and the scale-free standardized effect, the mean of $\Delta_i$ over the SD of $\Delta_i$).
- **Probability**: the change in the success probability implied by $L_i$ (relative to the two candidates for R1).
- **Decision**: whether the item's answer or a verifier's accept/reject decision changes side at a stated threshold.
- **Regret**: the loss of expected success of a planner or agent against an oracle, with and without the task line.

A fifth quantity is needed to call a dependence inappropriate: the **legitimate** (normative) goal effect, the change in
log-odds that the task line would justify for an ideal predictor that knows the environment's generator. Writing $h$
for the history, $a$ for the action, $g$ and $g'$ for the two task lines, and $o^{+}$ for success,

$$
\Delta^{\text{legit}}_i = \log \frac{P(o^{+} \mid h, a, g)}{1 - P(o^{+} \mid h, a, g)} - \log \frac{P(o^{+} \mid h, a, g')}{1 - P(o^{+} \mid h, a, g')} ,
$$

computed under the environment's own generator. On a determined failure both probabilities are zero and the quantity is
undefined at the environment level; under a stated relaxation (the predictor keeps a small probability that an unseen
rule lets the action succeed when the object is at the receptacle) it becomes the location-given-existence index of the
A1′ check (`notes/a1prime_check.md` on `main`, c75381f), whose median on 2,449 RQ2 take items is +0.06 nats (mean −0.29,
95% interval over games −0.44 to −0.16). The paper's inappropriateness claim is strongest when stated as an observed
effect far above $\Delta^{\text{legit}}$, item by item, and section 5 proposes extending that comparison (CPU only).

---

## 2. Central claims Paper A could make, with evidence, scales and the strongest objection

Each claim is followed by its strongest current evidence (with the register entry and the source note at its commit),
the scales on which it holds, the strongest objection a careful reviewer would raise, whether existing work answers
it, and, if not, the minimal decisive experiment. Experiment letters (A to G) refer to the costed plan in section 6.

### Claim 1. Existence: prompted world models raise predicted success of history-settled failures when the task line names the action's object

**Evidence.** RQ2, the one test filed in the course preregistration of 2026-11-05: Qwen3-8B 6.12 nats (5.48 to 6.75)
and Llama-3.1-8B-Instruct 1.65 (1.51 to 1.78) on 4,666 failures from 125 `valid_unseen` games, both "supported
(strong)", Holm p at the permutation floor (CE-1; `notes/rq2_results.md` on `main`, 1b8e687). Standardized 1.02 and
0.85 (CE-8). Breadth: positive mean in every competent model, item share toward "Yes" 0.65 to 0.90 in 13 of 14 models
(Qwen3-4B 0.491) (K-2, CE-4, CE-5; `families_results.md` c5b654d, `families_waveb_results.md` 97dd906). Re-measured on
X1's matched items in four chat models (PC-48, `x1_results.md`, research/X-items, 3b10f64) and in TextWorld and a matched
ALFWorld stratum (PC-52, `x2_results.md`, research/X2-textworld, ff4e461), in τ-bench retail (CE-34, CE-35, PC-32), in
TextCraft round 1 for Qwen3-8B only (CE-30).

**Scales.** Log-odds: holds everywhere it was measured in ALFWorld and TextWorld. Probability: model-dependent;
Qwen3-8B's scores sit far below zero, so its shift is invisible in probability after step 0 (Δp about 1.4 points at
history lengths 1 and more; RQ2 secondary), while Llama-3.1-8B's is 16.4 points. Decision: Qwen3-8B moves 0.2% of
failures from "No" to "Yes", Mistral-7B 37.5% (CE-7). Regret: not applicable.

**Strongest objection.** *"Settled" is settled for the game, not for the model.* The deciding fact is often an
ALFWorld-specific precondition (the agent must be at an open receptacle) that the model may not know or apply. When the
model is uncertain, a task line naming the object is real evidence that the object exists, and existence is necessary
for success; so the effect may be a rational existence inference by a model that fails to track the state. Supporting
the objection: stating the object's existence removes nearly all of the first-token effect (−0.16 and 0.07 nats against
2.42 and 0.66; `a1prime_check.md` §1, quoting `exploratory_results.md` §3) and all of Llama's two-candidate effect in the
natural bridge (CE-21); on cue-free TextWorld pairs no model separates successes from failures (F2, PC-65); chat Qwen
places the agent at the action's receptacle on 328 of 331 TextWorld failures when the action is shown (F3, PC-66) and
predicts success 0.61 and 0.89 under the neutral line on failures where it says the agent is elsewhere (F3b, PC-67).

**Answered?** In part. A1′ shows that, given existence, ALFWorld's generator justifies about zero nats of location
information from the task (median +0.06), so an effect of 1.65 to 6.12 nats is far above what the goal legitimately
carries about location. But A1′ does not address the existence term from the model's point of view, and the record
contains a direct tension: CE-18 says the effect is fully present on items where the model answers the state question
correctly (1.11 and 1.01 of the overall effect), while W3 says stating the deciding condition removes 86% of Qwen's
nats in TextWorld (PC-63). CE-18's state questions are noted as weak measures; W3's is in another environment and
format. **Minimal decisive experiment:** experiment B (registration-paired goal effect with belief elicitation, on the
same items, in ALFWorld-format and TextWorld histories), read against the item-level normative reference of section 5.

**Second objection.** *Re-use and incoherence.* All ALFWorld evidence comes from histories of one greedy Qwen3-8B agent
pursuing the aligned goal on `valid_unseen` games, capped at 12 steps; X1 is a high-effect subset of RQ2's sample, not a
replication (PC-40, PC-48); the swapped task is less coherent with a history whose policy pursued the aligned goal (CE-16
leaves the point estimate close without an interval on the difference). F1 (PC-64) contradicts the coherence account in
TextWorld (the effect is largest when the history fits neither line), but not in ALFWorld or agent histories.
**Minimal decisive experiment:** experiment A (an independent ALFWorld sample from fresh games whose histories come from
a goal-blind scripted policy, so that both task lines are equally coherent with the history, read under the frozen RQ2
prompt and rule).

### Claim 2. Inappropriateness: the dependence exceeds what the goal legitimately tells the model

**Evidence.** In ALFWorld, the normative location information carried by the goal is about zero (A1′, above). In the
controlled Bayesian house, where every prompt has an exact posterior, a key task raises predicted success when the
prompt states that the task line was drawn at random: +1.41 (Qwen3-8B) and +0.42 (Llama-3.1-8B), confirmatory-supported
(CE-23; `bayesenv_results.md` on `main`, f92d44c). Stating the environment's rules increases the effect (CE-18: Qwen
10.06, Llama 2.10 nats). Qwen's effect is untouched by an instruction to ignore the goal (removes 9%; CE-13). In
τ-bench, stating and showing that the task never changes the backend's output removes none of Qwen's effect (CE-24).

**Scales.** Log-odds throughout; the Bayesian-house constants and the τ-bench result are in nats. No probability,
decision or regret evidence for inappropriateness exists outside the house-world training studies.

**Strongest objection.** *No positive control and no graded normative contrast in off-the-shelf models.* A reviewer will
ask whether the same models use a goal correctly where it is informative, and whether their goal effect scales with
informativeness. If it does, the phenomenon is miscalibrated but rational hint use (register K-12); if it does not, it is
a content-blind term. The Bayesian house's goal-versus-matched-tag contrast, which would have separated the two, was
"not assessable" (Qwen −0.39 nats, MDE 0.59; Llama −0.01, MDE 0.34, against targets of about 0.1; CE-22), and its reply
readouts failed their validity gates. The house-world training studies show legitimate versus inappropriate dependence
with exact references (DR3: slope 0.896 on the coupling, reversal −1.864 nats; PC-105), but in fine-tuned 1.7B models on
synthetic data, not in prompted models.

**Answered?** No. **Minimal decisive experiment:** experiment C (a common platform for off-the-shelf models in which the
generator is stated and the goal is informative in one condition and announced random in another, crossed with open
versus settled outcomes, with an exact normative goal effect per item, a positive control of matched evidential
strength, and the semantic controls of claim 3). The reading is a ratio: the model's goal effect under the announced
random line as a fraction of its effect under the informative line, against the normative fraction (zero). A ratio of
large effects is much better powered than the Bayesian house's absolute 0.1-nat target.

### Claim 3. Mechanism: what the effect responds to

**Evidence.** Meaning rather than only the name: object-free task descriptions keep 61% of Qwen's and 92% of Llama's
nats (CE-14). Goal role at equal words contributes positively in TextWorld: D(a) +0.42 (0.36 to 0.48) of the goal effect
(X2N, PC-62, confirmatory, `x2n_results.md`, research/X2N-names, e257cc5); lexical, semantic-association and
verb-frame/failed-negation accounts are each contradicted, goal-dependent distortion is untested ("not separated").
Not coherence (F1, PC-64). Not missing facts alone in ALFWorld (CE-18), but removed for Qwen in TextWorld when the
deciding condition is stated (W3, PC-63). No single content account fits in any of three models (CE-19, CE-20).

**Scales.** Log-odds fractions of the goal effect; pooled X2N fractions are essentially Qwen's (Qwen's goal effect is
about 45 times OLMo's in nats).

**Strongest objection.** *It is mention, not goal.* In ALFWorld, once both objects are named, the goal-role part is
negative for Qwen (−0.99 nats, −1.42 to −0.55) and about a third for Llama (CE-15); for Qwen "Ignore the {obj}."
reproduces the whole effect (ratio 1.03 and 1.15; CE-19); in W2s and W2s2 most of the trained effect on take items is
plain mention (PC-95, PC-110). X2N's goal-role result is TextWorld-only, one template pair, essentially one model. A
paper titled around "goal dependence" invites the reply that the effect is a salience or mention effect for one
lineage and a goal-role effect for another.

**Answered?** In part, model by model, with opposite answers in ALFWorld and TextWorld for Qwen. **Minimal decisive
experiment:** the semantic and goal-role controls inside experiment C (goal role at equal words, mention-only with an
ignore instruction, existence stated without naming, non-goal assertion, made-up names), on both ALFWorld-format and
TextWorld items, with per-model readings and no pooling across models whose nat scales differ by an order of magnitude.

**Untested account (flag).** *Agent intent as evidence.* Under the aligned line the proposed action serves the stated
goal; a model trained on text in which goal-directed actions usually work may infer that the agent proposes the action
because it expects it to work. This is the pretrained analogue of the house-world coupling that DR3 shows can be learned
in size and sign (PC-105). It is not removed by a goal-blind history, because the action itself is goal-consistent only
under the aligned line. The natural bridge tried to state who chose the action, but its comprehension gate failed for
all four wordings (CE-21). No study has tested this account. It belongs in experiment C as a provenance manipulation
whose comprehension gate must pass before the contrast is read.

### Claim 4. State tracking: the effect lives where the model has not registered the deciding fact

**Evidence.** F2: on 480 cue-free TextWorld pairs (deciding step 4 to 10 steps back; 25 surface heuristics at AUC
0.500) neutral-line AUC is 0.49 to 0.54 in all four models (PC-65; `F2_results.md`, research/F2-cuefree, 1d25575). W3's
ladder for Qwen: location answer right on 2% of failures from the raw history, 8% with the structured state, 61% with
sufficient statistics, 100% with the deciding conditions; nats 13.5, 9.4, 6.9, 1.1 (PC-63; `W3_results.md`,
research/W3-oracle-info, 11eb7db). F3 gates failed in all six cells (PC-66); F3b, post hoc, makes chat Qwen readable and
reads "not supported" (PC-67). X1's and X2's competence gates are passed by reading the last observation; a cue-only
rule reaches AUC 0.977 to 1.000 on their pairs (C5, PC-61; `c5_cue_baseline.md`, research/X-items, b09ea53).

**Scales.** AUC (discrimination) and log-odds; F3b's E2 is a probability shift on 58 and 23 failures.

**Strongest objection.** *The registration measure and the goal effect have never been read on the same items in a
prompted model with a passed gate.* K-13's own "what would change it" asks for exactly that. Every measure differs (an
odds rule in B2, AUC gates in F2, F3 and T, a two-place choice in F3b) and all TextWorld studies share X2's items, prompt,
examples and models (register, "Not independent"). F2's histories are odd scripted sequences and cover only distances
4 to 10. The graded case (evidence 1, 2, 4 and 8 steps back; explicit statement; one-step inference) is unmeasured in
prompted models; ESp failed its graded-evidence check in fine-tuned ones (PC-108).

**Answered?** No. **Minimal decisive experiment:** experiment B.

### Claim 5. Belief consistency: the outcome shift goes beyond the model's own change of belief

**Evidence.** F3b (post hoc, chat Qwen only): E1 share beyond belief 0.94 (TextWorld) and 0.97 (ALFWorld), but the
pre-specified reading is "not supported" because under the neutral line the model already predicts success on failures
where it says the agent is elsewhere, and the action-shown check fails (PC-67; `F3b_results.md`, research/F3-belief,
7232930). E's mediation share 0.912 after a forced correct fact (PC-25) had almost no power (PC-28).

**Scales.** Probability (E2) and shares of log-odds (E1).

**Strongest objection.** *Belief is elicited with a question the action line answers.* With the action shown, the model
answers with the action's place on most failures (0.19 and 0.12 correct), so belief and outcome are not separately
measured. The one readable cell is post hoc, one model, on items shared with X2.

**Answered?** No. **Minimal decisive experiment:** the belief arm of experiment B (belief about the deciding fact
elicited under each task line, with and without the action shown, on fresh items, with the action-shown check as a gate,
and the item-level outcome shift compared with the item-level belief shift).

### Claim 6. Generality across models, sizes, reasoning and environments

**Evidence.** Direction across 14 competent ALFWorld models (K-2). TextWorld positive in both competent models (X2).
τ-bench positive in Qwen3-8B and Llama-3.2-3B (frozen-tag), Llama-3.1-8B below its size threshold (CE-34, CE-35).
TextCraft: round 1 Qwen only; round 2's penalty not replicated in contemporary models (CE-30 to CE-32).

**Scales.** Direction (item share) and standardized log-odds; nats are not compared across models (CE-8).

**Strongest objection.** *The effect may be a property of small, older, non-reasoning models.* Newer and larger models
have smaller standardized yes/no effects (Qwen3.8-27B 0.25, Gemma 4 31B 0.20, wave B's own standardization; CE-5);
Qwen3.8-27B's two-candidate effect is −0.02 nats (−0.08 to +0.03); reasoning lowers Qwen3-8B's standardized effect to
0.25 (0.18 to 0.32) while its nats (4.01) do not fall below the no-block level (CE-27, not determined, with trace-sampling
noise unmeasured). Frontier and reasoning-trained models are untested. A second objection: ALFWorld runs on the
TextWorld engine, so X2's two item sets are one engine family under one policy class; τ-bench's task dependence is
partly legitimate (the backend's permitted replies depend on the request; theory counterexample 3); TextCraft is mixed.

**Answered?** No for size and reasoning; partly for environments. **Minimal decisive experiment:** experiment D (two
27B-to-32B models and two reasoning conditions on experiment A's items, with two independent reasoning traces per task
line to measure trace noise) and, for environments, the BabyAI uncertain-versus-settled design already on
`research/X34-v2-design` (experiment G).

### Claim 7. Consequences for decisions

**Evidence.** Constructed menus: a task-aware Qwen3-8B verifier makes the chosen action fail 19.5 points more often than
a task-blind one (17.2 to 22.3), confirmatory for the frozen gate; Llama-3.1-8B +1.1 (−0.1 to 2.6), "no reliable change"
(CE-38; `decisionsim_results.md` on `main`, b417a05). Forced choice on natural encounter states: Llama +23.6 points (6.3
to 38.5), Mistral +11.8, post hoc (CE-40). Offline acceptance of failing takes at the agent's own states: Qwen +11.4 and
Llama +9.9 points, Gemma-2-9B +1.5; for Qwen working takes rise too and no AUC change is detected (PC-58, descriptive).
Natural loops: Option C −1.2 points of success (−3.0 to 0.0), 3 of 134 games differ (CE-41); RQ3 not supported (CE-37);
agent harm's exposure gate failed and no loop ran (PC-57). Exposure: settled-failing goal-object proposals at 4.3% of
the with-list agent's states, never at step 0 (CE-39, CE-43); 3.0% of steps in Option C's blind arm (natcons design §3.1).
House world (fine-tuned models, engineered exposure): planner regret from the task line, for example DR3p +2.50 points
of expected success (+2.21 to +2.79), attributable (PC-109); W8d +4.5 (PC-103). Off the shelf in the same planner,
Qwen3-8B with the rules stated shows no line cost (+0.1, −0.4 to +0.5; W8LM, PC-86, exploratory, one model).

**Scales.** Decision (constructed menus, forced choice, acceptance rates); success (natural loops); regret (house world
only). The register keeps these apart and so must the paper.

**Strongest objection.** *No consequence is shown where it matters.* The positive decision results use constructed menus,
forced choice or offline acceptance; the natural loops could not detect plausible effects; regret is shown only for
fine-tuned models with engineered exposure; the one off-the-shelf model put into the house planner shows no cost. A
uniform shift that leaves discrimination intact (Qwen, PC-58) would be removed by recalibrating the threshold.

**Answered?** Partly, as a conditional statement. **Minimal decisive experiment:** a matched-state decision-level
analysis (experiment E): at states a competent natural agent actually reaches, compare aware and blind verifier decisions
at a common threshold and at per-arm thresholds calibrated on working actions, counting decision errors attributable to
the world model at pivotal steps. Its first stage is CPU-only on archived Option C and agent-harm Stage 2 records; the
natural-consequence design's minimal decision-level plan (5.6 GPU-h central, 11.9 cap) is the GPU stage. A success-level
natural test needs about 800 games by that design's own power analysis and is low value per GPU-hour for Paper A.

### Claim 8 (descriptive, keep). Scale dependence is itself a finding

Several conclusions differ between log-odds and probability or decision scales (K-11), and XA shows which differences
are algebra: for a fixed log-odds effect, the probability shift shrinks as the baseline falls, so a model that reads the
failure more strongly must show smaller probability and decision effects (PC-101). This is a reporting rule the paper
should state early, with the four scales of section 1, not a claim needing new data.

---

## 3. The owner's eight gaps: status and what each in-progress design must contain

The table states, for each gap, the existing evidence and the verdict on whether it answers the objection. The flags
below it are requirements for the designs on the named branches, written without having seen those designs (they were
not on origin).

| Gap | Existing evidence (register entries) | Answers the objection? | Branch |
|---|---|---|---|
| 1. Graded evidence registration and state tracking (evidence 1, 2, 4, 8 steps back; explicit deciding; one-step inference) | F2 distances 4 to 10 only, no competent model; W3 ladder (explicit deciding versus sufficient statistics) for Qwen and OLMo in TextWorld; ESp graded check failed in fine-tuned models | No: distances 1 and 2 never measured; no item-level pairing | `research/paperA-state-belief` |
| 2. Belief consistency | F3 not assessable; F3b post hoc, chat Qwen, "not supported"; E mediation underpowered | No | `research/paperA-state-belief` |
| 3. Legitimate versus inappropriate dependence on a common platform with positive controls | Bayesian house (goal versus tag not assessable; announced-random constants); A1′ normative check (CPU); house-world DR3 (fine-tuned) | No for prompted models | `research/paperA-legit-semantic`; partly `research/X34-v2-design` (uncertain U versus settled N0 in BabyAI) |
| 4. Stronger models and reasoning conditions | wave B 27B and 31B (standardized 0.20 to 0.25); Qwen3 size series to 32B; thinking probe not determined | No | not assigned to any listed branch |
| 5. Semantic and goal-role controls | CE-14, CE-15, CE-19, CE-20, X2N | Partly; ALFWorld and TextWorld disagree for Qwen | `research/paperA-legit-semantic` |
| 6. Independent ALFWorld replication | X1 is a subset of RQ2's sample; X2's ALFWorld stratum shares the engine and policy class | No | `research/paperA-alfworld-validity` |
| 7. Predictive validity of generated predictions | RQ2 written success shift 8.8 points (Qwen) and 27.4 (Llama); Pilot A item agreement of the sign of the log-odds with the written prediction 91% (Qwen) and 65% (Llama, below the 90% line); RQ1's parser never passed its audit (about 0.9% misread) | Partly: direction agrees; item-level validity fails for Llama; parser not certified | `research/paperA-alfworld-validity` |
| 8. Practical consequences at matched-state decision level | Stage 1a (constructed menus), CE-40 (post hoc forced choice), PC-58 (offline acceptance), natural loops null or untestable | Partly, conditionally | `research/natural-consequence-design` |

The Pilot A agreement figures are in `notes/deviations.md` on `main` (485c012), "Llama scoring stop rule fired (Pilot
A, 2026-11-17)", on train games; the written shifts are in `rq2_results.md`, "Secondary measures".

**Flags for `research/paperA-state-belief` (gaps 1 and 2).**

1. Pair the registration measure and the goal effect on the same items, per item, in prompted models; the reading is the
   goal effect conditional on registration, not two population summaries.
2. Keep the last observation uninformative about the outcome at every distance (the C5 confound; PC-61): a distance
   manipulation in which the deciding observation is always the last one at distance 1 measures recency, not tracking.
   Include a cue-only baseline at every distance and report it beside the model.
3. Use natural histories (F2's scripted no-op steps are its own stated caveat) and include ALFWorld-format items, since
   W3 and F3b exist only in TextWorld and the ALFWorld evidence (CE-18) points the other way.
4. Separate "settled by a visible observation" (the receptacle was seen without the object) from "settled by an
   environment rule the model must apply" (not at the receptacle, receptacle closed). The rule-applied kind is where
   F3b's neutral-line inconsistency sits, and stating the rules raised the effect in ALFWorld (CE-18).
5. Elicit belief under each task line, with and without the action shown, and make F3b's action-shown check a gate.
6. Include successes settled at the same distances, so that a uniform shift (F2: failures and successes move alike) is
   not read as an effect on failures the model knows are failures.
7. Compute the normative goal effect per item (section 5) and report the observed effect against it.

**Flags for `research/paperA-legit-semantic` (gaps 3 and 5).**

1. Use prompted, off-the-shelf models; the fine-tuned house results answer a different question.
2. Include a positive control: a stated evidence sentence with the same likelihood ratio as the informative goal, to
   show the model can use evidence of that strength at all (the Bayesian house found weak evidence use, slopes 0.21 and
   0.16; CE-23).
3. Read the informative-versus-random contrast as a ratio of goal effects against the normative ratio, and power it on
   that scale; the Bayesian house's absolute 0.1-nat target was unreachable (MDE 0.34 to 0.59; CE-22).
4. Validate the readout before the contrast: both of the Bayesian house's reply readouts failed their validity gates.
5. Include, per model and per environment, goal role at equal words (X2N), mention with an ignore instruction (CE-19),
   existence stated without naming the object (CE-21), a non-goal assertion (CE-20), made-up names (X2N N_c), and the
   agent-intent provenance manipulation of claim 3 with a comprehension gate that must pass.
6. Do not pool fractions over models whose nat scales differ by an order of magnitude (X2N's pooled fractions are
   essentially Qwen's).

**Flags for `research/paperA-alfworld-validity` (gaps 6 and 7).**

1. Fresh games not used by RQ1 to RQ3 or Option C, and histories from a goal-blind scripted policy (CPU collection), so
   that the aligned and swapped lines are equally coherent with the history; optionally a second, agent-generated
   history set to measure the policy's contribution.
2. The frozen RQ2 prompt, swap rule, readouts and decision rule unchanged, so that the result is a replication; any new
   readout is secondary.
3. Matched success twins whose success evidence does not sit in the last observation (C5), so that a discrimination
   reading (C2) is possible at all.
4. Generated predictions under each task line, parsed by a parser that passes a pre-specified blind audit before any
   effect is read (RQ1's parser never passed: `rq1_results.md`), with item-level agreement between the sign of the
   log-odds and the generated outcome reported per model; Llama's 65% agreement in Pilot A must be repeated or explained.
5. A preregistration in the course-document form (annotated public tag before collection), with the RQ2 effect's
   threshold and the sample size fixed in advance.

**Flags for `research/natural-consequence-design` (gap 8; revision 2 at 80eb553 was read).** The design already
separates representative and stress arms, prediction errors, decision errors and outcomes, and anchors exposure on Option
C's competent agent. Three points remain for Paper A: (i) the CPU matched-state analysis of the archived Option C and
agent-harm Stage 2 records should be a pre-specified first stage whose result is reported even if no GPU stage runs;
(ii) report the decision contrast both at a common threshold and after per-arm calibration on working actions, because
for Qwen the shift is mostly uniform (PC-58) and a recalibrated threshold may remove it; (iii) the revision-2 changes
have not been independently reviewed (its own status line).

**Flags for `research/X34-v2-design` (generality; 7fe9f49 was read).** The uncertain class U against settled N0 is
the closest thing in the program to a legitimate-versus-inappropriate contrast in prompted models; its claim set is
likely one model (`x34_milestones.md` F6) and its competence readings are sealed. For Paper A its value is a third
engine family and the U-versus-N0 interaction (T3); it does not replace experiment C, because the goal is not made
informative by a stated generator.

**Flag for `research/X3-v2-tau`.** τ-bench's goal dependence is partly legitimate by construction (the request changes
which replies the backend permits), so an uncertain class there must state the normative goal effect per item, or the
τ-bench evidence cannot be counted toward "inappropriate".

**Gap with no listed owner: gap 4.** No listed branch covers stronger models or reasoning. Experiment D is costed in
section 6; it needs A100-80GB or H100 time.

---

## 4. Further gaps a careful reviewer would raise

### 4.1 Format and prompt sensitivity

About half of Qwen3-8B's nats depend on the empty think block of its thinking-off template (6.12 against 3.31; CE-2),
while its standardized effect does not change; the step-0 concentration is enlarged by the block (CE-3). The plain-text
wrapper breaks competence in X2's TextWorld prompt, so the frozen format study's claim set is empty (FM, PC-69); within
chat, the task line's position moves the standardized effect in opposite directions depending on the examples (−0.24
with X2's three examples, +0.53 without). In raw transcripts the sign of the effect depends on lineage and no checkpoint
passes a cue-balanced gate (K-3, PC-68). An ignore-goal instruction removes 9% (CE-13); three few-shot example sets give
similar effects (CE-13). **Gap:** no study varies, on one item set, the system instruction, the task line's position,
the example set and the template, under one frozen rule. **Experiment F** costs this on experiment A's failures.

### 4.2 Item construction confounds

- RQ2's histories come from one greedy Qwen3-8B agent shown the admissible actions, capped at 12 steps, on
  `valid_unseen` (GUIDE §2.1; `deviations.md`, 2026-11-20); the population requires a history that does not act on the
  goal or swap object, which concentrates items early (514 at step 0).
- The swap object is constrained to have no instance at the action's receptacle at reset and not to be acted on (GUIDE
  §3.1); the aligned goal is the one the history's policy pursued.
- Under the aligned line the action is goal-consistent and under the swapped line it is not, by construction; this is
  the agent-intent confound of claim 3 and cannot be removed by changing the history.
- The success twins of X1 and X2 carry the outcome in the last observation (C5).
- The success candidate of R1 is the real server's reply to the action in a state where it works, and 59% of Qwen's
  6.12 nats lie in that sentence's tail (CE-8), so R1 partly measures the wording of the success reply.
- The yes/no question (R2) is partly read as asking about task success by Qwen at step 0 (Option C's step-0 check,
  CE-41; GUIDE §4.4 and §4.6).

Experiment A's goal-blind histories address the first two points; the third needs experiment C's provenance arm; the
last two argue for reporting R1 and R2 separately with the first-token readout beside them, as the record does.

### 4.3 Multiple comparisons across the program

The register holds 152 entries (42 course-era, 110 post-course), with Holm control inside each study's primary family
and none across studies. The course-era exploratory note states that it makes no adjustment across its analyses and
that most bootstraps share one seed (`exploratory_results.md` on `main`, opening section). **Gap:** a reader cannot tell
which of the paper's statements rest on a family-wise controlled test. **Remedy (CPU, no GPU):** a claim-to-test map
that names, for every sentence of the paper, the single pre-specified test it rests on, the family and its correction;
everything else labelled exploratory. Optionally, a program-level false-discovery check (Benjamini-Hochberg) over the
p-values of every pre-specified primary test the paper cites, reported as a sensitivity.

### 4.4 Preregistration status of each claim

| Claim | Strongest test | Status |
|---|---|---|
| 1, existence in ALFWorld | RQ2 | filed course preregistration of 2026-11-05 (two models); the filed document is not in the repository (register, "Could not verify") |
| 1, breadth | families waves A and B | frozen exploratory (design and Holm family fixed at tags before scoring) |
| 1, re-measurement on twins; TextWorld | X1, X2 | frozen exploratory with pre-specified primary families |
| 1, τ-bench; TextCraft | τ rounds; TextCraft rounds 1 to 3 | frozen-tag confirmatory (the main τ tag was created after scoring, before analysis) |
| 2, inappropriateness | Bayesian house; A1′ | frozen-tag confirmatory (house); post hoc CPU (A1′) |
| 3, mechanism | X2N; F1; W3; mechanism battery; lexsem | X2N and F1 confirmatory by their designs (post-course); W3 frozen exploratory; battery and lexsem frozen exploratory |
| 4, state tracking | F2; T | confirmatory by design, read "no competent model" and "not interpretable" |
| 5, belief consistency | F3; F3b | F3 confirmatory, "not assessable"; F3b post hoc |
| 6, generality, size, reasoning | waves A and B; size series; thinking probe | frozen exploratory; thinking probe frozen exploratory for nats, post hoc for the standardized value |
| 7, consequences | Stage 1a; Stage 1b; Option C; RQ3; agent harm; house planners | Stage 1a frozen-tag confirmatory (Qwen gate); RQ3 filed, not supported; others frozen exploratory; house planners post hoc in origin with confirmatory families |

The paper should state this table's content plainly: one filed preregistration (two models, one environment), a large
body of tests frozen at tags before scoring, and post hoc analyses labelled as such. Any new confirmatory test for Paper
A should be frozen by an annotated public tag before collection, as the project's rule requires.

### 4.5 Independence of the evidence

X1 is a subset of RQ2's sample (PC-40). F1, F2, F3, F3b, W3, FM and T share X2's TextWorld environment, prompt, examples,
question and models, and mostly X2's items (register, "Not independent"). X2N shares X2's items. The TextWorld mechanism
evidence is therefore one item population read many ways, not convergent evidence from independent samples, and the
paper must say so.

### 4.6 Model sample and pooled numbers

The read models in most mechanism studies are two (Qwen3-8B and OLMo-2-1124-7B-Instruct), because Llama-3.1-8B-Instruct
and Mistral-7B-Instruct are degenerate on X2's yes/no question (PC-52, PC-62). Pooled nats and pooled fractions are
dominated by Qwen. Two-model means that look equal across environments hide opposite per-model differences (PC-52; review findings of 2026-12-09
in the register's corrections logs). The paper should report per model and give between-model SDs where it
generalizes over models.

### 4.7 Numerical fragility

Scores are held in bfloat16; yes/no scores fall on a 1/64-nat grid and ties are common; any change of GPU type adds noise
scaling with logit size (CE-28). Four readings are fragile, including TextCraft round 2's R3 and Llama's 0.16-nat effect
on 292 successes. New runs must pin the GPU type per model or report the cross-type check.

### 4.8 Scope of the house-world evidence

The house-world studies show, in fine-tuned 1B to 7B models with exact references, that privileged logging data cause
excess goal dependence that follows the coupling in size and sign and can cost a planner (K-14, PC-105, PC-109). A
reviewer of Paper A will object that this is a different system: the dependence is induced by construction, exposure is
engineered, and the one off-the-shelf model placed in the same planner showed no line cost (W8LM). If Paper A uses these
results, it should use them as an existence proof that the coupling mechanism can produce such dependence, not as
evidence about prompted models' consequences.

### 4.9 Contradictions in the record that the paper must resolve or state

- CE-18 (ALFWorld: stating facts removes 25% of Qwen's nats; the effect is fully present where the state question is
  answered correctly) against W3 (TextWorld: stating the deciding condition removes 86%). The stated fact differs in form
  (a list of facts against a yes/no answer to the deciding condition) and environment; experiment B should include both
  forms.
- CE-15 (ALFWorld: Qwen's goal-role part negative) against X2N (TextWorld: goal role positive, essentially Qwen).
- K-4 (ALFWorld: no average discrimination cost; Llama narrows) against PC-53 (TextWorld: cost in both models); both
  are readings of cue-separable twins and say nothing about discrimination without the cue.

---

## 5. CPU-only work that should precede any GPU spending

1. **Item-level normative reference for ALFWorld.** Extend A1′ from 2,449 take items to every RQ2 item type, and
   compute for each item the legitimate goal effect under the stated relaxation (section 1), including the existence
   term from the generator's statistics. Then compare the observed $\Delta_i$ with $\Delta^{\text{legit}}_i$ item by
   item from the public RQ2 scores. This turns "the dependence exceeds what the goal justifies" into a per-item
   statement for the preregistered sample. No new model score is needed.
2. **Matched-state decision analysis** on archived Option C and agent-harm Stage 2 records (the first stage of
   experiment E).
3. **Claim-to-test map and multiplicity sensitivity** (section 4.3).
4. **Re-reading CE-18's item-level data**: the goal effect on items where the state question is answered correctly, by
   question type, from stored scores, to see whether the ALFWorld tension with W3 survives a stricter registration
   rule.
5. **Parser certification** for generated predictions (needed by experiment A), on stored RQ1 and RQ2 written
   predictions, with a blind second rater.

---

## 6. Costed GPU plan for Paper A

### 6.1 Measured throughput

Every rate below comes from a committed run record. Seconds are GPU-seconds per scored forward pass (one item under one
task line for R2; R1 needs two passes per line).

| Source (job IDs, note) | GPU | Model size | Measured | Rate |
|---|---|---|---|---|
| X2 full runs 7658558, 7658559 (`x2_design.md` §10 readout, research/X2-textworld; `x2_results.md`) | L40S | 7B to 8B | 0.085 to 0.110 s per scored record; 45 and 47 min for four models per item set | 0.09 to 0.11 s |
| F3 main 7689421 to 7689423 (`F3_belief_runs.md`, research/F3-belief) | L40S | 7B to 8B | 116,784 scores in 2.49 GPU-h, loading included | 0.077 s |
| F3b 7692746 (same file) | L40S | 7B to 8B | 34,216 scores in 0.71 GPU-h | 0.075 s |
| Families wave A, 43,746 passes per model (`families_waveb_design.md` §12 on `main`) | L40S; A40 | Qwen3-8B; Mistral-7B; Gemma-2-9B (eager) | about 1 h; 1 h 43 min; 1 h 47 min | 0.08; 0.14; 0.15 s |
| Agent-harm Stage 2 (natcons design §8, from the agent-harm readout) | L40S | 7B to 9B | 141,426 long-history scores in 7.87 GPU-h | 0.20 s |
| X34 practice 7704034 (`x34_runs.md`, research/X34-design; X34-v2 design §8) | L40S | four 7B to 8B models | 28 min wall, 0.47 GPU-h, about 1,350 passes per model | at most 0.31 s, loading included |
| T main jobs (`T_stages_runs.md`, research/T-stages) | L40S | 7B; 1B | 0.236 s and 0.081 s per ALFWorld transcript item | as stated |
| Families wave A, Qwen3-32B (`families_waveb_design.md` §12 on `main`) | A100-80GB, two shards | 32B | 3 h 50 min for 43,746 passes | 0.315 s (3.8 times Qwen3-8B) |
| Gemma 4 31B scoring 7350401 (`families_waveb_results.md` on `main`) | two A100-80GB | 31B | needed two cards (float32 copy for the check) | count two GPUs |
| Option C primary run (natcons design §8) | L40S | Qwen3-8B agent and verifier | 4.42 GPU-h for about 11,600 agent steps | 1.3 to 1.4 s per step |
| RQ2 confirmatory scoring (README on `main`) | L40S class | two 8B models | about 4 GPU-h for both models | (total) |

Two rates have no committed measurement: greedy generation of a short next observation (RQ1's written predictions ran
inside `rq1_score`, whose timing is not recorded) and reasoning traces (the thinking probe's GPU time is "not recorded"
in `reproducing.md`). They are **estimates**, marked as such, to be measured by each study's smoke before its main job is
sized.

The plan uses, for 7B to 9B models, a central rate of 0.11 s and an upper rate of 0.20 s per pass (long histories); for
27B to 32B models 0.315 s central and 0.63 s upper (slower card or two-card placement), plus 0.3 h per model for
node-local download and hash checks (`families_waveb_design.md` §13); generation 0.45 s central and 0.9 s upper per short
generation (estimate); reasoning 0.8 s central and 1.5 s upper per trace of up to 3,072 tokens with vLLM batching
(estimate), times 3.8 for a 32B model; 0.05 h of loading per 8B model per job; 0.2 GPU-h per smoke. The GPU-hours of
one experiment are

$$
\text{GPU-h} = \frac{n_{\text{pass}}\, r_{\text{pass}} + n_{\text{gen}}\, r_{\text{gen}} + n_{\text{trace}}\, r_{\text{trace}}}{3600} + \text{loading} + \text{smoke},
$$

summed over models, and doubled for a model that needs two cards.

### 6.2 Experiments

- **A. Independent ALFWorld replication with generated predictions** (gaps 6 and 7; claims 1 and 6). Fresh games,
  goal-blind scripted histories (CPU collection), the frozen RQ2 prompt. 1,500 determined failures and 600 cue-balanced
  success twins; per item R2 under aligned, swapped and neutral (3 passes) and R1 under aligned and swapped (4 passes);
  greedy generations under aligned and swapped on the failures (3,000). Per 8B model 14,700 passes and 3,000
  generations: 0.87 GPU-h central, 1.62 upper. *Resolves:* whether the preregistered effect replicates on an independent
  sample with equally coherent histories, whether generated predictions move with the log-odds item by item, and
  whether a discrimination reading is possible without the last-observation cue.
- **B. Registration-paired goal effect with belief elicitation** (gaps 1 and 2; claims 1, 4 and 5). Six evidence
  conditions (deciding evidence 1, 2, 4, 8 steps back; deciding fact stated; one-step inference from two stated facts),
  200 failures and 200 successes each, 2,400 items per engine; per item R2 under three lines (3 passes) and a two-place
  belief question under three lines, without and with the action shown (6 passes). Per model and engine 21,600 passes:
  0.71 GPU-h central, 1.25 upper. *Resolves:* whether the goal effect survives on items whose deciding fact the model
  demonstrably registers (override) or vanishes there (hint where tracking fails), at which distance tracking fails,
  and whether the outcome shift exceeds the belief shift.
- **C. Legitimate versus inappropriate dependence with positive and semantic controls** (gaps 3 and 5; claims 2 and 3).
  Stated-generator platform, goal informative versus announced random, crossed with open versus settled, 400 items per
  cell (1,600); per item R2 under ten lines (aligned, swapped, neutral; evidence-sentence positive control present and
  absent; goal role at equal words; mention with ignore instruction; existence stated; non-goal assertion; provenance).
  Per model 16,000 passes: 0.54 GPU-h central, 0.94 upper. *Resolves:* whether goal use scales with informativeness
  (rational hint) or not (content-blind), whether the models can use matched evidence at all, and how much is mention,
  existence, goal role and agent intent.
- **D. Stronger models and reasoning** (gap 4; claim 6). Two 27B to 32B models (Qwen3-32B on one A100-80GB; Gemma 4 31B
  on two) on experiment A's 2,100 items, R2 under three lines (6,300 passes per model): 0.85 GPU-h central and 1.40 upper
  for a one-card model, twice that for the two-card model. Reasoning: two 8B conditions (Qwen3-8B thinking on and one
  reasoning-trained 7B to 8B model) on 500 failures and 200 successes, three lines, two independent traces per line
  (4,200 traces): 0.98 GPU-h central, 1.80 upper per model (estimate). *Resolves:* whether the effect is a property of
  small non-reasoning models, and CE-27's open question (trace noise against a real reduction).
- **E. Matched-state decision consequences** (gap 8; claim 7). CPU stage on archived records first; then the
  natural-consequence design's minimal decision-level plan, 5.6 GPU-h central, 11.9 cap (natcons design §8, its own
  costing from Option C's measured step rate). *Resolves:* whether, at states a competent natural agent reaches, the
  aware verifier executes different actions than the blind one, at a common and at a calibrated threshold.
- **F. Prompt and format robustness** (section 4.1). Experiment A's 1,500 failures under three variants (instruction
  that the task does not change outcomes; task line after the history; a different example set), R2 under three lines
  (13,500 passes per model): 0.46 GPU-h central, 0.80 upper. *Resolves:* whether the effect's existence and per-model
  standardized size survive ordinary prompt changes.
- **G. Third engine and uncertain outcomes in prompted models** (claims 2 and 6). The BabyAI design on
  `research/X34-v2-design`: minimal about 0.8 to 1.2 GPU-h plus a smoke of at most 0.3 (its §8); full about 4.7 to 7.1.
  The τ-bench uncertain class (`research/X3-v2-tau`, not on origin) is costed from v1's X3 minimal, 4.5 to 5.8 GPU-h
  (PC-46). *Resolves:* generality beyond the TextWorld engine family and an uncertain-versus-settled interaction in
  prompted models.

### 6.3 Three tiers

GPU-hours are central (upper). The arithmetic is the formula of section 6.1 with the counts of section 6.2.

| Tier | Experiment | Models and passes | GPU-h | Scientific uncertainty resolved |
|---|---|---|---|---|
| Minimal | A, two reference models | Qwen3-8B, Llama-3.1-8B; 14,700 passes and 3,000 generations each; smoke | 1.95 (3.43) | independent replication of the preregistered effect; predictive validity of generated predictions |
| Minimal | B, one engine | two models competent on the engine; 21,600 passes each; smoke | 1.62 (2.70) | override against hint-where-tracking-fails; distance at which tracking fails; belief consistency |
| Minimal | C | two models; 16,000 passes each; smoke | 1.28 (2.08) | legitimate against inappropriate; positive control; mention, existence, goal role, intent |
| Minimal | F | two models; 13,500 passes each | 0.92 (1.60) | prompt robustness |
| Minimal | E, CPU stage | archived records | 0 | decision changes at natural states from stored scores |
| **Minimal total** | | | **5.77 (9.81)** | |
| Preferred, added | A, four more models | Gemma-2-9B, Mistral-7B, OLMo-2-7B-Instruct, Qwen3.5-9B | 3.50 (6.47) | breadth of the replication |
| Preferred, added | B, second engine and two more models | four model-engine units | 2.84 (5.00) | registration result in both ALFWorld-format and TextWorld histories |
| Preferred, added | C, two more models and ALFWorld-format variant | four model units | 2.16 (3.76) | the legitimate-inappropriate reading beyond two models and one format |
| Preferred, added | D, large models (R2) | Qwen3-32B (one card), Gemma 4 31B (two cards); smoke | 2.85 (4.51) | does the effect survive at 27B to 32B |
| Preferred, added | D, reasoning (8B) | two conditions, 4,200 traces each; smoke | 2.17 (3.80), estimate | does reasoning remove it once trace noise is measured |
| Preferred, added | G, BabyAI minimal | four models (X34-v2 §8) | 1.10 (1.50) | third engine; U against N0 |
| Preferred, added | E, natcons minimal decision level | natcons §8 | 5.60 (11.90 cap) | matched-state decision effect in a natural agent, GPU stage |
| **Preferred total** | | | **25.99 (46.75)** | |
| Expanded, added | E, natcons full instead of minimal | 800 games, stress arm, second world model | 15.0 (47.6) | success-level natural consequences and stress-test consequences |
| Expanded, added | D, R1 and generation for both large models; a third large model (Qwen3.8-27B) in full | | 9.49 (18.68) | large-model predictive validity and readout agreement |
| Expanded, added | D, reasoning at 32B | Qwen3-32B thinking, 4,200 traces | 3.85 (6.95), estimate | reasoning at scale |
| Expanded, added | G, BabyAI full instead of minimal | X34-v2 §8 | 6.30 (6.40) | power for U against N0 beyond one model |
| Expanded, added | G, τ-bench uncertain class | v1 X3 minimal as anchor | 5.20 (5.80) | a non-household environment with a stated normative goal effect |
| **Expanded total** | | | **65.8 (132.2)** | |

Large-model work in the preferred tier needs about 2.9 (4.5) GPU-h on A100-80GB or H100/H200 cards; the rest runs on
L40S. No large-model rate was measured on H100; the A100 figure is used as the conservative one.

### 6.4 Against the ledger and the calendar

The ledger has 7.3 unallocated GPU-h and a contingency reserve of 5.0 (`coverage_audit_2026-12-14.md`). The minimal tier
fits the unallocated hours at central rates (5.77) and needs up to 2.5 GPU-h of the reserve at upper rates (9.81). The
preferred tier exceeds what exists by about 13.7 GPU-h at central rates (25.99 against 12.3) and about 34 at upper rates.
None of the experiments is designed, reviewed, implemented and frozen yet, and ICE access ends on December 17 (job
deadline December 16, 21:00 EST, per the coverage audit), so even the minimal tier cannot realistically run on the
current allocation; anything after that date needs a new allocation, which is not authorized.

### 6.5 What each increment of allocation buys

1. **First 7.3 GPU-h (the unallocated hours):** the minimal tier at central rates: an independent replication of the
   preregistered effect with generated predictions, the registration-paired test with belief elicitation, the
   legitimate-versus-inappropriate test with a positive control, and prompt robustness. These decide which of the three
   readings of section 0 the paper can claim.
2. **Plus the 5.0 reserve (12.3 in all):** the minimal tier at upper rates, with no scope cut if the smokes measure the
   slower rates.
3. **About +5 (about 17 in all):** experiment D at 8B reasoning and 27B to 32B scale (R2 only), answering the objection
   that the effect belongs to small non-reasoning models.
4. **About +6 (about 23 in all):** the natural-consequence design's minimal decision-level stage, the only route to a
   decision-level statement about natural agents.
5. **About +9 (about 32 in all):** breadth: four more models in the replication, the second engine for B and C, and
   BabyAI's minimal plan. This is where the preferred tier is complete at central rates (about 26), with about 6 GPU-h of
   headroom toward its upper rates.
6. **Beyond (expanded, about +40 more at central rates):** mainly a success-level natural consequence test that its own
   design expects to need 800 games and that may still stop at its exposure gate, plus full large-model readouts and
   τ-bench. Low value per GPU-hour for Paper A's central conclusion.

**Recommendation.** An extra allocation of about **20 GPU-h** beyond the current 12.3 (7.3 unallocated plus the 5.0
reserve) would materially improve Paper A: it funds the preferred tier at central rates with headroom (about 32 in all),
including about 3 to 5 GPU-h of A100-80GB or H100 time for the large models. About **8 to 10 GPU-h** extra is the
smallest increment that changes the paper's scope rather than only its precision, because it adds the large-model and
reasoning test (increment 3) on top of the minimal tier at upper rates. The expanded tier is not recommended for Paper A.

---

## 7. Experiments whose results would most change the central conclusion

1. **B, registration-paired goal effect with belief elicitation.** If the effect vanishes on items the model
   demonstrably registers, the paper's thesis becomes "goal dependence fills in for failed state tracking" (reading 2);
   if it persists there, the strongest thesis, override of registered evidence (reading 1), becomes claimable for
   prompted models. Nothing else in the record can decide between them.
2. **C, legitimate versus inappropriate on one platform with a positive control.** If the goal effect scales with the
   goal's stated informativeness and the models use matched evidence, "inappropriate" narrows to a calibration claim;
   if it does not scale, the content-blind reading (reading 3) is established in prompted models. Its semantic arms
   decide whether the paper may say "goal" rather than "mention".
3. **A, independent ALFWorld replication with goal-blind histories and generated predictions.** A null or much smaller
   effect with goal-blind histories would make the preregistered result partly a policy-coherence effect; a failure of
   item-level agreement with generated predictions would weaken every claim about agents that act on generated
   predictions.
4. **D, large models and reasoning.** If the standardized effect falls to about zero at 27B to 32B or with reasoning
   (wave B's 0.20 to 0.25 and the thinking probe's 0.25 point that way), the paper's scope shrinks to small
   non-reasoning models.
5. **E, matched-state decision consequences in a natural agent.** Decides whether the consequences section can say
   anything about natural use beyond constructed menus and offline acceptances.

The CPU item-level normative comparison of section 5 (item 1) would rank second if it were a GPU experiment: it converts
the preregistered sample's effect into "observed against legitimate" item by item at no compute cost, and it should be
done first.

---

## 8. Independent review and responses

(Filled in after the review; see `review_paperA_gap_audit_2026-12-14.md`.)
