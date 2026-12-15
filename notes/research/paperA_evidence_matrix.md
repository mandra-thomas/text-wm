# Paper A evidence matrix (2026-12-15)

**Status.** Documentation and CPU checks only. No model was scored, no job was submitted, no frozen analysis was changed.
Every label is the one its own study gave it; nothing here upgrades a reading. This note covers results committed by
2026-12-15 06:15 CET. Not read, on purpose: the metrics of the mitigation study (MIT), and the results of the mechanism
follow-ups (FU), which are being written up elsewhere. An independent review of the first version (2a52d41) is under way; its
findings are not in this text yet.

**Question.** A language model is prompted to act as a world model: "will this action succeed?" The agent's task line (its
goal) moves the answer even where the history already settles it. Is that inappropriate, why does it happen, does it hurt
decisions, and can it be removed selectively?

**Scope rule.** The claims here concern models used as released ("prompted"). Results from models *fine-tuned* on the simulated
house are marked **[fine-tuned]** and are never counted as evidence about prompted models.

## 1. What the matrix says, in plain words

1. **The preregistered effect holds in both preregistered models; its sign on settled failures is not stable across models and
   platforms.** The effect is that naming the action's object in the task line raises the log-odds of success on failures the
   history proves. On the controlled platforms the two newest large models show almost no probability shift on settled
   failures: under 0.01 for Qwen3.8-27B (two platforms) and about zero for Gemma-4-31B (one). On settled **successes** the
   contrast is positive in all seven models of one study and in all three readable models of another. So the result that holds
   across most models is that the task line moves predictions whose outcome is already settled.
2. **"Inappropriate" now has an exact reference, in one synthetic format.** Seven of seven models raise predicted success when
   the rules say the task was drawn by a fair coin. But six of the seven use *every* stated frequency at under a tenth of its
   strength, and in three of them a non-goal label moves predictions more than the goal does. So the dependence is
   inappropriate against the reference, while "specific to goals" is not established.
3. **No mechanism is established.** One model (Qwen3-8B), on one platform, keeps the effect on failures it has registered. In
   that study most of the contrast comes from the mismatched task line *lowering* the prediction, not from the matching one
   raising it, and that split was not computed on the registered items.
4. **Harm depends on putting the decision in front of the model.** With constructed exposure, decisions change in most models.
   At natural exposure almost no decision of the needed kind arises, so a small effect there cannot be told apart from no
   opportunity. No task-success loss has been shown. Planning regret is shown for fine-tuned models only; the one prompted
   model tested lost nothing.
5. **Four questions have no usable answer yet:** selective mitigation, neural mechanism, reasoning, and multistep prediction.

## 2. Sources

Each tag below is used throughout. "main" means `origin/main` at b3ad5ea; other rows are `origin/research/<branch>`.
The numbers were opened at these commits, and section 10 says which of them a script re-checks.

| Tag | What it is, in plain words | Branch @ commit | File (under `notes/research/` unless it starts with `notes/`) |
|---|---|---|---|
| RQ2 | Preregistered ALFWorld test, 4,666 history-settled failures, two 8B models | main | `notes/rq2_results.md` |
| RQ3 | Preregistered agent test with injected errors | main | `notes/rq3_results.md` |
| Families | The RQ2 items in 14 competent models | main | `notes/families_results.md`, `notes/families_waveb_results.md` |
| Explor | Follow-ups on the RQ2 items (descriptions instead of names, stated facts, reasoning) | main | `notes/exploratory_results.md` |
| Battery | Mechanism battery: rewritten task lines on RQ2 items | main | `notes/mechanism2_results.md` |
| House-B | Bayesian house: six boxes, exact posteriors, two models | main | `notes/bayesenv_results.md` |
| Stage 1a, 1b | A verifier choosing from constructed menus; from the agent's own proposals | main | `notes/decisionsim_results.md`, `notes/decisionsim_agent_results.md` |
| Option C | Closed loop: agent plus verifier, whole games | main | `notes/optionc_results.md` |
| τ, τ-auth, τ-fam | τ-bench retail; the version that states the backend ignores the task; more models | main | `notes/tau_results.md`, `notes/tau_auth_results.md`, `notes/tau_families_results.md` |
| TextCraft | Crafting game, rounds 1 and 3 | main | `notes/textcraft_results.md`, `notes/textcraft_r3_results.md` |
| Interp | First look inside Qwen3-8B (calibration pilot) | main | `notes/interp_results.md` |
| Register | Claims register (entries cited as K-, CE-, PC-) | post-course-2026-12 @ 07c702a | `claims_register_2026-12.md` |
| Status | Program status | post-course-2026-12 @ b189d7c | `status_2026-12-15.md` |
| Audit, Prework | Gap audit; CPU re-reading of archived scores | paperA-gap-audit @ 6e854d0 | `paperA_gap_audit.md`, `paperA_cpu_prework_results.md` |
| LS | House with stated task informativeness and exact references, seven models | paperA-legit-semantic @ 573a78c | `LS_results_2026-12-15.md` |
| PA-SB | TextWorld pairs that measure, per item, whether the model registered the deciding fact | paperA-state-belief @ 76c9a58 | `PA_SB_results_2026-12-15.md` |
| natcons | What a verifier with and without the task executes at a real agent's states | natural-consequence-design @ 8d1fac4 | `natcons_results_2026-12-15.md` |
| HC | Which actions the line suppresses; removing and injecting the dependence in a planner | harm-causal @ 3688824 | `harm_causal_results.md` |
| DR3p | Planning with models fine-tuned on informed or anti-informed players **[fine-tuned]** | DR3p @ bc9a32a | `DR3p_results.md` |
| W8b, W8c, W8d, W8e | Planner costs of fine-tuned house models **[fine-tuned]** | W8-planner @ 89ee91c; W8c @ 7ecd175; W8d @ 22b1f57; W8e @ 661f701 | `W8b_results.md`, `W8c_results.md`, `W8d_results.md`, `W8e_results.md` |
| W8LM | A prompted model driving the house planner | W8LM @ 6c4a114 | `W8LM_results.md` |
| X1 | Working twins of RQ2 failures, four models | X-items @ 405c4ea | `x1_results.md` |
| X2 | TextWorld against an ALFWorld stratum | X2-textworld @ 0746eb7 | `x2_results.md` |
| X2N | Goal role and object names at equal words (TextWorld) | X2N-names @ 66f6b65 | `x2n_results.md` |
| W3, F1, F2, F3b, E | Deciding fact stated; history fit; cue-free pairs; location belief; two-question chain | W3-oracle-info @ 11eb7db; F1-coherence @ ecbe222; F2-cuefree @ c9d7ec2; F3-belief @ 52c48f4; E-mechanism @ d86ebff | `W3_results.md`, `f1_results.md`, `F2_results.md`, `F3b_results.md`, `E_results.md` |
| Agent harm | Planner with a no-list agent; only the offline stages ran | agent-harm @ 7e8a153 | `agent_harm_design.md` (readout section) |

**Queued or designed.** X34v2 (BabyAI and τ-bench, uncertain against settled outcomes; X34-v2-design @ 9688c0e), PA67 (fresh
ALFWorld games plus generated predictions; paperA-alfworld-validity @ f038455), PAR (prompt-format robustness;
paperA-robustness @ 58e2786), FU (three mechanism follow-ups FU-SBM, FU-LSM and FU-NREG; followups-2026-12 @ 641cc78), IV2
(edits to internal states; interp-v2 @ 231eac0), MIT (seven inference-time mitigations; paperA-mitigation @ 3caf9ff), RO
(multistep rollouts in BabyAI; rollout @ 1d85dc9), CL (closed loop in the house with prompted models; closed-loop @ ca77ac7).
HCX (every admissible ALFWorld action scored at the natural states, Llama-3.1-8B then Mistral-7B; harm-causal-ext @ df9ac7d)
has a scoring deviation note but no analysis plan yet. **Four successors have a branch name but no committed design** when this
was written: CL2 (closed-loop-v2), BG (bayes-graded), RB (reasoning-budget), MX (mechanism-ladder). Where the matrix names one
of these, it says what the study *must* contain to close the gap, not what it contains.

## 3. The matrix

**Kinds of evidence, kept apart.** *Prediction*: the model's scores or answers move. *Behavioural explanation*: which change
of prompt or which item property moves the effect. *Neural*: internal states. *Decision*: a different action is chosen at a
fixed state, or one step costs more. *Task*: success, or expected success, of a whole episode or plan. Evidence of one kind
is never used for a claim of another.

### 3.1 Claim, evidence and replication

"New items", "new environment" and "new models" say what is new. "Re-used" means the same items were read again, which is
not replication. The exact supported statement for each row is in section 4.

| ID | Claim (short) | Kind | Best evidence today | Independent replication | State |
|---|---|---|---|---|---|
| E1 | The effect exists on settled failures (ALFWorld) | Prediction | RQ2: 6.12 and 1.65 nats | Partial. X2: new environment, and new ALFWorld items in the same games, two models. X1 is re-used | Supported in RQ2's two models |
| E2 | Settled successes move too; not failure-specific | Prediction | LS: positive in 7 of 7 | New items, new environment, partly new models: PA-SB 3 of 3 readable | Supported; failure-specificity is not |
| I1 | Inappropriate against an exact reference: an announced-random task | Prediction | LS: positive in 7 of 7 | LS replicates House-B on new items and adds five models; same kind of synthetic house | Supported, synthetic house only |
| I2 | Larger than the goal's information in natural environments | Prediction | Prework: above the generator's information in 10 of 10 cells | None; re-used RQ2 items. τ-auth: one model | Partly supported, post hoc |
| G1 | Holds across models | Prediction | Families: positive yes/no mean in 14 of 14 | New models on re-used items; LS and PA-SB add new items | Supported with exceptions |
| G2 | Holds across environments | Prediction | X2, τ, LS | Each is its own new environment | Mixed, with boundaries |
| M1 | The goal fills in where the fact was not registered | Behavioural | W3: stating the condition removes the effect (Qwen3-8B) | PA-SB (new items): opposite label, same model | Contradicted as sole account, one model |
| M2 | A residual remains after registration | Behavioural | PA-SB: persists on registered failures (Qwen3-8B) | None on failures | One model, one platform |
| M3 | The fact is read but not applied | Behavioural | PA-SB: the outcome question is the bottleneck (Qwen3-8B) | W3, same direction, other items | Descriptive |
| M4 | Showing the action makes its preconditions look true | Behavioural | PA-SB: prediction confirmed (Qwen3-8B) | F3b, other items, post hoc | Supported for belief, not linked to the effect |
| M5 | Naming alone carries the effect | Behavioural | Battery: ratio 1.03 (Qwen3-8B), 0.31 (Llama) | LS and X2N disagree with it | Depends on model and platform |
| M6 | The goal role adds beyond the same words | Behavioural | X2N: plus 0.42 of the effect | LS (new platform): 5 of 7 models | Supported, not universal |
| M7 | A general push toward "Yes" | Behavioural | LS: positive yes-shift part | None tested on another platform | Present; share untested |
| M8 | The history merely fits the task | Behavioural | F1: the effect is smallest when it fits | Prework step-0 items, re-used | Contradicted as necessary |
| M9 | The model reads the action as the agent's intent | Behavioural | LS provenance pair: signs differ by model | None; earlier test unreadable | Not determined |
| M10 | Wishful prediction (what the user hopes) | Behavioural | Battery: ratio 0.07 (Qwen3-8B) | LS: wanted minus unwanted is positive in 7 of 7 | Conflicting |
| M11 | Learned from data where choices reveal outcomes **[fine-tuned]** | Behavioural | DR3p's models follow the coupling | Other fine-tuned families | Shown for fine-tuned models only |
| B1 | Goal use is proportional to its stated informativeness | Behavioural | LS slopes: about 0 to 0.1; Gemma 1.10 | House-B slopes near zero, re-used design | Contradicted in 6 of 7 |
| B2 | Goal use reverses when the goal is counter-evidence | Behavioural | LS: positive at anti-informative levels, 7 of 7 | None | Contradicted, post hoc description |
| B3 | Matched non-goal evidence is used correctly | Behavioural | LS label slope: reliable in 5 of 7, tiny in 4 of those | House-B slopes 0.21 and 0.16 | Weak use in all but Gemma |
| B4 | The outcome shift matches the model's own belief shift | Behavioural | PA-SB: belief moves at most 0.25 nats | F3b, post hoc, one model | Points against; not tested |
| D1 | Decisions change at natural exposure | Decision | natcons: 17 to 26 pivotal decisions, 373 needed | Stage 1b, same states | Not determined |
| D2 | Decisions change under constructed exposure | Decision | Stage 1a: plus 19.5 points (Qwen3-8B) | natcons stress arm: 6 of 7 models, same games | Supported, conditional |
| D3 | The line suppresses useful non-goal steps | Decision (scores) | HC: suppression in 3 of 3 models | None; same archive | Scores yes; cost not determined |
| D4 | Planning regret **[fine-tuned]** | Task (simulated) | DR3p: plus 2.50 points; HC removal and injection | W8b to W8d, other training data | Supported for fine-tuned models |
| D5 | Planning regret, prompted models | Task (simulated) | W8LM: plus 0.1 points, "no difference" | None | One model, no cost there |
| D6 | Task success falls | Task | Option C: minus 1.2 points (minus 3.0 to 0.0) | RQ3 (different question), not supported | Not shown; not testable so far |
| N1 | An internal mechanism carries the effect | Neural | Interp: path partly localized | None | Not established |
| S1 | It can be removed selectively | Prediction | None readable | None | Unread |
| R1 | Reasoning reduces it | Prediction | Explor: nats and standardized scale disagree | LS reasoning extra: not assessable | Not determined |
| P1 | It persists or grows over several steps | Prediction | None | None | Unmeasured |
| P2 | What the model writes moves too | Prediction | RQ2: 8.8 and 27.4 points | None; the parser never passed its audit | Weak |

### 3.2 What is unread, what is coming, and whether the claim can be identified

| ID | Gate or measurement that failed, and what it leaves unread | Studies that bear on it | Identifiable with the designs available? |
|---|---|---|---|
| E1 | None for RQ2, but all its histories come from one agent on 134 games | PA67, PAR | Yes (PA67) |
| E2 | F2: no model separates cue-free pairs, so a clean failure-against-success contrast is unread | PA67 cue-balanced pairs, X34v2 | Partly; may be gated again |
| I1 | LS: OLMo fails the provenance question gate; the label control fails for Qwen3-8B and OLMo | BG, FU-LSM | Yes, in stated-rule houses |
| I2 | None; the reference covers take actions only | X34v2; no study announces a random task in ALFWorld | Partly |
| G1 | PA-SB: three of six models fail the outcome gate | PA67 strong models, PAR | Yes |
| G2 | X2: two of four models fail; TextCraft round 3 did not replicate round 2 | X34v2, RO | Boundaries yes; causes of differences no |
| M1 | PA-SB: too few registered items for Qwen3.5-9B; three models gated out | FU-LSM, FU-NREG, MX | Per model, if items are registered |
| M2 | As M1; also no failure effect to explain in Qwen3.8-27B | FU-SBM, FU-LSM, FU-NREG, MX | Partly; in practice one model |
| M3 | The PA-SB inference condition has almost no registered items | FU-LSM, IV2 | Partly |
| M4 | None | FU-LSM, FU-SBM | Yes, for belief |
| M5 | None | FU-SBM card lines, FU-LSM, IV2 | Yes, per platform |
| M6 | LS's test where failure is settled is readable for three models | FU-SBM, FU-LSM, IV2 | Yes |
| M7 | PA-SB asks one polarity only | FU-SBM | Yes |
| M8 | None | PA67 goal-blind histories | Yes |
| M9 | Natural bridge: comprehension failed for all four wordings | None queued | Partly |
| M10 | None | None queued | Needs a wording study |
| M11 | Not applicable to prompted models | Fine-tuning studies only | Not for prompted models: their data are unknown |
| B1 | As I1: no matched-control ratio for Qwen3-8B and OLMo | BG | Yes, if the control is usable |
| B2 | Same | BG | Yes |
| B3 | Label control fails for two models | BG | Yes |
| B4 | F3: all six cells "not assessable" | FU-SBM, FU-LSM | Partly: the two questions have different baselines |
| D1 | Exposure reading "insufficient" for all seven models | None that fixes exposure affordably | No, at any size costed so far |
| D2 | None | FU-NREG | Yes, conditional on exposure |
| D3 | One-step regret: not determined for Qwen3-8B and Mistral | HCX | Partly |
| D4 | None | Fine-tuning studies | Yes, within the house |
| D5 | W8LM: three of four models incompetent; without stated rules Qwen3-8B too | CL, CL2 | Only for models that pass the gate |
| D6 | Agent harm: exposure gate failed, so no loop ran | CL2 | No in ALFWorld; perhaps in a built environment |
| N1 | Pilot gives no verdict by design | IV2 (Qwen3-8B, Llama) | Route yes; "the" mechanism no |
| S1 | The TextWorld platform is withheld for models that fail PA-SB's gate | MIT | Yes; mainly Qwen3-8B on TextWorld |
| R1 | LS: 84 of 168 traces hit the cap, all of them in open histories | PAR and PA67 reasoning cells, RB | Yes, with a larger cap |
| P1 | None run | RO | Yes; low power for small effects |
| P2 | RQ1 parser audit never passed | PA67, PAR | Yes, if the blind audit passes |

### 3.3 What each result would imply

"Positive" means the short claim of section 3.1 is borne out by the studies named in section 3.2.

| ID | Positive | Negative | Mixed or not assessable |
|---|---|---|---|
| E1 | The effect does not depend on RQ2's games, agent or goal-pursuing histories | It depends on that item population or history policy | It depends on strata such as step 0 or action type |
| E2 | The task line shifts settled outcomes of either sign | Failures move more, which would be evidence of a failure-specific override | Specificity differs by model and stays undetermined |
| I1 | The misuse is not an artefact of one wording or rule set | It came from the wording or the rules block | It depends on the model or on how the rules are stated |
| I2 | The dependence exceeds the goal's information outside stated-rule houses | Goal use there could be rational given the generator | Known for take actions only |
| G1 | Contemporary models share the effect | It is limited to older or smaller models | It depends on the model, with no common size |
| G2 | It does not depend on one engine family or text style | It is tied to household text games | Boundary conditions, whose causes stay unidentified |
| M1 | The goal acts as a hint where state tracking fails | Failed tracking does not explain the effect in the models read | Different models need different accounts |
| M2 | Something beyond failed tracking moves the prediction | The effect is a by-product of failed tracking | Override and hint stay unseparated |
| M3 | Applying the rule, not reading the fact, is the weak step | Reading the fact is the weak step | Only error shares are known |
| M4 | The proposed action supplies part of the belief the goal then uses | The effect does not need presupposition | A shift in belief with no known link to the effect |
| M5, M6 | Word and role contribute separately | Mention alone explains it, and goals are not special | The split depends on model and format |
| M7 | Part of the effect is an answer bias | The effect is about this action's success | The share differs by model |
| M8 | History fit contributes at later steps | Fit contributes nothing measurable | Known only at step 0 and in TextWorld |
| M9 | The proposal is read as informed evidence | Proposer identity does not matter | The sign differs by model, so no common account |
| M10 | Desirability matters at equal information | The effect is not wishful | The answer depends on how desire is worded |
| M11 | Data with revealing choices are sufficient to create the dependence | They are not sufficient in that backbone | Silent on prompted models in every case |
| B1 to B3 | Goal use is evidence use, mis-scaled | Goal use ignores the stated evidence | Models differ in kind, as Gemma already does |
| B4 | The outcome shift follows the model's own beliefs | It goes beyond them | The two readouts cannot be compared |
| D1 | The bias reaches a natural agent's decisions | It does not, at the exposure reached | Bounded by exposure; nothing learned about size |
| D2 | The bias changes choices once such a decision arises | Score shifts do not cross decision boundaries | It depends on the threshold and the model |
| D3 | Lower scores on useful steps cost actions | They do not change what is executed or its cost | Scores move, cost unknown |
| D4 | A learned dependence can cause planning loss | The loss comes from other learned errors | It depends on planner and margin |
| D5 | A prompted model's dependence can cost return | No cost in that planner for the models read | Incompetent models carry no information on cost |
| D6 | Decision changes accumulate to episode level | Loss bounded, if the test had power | Success is insensitive to the rare changes |
| N1 | A named route carries a stated share of the effect | No single route does | Localization without a mechanism |
| S1 | Misuse and legitimate use are separable at inference time | They are not separable by these methods | A trade-off that depends on method and model |
| R1 | Explicit reasoning corrects part of the dependence | The dependence survives reasoning | The scale or sampling noise decides the answer |
| P1 | One-step measures understate the effect in rollouts | They are adequate or overstate it | Weak evidence at this power |
| P2 | The log-odds shift appears in generated text | The shift stays below what greedy text shows | Readouts disagree by model |

## 4. The reasoning behind each row

Each entry gives the strongest statement the evidence supports today, then the evidence, known confounds, and evidence against.

### 4.1 Existence

**E1. Supported:** "On 4,666 ALFWorld failures that the visible history settles, a task line naming the action's object
raised the log-odds of the success reply relative to one naming another object, by 6.12 nats (5.48 to 6.75) in Qwen3-8B and
1.65 (1.51 to 1.78) in Llama-3.1-8B." This is the filed test (RQ2).

*Confounds.* About half of Qwen3-8B's nats come from the empty think block in its prompt template (3.31 without it), while the
standardized effect does not change. The histories come from one agent pursuing the real task, so the aligned line is also the
one the history fits. The comparison line is not neutral. *Against.* Qwen3.8-27B's two-candidate effect on these items is
−0.02 nats (Families). *Replication.* X1 is a **subset** of RQ2's sample, and a high-effect one, so it re-measures. X2's
ALFWorld stratum is a partial replication: new histories from another policy and new items (143 pairs, 51 games), positive in
both readable models, but in the same 134 games and on the yes/no question.

**E2. Supported:** "Where the outcome was settled as a success, a task naming the action's object also gave higher
predicted success than one naming another object, in all seven models of the stated-rules house; the effect is not specific to
failures." LS: positive and Holm-rejected in seven of seven, from 0.727 (Qwen3.5-9B) to 17.637 nats (Qwen3-8B). PA-SB agrees
in its three readable models.

*Confounds.* It is a contrast between two lines. In Qwen3.8-27B and Gemma both lines sit below the neutral one. In probability
the shift is 0.007 for Qwen3.8-27B in LS but 0.54 on its registered successes in PA-SB. *Against failure-specificity.* τ: the
working call moves 5.47 nats more than the failing one (Qwen3-8B). LS: failure minus success is negative in all seven models;
in absolute size Gemma reverses. X1's and X2's twins carry the outcome in their last observation, so they cannot settle this.

The two controlled platforms side by side, for settled outcomes. Nats are comparable only within a model; read the signs.

| Model | LS, failure settled | LS, success settled | PA-SB, failure (evidence one step back) | PA-SB, success (one step back) |
|---|---|---|---|---|
| Qwen3-8B | +0.310 (−0.095 to 0.715), not determined | +17.637 | +5.91 (5.28 to 6.55) | +9.79 |
| Qwen3.5-9B | gate failed | +0.727 | +0.81 (0.72 to 0.89) | +1.31 |
| Qwen3.8-27B | +0.097 (0.066 to 0.128); probability −0.0005 | +0.924 | −1.10 (−1.24 to −0.95); probability −0.003 | +3.53 |
| Gemma-4-31B | −1.250 (−1.321 to −1.178) | +0.893 | not run | not run |
| Llama-3.1-8B | gate failed | +2.078 | withheld by gate | withheld by gate |
| Mistral-7B | gate failed in the code, passed in the design text (+0.712) | +10.320 | withheld by gate | withheld by gate |
| OLMo-2-7B | gate failed | +2.394 | withheld by gate | withheld by gate |

Success is positive wherever it is read. Failure is positive, undetermined or negative depending on the model *and* the
platform, and for Qwen3-8B the two platforms give different readings.

### 4.2 Inappropriateness

**I1. Supported:** "When the rules stated that the task had been drawn by a fair coin, so that it carried no information, a
task naming the action's object still raised predicted success in all seven models." LS: +0.289 (Llama) to +13.027 nats
(Gemma); probability shifts 0.030 (Llama) to 0.880 (Gemma). House-B, earlier items: +1.41 (Qwen3-8B) and +0.42 (Llama).

*Confounds.* Six of seven models use the non-goal label, stated with the same frequencies, at under a tenth of its exact
strength. Failing to take in "drawn at random" may therefore be a general failure to use stated frequencies. *Is it the goal?*
In open histories the goal moves predictions *less* than that label in three models: Llama −0.459 (−0.493 to −0.425),
Mistral −2.535 (−2.868 to −2.202), Qwen3.5-9B −0.196 (−0.235 to −0.158). It moves them more in the other four (Qwen3-8B
+2.583, OLMo +0.520, Qwen3.8-27B +0.191, Gemma +1.564). These contrasts are in the LS metrics file but not in its results note.
They are exploratory, and the label says something about the box itself, so they are not an equal-words comparison.

**I2. Supported:** "On take actions the ALFWorld effect exceeded what the game generator implies about the object's
existence and place, in five models and two readouts." (Prework; post hoc, RQ2 items.) The reference ignores what a proposed
action implies about the agent's intent. In τ-bench, stating and showing that the backend never reads the task removed −0.09
nats (−0.42 to 0.26) of Qwen3-8B's 2.30-nat request part (τ-auth); both Llama models failed that study's gates.

### 4.3 Generality

**G1. Supported:** "On the RQ2 items the mean yes/no effect was positive in all 14 competent models, most failures moved
toward 'Yes' in 13 of 14, and the two-candidate effect was positive in 13 of 14." The exceptions are different models:
Qwen3-4B's share is 0.491, and Qwen3.8-27B's two-candidate effect is about zero. Practical size varies widely: 0.2% of
failures change from "No" to "Yes" in Qwen3-8B and 37.5% in Mistral-7B. Newer large models have small standardized yes/no
effects (0.25 and 0.20), on a scale defined differently from the older models' (Register K-2).

**G2. Supported:** "The effect recurs in TextWorld (both readable models of four), in τ-bench retail (Qwen3-8B,
Llama-3.2-3B) and in a synthetic house; in a crafting game it appeared in one of two models." X2, standardized: Qwen3-8B 1.30
and 0.95, OLMo-2 1.20 and 1.57 (TextWorld, then ALFWorld). The two-model means look equal only because the models differ in
opposite directions, and equality was never tested. ALFWorld runs on TextWorld's engine. τ: +3.98 (Qwen3-8B) and +0.99
(Llama-3.2-3B) nats, with Llama-3.1-8B below the size threshold. TextCraft round 1: +0.94 and −0.19 nats.

### 4.4 Behavioural explanations

**M1, failed registration, and M2, residual after registration. Supported:** "In TextWorld, Qwen3-8B's effect was still
present on failures whose deciding fact it had registered: 7.48 nats on 50 registered failures against 5.74 on unregistered
ones. Whether it is smaller, equal or larger there is not determined."

*Why this is narrow.* The other readable model, Qwen3.8-27B, has a *negative* failure effect (−1.05 nats on registered
failures), so the question cannot be put to it. Qwen3.5-9B had 26 registered items against 30 required, and its unlabelled
estimates point the other way. Three models were withheld. Of the weight behind Qwen3-8B's reading, 83% comes from pairs whose
failure member also matches the default belief that containers are closed. *What the contrast contains.* With the evidence one
step back, the swapped line lowers Qwen3-8B's failure log-odds by 7.19 nats against neutral, and the aligned line lowers them
by 1.27. That split covers all failures, not the registered ones.

*Evidence that conflicts.* W3: stating the deciding condition leaves 0.14 of Qwen3-8B's effect, against the same block without
the value. PA-SB: stating the container's state does not shrink it (+0.42 nats against the longest distance, −0.04 to 0.87).
The facts differ (the agent's location, a container's state) and so do the comparisons. W3's OLMo-2 keeps a small residual
(probability 0.027) with the fact handed to it. In ALFWorld the effect is fully present where the state question is answered
correctly (share 1.11, weak questions; Explor). LS leaves Qwen3-8B's settled-failure effect undetermined.

**M3, failed application. Supported, as description:** "When the container's state was written in the prompt, Qwen3-8B
reported it every time but predicted the outcome correctly in both members of only 34.5% of pairs." E: after a forced correct
fact, 0.912 of Qwen3-8B's plain-text effect remains; the joint reading is "undecided", and Llama failed the gates.

**M4, presupposition. Supported:** "Showing the proposed action moved Qwen3-8B's stated belief about the container toward
the state the action needs, by 7.45 to 10.65 nats." No study links this to the size of the goal effect. OLMo moves the other
way.

**M5, naming, and M6, goal role. Supported:** "How much of the effect the object's name carries, and how much its role as
the goal adds, depends on the model and the platform." In ALFWorld, "Ignore the bowl" reproduces Qwen3-8B's effect (ratio 1.03)
and 0.31 of Llama's; descriptions without the name keep 61% and 92%, so meaning counts and not only the word. In TextWorld the
goal role adds +0.42 of the effect at equal words. That pooled number is essentially Qwen3-8B's (OLMo-2 0.56). The companion
contrast, naming the object in an unwanted goal, is +0.34 pooled but −0.07 in OLMo-2. In LS the goal exceeds the same words on
a card in five of seven models (Qwen3-8B +4.221), with no reliable difference in Llama (−0.011) and Qwen3.5-9B (+0.012).
*Tension, not a clean contradiction.* In LS, "Ignore the X" gives Qwen3-8B a predicted success 2.877 nats *lower* than
"Ignore" with another object. The ALFWorld number compares the ignore sentence with no such sentence, so the two contrasts
differ.

**M7, general "Yes" push. Supported:** "Part of the goal's effect in LS raises 'Yes' to both the success and the failure
question." It is reliable in seven of seven models (+7.410 nats in Qwen3-8B). PA-SB, X2 and the yes/no readout on
RQ2's items ask one polarity, so any such push is inside their numbers.

**M8, history fit. Supported:** "The effect does not need a history that fits the task." F1 (two models, TextWorld):
standardized 1.77 when the history fits the line, 2.13 when it fits neither. The effect is present at step 0 in five models
(Prework). Search behaviour at later ALFWorld steps is untested.

**M9, intent. Not determined.** LS: saying the player rather than a random tester proposes the action raises the
prediction in four of the six models that understood the sentence and lowers it in two. **M10, wishful prediction. Not
determined.** A stated hope hardly matters in the battery (ratio 0.07, Qwen3-8B), but LS's wanted-minus-unwanted contrast is
positive in all seven. The wordings differ.

**M11, learned coupling [fine-tuned]. Supported only as:** "Fine-tuned house models can acquire such a dependence from
data in which a player's choices reveal outcomes." It shows possibility. It is not evidence about where prompted models got it.

### 4.5 Bayesian consistency

Each statement is separate, and each holds only inside houses whose rules are written in the prompt. With $\beta$ the slope of a
model's contrast on the exact contrast, full use is $\beta = 1$ and no use is $\beta = 0$.

- **B1, proportionality.** Supported: "Six of seven models barely scaled their use of the goal with its stated informativeness
  (slopes −0.006 to 0.097); Gemma-4-31B did (1.104)." LS's label "legitimate use plus inappropriate dependence" needs only a
  slope reliably above zero. Llama earns it with 0.004, so the label means little without the slope.
- **B2, reversal.** Supported as a post hoc description: "No model's goal contrast turned negative when the task was stated to
  be evidence against success." There is no test behind it.
- **B3, matched evidence.** The label control is reliably positive in five models, at 0.010 to 0.089 in four of them and 2.877
  in Gemma. Qwen3-8B uses it backwards (−0.046). Without a working control, "as much as matched evidence" says little.
- **B4, belief consistency.** In PA-SB the goal moves the stated belief by at most 0.25 nats in any model (one and eight steps
  back) while it moves the outcome by much more in Qwen3-8B. No test compares them item by item, and F3 was not assessable, so
  whether the shift goes beyond the model's own beliefs is open.

### 4.6 Decisions and task performance

**D1. Supported:** "At the states a competent agent reached in 134 games, no reliable change in executed settled-failing
goal-object actions was found for the two primary models; such decisions were too rare (17 to 26 distinct, against 373 needed)
to bound the effect." Qwen3-8B +0.075 and OLMo-2 +0.052 per episode. Mistral's descriptive label *is* a change toward failures
(+0.097, unadjusted p 0.020; two distinct actions after removing repeats). For four models the task-blind verifier already
accepted nearly every such action, so their near-zero estimates carry no information. *Not independent:* Stage 1b, Prework (d),
natcons and HC all read the same 2,973 states.

**D2. Supported:** "When settled-failing goal-object actions were placed before the decision rule, six of seven verifiers
executed more of them when shown the task, from +0.11 (Qwen3.8-27B) to +4.58 (Llama) per game." The seventh, OLMo-2, gave −0.08
(90% interval −0.28 to 0.11), which is not a zero. The design fixed no test for this arm, and sizes are not comparable across
models. Stage 1a (frozen gate): +19.5 points (17.2 to 22.3) for Qwen3-8B and +1.1 (−0.1 to 2.6) for Llama. Most of Qwen's harm
sits at step 0, where this agent never makes such a proposal, and it falls from 71.6 to 38.8 points without the chat template.

**D3. Supported, about scores only:** "Showing the task lowered predicted success for necessary steps that do not involve the
goal object in all three models" (−10.27, −0.43 and −1.32 nats for Qwen3-8B, Llama and Mistral). Information gathering is
pushed down further in Qwen3-8B and Mistral, but slightly *less* in Llama (+0.27). A task naming another object causes most of
this too (post hoc). "Useful" is judged with hindsight. One-step regret: +0.31 actions per episode (Qwen3-8B, not determined),
+0.12 (Llama, no difference), −0.14 (Mistral, not determined).

**D4 [fine-tuned]. Supported:** "In a simulated house, fine-tuned models trained on an informed player's choices committed too
early when shown the task and lost expected success, beyond models trained on an uninformative player: +0.379 of look-first
episodes and 2.50 points." Removing the measured dependence cuts regret from 3.15 to 1.32 points, and injecting it into exact
predictions costs 2.08. *Confounds.* With an exact base any perturbation that flips a decision costs something: shuffling the
same values costs 2.66, reversing their sign 0.68, an uncoupled arm's own values 0.23. A correction applied to settled cells
only *adds* 1.08 points in the anti-informed arm. The planner sits close to its switching points. Related studies: W8b +5.3,
W8c +7.0 (threshold planner), W8d +4.5 points; W8e's settled-failure cost differs by 2.9 points between two checkpoints, which
is not a size law.

**D5. Supported:** "The one prompted model competent enough to drive the planner, Qwen3-8B with the rules stated, showed no
cost from the task line (+0.1 points, −0.4 to 0.5)." There the line was informative: of a calibrated shift of 0.60, 0.46 was
justified. It is one model, one planner, and no cost for gathering information.

**D6. Supported:** "No reliable change in task success was found." Option C: −1.2 points (−3.0 to 0.0), with 3 of 134 games
differing, so the test could not have reached significance. RQ3 tested injected errors, not this bias, and was not supported
(+0.94 steps, −0.20 to 2.14).

### 4.7 Inside the model, mitigation, reasoning, rollouts, generated text

**N1. Supported:** "In one model, a pilot traced most of the difference through the action's own object word to the answer
position." That route is largely forced by prompt order, and the pilot's design gives no verdict. **S1. No readable evidence**
until MIT is read. Evidence from fine-tuned models (removing the dependence in D4) is not a mitigation for prompted ones.

**R1. Not determined.** On 1,000 RQ2 items Qwen3-8B keeps 4.01 nats
after reasoning, against 3.33 without the think block, while its standardized effect falls to 0.25, partly through sampling
noise. In LS every open-history trace ran out of tokens. **P1. No evidence yet.** **P2. Supported, with the parser
caveat:** "Written predictions moved by 8.8 (Qwen3-8B) and 27.4 points (Llama) toward success."

## 5. Independence of the evidence

Many studies can look like many replications. They rest on a few item populations.

| Population | Studies that read it |
|---|---|
| RQ2's 4,666 failures (125 games, one agent) | RQ2, Families, Explor, Battery, E, Interp, Prework (a) to (c); X1 takes a subset; PAR will take 300 |
| One agent's 2,973 states in 134 games | Stage 1b, Prework (d), natcons, HC (ALFWorld part); FU-NREG will |
| X2's 331 TextWorld pairs (163 worlds) | X2, X2N, W3, F3b |
| New worlds, same engine as X2 | F1 (300), F2 (480), PA-SB (200) |
| LS's 96 house items | LS; FU-LSM, MIT and IV2 will |
| PA-SB's worlds | PA-SB; FU-SBM, MIT and IV2 will |
| DR3p's 80 models and caches [fine-tuned] | DR3p, HC (house part) |
| τ-bench, TextCraft, House-B items | One each |

Every ALFWorld result above except agent harm's second split uses the same 134 `valid_unseen` games, which share four
floorplans. PA67 is the only queued study that leaves them. FU, MIT, IV2 and PAR can explain the effect. None of them can
replicate it.

## 6. Gaps, ranked by how much the scientific conclusion depends on them

Each gap names the claims that rest on it and what would close it.

**1. The preregistered effect is not tested on new ALFWorld games, or there in contemporary models on new items (E1, G1, P2).**
One agent stands behind RQ2, and 134 games on four floorplans stand behind everything in ALFWorld. The newest large models
already differ on settled failures. Existence in the main environment rests on this: a null in PA67 would restrict the effect
to some older 8B models on one item population. *Needed:* PA67, minimal and strong tiers, with the blind parser audit.

**2. Which line moves: the matching line up, or the mismatched line down (E1, M2, every aligned-minus-swapped number).** For
Qwen3-8B in TextWorld most of the contrast is the mismatched line lowering the prediction. In ALFWorld, on the 1,000
reasoning-probe items, the matching line lifts it by 8.6 nats over neutral and the mismatched one by 2.5 (Explor). The same
model therefore shows opposite make-ups. The direction of the effect, optimism about goal actions or doubt about other ones,
rests on this. *Needed:* the two lifts per model for every study that stored a neutral line. **CPU only.** A script for PA-SB
exists in the MX worktree (uncommitted); RQ2's yes/no scores, X1 and X2 are not covered.

**3. Whether the effect is specific to goals (I1, M5, M6).** A label that is not a goal moves three of seven models more than
the goal does, and in two models no reliable difference from a card with the same words was found. If that holds in a game
format, the phenomenon is a response to any mention of the object. *Needed:* FU-SBM's card lines, and an equal-words cue in
ALFWorld format, which no queued study has.

**4. Registration on failures rests on 50 items from one model (M1, M2).** Override and hint are different explanations with
different predictions, and this is the only test that separates them item by item. *Needed:* more registered items in at least
two further models that show a positive failure effect. The queued follow-ups do not deliver that (section 6.1).

**5. "Inappropriate" has an exact reference only where rules are written out (I1, I2, B1).** Models that ignore all stated
frequencies will fail that test for any cue. *Needed:* an announced-random task in ALFWorld (designed as NANN, never built,
about 0.1 to 0.2 GPU-h per model), and a control the models can use (BG).

**6. Consequences for prompted models (D1, D5, D6).** Every claim about harm outside fine-tuned models rests on this. It ranks
sixth because the available designs can hardly change the answer: natural exposure cannot be fixed at any cost estimated so
far, and the prompted planner study will probably lose its models at the gate. *Needed:* CL2 must admit Qwen3-8B, the one
model known to pass the competence gate.

**7. Selective mitigation (S1).** Whether misuse and legitimate use can be separated is open. The existence and
inappropriateness claims do not depend on it. *Needed:* MIT.

**8. Reasoning (R1).** A clear reduction would limit the effect to answers given without reasoning. *Needed:* RB with a cap
above 1,536 tokens, the two lifts, and repeated traces to measure sampling noise.

**9. Environments outside one engine family (G2).** *Needed:* X34v2. A null in BabyAI would narrow the claim, and the prompt
format might explain it.

**10. Neural mechanism (N1) and 11. rollouts (P1).** They extend the result. Neither bears on whether the effect is real or
inappropriate.

### 6.1 Queued arms that will probably return "not assessable"

These follow from gates that already failed on the same items, or from committed scores. They are expectations, not results.

| Queued arm | Why it is likely to be unread |
|---|---|
| FU-SBM, OLMo-2 | Uses PA-SB's practice items and frozen gate, where OLMo-2 scored 0.455 against 0.70. FU-SBM would then read Qwen3-8B only |
| MIT on TextWorld: Llama, Mistral, OLMo-2 | Same gate. Llama's part is already withheld (Status) |
| MIT on LS, settled failure: Llama, Mistral, OLMo-2 | LS's registration gate failed for them |
| IV2's two tests of whether goal and label share a route (F3, F4) | They need the label's contrast to rise by at least 0.5 nats from the lowest to the highest level. In LS it rose by 0.10 for Llama and fell by 0.58 for Qwen3-8B (open histories averaged; IV2 reads one of them) |
| CL, Mistral and OLMo-2 | In W8LM they reached 0.64 and 0.60 on settled failures against 0.75. The generator differs, so this is likely, not certain. The model that passed, Qwen3-8B, is excluded by a numerical agreement check |
| RO | Two models at 150 trajectories; power 0.49 at a standardized effect of 0.20 (RO design, section 8.4), so a null would say little |

### 6.2 Pre-written follow-ups whose trigger has fired

The FU note fixed, before any score, which follow-up each outcome calls for. Four fired and have no implementation.

| Trigger that fired | Follow-up it names | Cost (FU note) |
|---|---|---|
| PA-SB's outcome gate failed while its belief gate passed: OLMo-2, Llama, Mistral | SB-FMT, rescue the format on practice items | 0.06 to 0.15 GPU-h per model and arm |
| PA-SB "no goal effect on unregistered items": Qwen3.8-27B | SB-ALF, a registration ladder in ALFWorld | About 1.2 GPU-h per 8B model, plus a builder |
| LS announced-random share "about 1": Qwen3-8B, OLMo-2 | NANN, announced-random task at natural ALFWorld states | 0.1 to 0.2 GPU-h per model |
| LS label control failed: Qwen3-8B, OLMo-2 | LS-PC, a plainer positive control | Under 0.1 GPU-h per model |

## 7. Arms designed but never run, or dropped

"Value" is this note's judgement of how much the arm could change a conclusion in section 3. "Gate" means a frozen rule stopped
the arm; that is a result, not an omission.

| Arm | Why it did not run | Cost | Value |
|---|---|---|---|
| natcons, no-list population (8,211 states) | Never submitted; a coordinator omission (Status) | About 6 GPU-h for four models | Low: settled failures at 1.0% and 2.1% of states, and the agent wins 1 of 274 games |
| NANN (section 6.2) | Sketched, not implemented | 0.1 to 0.2 GPU-h per model | **High**: the only exact-reference test in ALFWorld |
| SB-FMT (section 6.2) | Sketched, not implemented | 0.4 to 0.9 GPU-h for three models and two formats | **High**: could raise the readable 7B to 8B models from one to up to four |
| LS-PC (section 6.2) | Sketched, not implemented | Under 0.1 GPU-h per model | Medium to high: repairs the control for two models |
| PA-SB, share of reported facts for the three gated models | Implementation gap; scores exist | CPU, minutes | Medium: separates "did not read" from "did not apply" |
| PA-SB, Gemma-4-31B and the reasoning condition | Expanded tier not funded | Expanded 18.7 against 9.6 GPU-h planned | High for Gemma: would show whether its negative failure contrast repeats |
| PA-SB in ALFWorld (SB-ALF) | Needs a new validated builder | About 1.2 GPU-h per 8B model | High, but slow |
| CL: Llama, Qwen3-8B, Qwen3.5-9B | Excluded by a batched-against-single agreement check, not by competence | 3.6 GPU-h with one competent model | **High** for Qwen3-8B |
| CL: 27B and 31B models | Cost | Doubles the plan | Medium |
| HC, every admissible action (Llama) | Smoke failed its cost rule: 3.5 against 2.5 GPU-h. HCX now takes it up, with Mistral | 3.5 GPU-h per model | Medium: removes the "agent proposals only" limit of D3 |
| HC, closed loop with corrected and injected verifiers | Not built; success not detectable | 3.9, cap 6 GPU-h | Low to medium |
| Agent harm, all world-model loops | **Gate** (41.0% of games against 50%) | Planned 62 to 67 GPU-h (two-model tier), 18.1 used | Low as designed |
| Option C, Llama verifier in the loop | Owner's decision | 19 GPU-h by design; the note estimates 5 to 8 | Low |
| natcons, success arm and thinking-on scoring | Withdrawn by design | Not costed here | Low |
| MIT, expanded tier (three stronger models) | Not funded | 19.7 GPU-h central | Medium, after the first result |
| RO, five other models and TextWorld | Budget; TextWorld not built | 2.2 to 4.2 GPU-h per 8B model | Medium: the one-step effect is known in TextWorld |
| PA67, all 197 games; agent-made histories | Budget; not built | 33.4 GPU-h central for the expanded tier | Medium |
| LS, 128 items instead of 96 | Budget | 21.9 against 15.6 GPU-h, reasoning included | Low |
| LS semantic arms (existence, non-goal assertion, ALFWorld items) | Scoped out, with reasons | Not costed | Medium for the ALFWorld items |
| X34, ALFWorld and TextWorld items with rules stated | Left out of the v2 pipeline | Not costed | Medium: without them the planned cross-environment reading is not computed |
| FM: room detail, numbered turns, repeated task line | Never funded | About 1 GPU-h | Low to medium |
| F3: X2's original failures | Never funded | 0.25 GPU-h per arm | Low |
| X1: Gemma-2-9B; a Qwen3-8B plain-text arm | Weights unavailable; arm dropped before the freeze | Not costed | Low |
| τ-fam: Gemma-2-9B; full-reply readout | Prompt longer than its context; dropped for cost | Not costed | Low |
| Interp, full pilot with history probes | Replaced by IV2 | Not costed | Superseded |

The arms with the most information per unit of cost are the CPU split of every stored contrast against the neutral line,
SB-FMT and NANN. Together they cost about 0.6 to 1.3 GPU-h by the sketches' own rates (two models for NANN) and bear on gaps
2, 4 and 5. SB-FMT only opens the door: a model that passes still needs its evaluation run. Time on the cluster limits these
more than GPU-hours do.

## 8. Limits that apply to several claims

| Limit | Why | Claims |
|---|---|---|
| Sizes in nats cannot be compared across models | Score ranges differ, and the think block inflates Qwen3-8B's | All prediction rows |
| Averages over models are not informative | Signs differ: settled failures in LS, Llama in X1, OLMo-2 in X2N | E1, E2, G1, M6 |
| Contrasts are against a mismatched task line, not a neutral one | That line can itself lower the prediction | All aligned-minus-swapped rows |
| Similar sizes in TextWorld and ALFWorld are not shown to be equal | Equality was not tested; the two models differ in opposite directions | G2 |
| X1 is not an independent replication | It is a high-effect subset of RQ2's items | E1 |
| A sign-change rate is not a rate of flips to success | It counts both directions. X1: 13.7% changed sign, 13.0% toward "Yes" | E1 |
| A result that is "not detected" is not a zero | OLMo-2's stress arm: −0.08, 90% interval −0.28 to 0.11 | D1, D2, D6 |
| Near zero in probability is not zero in nats | Qwen3.8-27B on PA-SB failures: −1.05 nats, with an interval excluding zero | E1, G1 |
| Registration is shown through pairs, and partly matches a default belief | 83% of the weight in Qwen3-8B's reading | M1, M2 |
| Matched-evidence ratios say little | The non-goal control is used at under a tenth of its strength in six of seven models | B1, B3 |
| A larger model is not a less affected one in general | Gemma-4-31B has the largest probability shift under an announced-random task | G1, I1 |
| Natural-exposure nulls do not show that the bias is harmless | Too few pivotal decisions in every model | D1 |
| Decision harm is not success harm | No success loss has been shown | D2, D6 |
| Planning regret is shown for fine-tuned models only | The one prompted model tested showed none | D4, D5 |
| Removing the dependence was done on cached predictions | A partial correction created a cost in one arm | D4, S1 |
| The training data of prompted models are unknown | Fine-tuning shows possibility, not origin | M11 |
| A perfect feasibility predictor did not lower regret | Shown for one-step regret with one agent's proposals only | D3 |
| Localization follows prompt order | The route is largely forced | N1 |
| The number of studies is not the number of replications | Several studies read the same items (section 5) | All |

## 9. What was found wrong or stale in existing notes

No other note was edited from this branch. Items 1 to 4 were errors in `status_2026-12-15.md` at 07c702a. **The coordinator
has since fixed all four** (b189d7c on `research/post-course-2026-12`, checked here); they are kept as a record.

1. **Fixed. `status_2026-12-15.md`, natcons row: "no representative decision change detected in any of 7 models".** The frozen
   label for Mistral-7B is "changes natural decisions toward failures, by less than the margin (descriptive ...)". No change
   was detected in the other six, the two primary models among them.
2. **Fixed. Same file, PA-SB row: "Qwen3.8-27B shows no failure effect".** The effect is −1.05 nats on registered failures,
   and every interval in PA-SB's table excludes zero. The frozen label is "no goal effect on unregistered items to compare
   with". The shift is near zero in probability only.
3. **Fixed. Same file, harm-causal bullet: "pushes information gathering down further", for three models.** True of Qwen3-8B
   and Mistral; Llama's contrast is +0.27 nats, the other way.
4. **Fixed. Same bullet, null injections.** It listed the uncoupled arm (0.23) and a constant shift (0) but not the
   within-cell shuffle, which costs 2.66, more than the real values' 2.08. The harm comes from the size, sign and
   spread of the values, not from which history gets which value.
5. **`LS_results_2026-12-15.md` omits the goal-against-label contrast in open histories.** The note says the metrics file
   holds it. It is reliably negative in three of seven models and bears on whether the effect is specific to goals.
6. **The gap audit and the claim-to-test map predate the new results.** "No study pairs registration with the goal effect" and
   "no study tests legitimate against inappropriate use with a validated readout" are no longer true.
7. **The claims register has no entries for** LS, PA-SB, natcons, harm-causal, the CPU pre-work, or the retry re-analysis.
8. **FU-SBM's roster** includes OLMo-2, which had already failed the gate that FU-SBM applies, on the same items (section
   6.1). The roster was fixed before that result was read, so this is a planning consequence and not a fault in the note.
9. **Still open in `status_2026-12-15.md` at b189d7c, PA-SB row:** the effect on Qwen3-8B's registered failures is called
   "mostly a swapped-line penalty". PA-SB measured that split over all failures, and its note says it was not computed for
   registered items.

## 10. How the numbers were checked

`python scripts/research/paperA_matrix_check.py` reads 194 quoted values from 36 committed metrics files at the commits of
section 2 and compares each with its printed form. All match. Taken from prose or tables of the named notes without that
check: percentages and p-values given in passing, gate AUCs, costs, power, item counts, X1's sign-change rates, the 8.6 and
2.5 nat lifts, the 3.33 nats without a think block, Stage 1a's step-0 rates, PA-SB's presupposition range and stated-pair
share, LS's ignore, provenance and yes-shift contrasts, Prework's counts, and Register entries. The judgements in the "value"
column and the ranking are this note's own.