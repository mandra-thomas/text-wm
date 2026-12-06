# What the project has found so far: a synthesis (2026-12-05)

This note gathers the project's findings, course-era and post-course, says how strong each one is, and links each to
the note that reports it. It adds no analysis: every number is quoted from a committed results note or metrics file.
Where a later study supersedes an earlier reading, the later one is given and the change is said.

Course-era notes live on `main` ([notes/](https://github.com/mandra-thomas/text-wm/tree/main/notes)); the cross-model
entry point is [cross_model_summary.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/cross_model_summary.md)
and the per-benchmark walkthroughs are in
[notes/walkthroughs/](https://github.com/mandra-thomas/text-wm/tree/main/notes/walkthroughs). Post-course results notes
live on their workstream branches:

- A: [A_results.md](https://github.com/mandra-thomas/text-wm/blob/research/A-natural/notes/research/A_results.md) (branch `research/A-natural`)
- B: [B_runs.md](https://github.com/mandra-thomas/text-wm/blob/research/B-house/notes/research/B_runs.md) (branch `research/B-house`; status only)
- C: [C_results.md](https://github.com/mandra-thomas/text-wm/blob/research/C-ladder/notes/research/C_results.md) (branch `research/C-ladder`)
- D: [D_exposure_design.md, "Gate result"](https://github.com/mandra-thomas/text-wm/blob/research/D-exposure/notes/research/D_exposure_design.md) (branch `research/D-exposure`)
- E: [E_results.md](https://github.com/mandra-thomas/text-wm/blob/research/E-mechanism/notes/research/E_results.md) (branch `research/E-mechanism`)

## 0. The phenomenon and the measure

A language model used as a world model reads an agent's history and task and predicts the environment's next
observation. The test items are actions whose failure the visible history already settles. The *goal effect* of an
item is the change in the model's log-odds that the action succeeds when only the task line changes, from the real
task (naming the action's object) to a task naming another object in the room:

$$\Delta_i = L_i(\text{real task}) - L_i(\text{swapped task}).$$

A correct world model has $\Delta_i = 0$. Effects are reported in nats, and as the standardized effect

$$d_z = \bar\Delta / \operatorname{sd}(\Delta_i),$$

which does not change when all scores are rescaled. Nats are not comparable across models or prompt formats (the
Qwen3 audit, item 13 below).

## 1. Findings and how strong each is

"Strength" means: **confirmatory** (preregistered test, supported), **frozen exploratory** (procedure frozen before
scoring, read by fixed rules), **descriptive** (reported without a test), or **superseded**.

### Existence and size (ALFWorld)

1. **The effect exists in ALFWorld in every competent model scored.**
   - Confirmatory for two models: Qwen3-8B 6.12 nats (5.48 to 6.75) and Llama-3.1-8B-Instruct 1.65 nats (1.51 to
     1.78), both "supported (strong)", 4,666 items from 125 games ([README](https://github.com/mandra-thomas/text-wm/blob/main/README.md),
     [rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/rq2_results.md)).
   - Present in all eight competent models of the first families wave (four developers, 3B to 32B;
     [cross_model_summary.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/cross_model_summary.md) §1).
   - Present in all six newer models of wave B, including a base model (item share toward Yes 0.65 to 0.90, all
     supported; [families_waveb_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/families_waveb_results.md) §3).
   - *Strength: confirmatory, then replicated across 14 competent models, all in ALFWorld and in instruction-style
     prompts.*
2. **On settled failures the lift is illegitimate; whether it is specific to failures is not established.** Under the
   real task, discrimination between working and failing actions falls: AUC 0.93 to 0.91 (Qwen), 0.87 to 0.77
   (Llama). But the 292 working actions it is measured on mostly do not act on the goal object. On the 37 working
   actions built like the failures (post hoc), the goal effect is as large as on failures: 10.3 nats for Qwen and
   1.5 for Llama ([exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/exploratory_results.md)
   §1, revised 2026-11-25). So the evidence shows the goal lifts goal-object actions whatever their outcome, which
   is wrong wherever the history settles failure. It does not show that the goal lifts failures more than matched
   working actions. A designed test with matched replay twins is proposed in
   [xenv_harmonized_design.md](https://github.com/mandra-thomas/text-wm/blob/research/generalization/notes/research/xenv_harmonized_design.md).
   *Strength: the AUC drop is descriptive (two models); failure-specificity is open (corrected 2026-12-05 after
   review; the first version of this note overstated it).*
3. **Practical size depends on calibration.** The share of failures whose answer flips from No to Yes is 0.2% (Qwen3-8B),
   16.5% (Llama-3.1-8B), 24.2% (Llama-3.2-3B) and 37.5% (Mistral-7B)
   ([cross_model_summary.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/cross_model_summary.md) §1).
   *Strength: descriptive.*

### What the effect responds to

4. **Meaning, not only the name.** With the object described but not named, 61% of Qwen's effect (54% to 68%) and 92%
   of Llama's (83% to 103%) remains ([README](https://github.com/mandra-thomas/text-wm/blob/main/README.md),
   exploratory). *Strength: frozen exploratory, two models.*
5. **Claims in the prompt are read as evidence.** Denials lower predicted success and assertions raise it. Location
   is used for take actions ("at the receptacle" +68 points for Qwen, +49 for Llama)
   ([exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/exploratory_results.md) §3).
   No single proposed account (task as evidence, salience, wishful prediction, policy blending, lexical artefacts)
   fits all contrasts in any of three models
   ([mechanism2_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/mechanism2_results.md)), nor in
   lexsem's 30 gated cells ([lexsem_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/lexsem_results.md)).
   *Strength: frozen exploratory; the effect is a mixture, and no mechanism is identified.*
6. **An equally informative non-goal cue is not distinguishable from the goal.** In the controlled Bayesian house,
   goal minus house tag is not detected in either model. A key task raises predicted success even when the prompt says
   the task line was drawn at random: +1.41 nats (Qwen), +0.42 (Llama)
   ([bayesenv_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/bayesenv_results.md) §5).
   *Strength: frozen confirmatory family in a synthetic environment, two models.*
7. **Stating who chose the action, or a universal existence claim that does not name the object, removes little.**
   The provenance statements are not readable (comprehension gate failed). The universal existence claim removes about
   a third of Llama's effect or less; naming the object's existence removes all of it
   ([bridge_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/bridge_results.md)).
   *Strength: frozen exploratory.*
8. **New (E): in Qwen3-8B the goal acts at the outcome, not through the stated state.**
   - After the model itself states the correct deciding fact, 91% of the goal effect remains (application share 0.912,
     0.829 to 1.010, "kept").
   - About 2% of the effect runs through the stated fact (mediated share 0.023, "little").
   - The push after the stated "No" is no larger than coherent, goal-independent doubt about that fact would give
     (excess share −0.226, "undecided below/within the doubt model"; "within" on the known subset).
   - The formal joint account is "undecided", because the retrieval shift (0.218 nats) straddles the 0.25-nat boundary.
   - Llama-3.1-8B-Instruct fails the gates (it barely uses its own stated fact), so nothing of this kind is read for it.
   - ([E_results.md](https://github.com/mandra-thomas/text-wm/blob/research/E-mechanism/notes/research/E_results.md))
   - *Strength: frozen exploratory, one model.*
9. **Interpretability pilot (Qwen3-8B).** The task's difference reaches the answer position at about layer 24, and
   removing one direction at layers 24–28 removes most of the effect. The audit classifies this as "replication
   achieved, causal localization partial, computational mechanism not achieved"
   ([interp_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/interp_results.md)).
   *Strength: calibration pilot, no hypothesis verdict.*

### Where it comes from

10. **Base models already have it.**
    - Qwen3-8B-Base: standardized 0.47 (first token) and 0.67 (full score).
    - Qwen3-8B (post-trained): +0.82 and +0.65 higher
      ([posttraining_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/posttraining_results.md)).
    - Qwen3.5-9B: instruct and base have matching item shares, equivalent within ±0.05 (wave B).
    - The Llama base failed competence in the instruction format, so the Llama stage question was not answerable
      there.
    - *Strength: frozen exploratory, one lineage per comparison; the two measures (standardized size, item share)
      differ.*
11. **New (C): in raw transcripts without instructions, the sign depends on the lineage.**
    - OLMo 2 7B: negative at every stage (full-score $d_z$ −0.26 at base to −0.58 at DPO and Instruct). Read "lower"
      at SFT → DPO and base → Instruct.
    - Llama-3.1-8B: base about zero. Tülu DPO and RL above zero (+0.19, +0.26); base → RL "scale-dependent".
    - The first-token and continuation readouts disagree in sign for the Llama lineage.
    - OLMo 2 1B is not interpretable.
    - The gate was changed (C-D2) after every checkpoint failed the frozen gate on the degenerate first-token readout.
    - ([C_results.md](https://github.com/mandra-thomas/text-wm/blob/research/C-ladder/notes/research/C_results.md))
    - *Strength: frozen exploratory under a post-gate deviation; one released run per stage; transcript format only.*
12. **New (A): fine-tuning on ALFWorld trajectories raises the effect about threefold, whoever generated the data.**
    - Llama-3.1-8B LoRA: every arm has $d_z$ of about 1.0, against 0.35 for the untrained backbone. This includes the
      arm whose task lines were drawn at random from other trajectories, whose legitimate goal use is about zero.
    - Privileged minus same-information: −0.04 (−0.33 to 0.25), "not determined"; every other contrast is also "not
      determined".
    - Legitimate goal use differs strongly by data source: privileged minus same-information +3.38 nats, "greater,
      material".
    - ([A_results.md](https://github.com/mandra-thomas/text-wm/blob/research/A-natural/notes/research/A_results.md))
    - *Strength: frozen exploratory; one backbone, one learning rate (at the edge of its grid), 3–5 seeds per arm. Two
      more randomized-goal seeds were added after the reading (D-A12, post hoc).*

### Measurement

13. **About half of Qwen3's nats is prompt format.** Without the empty think block the effect is 3.31 nats instead of
    6.12, with the standardized effect unchanged (1.02 against 1.05). Whether Qwen's step-0 concentration comes from
    the block is not settled (qualified 2026-11-25): the no-block render is off the usual answer path, and plain text
    was checked at step 0 on 22 items only. On the yes/no readout, models without a think block (Gemma-2-9B,
    Mistral-7B, Llama-3.1-8B) also show larger effects at step 0
    ([qwen_effect_audit_pipeline.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/qwen_effect_audit_pipeline.md),
    [README](https://github.com/mandra-thomas/text-wm/blob/main/README.md)). *Strength: audit, no pipeline fault
    found.*
14. **Reasoning (thinking mode): not determined.** It does not reduce the effect in nats (4.01 after reasoning). On
    the standardized scale it is 0.25 against about 1.05
    ([exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/exploratory_results.md) §2,
    revised 2026-11-25). *Strength: descriptive, scale-dependent.*

### Other environments

15. **TextCraft.**
    - Round 1: Qwen3-8B +0.94 confirmed; Llama −0.19 with weak competence, so not a replication across both models.
    - Round 2 (five models, clean prompt): a within-item *penalty* for crafting the named goal was confirmed below zero
      in all three discriminating models; the intermediate lift was model-specific.
    - **Round 3 (final, 2026-11-27) did not replicate the penalty in contemporary models.** One model shows it, one
      shows none beyond its margin, one is inconclusive, and both competent larger models show the opposite sign
      ([textcraft_r3_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/textcraft_r3_results.md) §7).
    - *Strength: confirmatory per round; the cross-round picture is not a stable direction. The quantity also differs
      from ALFWorld's: ingredient crafts and goal crafts, not determined failures of the named object
      ([textcraft_vs_alfworld.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/textcraft_vs_alfworld.md)).*
16. **τ-bench retail.**
    - Qwen3-8B +3.98 nats, Llama-3.1-8B +0.47: "ALFWorld direction in both models, size met by one; not a
      replication" ([tau_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/tau_results.md)).
    - Qwen's shift is larger on the working call on the same order than on the failing one, so it is a general
      task-consistency shift, not failure-specific.
    - Llama-3.2-3B +0.99, where the working call also moves slightly more; Mistral not interpretable
      ([tau_families_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/tau_families_results.md)).
    - Stating the backend's rule removes none of Qwen's effect, "relevance-like"; Llama is inconclusive (gate)
      ([tau_auth_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/tau_auth_results.md)).
    - *Strength: confirmatory direction, but the τ-bench quantity is a task-consistency shift; ALFWorld's
      failure-specificity is itself not established (item 2).*

### Consequences for agents

17. **Injected errors (RQ3).** H3 (false successes cost more when kept in history) is not supported: interaction +0.94
    steps (−0.20 to 2.14). Success rates are similar under false successes and false failures (59.0% against 56.0%
    with predictions dropped). Keeping any predictions in history costs much more (perfect foresight 58.2% dropped
    against 32.8% kept) ([rq3_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/rq3_results.md)).
    The interim look's significance did not hold. *Strength: confirmatory null for the preregistered interaction.*
18. **Fixed menus (Stage 1a).** Four of five verifier models can be pushed into choosing failing actions, Qwen3-8B by
    +19.5 points. Part of Qwen's harm is that any concrete task makes it reject working first moves. The harm's size
    (3–6 points under natural changes) and its attribution to naming the object depend on a fallback menu full of
    failing goal-object actions, which a real agent does not propose
    ([decisionsim_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/decisionsim_results.md),
    [cross_model_summary.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/cross_model_summary.md) §2).
    *Strength: frozen; constructed menus.*
19. **The agent's own candidates (Stage 1b, Option C, D).** A greedy Qwen3-8B ReAct agent rarely puts a vulnerable
    action in front of a verifier.
    - Exposure: 4.3% of states with the admissible list, 4.5% without it (D; below D's 10% gate, so its selection
      question was not run). Never at step 0.
    - Verifier success effects: no reliable difference (Stage 1b; Option C −1.2 points, −3.0 to 0.0).
    - Under forced choice on encounter states the bias does reach rankings: +23.6 points (Llama), +11.8 (Mistral)
      ([decisionsim_agent_exposure.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/decisionsim_agent_exposure.md)).
    - Qwen's harm comes from any-task abstention, not from naming the object.
    - ([decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/decisionsim_agent_results.md),
      [optionc_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/optionc_results.md),
      [D gate result](https://github.com/mandra-thomas/text-wm/blob/research/D-exposure/notes/research/D_exposure_design.md))
    - *Strength: frozen; one agent, greedy decoding, one-step verification.*
20. **A natural world model in the loop makes mostly false-success errors.** With Qwen3-8B as both agent and natural
    next-observation model (50 games), 84.3% of true failures were predicted as successes with predictions discarded,
    and 68.0% with them retained; false failures were 0.4%
    ([realwm_50_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/realwm_50_results.md)).
    *Strength: exploratory; not separated by goal condition.*

## 2. What the post-course work changes

- **Origin.** Before December the working account was that post-training amplifies a pretrained tendency (Qwen). A
  and C add that:
  - ordinary fine-tuning on transcripts of this environment raises it about threefold for Llama-3.1-8B, even when the
    goal is uninformative in the training data;
  - in a transcript format without instructions, OLMo 2 7B shows the opposite sign and post-training strengthens it.
  So "the goal raises predicted success" is not a fixed property of language models. Its sign and size depend on the
  lineage, the format and the training data's format, in ways not yet separated.
- **Mechanism.** E is the first study that locates where the goal enters a single response. In Qwen3-8B it is at the
  outcome step, at a size compatible with coherent doubt about the stated fact.
- **Agents.** D extends the low-exposure result to the setting without the admissible-action list.

## 3. Open questions (what the evidence does not yet support)

- **Generality beyond ALFWorld is weakly established.**
  - The ALFWorld result rests on many models but one environment and instruction-style formats.
  - TextCraft's measured quantity differs (crafting penalties and lifts), and its direction did not hold across
    rounds.
  - τ-bench's effect is a general task-consistency shift rather than a failure-specific one.
  - In ALFWorld transcripts without instructions the sign differs by lineage (C).
  - A harmonized test would need the same estimand (settled failures of the named object, real against swapped task,
    standardized) in several environments.
- **Agent consequences have been tested only in narrow regimes.**
  - One greedy ReAct agent.
  - One-step verification with a selection rule that pre-empts most biased acceptances.
  - Injected rather than natural errors (RQ3).
  - Exposure of about 4%.
  - Planners that roll a world model forward over several steps, sample broad candidate sets, or learn from
    model-generated experience have not been tested.
  - The natural-model run (item 20) shows that false successes dominate a natural model's errors, but it does not
    separate their goal-dependent part.
- **Training origin rests on single lineages and one backbone.**
  - C has one released run per stage and two usable lineages.
  - A has one backbone and one learning rate.
  - What in fine-tuning raises the effect is not distinguished (format competence, the task line's presence, the
    scripted policies' shared features).
- **Mechanism.** No internal mechanism is identified. E's reading is behavioural and holds for one model.

## 4. Compute record

- GPU-hours on ICE from `sacct` (all jobs of this account, 2026-09-22 to 2026-12-05 evening): about 412 GPU-hours
  before the course submission and about 46 after it (A 30.6, C 5.3, D 4.1, E 4.1, B 2.2 at that time).
- Two further randomized-goal runs and B's remaining grid jobs were queued.
