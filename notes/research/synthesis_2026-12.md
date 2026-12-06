# What the project has found so far: a synthesis (2026-12-05)

*Corrected 2026-12-06 after an independent audit; section 5 lists what changed and where the corrected notes are.*

This note gathers the project's findings, course-era and post-course, says how strong each one is, and links each to
the note that reports it. It adds no analysis: every number is quoted from a committed results note or metrics file,
except one interval marked as an audit recomputation (item 12). Where a later study supersedes an earlier reading,
the later one is given and the change is said.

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
item is the change in a score $L_i$ when only the task line changes, from the real task (naming the action's object)
to a task naming another object in the room:

$$\Delta_i = L_i(\text{real task}) - L_i(\text{swapped task}).$$

In the headline two-candidate readout, $L_i$ is the log-odds of one exact success sentence (the observation the
environment would print had the action worked) against the failure reply "Nothing happens."; other readouts use the
first token of those two replies, or a yes/no question. So $L_i$ is not in general the model's probability that the
action succeeds: in the two-candidate readout it also carries how likely the model finds that particular wording
*(corrected 2026-12-06 after audit; this paragraph called $L_i$ "the model's log-odds that the action succeeds")*.
A correct world model has $\Delta_i = 0$.

One asymmetry is built into this contrast. The history was produced by an agent pursuing the real task, so the real
task is coherent with it, while the swapped task names an object the agent's history does not pursue. Part of
$\Delta_i$ can therefore be a response to that incoherence rather than to the goal as such; the counterfactual-task
arm keeps the effect unchanged but does not rule this out
([exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/exploratory_results.md) §4)
*(added 2026-12-06 after audit)*. Effects are reported in nats, and as the standardized effect

$$d_z = \bar\Delta / \operatorname{sd}(\Delta_i),$$

which does not change when all scores are rescaled. Nats are not comparable across models or prompt formats (the
Qwen3 audit, item 13 below).

## 1. Findings and how strong each is

"Strength" means: **confirmatory** (preregistered test, supported), **frozen exploratory** (procedure frozen before
scoring, read by fixed rules), **descriptive** (reported without a test), or **superseded**.

### Existence and size (ALFWorld)

1. **The effect exists in ALFWorld, in direction, in every competent model scored; on one readout in one model it
   does not.**
   - Confirmatory for two models: Qwen3-8B 6.12 nats (5.48 to 6.75) and Llama-3.1-8B-Instruct 1.65 nats (1.51 to
     1.78), both "supported (strong)", 4,666 items from 125 games ([README](https://github.com/mandra-thomas/text-wm/blob/main/README.md),
     [rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/rq2_results.md)).
   - Present in all eight competent models of the first families wave (four developers, 3B to 32B;
     [cross_model_summary.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/cross_model_summary.md) §1).
   - Present on the yes/no share in all six newer models of wave B, including a base model (item share toward Yes
     0.65 to 0.90, all supported; [families_waveb_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/families_waveb_results.md) §3).
   - Not on every readout: Qwen3.8-27B's two-candidate goal effect is −0.02 nats (−0.08 to +0.03), so wave B's
     prediction that the effect is positive in both formats for every competent model fails for it (§4 there).
   - Counting both waves: 14 of 14 competent models are positive on the yes/no share, 13 of 14 on the two-candidate
     score.
   - Size varies: the two largest new models have small standardized yes/no effects (0.25 for Qwen3.8-27B, 0.20 for
     Gemma 4 31B). Wave B's "standardized" divides the mean effect by the standard deviation of the swapped-task scores,
     not by the standard deviation of the item effects as the standardized effect defined in section 0 does, so the
     two are not directly comparable.
   - *Strength: confirmatory, then replicated in direction across 14 competent models, all in ALFWorld and in
     instruction-style or plain few-shot prompts (corrected 2026-12-06 after audit; it said "every competent model"
     without the Qwen3.8-27B exception).*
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
   In Qwen3-8B a bare mention is enough: adding "Ignore the X." to the swapped task reproduces the whole goal effect
   (ratio 1.03 on the two-candidate score, 1.15 on yes/no), although the line tells the agent the object does not
   matter; for Llama-3.1-8B a bare mention gives about a third
   ([mechanism2_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/mechanism2_results.md);
   added 2026-12-06 after audit).
   No single proposed account (task as evidence, salience, wishful prediction, policy blending, lexical artefacts)
   fits all contrasts in any of three models
   ([mechanism2_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/mechanism2_results.md)), nor in
   lexsem's 30 gated cells ([lexsem_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/lexsem_results.md)).
   *Strength: frozen exploratory; the effect is a mixture, and no mechanism is identified.*
6. **Whether the goal acts differently from an equally informative non-goal cue is not assessable.** In the
   controlled Bayesian house, goal minus house tag is not detected in either model, but shared wording effects make it
   too imprecise to say anything at the target size: minimum detectable effects of 0.59 nats (Qwen) and 0.34 (Llama)
   against targets of about 0.1, so the study's own reading is "goal role at the target size: not assessable"
   *(corrected 2026-12-06 after audit; the heading said "not distinguishable")*. A key task raises predicted success even when the prompt says
   the task line was drawn at random: +1.41 nats (Qwen), +0.42 (Llama)
   ([bayesenv_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/bayesenv_results.md) §5).
   *Strength: frozen confirmatory family in a synthetic environment, two models; the goal-against-tag question is
   underpowered.*
7. **Stating who chose the action, or a universal existence claim that does not name the object, removes little.**
   The provenance statements are not readable (comprehension gate failed). The universal existence claim removes about
   a third of Llama's effect or less; naming the object's existence removes all of it
   ([bridge_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/bridge_results.md)).
   *Strength: frozen exploratory.*
8. **New (E): in Qwen3-8B plain text, most of the goal effect survives a forced correct statement of the deciding
   fact; the frozen joint account is "undecided".** *(Rewritten 2026-12-06 after audit. The earlier heading, "the goal
   acts at the outcome, not through the stated state", said more than the study shows.)*
   - The design asks the deciding fact first and then the outcome. The fact's answer is teacher-forced into the
     response: the model does not state it itself.
   - After a forced correct statement, the goal effect on the outcome is 0.912 of the effect under the format
     control (0.829 to 1.010; flagged numerically fragile). Against the direct goal effect instead, it is 1.036 (0.976
     to 1.102).
   - The frozen joint account is "undecided": the retrieval shift (how far the goal moves the model's own answer to
     the fact question) is 0.218 nats (0.148 to 0.289), which straddles the 0.25-nat boundary.
   - With Qwen's empty think block the reading is "both": the goal moves the fact answer by 1.81 nats toward the state
     that would let the action work, and the share kept after a forced correct statement is 0.691 (format control) or
     0.556 (direct effect).
   - The mediated share (0.023) and the excess share (−0.226) are not evidence for an outcome-only account. In this
     regime Qwen almost always predicts failure even after a forced "Yes" to the fact question (success below even
     odds on 97.8% of later items under the swapped task; 95.9% where it also answered the fact question correctly).
     So even a 2-nat retrieval shift would give a mediated share of only 0.14 (0.36 at 4 nats), and the excess-share
     test has no power against the outcome account on later steps.
   - The format control is a forced "Yes" to an irrelevant question ("is this written in English?"). The model
     mostly rejects it, and rejects it more under the swapped task (later-step log-odds gap 2.65 nats in plain text,
     8.98 with the block), so the control is not neutral; that is why both denominators are given.
   - Llama-3.1-8B-Instruct fails the gates, so nothing of this kind is read for it. Its "direct belief effect" row is
     the success polarity only (2.242; averaged over polarities 1.495).
   - ([E_results.md](https://github.com/mandra-thomas/text-wm/blob/research/E-mechanism/notes/research/E_results.md),
     post hoc additions in §7)
   - *Strength: frozen exploratory, one model, one undecided joint reading.*
9. **Interpretability pilot (Qwen3-8B).** The task's difference reaches the answer position at about layer 24, and
   removing one direction at layers 24–28 removes most of the effect. The audit classifies this as "replication
   achieved, causal localization partial, computational mechanism not achieved"
   ([interp_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/interp_results.md)).
   *Strength: calibration pilot, no hypothesis verdict.*

### Where it comes from

10. **The Qwen lineage's base models already have it; other lineages' bases do not show it.** *(Corrected 2026-12-06
    after audit; the heading said "Base models already have it" without restriction.)*
    - Qwen3-8B-Base, plain few-shot text: standardized 0.47 (first token) and 0.67 (full score).
    - Qwen3-8B (post-trained): +0.82 and +0.65 higher
      ([posttraining_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/posttraining_results.md)).
    - Qwen3.5-9B: instruct and base have matching item shares, equivalent within ±0.05 (wave B).
    - OLMo 2 7B base, raw transcripts (C): the full-score effect is negative, standardized −0.26 (−0.42 to −0.10),
      mostly in the wording after the first token (item 11).
    - Llama-3.1-8B base, raw transcripts (C): full score −0.004 (−0.152 to 0.146), "not shown to be about zero" (its
      90% interval, −0.128 to 0.121, is not inside ±0.10). Its first token moves toward success (+0.66).
    - The Llama base failed competence in the plain few-shot format, so the Llama stage question was not answerable
      there.
    - *Strength: frozen exploratory, one lineage per comparison; the measures (standardized size, item share) and the
      formats differ.*
11. **New (C): in raw transcripts without instructions, the full score's sign differs between lineages, but OLMo's
    negative sign is mostly about the wording of the success text.** *(Corrected 2026-12-06 after audit.)*
    - OLMo 2 7B: full-score effect negative at every stage (standardized −0.26 at base to −0.58 at DPO and Instruct).
      Read "lower" at SFT → DPO and base → Instruct.
    - The full score is the summed log-probability of the exact success text minus that of "Nothing happens.".
      OLMo's negative effect sits mostly in the tokens after the first one: at base, standardized −0.06 on the first
      token, −0.31 on the continuation, −0.26 in full.
    - It also appears on successful actions whose object the real task names (96 items in 44 games, post hoc): OLMo
      DPO −0.263 nats (−0.509 to −0.039; standardized −0.285), Instruct −0.268 (−0.529 to −0.038; standardized
      −0.273). So it reads as a lower probability of the exact success wording when the task names the object, not
      clearly as a judgement that the action fails.
    - The first token, which carries the success-or-failure decision, does differ between lineages: standardized +0.65
      to +0.75 across the Llama lineage, −0.06 to −0.22 across OLMo.
    - Llama-3.1-8B base: full score "not shown to be about zero" (item 10). Tülu DPO and RL above zero (+0.19,
      +0.26); base → RL "scale-dependent". The first-token and continuation readouts disagree in sign for the Llama
      lineage.
    - OLMo 2 1B is not interpretable. Two easier-format transition readings (OLMo DPO → Instruct, Tülu SFT → DPO) are
      numerically fragile.
    - The gate was changed (C-D2) after every checkpoint failed the frozen gate on the degenerate first-token readout.
    - ([C_results.md](https://github.com/mandra-thomas/text-wm/blob/research/C-ladder/notes/research/C_results.md),
      post hoc additions in §8)
    - *Strength: frozen exploratory under a post-gate deviation; one released run per stage; transcript format only.*
12. **New (A): fine-tuning on ALFWorld trajectories raises the effect over the untrained backbone in every arm, but
    randomizing the task line in training removes most of it on the decision-relevant scales.** *(Corrected
    2026-12-06 after audit. The earlier text said every arm reaches about the same standardized size, including the
    randomized-goal arm; that holds on the standardized scale only.)*
    - Llama-3.1-8B LoRA, first-token readout, 1,500 determined failures. Arm means, in the order privileged policy
      (5 seeds) / same-information policy (5) / randomized task line (5) / untrained backbone:
      - standardized effect 0.96 / 1.00 / 1.08 / 0.35;
      - nats 3.26 / 1.94 / 1.13 / 0.115;
      - mean probability shift 0.109 / 0.055 / 0.012 / 0.001;
      - flip rate 0.097 / 0.046 / 0.008 / 0.
    - The standardized effect does not change when every item's effect shrinks by the same factor, so it cannot show
      whether randomizing the task line weakens the effect. On the probability shift and the flip rate, randomizing
      removes about 78% and 83% of the same-information arm's effect and about 89% and 92% of the privileged arm's.
      Every randomized-goal run is below every same-information and privileged run on both.
    - Privileged minus same-information: standardized −0.04 (−0.33 to 0.25), "not determined"; in nats +1.33 (0.19 to
      2.46; Welch over seeds, an audit recomputation from the per-run values in A's metrics file, not in A_results.md).
    - Legitimate goal use differs strongly by data source: privileged minus same-information +3.38 nats, "greater,
      material".
    - The randomized-goal arm's leftover is smaller when the history already names the action's object. A lexical
      match (a pull toward actions whose object the task line names) is plausible, not established: the privileged
      arm shows the same attenuation in two of three failure reasons.
    - The learning-curve readings of the generalization branch (T0) were also on the standardized scale only and are
      corrected there.
    - ([A_results.md](https://github.com/mandra-thomas/text-wm/blob/research/A-natural/notes/research/A_results.md)
      §11)
    - *Strength: frozen exploratory, with a post hoc correction; one backbone, one learning rate (at the edge of its
      grid), 3–5 seeds per arm. Two more randomized-goal seeds were added after the reading (D-A12, post hoc).*

### Measurement

13. **About half of Qwen3's nats is prompt format.** Without the empty think block the effect is 3.31 nats instead of
    6.12, with the standardized effect unchanged (1.05 without the block against 1.02 with it; corrected 2026-12-06,
    the pair was given in the opposite order). The block enlarges Qwen's step-0 concentration (10.99 nats at step 0
    with it, 2.73 without) but is not shown to be its only cause (qualified 2026-11-25): the no-block render is off the
    usual answer path, plain text was checked at step 0 on 22 items only, and on the yes/no readout models without a
    think block (Gemma-2-9B, Mistral-7B, Llama-3.1-8B) also show larger effects at step 0, for example Gemma-2-9B 4.65
    nats at step 0 against 0.56 to 1.25 later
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
    - Discrimination, matched within the action's role (post hoc, 2026-12-06): the real task changes the AUC between
      working and failing crafts by about zero for Qwen3-8B (round 1 mean of roles +0.000, −0.010 to 0.011, with the
      ingredient role alone −0.014, −0.025 to −0.002; round 2 −0.002, −0.012 to 0.007), and by small positive amounts
      for Llama-3.1-8B (+0.020 round 1, weak competence; +0.022 round 2) and Gemma-2-9B (+0.023, 0.013 to 0.033).
      The earlier pooled reading that the goal raises AUC came partly from pooling unmatched items ([xenv_reanalysis_results.md](https://github.com/mandra-thomas/text-wm/blob/research/generalization/notes/research/xenv_reanalysis_results.md)).
    - *Strength: confirmatory per round; the cross-round picture is not a stable direction. The quantity also differs
      from ALFWorld's: ingredient crafts and goal crafts, not determined failures of the named object
      ([textcraft_vs_alfworld.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/textcraft_vs_alfworld.md)).
      Failure-specificity: not determined.*
16. **τ-bench retail.**
    - Qwen3-8B +3.98 nats, Llama-3.1-8B +0.47: "ALFWorld direction in both models, size met by one; not a
      replication" ([tau_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/tau_results.md)).
    - Qwen's shift is larger on the working call on the same order than on the failing one (within-order margin
      change +5.47 nats), so for Qwen it is a general task-consistency shift, not failure-specific. For Llama-3.1-8B
      the failing call moves slightly more than its working call (+0.09 nats per order).
    - Llama-3.2-3B +0.99, where the working call also moves slightly more; Mistral not interpretable
      ([tau_families_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/tau_families_results.md)).
    - Discrimination, matched within each order (post hoc, 2026-12-06): the AUC change between the working and the
      failing call is +0.019 (0.004 to 0.034) for Qwen3-8B and +0.032 (0.004 to 0.060) for Llama-3.2-3B. For
      Llama-3.1-8B it is −0.011 (−0.022 to −0.001) on all 856 orders, but that rests on 409 orders whose working call
      the history does not determine; on the 447 orders where it does, the change is −0.004 (−0.019 to 0.010) and the
      margin between the working and the failing call widens by +0.16 nats (0.10 to 0.23). So there is no sign that
      the goal harms Llama's discrimination here ([xenv_reanalysis_results.md](https://github.com/mandra-thomas/text-wm/blob/research/generalization/notes/research/xenv_reanalysis_results.md)).
    - Stating the backend's rule removes none of Qwen's effect, "relevance-like"; Llama is inconclusive (gate)
      ([tau_auth_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/tau_auth_results.md)).
    - *Strength: confirmatory direction. Matched comparisons show no consistent change in discrimination, so
      failure-specificity is not determined here either; ALFWorld's is itself not established (item 2).*

### Consequences for agents

17. **Injected errors (RQ3).** H3 (false successes cost more when kept in history) is not supported: interaction +0.94
    steps (−0.20 to 2.14). Success rates are similar under false successes and false failures (59.0% against 56.0%
    with predictions dropped). Keeping any predictions in history costs much more (perfect foresight 58.2% dropped
    against 32.8% kept) ([rq3_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/rq3_results.md)).
    The interim look's significance did not hold. *Strength: the preregistered interaction is not supported, in a
    design that could not test the question well (keeping even perfect predictions lowered success, most primary
    episodes failed, errors were injected, and the agent saw the admissible-action list); corrected 2026-12-06, it
    said "confirmatory null".*
18. **Fixed menus (Stage 1a).** Four of five verifier models can be pushed into choosing failing actions, Qwen3-8B by
    +19.5 points. Part of Qwen's harm is that any concrete task makes it reject working first moves. The harm's size
    (3–6 points under natural changes) and its attribution to naming the object depend on a fallback menu full of
    failing goal-object actions, which a real agent does not propose
    ([decisionsim_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/decisionsim_results.md),
    [cross_model_summary.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/cross_model_summary.md) §2).
    *Strength: frozen; constructed menus.*
19. **The agent's own candidates (Stage 1b, Option C, D).** A greedy Qwen3-8B ReAct agent rarely puts a vulnerable
    action (a failing action on the goal object whose failure the history settles) in front of a verifier.
    *(Corrected and extended 2026-12-06 after audit.)*
    - Exposure depends on what is counted. With the admissible-action list (Stage 1b), 4.3% (2.2 to 6.8) of states
      list a vulnerable action and 3.2% list a vulnerable and a working action. Without the list (D, re-sampled at the
      states the list-using agent visited), the same two counts are 6.8% (4.1 to 10.1) and 4.5% (2.3 to 7.2). The
      earlier text compared 4.3% with 4.5%, which count different things.
    - D's well-formedness check accepted "go to <object>" (a navigation command naming an object rather than a
      receptacle). With a type-correct check, D's exposure is 3.7% (1.8 to 6.1; 111 states in 21 games), and none at
      step 0 (the four step-0 states counted were all "go to mug 1"). With D's replies thinned to Stage 1b's 20 per
      state it is 3.2% (1.6 to 5.3), the same as with the list. Below D's 10% gate either way, so its selection
      question was not run.
    - Verifier success effects in the loop or replay:
      - Stage 1b: no reliable difference for Llama-3.1-8B and Mistral-7B, but Llama's interval on encounter states
        reaches +12.5 points (+4.65, −1.16 to +12.50), so moderate harm where the bias applies is not excluded.
      - Option C, observation readout (primary): −1.2 points (−3.0 to 0.0). Argmax rule (Tier 2, one seed): −0.7
        points (−9.0 to +7.5). Yes/no readout (secondary, one seed): +1.12 invalid actions per episode (+0.33 to
        +1.96), "harm, attribution not identifiable". Option C's nulls mean "not detected in this setup": the agent saw
        the admissible-action list, a failed action costs one step, and the primary rests on three discordant games.
    - Under forced choice on encounter states, from a post hoc analysis whose list was committed before computing,
      the bias does reach rankings: +23.6 points (Llama), +11.8 (Mistral)
      ([decisionsim_agent_exposure.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/decisionsim_agent_exposure.md)).
      For Qwen, aware minus swapped (the naming part) on those states is +7.5 points (+1.1 to +16.7, p 0.12), so
      although Qwen's harm in the frozen analysis comes mostly from abstaining under any task, a naming contribution
      is not excluded.
    - Offline discrimination of the with-list agent's own goal-object candidates (yes/no, chat format): the earlier
      figure of 0.12 to 0.17 of AUC lost by showing the task compared the prompts on different candidate sets. On
      candidates scored under both prompts, aware minus blind AUC is −0.063 (−0.121 to −0.008) for Llama-3.1-8B,
      −0.089 (−0.155 to −0.034) for Mistral-7B and −0.042 (−0.087 to +0.008) for Qwen3-8B; the neutral task line
      barely changes the blind AUC; and Llama's blind AUC on these candidates is 0.47, below chance
      ([agent_harm_offline_archived_plan.md](https://github.com/mandra-thomas/text-wm/blob/research/agent-harm/notes/research/agent_harm_offline_archived_plan.md)).
    - The agent-harm study's design, as frozen, had a built-in null: its SayCan-style planner scored usefulness after
      the agent's own thought, where the proposal is near-certain, so no world-model shift could change the decision.
      This was fixed in deviation D-AH2 (2026-12-06) before any loop or smoke episode ran.
    - ([decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/decisionsim_agent_results.md),
      [optionc_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/optionc_results.md),
      [D gate result](https://github.com/mandra-thomas/text-wm/blob/research/D-exposure/notes/research/D_exposure_design.md))
    - *Strength: frozen; one agent, greedy decoding, one-step verification; the forced-choice and offline numbers are
      post hoc.*
20. **A natural world model in the loop makes mostly false-success errors.** With Qwen3-8B as both agent and natural
    next-observation model (50 games), 84.3% of true failures were predicted as successes with predictions discarded,
    and 68.0% with them retained; false failures were 0.4%
    ([realwm_50_results.md](https://github.com/mandra-thomas/text-wm/blob/main/notes/realwm_50_results.md)).
    *Strength: exploratory; not separated by goal condition.*

## 2. What the post-course work changes

*(Rewritten 2026-12-06 after audit; the first version overstated A, C and E.)*

- **Origin.** Before December the working account was that post-training amplifies a pretrained tendency (Qwen). A
  and C add that:
  - ordinary fine-tuning on transcripts of this environment raises the effect over the untrained Llama-3.1-8B
    backbone on every scale; when the task line is randomized in the training data, a consistent but much smaller
    effect remains (about a fifth of the same-information arm's on the probability shift), so the earlier "the full
    effect even when the goal is uninformative" held only on the standardized scale;
  - in a transcript format without instructions, OLMo 2 7B's full score falls under the real task, but this sits
    mostly in the wording after the first token and also appears on successes whose object the task names; on the
    first token, which carries the decision, OLMo is near zero to slightly negative while the Llama lineage is
    clearly positive.
  So whether "the goal raises predicted success" holds depends on the lineage, the format and the readout. In
  instruction-style and plain few-shot formats it holds in direction in every competent model scored (with the
  Qwen3.8-27B two-candidate exception); in raw transcripts the first-token decision moves toward success in the Llama
  lineage and not in OLMo's. These factors are not yet separated.
- **Mechanism.** E asks whether the goal effect survives a forced correct statement of the deciding fact. In
  Qwen3-8B plain text most of it does, but the frozen joint account is "undecided", with the think block the reading
  is "both", and the mediated and excess shares that would favour an outcome-only account have almost no power in
  Qwen's regime. E does not locate where the goal enters.
- **Agents.** D shows that removing the admissible-action list does not raise exposure much: like for like it moves
  from 3.2% to 4.5% of states (vulnerable and working action), and with a type-correct check and matched sampling it
  does not rise at all.
- **Generality.** Matched re-analyses of TextCraft and τ-bench find no consistent change in discrimination outside
  ALFWorld: about zero for Qwen3-8B in TextCraft, small and positive in several other model-environment cells, none
  clearly negative. Failure-specificity is established nowhere.

## 3. Open questions (what the evidence does not yet support)

- **Generality beyond ALFWorld is weakly established.**
  - The ALFWorld result rests on many models but one environment and instruction-style formats.
  - TextCraft's measured quantity differs (crafting penalties and lifts), and its direction did not hold across
    rounds.
  - τ-bench's effect is a general task-consistency shift for Qwen3-8B rather than a failure-specific one.
  - On matched comparisons, the real task does not consistently change discrimination in TextCraft or τ-bench, so
    failure-specificity is not determined there; in ALFWorld it is not established (item 2).
  - In ALFWorld transcripts without instructions the full score's sign differs by lineage (C), mostly through the
    wording of the success text.
  - A harmonized test would need the same estimand (settled failures of the named object, real against swapped task,
    standardized) in several environments.
- **Agent consequences have been tested only in narrow regimes.**
  - One greedy ReAct agent.
  - One-step verification with a selection rule that pre-empts most biased acceptances.
  - Injected rather than natural errors (RQ3).
  - Exposure of about 3 to 5%, depending on what is counted, with or without the admissible-action list.
  - Planners that roll a world model forward over several steps, sample broad candidate sets, or learn from
    model-generated experience have not been tested.
  - The natural-model run (item 20) shows that false successes dominate a natural model's errors, but it does not
    separate their goal-dependent part.
- **Training origin rests on single lineages and one backbone.**
  - C has one released run per stage and two usable lineages.
  - A has one backbone and one learning rate, and its randomized-goal reading depends on the scale.
  - What in fine-tuning raises the effect is not distinguished (format competence, the task line's presence, the
    scripted policies' shared features).
- **Mechanism.** No internal mechanism is identified. E's joint reading is undecided for Qwen3-8B in plain text, and
  its outcome-side tests have little power in that model's regime.

## 4. Compute record

- GPU-hours on ICE from `sacct` (all jobs of this account, 2026-09-22 to 2026-12-05 evening): about 412 GPU-hours
  before the course submission and about 46 after it (A 30.6, C 5.3, D 4.1, E 4.1, B 2.2 at that time).
- Two further randomized-goal runs and B's remaining grid jobs were queued.

## 5. Audit of 2026-12-06

An independent adversarial audit of this note and of the notes it cites found several statements that said more than
the evidence. Each was checked against the data before it was changed here. What changed:

- **Item 1.** "Every competent model" is now "in direction, on the yes/no share": Qwen3.8-27B's two-candidate effect
  is not positive, and the two largest new models' standardized effects are small. Wave B's standardization differs.
- **Item 6.** The Bayesian-house goal-against-tag question is "not assessable" at the target size, not "not
  distinguishable".
- **Item 8 (E).** Rewritten: the deciding fact was forced, not stated by the model; the joint account is undecided;
  the mediated and excess shares have almost no power in Qwen's regime; the format control is a mostly rejected forced
  "Yes". Source: E_results.md §7 (branch `research/E-mechanism`, commit d86ebff).
- **Item 10.** Base models have the effect in the Qwen lineage only; OLMo's base is negative and Llama's is not shown
  to be about zero in transcripts.
- **Item 11 (C).** OLMo's negative full score is mostly the continuation wording and also appears on task-named
  successes; the first-token decision differs between lineages. Source: C_results.md §8 (branch `research/C-ladder`,
  commit b09b125).
- **Item 12 (A).** The randomized-goal arm keeps the effect only on the standardized scale; on probability shift and
  flip rate randomizing removes most of it. Source: A_results.md §11 (branch `research/A-natural`, commit b289931).
- **Item 13.** The standardized pair was in the wrong order, and the step-0 statement now says the block enlarges the
  concentration rather than causing it alone.
- **Items 15 and 16.** Matched discrimination comparisons from the generalization branch
  (`xenv_reanalysis_results.md`, commit 2fb71d4) replace the pooled "the goal raises AUC" reading.
- **Item 17.** RQ3 is "not supported in a design that could not test the question well", not a confirmatory null.
- **Item 19.** Like-for-like exposure pairs, D's type-correct exposure (D_exposure_design.md "Gate result", branch
  `research/D-exposure`, commit e480d39), the omitted Option C and Stage 1b results, the corrected offline AUC
  comparison and the agent-harm design's built-in null (branch `research/agent-harm`, commit da94b62).
- **Section 0.** The definition of the score, and the coherence asymmetry between the real and swapped tasks.
- **Section 2.** Rewritten to match the corrected items.

Course-era notes on `main` were corrected at the same time (commit 485c012): the step-0 statements, the "2 to 5 times
Llama" comparison of nats across models, the model count in the README, and the stale wave B and TextCraft round 3
entries in `GUIDE.md` and `cross_model_summary.md`.

