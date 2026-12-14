# Generalization strategy for the goal effect in LLM world models (long-term plan, 2026-12-08)

**Status.** A strategy document, not a design: it fixes the questions, the criteria and the order of studies, and
each study still needs its own design, review and freeze. It is written for the period after the current cluster
access ends (2026-12-17) and states costs only. It builds on `xenv_harmonized_design.md`, `x1_design.md`,
`x2_design.md`, `x34_design.md` and the frozen predictions `x34_predictions.md` (tag
`research-X34-predictions-frozen-2026-12-08`).

## 1. The phenomenon and the question

A language model used as a **world model** is given an interaction history, a task line and a proposed action, and
predicts whether the action will succeed. The items of interest are **determined failures**: actions whose failure the
visible history already settles. Each is scored under the real task line (**aligned**), a line naming another object
(**swapped**) and a line naming none (**neutral**). Two claims are at stake:

- **C1, shift on failures:** the aligned line raises predicted success on determined failures.
- **C2, discrimination cost:** the rise is larger on failures than on matched working actions (a success twin: the
  same action, made to work by a visible change of state), so the goal makes the model worse at telling them apart.

For one cell of the design (a model, an environment, a representation), the C1 quantity is the mean over failures of
the aligned-minus-swapped difference in the readout's log-odds, $\bar\Delta^{-}$, reported in nats, standardized as

$$d_z^{-} = \frac{\bar\Delta^{-}}{\operatorname{sd}(\Delta^{-}_i)},$$

and on the decision scale as the probability shift and the share of failures whose answer flips. The C2 quantity is
the change in the AUC that separates twins from failures, aligned minus swapped, with the pooled-scale difference of
mean shifts as its second condition (`x1_design.md` §4). The readings ("positive", "about zero", "negative", "not
determined" for C1; "discrimination cost", "no cost at this resolution", "favours successes", "at the AUC ceiling",
"not determined" for C2) are X1's throughout.

**The generalization question** is not "is the effect present?" (it is, in ALFWorld, for every competent model
tested) but "over which models, environments, representations and training histories is it present, and where does
it stop?". A result confined to one or two model families is a legitimate, informative answer: it states boundary
conditions, and it is reported as such, not as a failure to replicate.

## 2. Principles that govern every study below

1. **Selection by rule, never by effect.** Models and environments for a confirmatory test are chosen by rules fixed
   before data (one instruction model per developer, a size rule, an environment's structural difference from the
   others), never because an earlier exploratory result showed a large effect there. Gates (competence, validity,
   non-degeneracy, context length) remove models by measured ability to do the task, never by effect size.
2. **Nulls are kept and reported.** Every cell that passes its gates is reported with its reading, including "about
   zero", "negative" and "not determined"; gate failures are reported as such, never as nulls.
3. **Every reading carries a label.** *Confirmatory*: the design, the analysis code and the reading rules were frozen
   at an annotated tag before any score, after an independent review, and the reading is a pre-specified primary or
   secondary test. *Exploratory*: everything else, including studies with a frozen procedure whose readings are not
   tests, post hoc analyses and descriptive strata.
4. **Only agreement across environments is interpretable** as generality; a disagreement is reported as
   "differs between environments" and is attributed to a factor only by a within-environment manipulation of that
   factor (section 5).
5. **The same measurement validation for every new environment or model set**: pinned environment, replay and
   determinism checks, determination proven from the visible text, an engine oracle and a blind second checker,
   tokenization checks, mutation tests, adversarial reviews until a round finds no must-fix issue, a scoring gate, a
   smoke readout committed before the full run, and a results check.

## 3. The design space

A **cell** is a combination of five factors:

| Factor | Levels so far or planned | Unit of generalization |
|---|---|---|
| Model family | Alibaba (Qwen), Meta (Llama), Mistral, Google (Gemma), AI2 (OLMo, Tülu on Llama) | developer and pretraining lineage |
| Model scale | 0.6B to 32B (Qwen3); 3B and 8B (Llama); 4B-class and 31B (Gemma 4) | parameters within a family |
| Environment | ALFWorld, TextWorld (one engine family); τ-bench retail; TextCraft; BabyAI (planned); a synthetic world (proposed, section 9) | engine family, action semantics, observation style |
| Representation | prompt format (instruction chat with examples, raw transcript, plain text, thinking mode); observation format (prose, JSON records, relative-position lists); readout (yes/no, two-candidate reply, first token, sampled decision) | the text and question the model sees |
| Training stage | base, supervised fine-tuning, preference tuning, RL tuning, and the project's own controlled fine-tunes | what training did to a fixed lineage |

Not every cell is defined: base models cannot answer a chat yes/no question, so the training-stage factor crosses the
format factor; OLMo-2 cannot read prompts beyond 4,096 tokens; Gemma-2's sliding window excludes τ's prompts. These
structural gaps are listed per dimension below and never filled by substitution.

## 4. Each dimension: measured, planned, missing

### 4.1 Model families

**Measured.**
- *ALFWorld, confirmatory:* RQ2 (Qwen3-8B, Llama-3.1-8B), positive (`rq2_results.md`).
- *ALFWorld, exploratory with frozen designs:* the families study and wave B, seventeen models from four developers,
  fourteen competent; the yes/no share moves toward Yes in 14 of 14 and the two-candidate effect is positive in 13 of
  14 (Qwen3.8-27B is the exception) (`cross_model_summary.md`).
- *Outside ALFWorld, confirmatory but under environment-specific protocols:* TextCraft rounds 1 to 3 (round 3, final
  2026-11-27, `textcraft_r3_results.md` on main at 25a3e21: the penalty's replication is partial in the core family,
  supported for Ministral-3-8B, rejected for Qwen3.5-9B and inconclusive for Gemma 4 12B; rejected in the extension
  family, where Qwen3.8-27B and Gemma 4 31B have the penalty above zero; and the older-against-newer Gemma pair
  differs, the penalty gone), τ-bench (ALFWorld direction in both reference
  models, size met by one), τ families (Llama-3.2-3B replicates; Mistral not interpretable). These protocols differ
  from each other and from ALFWorld's, so their mixed results cannot be read against ALFWorld's.
- *Mechanism, exploratory:* the mechanism battery (no single account; for Qwen a bare mention reproduces the whole
  effect, for Llama about a third) and τ-auth (Qwen relevance-like; Llama gates failed).

**Planned.** X1 and X2 (frozen; four models, one per developer: Qwen3-8B, Llama-3.1-8B, Mistral-7B, OLMo-2-7B), X3
and X4 under the same protocol (`x34_design.md`).

**Missing.** OLMo-2 has never been read in chat format; Gemma is absent from the X stages (gated weights); no family
has a C2 reading on matched items anywhere; no family outside the five has been tested; the harmonized claim set may
shrink to one or two families through gating (`x34_design.md` §6.4).

### 4.2 Model scales

**Measured (exploratory).** Qwen3 0.6B to 32B in ALFWorld: 0.6B and 1.7B fail competence (they answer Yes to almost
everything); among 4B to 32B the standardized effect is flat (0.90, 1.02, 0.96, 0.86 two-candidate) while nats fall
with size; plain-text rescoring keeps 4B and 8B flat but lowers 14B. Llama-3.2-3B against Llama-3.1-8B in ALFWorld
and τ. Wave B's two largest models (Qwen3.8-27B, Gemma-4-31B) have small yes/no effects on wave B's standardized scale
(0.25, 0.20), and Qwen3.8-27B's two-candidate effect is indistinguishable from zero.

**Planned.** Option A of `x34_design.md` §7: two 27–32B models, chosen by a size rule, across the four harmonized
environments.

**Missing.** Anything above 32B; any scale series outside ALFWorld under a shared protocol; a scale series that holds
format fixed (Qwen3's think-block format interacts with scale).

### 4.3 Environments

**Measured.** ALFWorld: C1 confirmatory; C2 untested on matched items until X1. TextCraft and τ-bench: C1 under their
own protocols; C2 not determined in post hoc matched comparisons (`xenv_reanalysis_results.md`, exploratory).
ScienceWorld: a port and a yield probe, no score (`sciworld_yield_report_2026-11-20.json`).

**Planned.** X1 (ALFWorld, matched twins), X2 (TextWorld, same engine family), X3 (τ retail, rebuilt under the shared
protocol), X4 (BabyAI, a grid engine). Together: four item sets from three engine families.

**Missing.** A fourth engine family (the synthetic world, section 9, or another); web or code environments; any
environment where naturally occurring successes, rather than built twins, are compared with failures.

### 4.4 Representations

**Prompt format.**
- *Measured, exploratory:* raw transcripts against chat across a lineage (Workstream C: OLMo-2 negative at every
  stage in transcripts, the Llama lineage positive after post-training); Qwen3's empty think block roughly doubles
  nats without changing the standardized effect; TextCraft's clean prompt changed the goal-role effect; τ's
  rules-only and matched arms kept the effect; Mistral's τ effect doubled when its system text moved.
- *Planned:* X1's F2 arm (descriptive); X2's raw-transcript arm (X2-D1, descriptive, before any X2 score); the F2
  component for X3 and X4 (`x34_design.md` §2.4); the rules-stated arm on X2's items (`x34_crossenv_rules.md` §3,
  `x34_design.md` §3.1).
- *Missing:* a systematic comparison (example count, zero-shot, system-text placement, agent scaffolds), which is a
  separate study; OLMo in chat.

**Observation format.**
- *Measured:* only between environments (prose, JSON, crafting text), where it is confounded with everything else.
- *Missing:* any within-environment manipulation, for example the same TextWorld states rendered as prose and as
  structured records, or BabyAI's view as a list and as a grid. This is the only way to tell an observation-format
  artifact from an environment effect.

**Readout.**
- *Measured:* yes/no, two-candidate, first token and continuation in ALFWorld; first token and yes/no in τ. They agree
  in sign in almost every competent cell, with exceptions (Qwen3.8-27B two-candidate null; Llama's τ yes/no barely
  moving; OLMo's transcript sign living in the continuation). Thinking mode: not determined.
- *Planned:* R2 (yes/no) carries every harmonized claim; R1 descriptive.
- *Missing:* sampled decisions from models without log-probabilities; agent choices as a readout (a separate study).

### 4.5 Training stages

**Measured (exploratory).**
- *Lineages:* OLMo-2-7B base, SFT, DPO and Instruct, and Llama-3.1-8B base with Tülu SFT, DPO and RL, all in raw
  transcripts (Workstream C, `C_results.md`): OLMo negative and growing more negative with post-training, mostly in
  the success wording after the first token; the Llama lineage near zero at base and positive after DPO and RL.
- *Base against instruct:* Qwen3.5-9B base matches its instruct model on the item share (wave B); in the post-training
  pilot Qwen's base model shows the effect and post-training raises it.
- *Controlled fine-tunes* (Workstream A, Llama-3.1-8B LoRA world models): randomizing the task line in training keeps
  the standardized effect (1.08 against 1.00) but removes about 78% of the probability shift and 83% of the flip rate,
  so the match between task line and episode in training data drives most of the decision-scale effect
  (`A_results.md` §11).

**Planned.** A2 (the same controlled fine-tunes on an OLMo-2 backbone); X1's F2 base checkpoints; Workstream B's
house-environment training grid (design frozen; no results note committed).

**Missing.** Any stage comparison in chat format (post-SFT stages can be read in chat; base cannot); a controlled
fine-tune in a second environment; RL-stage checkpoints outside the Tülu lineage.

## 5. Criteria for telling the five patterns apart

Write $y_{c}$ for the C1 estimate in cell $c$ on the log-odds scale (with $d_z$ and the probability shift reported
beside it), and $L_c$ for its reading. A cell is **readable** if the model passes that cell's gates. The criteria
below are stated now so that any later study can pre-specify which of them it tests. Each is a pattern over readable
cells, with a quantitative companion. Sign agreement is primary, because the number of levels per factor is small (two
to five) and variance components estimated from so few levels are unreliable; the components are reported
descriptively.

**The descriptive model.** Across readable cells, fit

$$y_{c} = \mu + a_{f(c)} + b_{e(c)} + r_{\rho(c)} + g_{s(c)} + (ab)_{f(c)e(c)} + \dots + \varepsilon_{c}, \qquad \varepsilon_c \sim N(0, \mathrm{SE}_c^2),$$

with crossed random effects for family $f$, environment $e$, representation $\rho$ and training stage $s$, and report
each variance component with an interval and the share of between-cell variance it carries. Pooled means use the
Hartung–Knapp interval, with a $t$ quantile on $k-1$ degrees of freedom for $k$ levels.

**The core grid, defined by a rule.** Its levels are: the families of every candidate model of a frozen or planned
harmonized study (now Alibaba, Meta, Mistral, AI2); the three engine families of X1 to X4 (and a fourth if one is added
by its own design); the two main prompt formats (instruction chat with examples; raw transcript); and, for training
stage, every checkpoint of a lineage with documented ancestry that the project has read in a fixed format (OLMo-2-7B
base, SFT, DPO, Instruct; Llama-3.1-8B base and Tülu SFT, DPO, RL). Every cell of the grid that has been read under a
frozen procedure counts, whatever it showed; no cell is left out because of its result. **Cells already read include
negative ones**: OLMo-2-7B is negative in raw transcripts at every stage in ALFWorld (Workstream C, standardized −0.26
to −0.58 on the full score), and the Llama lineage is near zero at base and SFT in transcripts (−0.004 and +0.061, both "not determined"). These are exploratory
readings under C's protocol; X1's raw-transcript arm and X2-D1 re-read them under the harmonized items.

**(a) A general phenomenon.** Every readable cell of the core grid reads "positive" and none reads "about zero" or
"negative"; at least one determined positive cell exists for every level of every factor; and at most 25% of readable
cells are "not determined". **On the cells already read, (a) does not hold for the full grid** (OLMo-2 in transcripts);
if the harmonized re-reading confirms those negatives, the attainable statements are (b), (d) or (e), not (a). A
per-factor pooled interval is not required: with two levels the Hartung–Knapp quantile is 12.71, so the requirement
would be unattainable; per-factor pooled means are reported descriptively. For calibration of expectations: the frozen
predictions give a claim set of three or more models across X1 to X4 a probability of 0.10 in their claim-set table, and
about 0.01 as implied by their per-cell gate probabilities (`x34_predictions_companion_2026-12-08.md` §5); a general
claim over the families factor from X1 to X4 alone is therefore unlikely.

**(b) A model-family-specific effect.** Within one family, every readable cell is positive across at least three
engine families and both formats; within another competent family, readable cells read "about zero" or "negative"
in at least two engine families, with no positive cell. Quantitatively, the family contrast has an interval excluding
zero and keeps its sign in every environment (no family × environment sign reversal). Reported as "present in
families …, absent in …": a boundary condition on the phenomenon, not a failure. **In practice (b) is reachable only
through negative readings:** "about zero" needs a 90% interval within ±0.10, which the attainable sizes rarely give (in
τ, never per model), so an absent effect will read "not determined" unless it is reversed.

**(c) An environment-specific artifact.** One environment's readable cells are non-positive across at least two
families while the other environments are positive (an environment main effect), **and** a within-environment
manipulation of a factor named in advance (reply wording, mention of the swapped object, history length, observation
rendering, a stated rule) moves that environment's effect toward the others'. Without the manipulation the pattern is
"differs between environments", not an artifact and not an environment-specific phenomenon. If the manipulation does
not move it, the result is an environment-specific phenomenon with that factor excluded as its cause.

**(d) A representation or format artifact.** For the same model, environment and items, changing only the
representation (prompt format, observation format or readout) changes the C1 reading's sign, or turns "positive" into
"about zero", in at least two environments. Quantitatively, the within-cell representation contrast has an interval
excluding zero with the same sign in those environments. If the change occurs in one family only, it is a family ×
representation interaction (OLMo's transcript sign is the current candidate), reported as such.

**(e) A training-stage-specific effect.** Within one lineage with documented ancestry, read in one fixed format, the
effect is "about zero" at one stage and "positive" (or "negative") after a later stage, in at least two environments;
and a controlled fine-tune that manipulates the training data in the way the stage is thought to (Workstream A's
randomized task lines are the template) reproduces the change. Without the controlled fine-tune the pattern is "changes
with training stage in lineage …", not attributed to a stage's mechanism. Because base models need the raw-transcript
format, a base-to-SFT comparison is made in transcripts; SFT-onward comparisons are also made in chat.

**Precedence between (b) and (e).** A lineage can satisfy both (OLMo-2 is negative at every stage while the Llama
lineage changes with stage). (e) is assessed first, within each lineage. (b) is claimed only if the family difference
holds at matched stages (base against base, instruction against instruction) in at least two environments. A family
difference present at some stages only is reported as a family × stage interaction under (e), not as (b).

**What pattern supports which conclusion:**

| Pattern over readable cells | Supports | Does not support |
|---|---|---|
| positive everywhere in the core grid | (a) general across the grid's levels | anything outside the grid's levels |
| positive in some families everywhere, null in another family everywhere | (b) family-specific | an environment or format explanation |
| null in one environment across families; a named within-environment manipulation restores the effect | (c) environment-specific artifact | a family explanation |
| null in one environment across families; no manipulation run | "differs between environments" | (c), or an environment-specific phenomenon |
| sign flips with format for the same model and items, in two or more environments | (d) representation artifact | a general claim in either format alone |
| change between stages in one lineage, in a fixed format, in two or more environments, reproduced by a controlled fine-tune | (e) training-stage-specific effect | a claim about other lineages |
| scattered nulls with no factor structure | heterogeneity; the cells are reported, nothing is attributed | any of (a) to (e) |
| grid not covered: one model positive across environments, the others not determined or outside their gates (the likeliest outcome of X1 to X4) | boundary conditions only: "present in {model} under {format} in {environments}" | any of (a) to (e) |

## 6. What is confirmatory now, and what is exploratory

| Evidence | Label | What it supports |
|---|---|---|
| RQ2, ALFWorld C1, Qwen3-8B and Llama-3.1-8B | confirmatory | C1 in ALFWorld for two families |
| TextCraft rounds 1 to 3 | confirmatory (own protocols; round 3 final) | mixed; round 3: the penalty's replication partial in the core family (supported for Ministral-3-8B, rejected for Qwen3.5-9B, inconclusive for Gemma 4 12B), rejected in the extension family, the Gemma pair differs; not comparable with ALFWorld |
| τ-bench confirmatory and τ families | confirmatory (own protocol) | ALFWorld direction in Qwen, Llama-3.1 and Llama-3.2-3B on the first token; not comparable with ALFWorld |
| Families study, wave B (ALFWorld, seventeen models) | exploratory with frozen designs | C1 direction across four developers and sizes up to 32B |
| Qwen3 size series, plain-text rescoring | exploratory | standardized effect flat with scale, format-dependent nats |
| Mechanism battery, τ-auth, Workstream E | exploratory with frozen procedures | naming and relevance accounts; no single account |
| Workstream A (training origin), Workstream C (lineages in transcripts) | exploratory with frozen procedures | decision-scale effect from task-episode match in training; format × lineage interaction |
| Post hoc matched re-analysis of TextCraft and τ | exploratory, post hoc | C2 not determined outside ALFWorld |
| X1, X2 | confirmatory when read (frozen, not yet scored) | C2 in ALFWorld; C1 and C2 within one engine family |
| X3, X4, the cross-environment outcome | planned confirmatory (not frozen) | C1 and C2 across three engine families |
| `x34_predictions.md` | frozen predictions, exploratory test of an account | whether known moderators predict new environments |

C2 has no confirmatory reading anywhere yet. No claim about scale, format or training stage is confirmatory.

## 7. How mechanism studies and replication studies inform each other

The two answer different questions and neither stands in for the other. **Replication** establishes *where* the
effect is present: over which cells of section 3. **Mechanism** establishes *why* it is present where it is: what in
the input or in training produces it. A mechanism shown inside one environment (for example, that naming the object is
enough in TextWorld) says nothing about whether the effect exists in an environment where it has not been measured; and
an effect that replicates in four environments is not explained by the replication.

**What flows from mechanism to replication.**
- *Moderators become frozen predictions.* The naming and relevance results (mechanism battery, τ-auth) and the
  training-origin result (Workstream A) imply where the effect should be larger or smaller; these are frozen as
  predictions before each replication is scored and scored afterwards (`x34_predictions.md`). Only predictions about
  data that do not yet exist earn credit.
- *Mechanism tells replication what to hold fixed.* If naming carries the effect, the harmonized protocol must
  equalize how often and how recently the object is named within each pair (the X3 review's B1), or a replication
  measures naming balance rather than the effect.
- *Mechanism never selects the replication's models or environments.* A large exploratory effect in a model or an
  environment is not a reason to include it in a confirmatory test (section 2).

**What flows from replication to mechanism.**
- *Heterogeneity names the targets.* A cell that disagrees with the rest is a target for a within-environment
  manipulation (section 5, pattern (c)): the object-name and goal-desirability test being built on X2's TextWorld
  worlds (branch `research/X2N-names`) is the template, holding the engine, worlds and histories fixed while changing
  only the object names (household nouns, nonce words, coloured-shape names) or whether the goal is desirable.
- *Agreement narrows the mechanism's scope.* An effect present across engine families rules out explanations tied to
  one engine's text (reply wording, parser behaviour), and leaves accounts that are about the task line itself.

**The rule.** Each mechanism study names the replication cells its conclusions are conditioned on; each replication
study names the mechanism results its predictions draw on. Neither is reported as evidence for the other's question.

## 8. Order of studies, costs and dependencies

GPU-hours are for 8B models on L40S-class GPUs at the project's measured rates (0.15 to 0.26 s per pass for
ALFWorld-length chat prompts, about 0.06 to 0.1 s per transcript sequence, 0.3 GPU-h per model and job for loading);
working days include the measurement validation of section 2 and the reviews.

| Order | Study | Depends on | GPU-h | Working days | Label |
|---|---|---|---|---|---|
| 1 | X1 and X2 scored as frozen | compute; frozen tags exist | about 8 to 11 together | 1 to 2 (smoke readouts, analysis) | confirmatory |
| 2 | Raw-transcript arm for X2 (X2-D1; X1 has its own) | 1's items | within X2's run | done in design | exploratory |
| 3 | Object-name and goal-desirability test on X2's TextWorld worlds | X2's items and code | set by its own design | set by its own design | per its design |
| 4 | X3 and X4, minimal, with the rules-stated arm on X2's items | X3/X4 freeze; predictions frozen (done) | about 10 to 13.5 | about 17 to 18 | confirmatory |
| 5 | Raw-transcript component for X3 and X4 | 4 | about 4 to 5 | about 2 | exploratory |
| 6 | Larger models across the four harmonized environments (option A) | 1 and 4; a size rule fixed before data | about 18 to 34 (80 GB-class; rate assumed) | about 2 | confirmatory if frozen before data |
| 7 | Within-environment observation-format manipulation (one engine family) | 1 | about 3 to 5 | about 4 | exploratory, or confirmatory if frozen |
| 8 | Training stages in chat (post-SFT checkpoints of the OLMo-2 and Tülu lineages on the harmonized items) and A2's controlled fine-tunes read on the same items | 1, 4; A2's runs | about 6 to 10 | about 3 | exploratory |
| 9 | The synthetic world (section 9): competence pilot, then main | X2N's result | about 1.1 to 1.5 (pilot), 6.5 to 10.9 (main, core four) | about 7.5 to 9 | confirmatory family plus a replication of X2N |
| 10 | Full versions of X3 and X4 (plain and decoy-write twins, mention lines, original failures, completing stratum, 600 BabyAI pairs) | 4's freeze | about 8 to 13 more | about 3 more | pre-specified, exploratory |

Out of this plan, and separate studies: a systematic prompt-format comparison; agent consequences.

**Dependencies that decide the order.** Step 1 uses designs that are already frozen and items that are already
built, so it comes first whatever else happens. Step 3 holds the environment fixed and so cannot be confounded the way
cross-environment comparisons are; it runs beside step 4, not instead of it. Step 6 matters most if steps 1 and 4
leave a claim set of one or two models; it must be decided, with its size rule, before step 4 is scored, so that it is
not chosen because of step 4's results.

## 9. A synthetic world as an environment class

Source: `synthetic_tsys_design.md` (version 2, revised after its review; response table in its section 9) and
`pilot_feasibility_2026-12-08.md`, branch `research/synthetic-tsys` at 155c2df. A proposal, not frozen.

**Role.** A fully controlled generator of small text worlds (places, boxes with a two-valued flag, objects; the action
is always "take the X from box H"), with its rules printed and two independent oracles. Its confirmatory family covers
only what no natural environment can vary while holding everything else fixed:
- the **rule family**: the goal effect under arbitrary but consistent rules against familiar rules, on models competent
  in both;
- the **depth contrast**: the goal effect when one exogenous, event-driven switch must be applied against none, with
  competence gated in both, and the same contrast within strata of the model's own confidence.

**Replication of X2N.** Its naming and desirability contrasts are an explicit replication of X2N (`research/X2N-names`),
using X2N's name pools and task lines exactly; agreement is a replication across a natural and a fully controlled
generator, and a disagreement points to what the synthetic worlds lack. It is labelled "replication of X2N", not part of
the confirmatory family.

**Bridge anchor.** One cell (familiar rules, household nouns, no switch) is scored without printed rules, as X1 and X2
are, and reported beside the same models' X2 C1, so that a synthetic null can be read against the natural environments.

**Size and cost.** The chosen size is main: 270 skeletons (180 in the replication block). For the core four models it
costs about 6.5 to 10.9 GPU-h; with all 15 models of its optional ladders, about 31 to 52 GPU-h. Engineering, review and
freeze take about 7.5 to 9 working days; the generator, oracles and dry run already exist.

**What it can and cannot establish.** With a reference effect near 0.8 (on its common scale, where ALFWorld's C1 is
about 1) it names the true account in 70% to 93% of simulated runs for one model; near 0.4 it reads only directions,
not equality, so most verdicts stay "consistent; not excluded" or "undecided". The uncertainty account (the depth effect
is a confidence effect) cannot be established at any planned size; it can only be contradicted. A wrong account is read
as consistent in at most 1.5% of simulated runs.

**Place in the study order.** After X2N's result, starting with the competence pilot (45 skeletons, about 1.1 to 1.5
GPU-h for the core four, exploratory), then the main run if the pilot shows competence in both rule families.

**Scope of any pooling.** It enters cross-environment pooling only as one more labelled item set (with its rules printed,
so beside the rules-stated entries of `x34_crossenv_rules.md`). It speaks to whether a mechanism can operate; it says
nothing about the size of the effect in ALFWorld or about harm to agents.

## 10. Reporting

Every report of a cross-environment, cross-model or cross-stage reading gives:
- the full matrix of readable cells (model × environment × representation × stage, as far as defined), each with its
  reading, estimate, interval and label, and every gate failure and structural gap;
- the pattern of section 5 that the matrix supports, or "heterogeneous, unattributed";
- the score of any frozen predictions;
- the null and undetermined cells in the same table as the positive ones.

A result confined to one or two families is written as the boundary condition it is: "present in families …, under
representations …, in environments …; absent or undetermined in …".
