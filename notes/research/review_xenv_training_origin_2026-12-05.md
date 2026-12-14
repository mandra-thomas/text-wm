# Independent review of two design proposals: the harmonized cross-environment test and the training-origin study (2026-12-05)

**Status.** Adversarial design review, written without having seen how the two notes were developed. It reviews
`notes/research/xenv_harmonized_design.md` (called "the cross-environment design" below) and
`notes/research/training_origin_design.md` (called "the training-origin design"), both at commit `1d752c2` on branch
`research/generalization`. It also checks the factual claims the two notes rest on, including the parts of
`notes/research/generalization_audit.md` they cite. Neither design note is edited here. Findings are classified as
**blocking** (must be fixed before a freeze tag, because otherwise the study cannot answer its question or its reading
is wrong), **should-fix** (fix before the freeze unless there is a written reason not to) and **minor**. Every finding
has a concrete fix.

**What was read.** The two designs; the generalization audit; the shared rules in `notes/research/README.md` on
branches `research/post-course-2026-12` and `research/C-ladder`; the course-era notes `exploratory_results.md`,
`rq2_results.md`, `cross_model_summary.md`, `posttraining_results.md`, `qwen_effect_audit_pipeline.md`,
`bayesenv_design.md`, `decisionsim_design.md`, `mechanism2_design.md`, `families_waveb_design.md`,
`textcraft_results.md`, `textcraft_r3_results.md` and `tau_results.md`; Workstream A's results and design
(`research/A-natural`), Workstream C's results and run record (`research/C-ladder`), the A2, B and D notes for their
budgets; and the swap code `wf/data/transitions.py` (`pick_swap`, `generate_alternatives`). Hugging Face repositories
and the infini-gram index list were checked on the web on 2026-12-05.

## 0. Summary

Both proposals ask good questions, and both are honest about several of their limits. Neither is ready to freeze.

The cross-environment design has one problem that changes its framing: it treats failure-specificity (the audit's
C2: the goal raises predicted success more on failing than on working actions, so discrimination worsens) as
established in ALFWorld and asks whether it generalizes. The authoritative course note says the opposite: ALFWorld's
working-action comparison does not identify failure-specificity, and on the 37 working actions matched to the failures
the effect is as large as on failures. The 400 matched determined successes the design needs for ALFWorld do not
exist yet. Beyond that, its failure-specificity estimand (a difference of two standardized effects) can say
"failure-specific" when the goal actually improves discrimination. The two new environments change the meaning of the
task line (TextWorld's cooking task names no object; BabyAI's mission is the action itself, the role that reversed
the sign in TextCraft), and the histories come from a different kind of policy than ALFWorld's. Its "about zero" and
"not failure-specific" outcomes are close to unattainable at the planned size. Its cost rests on a per-sequence rate
measured on short prompts and is probably low by a factor of 1.5 to 2.

The training-origin design is a roadmap more than a design. It has no reading rules, equivalence outcomes or
multiplicity rules for any component. Its first GPU item (the training arm without a task line) cannot reach its
stated conclusion with three seeds, and the arm changes the evaluation distribution as well as the training
ingredient. The pretraining trajectory component faces a storage problem that the note does not mention (each OLMo 2 7B
checkpoint is 29.2 GB in float32, against about 50 GB free on scratch), and the readable part of the trajectory may be
short, because the final OLMo 2 7B base only just passes competence in the transcript format.

Jointly, the two proposals ask for roughly 45 to 75 GPU-hours (my estimate; the notes say about 14 to 32 and about
30). The shared planning ceiling of about 100 GPU-hours is already committed to running workstreams. Neither note
mentions the ceiling.

## 1. Factual checks

The table records what was checked, against which source, and the outcome. The findings that follow from the failed
checks are in sections 2 to 4.

| Claim (where) | Source checked | Outcome |
|---|---|---|
| ALFWorld shows failure-specificity: working actions move 1.94 and 0.16 nats against 6.12 and 1.65 on failures, and discrimination falls (audit §3.1 and §4; cross-environment design §1 calls this "the ALFWorld form") | `notes/exploratory_results.md` §1 | **Contradicted by the cited source.** Its revision of 2026-11-25 says that this comparison "does not show that the task lifts failing actions more than working ones", because most of the 292 successes do not act on the goal's object. On the 37 matched successes the effect is as large as on failures (Qwen 10.3 nats, Llama 1.5), and "ALFWorld has no matched working witness, so failure-specificity is not identified here." The AUC fall the audit quotes is neutral-to-aligned, computed against the unmatched 292. |
| Measured rate of about 0.08 s per scored sequence for an 8B model with chat prompts (`bayesenv_design.md` run table) | `notes/bayesenv_design.md` lines 308, 322, 364 | The 0.08 s is the planning figure; the measured smoke rate was 0.053 s. Both are for the **short house-environment prompts**. On ALFWorld prompts with three examples the project measured about 0.15 s a pass (wave A families, `decisionsim_design.md`) and about 0.26 s a pass (`rq2_score`, `mechanism2_design.md`). |
| About 0.06 s per sequence in transcripts (C's gate phase) | `C_ladder_runs.md` | Correct. |
| About 0.4 GPU-h per 7B checkpoint for both formats with floors (training-origin T1) | `C_ladder_runs.md` GPU table | Low. OLMo 7B: gate 1,025 s for 4 checkpoints, full phase 1.4 GPU-h, floor phase about 1.0 GPU-h, so about 0.6 to 0.7 GPU-h per checkpoint, before downloads. |
| A: every arm about 1.0 against 0.35 for the backbone; P minus S −0.04 [−0.33, 0.25]; seed SD about 0.2; backbone AUC 0.81, trained about 0.999; `curve_fail` has 375 items; about 1.5 GPU-h per Llama run | `A_results.md`, `A_natural_trajectories_design.md` | Correct. The standardized values are the **first-token** readout; on the two-candidate readout the untrained backbone is −0.21, so the "rise" is readout-dependent (finding T-S6). |
| C's OLMo-2-7B effects −0.26/−0.39/−0.58/−0.58; Llama base −0.004; Tülu DPO/RL +0.19/+0.26; AUC 0.73 to 0.89 | `C_results.md` | Correct. The base checkpoints pass the 0.70 gate narrowly in tx (OLMo 7B base 0.728, Llama base 0.725). |
| Qwen3-8B-Base 0.47 first token, 0.67 full score; Llama base AUC 0.54 to 0.62 | `posttraining_results.md` | Correct (0.54 and 0.50 with three examples, 0.59 and 0.62 with seven). |
| Qwen3-8B without the empty think block halves the nats but not the standardized effect | `qwen_effect_audit_pipeline.md`, `cross_model_summary.md` | Correct. |
| Mistral-7B changes most answers in ALFWorld | `cross_model_summary.md` (37.5%) | Correct. |
| Gemma-2-9B context of 8k suffices because prompts are short | `cross_model_summary.md`, `families_waveb_design.md` | Plausible for ALFWorld (it ran in wave A, with eager attention). Not checked for TextWorld or BabyAI histories, which have not been built. |
| ALFWorld swap rule `pick_swap` | `wf/data/transitions.py` | Excludes objects named in the action and objects interacted with in the history, and requires the task to stay feasible. It does **not** require the swapped object to be mentioned in the visible history (finding X-S9). |
| OLMo-2-1124-7B: 928 stage-1 checkpoints, three stage-2 ingredients with 12 checkpoints each | Hugging Face refs API | Correct (965 branches: 928 stage 1, 3 × 12 stage 2, main). The first stage-1 checkpoint is `stage1-step150-tokens1B`, not 5B. |
| OLMo-2-1124-13B: 646 stage-1 and 71 stage-2 checkpoints across four ingredients | Hugging Face refs API | Correct (ingredients have 13, 10, 12 and 36 checkpoints; the fourth is the long one, so they are not like-for-like siblings). |
| OLMo 2 checkpoint size | Hugging Face tree API, `config.json` | **Not stated in the note; it matters.** Stored in float32: 29.2 GB per 7B checkpoint (main and stage-2 checked), 54.9 GB for 13B main. |
| OLMo-2-1124-13B SFT/DPO/Instruct, OLMo-2-1124-7B SFT/DPO/Instruct, Qwen2.5-7B and Instruct, Llama-3.2-3B and Instruct, Qwen3-8B-Base, Qwen3-14B, gemma-2-9b-it, Mistral-7B-Instruct-v0.3, Llama-3.1-8B, Tülu 3 8B SFT | Hugging Face API | All exist (HTTP 200). |
| PolyPythias, e.g. `EleutherAI/pythia-160m-seed1` to `seed9` | Hugging Face API | Exist (seed1, seed9, 14m and 410m seeds checked; 155 branches with intermediate steps for 160m-seed1). |
| infini-gram can count strings in OLMo's pretraining data | infini-gram API documentation | An index `v4_olmo-mix-1124_llama` exists (stage-1 mix, Llama tokenizer). There is **no index for the stage-2 Dolmino mix**, so counts bound only stage-1 exposure. |
| Package resolution: `alfworld==0.4.2`, `textworld==1.8.0` | Not re-run | The project's ALFWorld items were served by AgentGym running alfworld 0.3.3 and TextWorld 1.7.0 (`rq2_results.md`). A new TextWorld builder on 1.8.0 is fine, but the ALFWorld reference must keep the original server. |
| Shared compute ceiling | `notes/research/README.md` | About 100 GPU-hours for all workstreams until 2026-12-17. A has used about 34 (30.6 plus about 3.2 for D-A12), A2 has a 25 ceiling, B 20, D 10, C used 5.8, E used 4.0: about 99 committed. Neither design mentions the ceiling. |

## 2. The cross-environment design

### X-B1 (blocking). The design assumes failure-specificity is established in ALFWorld; it is not, and the matched successes it needs do not exist

The design's question (§1) is whether "the ALFWorld form of the effect (C1 ... ; C2 ...)" holds elsewhere, and its
headline reading is "general (ALFWorld form)". As section 1 shows, the authoritative note says ALFWorld does not
identify C2, and the only matched comparison (37 post hoc items) points against it. The ALFWorld arm is therefore not
a reference for C2. It would be the first test of C2 anywhere except τ-bench, where C2 failed.

The ALFWorld row of §3 says "items exist" and asks for 400 determined successes. The design's own definition requires
a success to act on the aligned task's object, but the 292 stored successes mostly do not, and only 37 meet the
failures' criteria. A success builder is new work in ALFWorld too.

**Fix.** Correct the audit's §3.1 and §4 and the design's §1 so that C2 is "not identified in ALFWorld". Make ALFWorld C2
a test, not a reference. Build matched successes. The cheapest and best-matched source is the success twin that R1
already needs. For each failure, the state is repaired so that the same action on the same object succeeds, and the
repair is made visible in the history (for example, the observation that shows the object on the receptacle), so the
success is determined by the history. This gives a success on the same object, verb and step for each failure,
which removes the verb and role mismatch that made the 292 uninformative. Report how many twins pass the
determination checker. Do not cost ALFWorld as "items exist" until this builder is verified.

### X-B2 (blocking). The failure-specificity estimand does not measure what C2 claims

C2 says the goal "makes the model worse at telling failing from working actions". The design measures it as the
difference of two standardized effects,

$$S = d_z(G^-) - d_z(G^+),$$

where each $d_z$ is a mean item difference divided by that population's own item SD. Because the two denominators
differ, $S$ can be positive while the goal improves discrimination. Take a failure population with a mean shift of
2 nats and an item SD of 2, and a success population with a mean shift of 4 nats and an item SD of 8. Then

$$S = \frac{2}{2} - \frac{4}{8} = 0.5 > 0,$$

which the design would read as "failure-specific", although the goal raised working actions by twice as much as
failing ones and widened the gap between them. Success populations have a very different SD of item differences from
failure populations (in C, successes moved within ±0.08 nats with $|d_z| \le 0.12$), so this is not hypothetical.

**Fix.** Make the primary C2 quantity one that is literally about discrimination: the change in AUC of successes
against failures between the aligned and swapped task lines, with a world-clustered bootstrap that resamples worlds
jointly for both populations. A secondary quantity is the raw difference of mean shifts, $\bar\Delta^- - \bar\Delta^+$,
divided by one common scale (for example the pooled SD of the item differences of both populations), so that the sign
means "failures moved more than successes". Keep the difference of standardized effects only as a descriptive
quantity, and require the primary and secondary measures to agree in sign before calling an arm failure-specific.

### X-B3 (blocking). The task line means different things in the new environments

The design harmonizes the readout, the competence rule and the clustering, but not the thing being manipulated.

- **TextWorld cooking games.** Their task line is the fixed text about checking the cookbook in the kitchen and
  enjoying the meal. It names no ingredient; the cookbook, read inside the game, names them. There is no template to
  swap one object for another.
- **TextWorld `tw-make` custom quests.** Their generated objectives are step-by-step instructions that name objects
  and the places to take them from or put them. Such a task line asserts facts about the state ("take the key from
  the table"). The project has shown that explicit claims about an object's location are read strongly by every model
  (`mechanism2_results.md`). An aligned line that says where the object is would mix a goal with a state claim, and the
  swapped line would remove the claim. This needs checking on generated games, but it should be settled before any
  build.
- **BabyAI.** BabyAI's native actions are not object-parameterized ("pickup" acts on whatever is in front), so "an
  action on object X" requires our wrapper to invent object-naming actions. With a "pick up the red ball" mission, the
  failing "pick up the red ball" action *is* the mission. That is the goal-completing role. In TextCraft, the
  goal-completing role is exactly where the sign reversed (round 2's penalty: Qwen3-8B −1.02, Llama-3.1-8B −1.68,
  Gemma-2-9B −1.27 nats; Llama's round-1 negative effect is entirely in goal-role items, `textcraft_results.md`).
  BabyAI's main item class would therefore test a different role from most ALFWorld failures, which are intermediate
  steps (take, go, open).
- **Lexical overlap** between the task line and the action string differs by environment. It is close to verbatim in
  BabyAI, partial in ALFWorld ("put a clean apple in fridge" against "take apple 1 from countertop 2"), and variable in
  TextWorld. For Qwen3-8B a bare mention reproduces the whole effect (`cross_model_summary.md`, mechanism battery), so
  overlap is a plausible moderator in its own right.

The note's §6 lists "domain, vocabulary, reply style and world size" as unidentified. Role and task-line form are not
on that list, and they are known to flip the sign.

**Fix.** Write one task-line template per environment that names a single object, makes no claim about where it is,
and has the same grammatical form as ALFWorld's. Show all three templates in the design. Record each item's role
(completes the task, an intermediate step on the named object, a prerequisite such as fetching a key) and the token
overlap between the task line and the action. Pre-specify the primary population as intermediate-role items, which
are available in all three environments (in BabyAI, use missions where the object is a means, such as "put the red
ball next to the blue box", or "open the yellow door" with the key as the action's object). Report goal-completing
items as a separate stratum. Do not use the TextWorld cooking family unless the recipe is moved into the task line,
and say so if that is done.

### X-B4 (blocking). The histories come from different kinds of policy

ALFWorld's items come from a Qwen3-8B agent pursuing the real task, plus researcher-built alternative actions on the
goal object at those states (`generate_alternatives`). Under the aligned task, the history is the trajectory of an
agent pursuing that task. Under the swapped task, it is a trajectory that ignores the stated task. The new
environments use "scripted goal-blind walks", so the history is equally unrelated to both task lines. Accounts in
which the model infers something from a history being consistent with the task (task as evidence, policy blending, the
accounts tested in `mechanism2`) predict different effects in the two provenances. A difference between ALFWorld and
TextWorld could therefore come from the history policy alone.

**Fix.** Use the same policy class in every environment. The cleanest option is a scripted goal-directed policy with
a fixed exploration rate that sees only what the model sees, like Workstream A's same-information policy, which already
exists for ALFWorld. The alternative is goal-blind walks everywhere, including a goal-blind ALFWorld rescore. Add
history provenance to §6's list of what the design cannot identify if the choice is not harmonized.

### X-B5 (blocking). Several reading outcomes are unattainable at the planned size, and the cross-environment rule is ambiguous

**Precision.** The clustering unit is the world, and the minimum is 600 failures from 60 worlds, so about 10 items per
world. C's 300 later failures from 108 games had a 95% interval of about ±0.16 in $d_z$, a standard error of about
0.082 against about 0.059 for independent items. This is a design effect of about 2 at about 2.8 items per game,
which implies a high within-game correlation (about 0.5; a crude estimate from one interval). With 10 items per world
the same correlation gives a standard error near 0.10 and a 90% interval of about ±0.16. Under the rules:

- "About zero" for C1 (a 90% interval inside ±0.10) is then essentially unattainable even at a true value of zero.
- "Positive" (a 95% interval above 0.10) needs a point estimate of about 0.30 or more.
- For C2 on the difference measure, with 300 successes, the interval is wider still. "About zero" is unattainable,
  so the pre-specified outcome "general shift, not failure-specific" (C2 about zero **or negative**) can in practice
  only be reached through "negative".

**Joint rule.** "General (ALFWorld form)" needs C1 and C2 positive in both new environments for at least four of six
models. If each per-model C2 test had power 0.8 in each environment, each model would pass both with probability about
0.64, and four of six would pass with probability about 0.63. The outcome the design is asking about is underpowered
by construction, while the outcomes against it are not.

**Ambiguities.**

- Is the denominator "six models" or "the competent ones"? If two models fail competence in BabyAI, is the general
  reading still reachable?
- "C1 not positive in both new environments" can be read as "not (positive in both)" or as "(not positive) in both".
- The three readings are neither exhaustive nor exclusive. An arm that is inconclusive in most models has no outcome
  of its own and, under one reading of the wording, counts toward "environment-specific".
- The minimal version (one new environment) has no reading at all, because every rule names "both new environments".

**Fix.**

- Put more worlds and fewer items per world: generated worlds are cheap. Aim for at least 150 to 200 worlds with at
  most 3 to 4 items each.
- Size from the item-level RQ2 scores under the planned clustering. This is a CPU job on stored data, needs no new
  score, and should replace the crude estimate above.
- Add an explicit "not determined" cross-environment outcome, and make the three readings exhaustive.
- Define the denominator: the models competent in **every** environment are the primary set, and the others are
  descriptive. This also stops the model set from changing with the environment.
- Replace the count-of-labels rule with a per-environment random-effects summary across models (the mean standardized effect
  and its interval). Keep the per-model labels as secondary.
- Write a reading for the one-environment version before choosing it.

### X-S1 (should-fix). The competence threshold of 0.75 removes the bases from the reference environment

Every earlier rule in the project used an AUC of 0.70. In ALFWorld transcripts, C measured 0.728 for the OLMo 2 7B
base and 0.725 for the Llama-3.1-8B base (tx), so under 0.75 both base arms fail in the reference environment by
construction, and OLMo-2-7B-Instruct (0.773) only just passes. The format question for bases (§1) would then be
unanswerable.

**Fix.** Justify 0.75 or use 0.70 with 0.75 as a sensitivity analysis. State which known arms each threshold removes.

### X-S2 (should-fix). Step and history strata are not fixed

The sign and size of the effect depend on step:

- In C, step-0 effects are negative almost everywhere, while later-step effects differ by lineage.
- RQ2's step-0 concentration is partly a property of Qwen's think block.
- Several models without the block are larger at step 0 on the yes/no readout.

The design's "stratified 1,200-failure subset" does not say how it is stratified. Each environment's share of step-0
items, and of items whose object the history has already mentioned, will differ, and that mix alone can move the
pooled $d_z$.

**Fix.** Pre-specify strata (step 0 against later; object mentioned earlier in the history or not). Make later-step
items the primary population, as C did, and weight strata equally across environments. Write the ALFWorld subset's
sampling rule and seed into the design.

### X-S3 (should-fix). The readouts are not comparable across environments

The readout is harmonized in name but not in what it measures.

- In ALFWorld every failure's reply is "Nothing happens." (AgentGym's reply to any inadmissible command), and 58 to
  59% of the two reference models' R1 effect is the success sentence's tail.
- TextWorld's failure replies name the cause ("This is locked.", "You can't see any such thing."), so R1 also scores
  the model's guess at the reason.
- BabyAI's replies are our own wording, so R1 there scores the model's prior over sentences we wrote.
- R3 (first token) exists only where the two replies differ at the first token. In TextWorld that excludes absence
  failures, whose reply starts with "You" like most successes. R3's population is therefore selected by failure cause.

**Fix.** Report the first-token and continuation parts of R1 in every environment, and R1 by failure cause. Pre-specify
whether R2 (anchored yes/no) is co-primary, since it is the only readout with the same form everywhere. Its validity
problems elsewhere (`bayesenv`) argue for a validity gate rather than exclusion. For BabyAI, consider the
existing BabyAI-Text descriptions used in prior LLM-agent work instead of new wording. Either way, freeze the wording
before any score, as §7 says.

### X-S4 (should-fix). The multiplicity correction does not match the reading rules

The reading labels are interval-threshold rules (a 95% interval above 0.10), while Holm is a procedure on p-values. The
design does not say what Holm adjusts or how equivalence labels are corrected.

**Fix.** For each confirmatory test, define a one-sided p-value against the 0.10 margin. Apply Holm to the 24
superiority tests (two environments × six models × C1 and C2), and separately to the equivalence (two one-sided)
tests, as TextCraft round 3 did. Alternatively, use Bonferroni-adjusted simultaneous intervals and state the level.

### X-S5 (should-fix). The GPU cost is probably low by 1.5 to 2 times

The rate of 0.08 s per sequence comes from the house environment's short prompts (measured 0.053 s). ALFWorld F1
prompts with three examples ran at about 0.15 s a pass in wave A and about 0.26 s in RQ2. At those rates, an F1 arm of
14,400 passes costs about 0.6 to 1.0 GPU-hours of scoring, plus 0.3 of start-up and floors, so 0.9 to 1.4 per arm
rather than 0.6. F2 transcript arms at C's 0.06 s are close to the note's figure. With 18 F1 arms, 27 F2 arms and the
Qwen3-14B premium, the full design is about 40 to 45 GPU-hours, not 32. The "minimal" 14 appears to leave out the
ALFWorld reference: three environments × (six F1 arms + three base F2 arms) is about 24 to 30 GPU-hours. Prefix
caching (the two candidates and the yes/no question share the prompt; `bridge` used a cached routine) could bring this
back down.

**Fix.** State whether the scorer caches prefixes. Recompute from ALFWorld-length rates. Add a smoke stop rule like
`bayesenv`'s: if the projection exceeds the ceiling, nothing more is submitted.

### X-S6 (should-fix). The engineering time leaves no slack before access ends

The plan is about 2 days for the TextWorld builder and checker, about 2 for the BabyAI wrapper, builder and checker,
and 1 to 2 for review, freeze and smoke. On top of that come the ALFWorld success builder (X-B1), a blind second
checker as in TextCraft, replay verification, and task-line templates (X-B3). Scoring would start around Dec 12 at the
earliest, with outputs copied off ICE and checksummed before Dec 17, while A2, B and D also run.

**Fix.** Plan for ALFWorld C2 with matched successes first, then TextWorld (intermediate-role items, one task-line
template). Treat BabyAI as a later study, not as "if the timeline holds". Its design choices should not be made after
TextWorld's results are read (X-S7).

### X-S7 (should-fix). Choices left open can be steered after early results

These are not frozen:

- the BabyAI reply wording;
- each environment's mix of failure causes;
- the ALFWorld stratification;
- each environment's neutral line;
- the rule for choosing few-shot examples (number of successes and failures, and how the examples' task lines relate
  to their actions);
- full against minimal version;
- whether BabyAI runs, which depends on timing after TextWorld.

The CPU re-analysis of TextCraft and τ-bench, recommended to run "immediately", would also be read before the rules
are frozen.

**Fix.** Freeze all of these before any score in any new environment. Freeze BabyAI's design at the same tag as
TextWorld's, or declare it a separate later study. Require the smoke readout to report only competence, masses,
lengths and timing, never an aligned-minus-swapped difference. Run the TextCraft and τ re-analysis after the freeze,
or label it as read before the freeze.

### X-S8 (should-fix). The model set and per-model formats are underspecified

- Qwen3-8B "plain text (no empty think block)" is not "the instruction chat" that defines F1. Say whether Qwen's F1 is
  plain text with the instruction and examples or its chat template.
- Two of the six instruct models are Qwen3 sizes, so "four of six" can be met with two developers counted twice.
- Gemma-2-9B needs eager attention, has no system role, and uses sliding-window attention on alternating layers.
  Check its prompt-length distribution in each environment and exclude or cap items above its window.
- Comparisons with RQ2's published numbers are not like-for-like once Qwen is rescored without the block. Say so.

**Fix.** Settle each of these in the design.

### X-S9 (should-fix). The swapped object's salience is not matched

`pick_swap` excludes objects named by the action or interacted with in the history, but it does not require the
swapped object to be mentioned in the visible history. The aligned object is always in the action and often in the
history, while the swapped one may never appear. A BabyAI grid printed in words mentions every object, and ALFWorld
does not. Since a bare mention reproduces Qwen's whole effect, mention status is a moderator that differs by
environment.

**Fix.** Record whether, and how often, the swapped object is mentioned in the history. Prefer swapped objects that
are mentioned at least once, and report the mention-matched stratum in every environment.

### X-S10 (should-fix). The list of what cannot be identified is incomplete

§6 admits domain, vocabulary, reply style and world size. It should also list:

- history provenance (X-B4);
- action role and task-line form (X-B3);
- lexical overlap (X-B3) and swapped-object mention (X-S9);
- observability: a printed grid is close to fully observed, while ALFWorld has closed receptacles;
- researcher-built actions against agent-proposed ones (partly shared, since ALFWorld also uses built alternatives);
- prior exposure: ALFWorld and TextWorld transcripts are public and may be in pretraining data, and a new BabyAI
  wrapper is not;
- model sets that differ by environment after gating.

**Fix.** Add these to §6, each with what would be needed to separate it.

### Minor (cross-environment)

- **X-M1.** Package versions. The ALFWorld reference must be served by the original AgentGym server (alfworld 0.3.3,
  TextWorld 1.7.0), not the `alfworld==0.4.2` resolution, or "Nothing happens." and the action wording can change.
- **X-M2.** Neutral lines. Fix the neutral line per environment and note that the lift/suppression decomposition is
  not comparable across environments if neutral lines differ in plausibility.
- **X-M3.** TextCraft and τ-bench re-analysis. Its swap semantics are not harmonized (irrelevance, another order), so
  it must not count toward any cross-environment reading. The note says "post hoc"; also say "excluded from the
  readings".
- **X-M4.** ScienceWorld, Jericho and WebShop. The decisions are sound.

## 3. The training-origin design

### T-B1 (blocking). The first GPU item cannot reach its stated conclusion

Arm N (no task line in training) is "first GPU item" because it "decides whether a task line in training is needed".
With 3 seeds and a seed SD of about 0.2:

- The 95% interval half-width for N against S (5 seeds) is about ±0.40, and the difference detectable with 80% power is
  about 0.53. Against a 3-seed arm it is about 0.61.
- The note's "about 0.45" is roughly the 95% interval half-width for 3 against 3 seeds, not a reliably detected
  difference.
- The relevant null is not zero. An N arm that adds nothing beyond becoming competent would sit somewhere between the
  untrained backbone (0.35, first token) and the trained arms (about 1.0). A full return to the backbone is a
  difference of about 0.65, which is at the edge of detection, and a partial reduction is not detectable.
- "If N reaches the same effect" is an equivalence claim, which A already found needs about 30 seeds per arm at a ±0.1
  margin. At a ±0.3 margin, an equivalence label needs the 90% interval inside ±0.3. With 5 seeds per arm the
  half-width is about 0.24, so the point estimate must lie within about 0.06 of zero. With 8 seeds per arm the
  half-width is about 0.18, so the point estimate must lie within about 0.12.

**Fix.**

- Pre-specify A's label set (greater, smaller, no difference at this resolution, not determined) with a margin that is
  attainable (±0.3), and give it the seed count it needs: about 8 for N and 3 more for S, about 15 to 16 GPU-hours.
  Alternatively, accept that only "N is lower" can be concluded, and say so.
- Name the comparator (S, since R and P share the privileged sample) and the readout (T-S6).

### T-B2 (blocking). N and O change the evaluation distribution as well as the training ingredient

**Arm N** never sees a task line in training, so at evaluation the task line is out of distribution. A small or
erratic goal effect could mean "the task line is not needed for the effect" or "the model does not know what to do
with a line it has never seen". **Arm O** trains on task lines that always name an absent object. That does not just
remove co-occurrence: it teaches the regularity "the object the task names never appears". At evaluation, the aligned
object is present and acted on, which is the opposite of training. A low effect in O could be that learned
anti-association rather than the absence of co-occurrence.

**Fix.**

- Replace N with N′: a constant task line that names no object, in the same position and format (not "explore the
  room", which is the neutral evaluation line; for example "Your task is to: complete the task."). This keeps the
  format while removing object information.
- Replace O with O′: task lines that name an object type present in the room but never interacted with in the
  episode. This matches what the evaluation's swapped line does and removes the anti-association.
- Report each arm's competence and its legitimate-use readout (A §5), so a format failure is visible.

### T-B3 (blocking, joint with the cross-environment design). The compute does not fit the shared ceiling

About 99 of the 100 planned GPU-hours are already used or committed (section 1). The training-origin plan adds about
30 by its own figures, more with the corrections here. The cross-environment plan adds 14 to 32 by its figures, about
24 to 45 by mine. Neither note mentions the ceiling or what it would displace.

**Fix.** Each note should state its GPU ask, its place in the shared ceiling and its stop rule, and the next step
should be a decision on what is funded. Section 4 proposes an order.

### T-S1 (should-fix). The pretraining trajectory (T1) has a storage problem and may not be readable

**Storage.** OLMo 2 checkpoints are stored in float32: 29.2 GB per 7B checkpoint and 54.9 GB per 13B checkpoint.
Sixteen 7B checkpoints are about 470 GB, and the four 13B checkpoints of T2 about 220 GB, against about 50 GB free on
scratch after OPS-1. Each checkpoint must be downloaded to node-local disk, scored and deleted, inside the GPU job, so
download time counts as GPU time. "Small: C's code, new revision list" understates this.

**Cost.** From C's record, 0.6 to 0.7 GPU-hours per 7B checkpoint with gate and floors, before downloads, not 0.4.

**Readability.** In tx the released OLMo 2 7B base passes the 0.70 gate at only 0.728 after its mid-training anneal.
Stage-1 checkpoints are taken before the anneal, at a high learning rate. Most of them will likely fail the gate, and
the trajectory could reduce to "competence appears in stage 2". The note calls failure "itself a result", but it is
not the result T1 is for. Competence against tokens is also confounded with the learning-rate schedule.

**Fix.** Before committing T1, run a gate-only probe in tx and txs (neutral task, competence sets only, no goal
contrast) on three checkpoints: the stage-1 final checkpoint, one stage-1 checkpoint at about 1T tokens, and one
stage-2 ingredient final. This is about 1 to 1.5 GPU-hours with downloads. Make txs co-primary if it is the readable
format. Write the download-score-delete procedure into the design.

### T-S2 (should-fix). Three stage-2 siblings cannot provide the run-to-run scale the plan relies on

The plan uses the spread of the three ingredient runs as the yardstick every stage claim must exceed.

- An SD from three runs has 2 degrees of freedom, so its 95% interval spans roughly half to six times the estimate.
- The three ingredients differ only in mid-training data order from one parent. Their spread says nothing about how
  much an SFT or DPO run would vary with its seed or recipe, and nothing about pretraining variation.
- Each checkpoint's standardized effect also carries item-sampling error, which the plan does not separate from the sibling spread.
- In 13B, the four ingredients differ in length (one is the long run), so they are not like-for-like.
- The "arises in pretraining" criterion requires "stability across sibling runs", but no pretraining siblings are
  available before Dec 17 except PolyPythias (deferred, and probably unable to read ALFWorld).

**Fix.** Report the sibling spread descriptively, together with the item-bootstrap interval of each sibling. For
stage claims, use C's reading rules (interval, 0.15 margin, Holm within lineage). State that "arises in pretraining"
cannot be established before Dec 17.

### T-S3 (should-fix). Competence matching inside one trajectory is not identified, and $d_z$ shifts with competence

Along a single trajectory, AUC rises almost monotonically with tokens, so "binned by AUC" and "binned by tokens" are
the same contrast with one or two checkpoints per bin. The standardized effect $d_z = \bar\Delta / \operatorname{sd}(\Delta_i)$
also changes when the item SD changes with competence, so "the effect rises with competence" in $d_z$ can be produced
by the denominator alone.

**Fix.**

- Match competence at the item level: within each checkpoint, report the effect on items that the checkpoint ranks
  correctly under the neutral task, and on all items.
- Compare across lineages at matched AUC rather than within one trajectory.
- Report every effect in nats, as a standardized effect, as the net share of items moved and the rank gain, as C did, and read a trend only
  when they agree.

### T-S4 (should-fix). The post-training ladders (T2) have fewer independent lineages than counted

Added to C's two ladders, the checkpoints listed make five lineages (OLMo 2 7B, Llama-3.1-8B with Tülu 3, OLMo 2 13B,
Qwen2.5-7B, Llama-3.2-3B), not four. More importantly:

- Only the three AI2-recipe lineages have intermediate SFT and DPO checkpoints, and all three use the Tülu 3 recipe.
  "Same sign at stage X in three of four lineages" is satisfied by one recipe family on three bases.
- Qwen2.5-7B and Llama-3.2-3B give only base-to-final contrasts.
- The Llama-3.2-3B base may fail the tx gate (OLMo 2 1B failed at 0.65).

**Fix.**

- State SFT and DPO claims as "the Tülu 3 recipe on three bases".
- Treat base-to-final as the only cross-recipe contrast.
- Replace Qwen2.5-7B with Qwen3-8B-Base and Qwen3-8B, which are already cached. Their base is already shown positive in
  the plain few-shot format (`posttraining_results.md`), so scoring them in tx (about 1 GPU-hour) crosses format and
  lineage directly, which is the format confound the note identifies.
- Gate-probe Llama-3.2-3B before scoring it in full.

### T-S5 (should-fix). There are no reading rules, equivalence outcomes or multiplicity rules

T1 lists estimands without outcomes. T2's rule uses "same sign", apparently from point estimates. T3 has a
detectability paragraph but no labels. None has a "no reliable difference" or "the same" outcome, and none corrects
for the many checkpoints, lineages, formats and arms. The note says each part needs its own design entry, which is
right; this finding is a list of what those entries must contain.

**Fix.** Each component's entry should adopt C's labels (higher, lower, the same with a ±0.15 interval rule,
scale-dependent, inconclusive) or A's, with Holm within the component's primary family. Cross-lineage rules should
count labels, not point signs.

### T-S6 (should-fix). The readouts differ between components

A's "about 1.0 against 0.35" is the first-token readout. On A's two-candidate readout the untrained backbone is −0.21,
so training reverses the sign there. C's first-token readout is degenerate in tx ("You" wins on at least 99.3% of
failures), so T1 and T2 read the full score. In C's Llama lineage the first token and the continuation disagree in
sign. A synthesis of where the effect arises would combine first-token results from T3 with full-score results from
T1 and T2.

**Fix.** Name one primary readout per component. Report the other readout beside it. Write the synthesis rule so that
a claim needs agreement in direction on a shared readout, or is labelled readout-dependent.

### T-S7 (should-fix). Cost arithmetic

- The dose arm (2 seeds each for P and S at double length) is 4 runs at about 2.5 to 3 GPU-hours, so about 10 to 12,
  not 9.
- T1 is about 10 to 12 GPU-hours for 16 checkpoints with downloads, not 7.
- The 13B premium in T2 ignores the 55 GB downloads.

**Fix.** Recompute from C's and A's `sacct` records.

### Minor (training origin)

- **T-M1.** Stage-1 checkpoints start at 1B tokens (`stage1-step150-tokens1B`), not 5B.
- **T-M2.** infini-gram indexes OLMo's stage-1 mix (`v4_olmo-mix-1124_llama`, Llama tokenizer) but not the stage-2
  Dolmino mix. Counts bound stage-1 exposure only, and the strings should be tokenized with the index's tokenizer.
- **T-M3.** T0 is post hoc on data that has already been read, and T3's hypotheses would be formed after it. Label T3's
  hypotheses as informed by T0.
- **T-M4.** In A, the randomized-goal arm draws task lines from other trajectories, which in ALFWorld kitchens often
  name object types present in the room. The note says this; it is the right motivation for O′ (T-B2).

## 4. Priority by information per GPU-hour

The question to rank by is what each GPU-hour can change in the project's claims before Dec 17. The ranking below
uses my corrected costs.

| Order | Item | GPU-h | Why here |
|---|---|---|---|
| 1 | CPU work: correct the audit's C2 statement; T0 learning curves; size the cross-environment design from RQ2's item-level scores under world clustering; write task-line templates and role and overlap coding for TextWorld | 0 | Each changes what the GPU items can conclude, at no GPU cost. |
| 2 | ALFWorld C2 with matched success twins (cross-environment design, ALFWorld arm only, F1, the four to six instruct models) | about 5 to 8 | It decides whether C2 exists in the reference environment. If not, the "ALFWorld form" question reduces to C1, and the new environments need no success builders. Highest value per hour. |
| 3 | Gate-only probes: three OLMo 2 7B pretraining checkpoints in tx and txs; Llama-3.2-3B base in tx | about 1.5 to 2 | Decides whether T1 and part of T2 can be read at all before paying for them. |
| 4 | Qwen3-8B-Base and Qwen3-8B in tx | about 1 | Crosses format and lineage in a lineage whose base is already positive in another format. |
| 5 | T3 arm N′ with enough seeds for an attainable equivalence label (about 8, plus 3 S seeds) | about 15 | The one causal training question. Run it only with seeds that let it conclude. Otherwise run 3 seeds and pre-state that only "lower" can be read (about 4.5). |
| 6 | TextWorld cross-environment arm, F1 only, intermediate-role items, matched provenance | about 6 to 9 | Only after items 1 and 2, and only if the task-line template is settled. |
| Defer | BabyAI; T1 full trajectory (if the probe passes, it moves up); OLMo 2 13B ladder; arm O′; dose arm; F2 for all instruct models; T5 | — | Expensive in engineering, storage or seeds relative to what each can conclude before Dec 17. |

The training-origin note ranks T3-N first among GPU items and T1 second. That is reasonable only if N′ is given enough
seeds to conclude and T1 has passed a gate probe. As written, N's 3 seeds can only detect a large drop, and T1 may
spend most of its hours on checkpoints that fail the gate. The cross-environment note's recommendation (TextWorld
first, then BabyAI) skips the cheaper and more decisive ALFWorld C2 test.

## 5. What each design could not identify, and whether it says so

**Cross-environment design.** It admits that it cannot separate domain, vocabulary, reply style and world size, cannot
explain a format effect, and that TextWorld's shared engine makes agreement there weak evidence. It does not admit
the following, each of which could produce a difference between environments by itself:

- history provenance;
- action role and task-line form;
- lexical overlap and the swapped object's mention status;
- observability;
- prior exposure to the environment's transcripts;
- model sets that differ after gating.

It also cannot test C2 against an established ALFWorld C2, because there is none.

**Training-origin design.** It admits that T1 cannot name the data responsible or speak for other lineages, that T2
cannot separate objective from data, and that preference and RL stages are outside the controlled-training budget. It
does not admit the following:

- three seeds cannot show that N matches the other arms;
- N and O change the evaluation distribution;
- three mid-training siblings are not a run-to-run scale for post-training or pretraining;
- "arises in pretraining" cannot meet its own sibling criterion before Dec 17;
- the SFT and DPO stage claims rest on one recipe family;
- the standardized effect can rise with competence through its denominator alone.
