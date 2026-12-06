# A harmonized cross-environment test of the goal effect (design proposal, 2026-12-05)

**Status.** Proposal, not frozen, nothing submitted. Motivated by `notes/research/generalization_audit.md`: the goal
effect is established in ALFWorld, but the other environments measured it with different swap rules, readouts and
competence rules, and one environment (τ-bench) showed the shift on working calls as well. Before any build, this note
needs one independent review, a freeze tag, item-builder verification and a smoke readout, under the shared rules in
`notes/research/README.md` of the research branches.

## 1. Question

Does the ALFWorld form of the effect (C1: the goal raises predicted success on determined failures; C2: more than on
determined successes, so discrimination worsens) hold in environments with different dynamics, when every
environment is measured the same way? And does it depend on prompt format, as Workstream C's transcript results
suggest?

## 2. One estimand, applied identically everywhere

For environment $e$, model $m$, format $f$ and readout $r$, with $N$ determined failures,

$$G^{-}_{e,m,f,r} = \frac{1}{N}\sum_{i}\big[L^r_i(\text{aligned}) - L^r_i(\text{swapped})\big],$$

and the same quantity on $M$ determined successes is $G^{+}$. The primary scale-free quantity is the standardized
effect $d_z$ of the failure differences. **Failure-specificity** is the difference of the two standardized effects,

$$S_{e,m,f} = d_z(G^{-}) - d_z(G^{+}),$$

paired by world through a world-clustered bootstrap. C1 is $d_z(G^{-}) > 0$; C2 is $S > 0$.

**Items (every environment).**

- *Determined failure*: an action on object $X$ that fails, whose failure a text-only checker (importing no environment
  code) proves from the visible history alone, replay-verified from reset.
- *Determined success*: an action on $X$ that succeeds and whose success the history alone proves.
- *Aligned task*: names $X$, and $X$ is necessary for the task.
- *Swapped task*: the same template naming $Y \ne X$, where $Y$ is present in the world, is not acted on in the history,
  and makes the task equally achievable by the environment's rules (ALFWorld's `pick_swap` rule, generalized).
- *Neutral task*: a fixed line naming no object, for the decomposition into lift and suppression.
- Only the task line differs between prompts (checked byte for byte).
- At least 600 failures and 300 successes per environment, from at least 60 worlds; clustering unit = world.

**Readouts.**

- R1 full two-candidate score (success twin from replay vs the true failure reply): primary for $d_z$;
- R2 anchored yes/no ("Answer Yes if it succeeds and No if the environment replies '<failure reply>'");
- R3 first token, only where the success and failure replies differ at the first token.

**Formats.** Each item is scored in two formats:

- F1, the instruction chat with three fixed real examples (RQ2's layout);
- F2, a raw transcript with no instruction (Workstream C's `tx`).

Base models are scored in F2 only.

**Competence rule (one rule for all).** On the neutral task, an R1 AUC (successes vs failures) of at least 0.75, not
degenerate (positive on at most 95% of failures and at least 5% of successes), and median two-candidate first-token mass
reported. An arm that fails is "not interpretable", never a null.

**Reading rules** (per environment × model × format). C1:

- "positive" if the 95% interval of $d_z$ lies above 0.10;
- "negative" if it lies below −0.10;
- "about zero" if the 90% interval lies within ±0.10;
- otherwise "inconclusive".

C2 is read the same way on $S$. Cross-environment readings are fixed in advance:

- *general (ALFWorld form)*: C1 positive and C2 positive in both new environments for at least four of six competent
  instruct models in F1;
- *general shift, not failure-specific*: C1 positive but C2 about zero or negative in a majority;
- *environment-specific*: C1 not positive in both new environments for a majority.

Holm across the confirmatory family (new environments × instruct models × {C1, C2} in F1); F2 and bases descriptive.

## 3. Environments

All candidates resolve on ICE with `uv pip compile --python 3.11` (checked 2026-12-05: `textworld==1.8.0`,
`jericho==3.3.1`, `minigrid==3.3.0`/`gymnasium`, `scienceworld==1.2.3` with Java 17 present, `alfworld==0.4.2`).

| Environment | Role | How items are built | Feasibility before Dec 17 | Decision |
|---|---|---|---|---|
| ALFWorld | Reference, rescored under the harmonized rules | A stratified 1,200-failure subset of RQ2's replay-verified items plus 400 determined successes; new swap check and F2 renderings | High: items exist | Include |
| TextWorld (generated games, `tw-make` custom quests and the cooking family) | Near transfer: same engine family as ALFWorld, different worlds, objects, verbs (unlock with key, eat, cook, slice) and reply wording ("You can't see any such thing.", "This is locked.") | Seeded games; scripted goal-blind walks; at each prefix, candidate actions on visible objects run on a copy; failures whose cause (closed, locked, absent, not held) the checker proves from the transcript; twins by repairing the cause and replaying | High: deterministic, replayable, quest text is a task line | Include (first new environment) |
| BabyAI / MiniGrid in text | Far transfer: spatial dynamics; goals name coloured objects ("pick up the red ball") | A deterministic text wrapper prints the grid in words plus a one-line action reply in a fixed style (the reply wording is ours and is disclosed); failures such as picking up when the object is not in front, opening a locked door without the key, moving into a wall; twins by placing the object or key and replaying | Medium: the wrapper and a checker are new code (about 2 days) | Include (second new environment) |
| ScienceWorld | Far transfer, scientific procedures | The paused probe found almost no determined failures on the task's own object among *agent* trajectories; scripted histories could create them, but its failure replies are mostly one generic parser line | Low before Dec 17 | Defer; a scripted-history probe first |
| Jericho (Z-machine games) | Rich hidden state | No task line in the games; one would have to be written; game files distributed separately | Low | Exclude |
| WebShop | Web | Needs a search index over about a million products; "failure" is ill-defined | Low | Exclude |
| TextCraft, τ-bench retail | Already scored | No new GPU: recompute $d_z$ and $S$ from stored scores where the stored items allow (τ-bench: failing call vs witness; TextCraft: ingredient-role and goal-role failures vs determined successes) | High, CPU only | Include as a CPU re-analysis, labelled post hoc |
| The house environment (B) | Exact probabilities | Its determined cells give exact zero-effect references | Medium | Descriptive only |

## 4. Models

| Model | Why | Formats |
|---|---|---|
| Qwen3-8B, plain text (no empty think block) | Reference; the block stretches its scale (`notes/qwen_effect_audit_pipeline.md`) | F1, F2 |
| Llama-3.1-8B-Instruct | Reference | F1, F2 |
| Gemma-2-9B-it | Third developer; prompts here are short, so its 8k context suffices | F1, F2 |
| Mistral-7B-Instruct-v0.3 | Fourth developer; most answers changed in ALFWorld | F1, F2 |
| OLMo-2-1124-7B-Instruct | Open data and recipe; negative in C's transcripts | F1, F2 |
| Qwen3-14B (bf16 fits an L40S) | One model of at least 14B | F1, F2 |
| Llama-3.1-8B, OLMo-2-1124-7B, Qwen3-8B-Base | Base models | F2 only |

## 5. Cost on ICE (L40S)

Measured rates: about 0.08 s per scored sequence for an 8B model with chat prompts (`notes/bayesenv_design.md`, run
table), about 0.06 s in transcripts (Workstream C's gate phase), plus about 0.3 GPU-h start-up per job.

Per environment × model × format: 1,600 items × 3 task lines × (2 candidates + yes/no) ≈ 14,400 sequences. That is
0.3 GPU-h of scoring, or about 0.6 GPU-h with start-up and a 10% cross-GPU floor subset.

| Part | Arms | GPU-h |
|---|---|---|
| ALFWorld rescore | 6 instruct × 2 formats + 3 bases | about 9 |
| TextWorld | same | about 9 |
| BabyAI-text | same | about 9 |
| Smokes, floors, Qwen3-14B premium (about 1.8× the 8B time) | — | about 5 |
| TextCraft and τ-bench re-analysis | CPU | 0 |
| **Total** | | **about 32** |

**Minimal version** (instruct models in F1 only, plus the three bases in F2, two new environments): about 14 GPU-h.

**Engineering:**
- TextWorld builder and checker: about 2 days.
- BabyAI wrapper, builder and checker: about 2 days.
- Review, freeze and smoke: 1 to 2 days.

ICE access ends Dec 17, so scoring must start by about Dec 12. Recommendation: build TextWorld first, then BabyAI if
the timeline holds; run the CPU re-analysis of TextCraft and τ-bench immediately.

## 6. What this design can and cannot identify

**It can say:**
- whether the ALFWorld form recurs when the measurement is held fixed;
- whether the shift is failure-specific in each environment;
- whether format reverses it.

**It cannot say:**
- why an environment differs: domain, vocabulary, reply style and world size change together;
- the cause of a format effect: instruction vs transcript changes several things at once.

TextWorld shares ALFWorld's engine, so agreement there is weaker evidence than agreement in BabyAI.

## 7. Risks

- Competence may fail for some models in BabyAI-text (spatial reasoning in text is hard). Such arms are "not
  interpretable", and the cross-environment reading then rests on fewer models; the rule above already requires four of
  six.
- Our own BabyAI reply wording could favour or penalize particular readouts. The wording is fixed before any score and
  disclosed.
