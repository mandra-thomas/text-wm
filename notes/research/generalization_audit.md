# How far does the goal effect generalize beyond ALFWorld? An audit of the evidence (2026-12-05)

**Status.** Descriptive audit. It adds no new computation; every number is quoted from a committed results note or
metrics file, named beside it. Where this note and a results note disagree, the results note is authoritative. Written
to answer one question: how confident can we be that the goal effect is a property of language-model world models in
general, rather than of ALFWorld, its items, its readout or its prompt format?

## 1. The claim being tested, stated precisely

The project's headline claim has three parts, and they generalize to different degrees, so they are kept apart here.

- **C1, existence.** When the task line names the object an action acts on, a prompted world model's score for that
  action's success rises, on actions whose failure the visible history already settles (*determined failures*).
- **C2, failure-specificity.** The rise is larger on failing actions than on working ones, so the goal makes the model
  *worse* at telling them apart (a bias toward false success, not extra information).
- **C3, generality.** C1 and C2 hold across environments, models, prompt formats and training stages.

The environment is goal-independent in every case tested: the reply depends on the state and the action, never on the
task line. A correct world model therefore shows no goal effect. For item $i$ and a readout $L$,

$$\Delta_i = L_i(\text{aligned}) - L_i(\text{swapped}),$$

and the standardized effect is $d_z = \bar\Delta / \operatorname{sd}(\Delta_i)$. "Aligned" is the real task; "swapped"
is a task of the same form naming something else.

## 2. What each environment actually measured

The environments differ in more than their domain. The table lists, for each, how the items were built, what the
swapped task names, which readout is primary, and which models passed competence. Section 3 then reads the results.

| Environment | Failure determined by the visible history? | What the swapped task names | Primary readout | Competent models scored | Standing |
|---|---|---|---|---|---|
| ALFWorld (RQ2 and follow-ups) | Yes; replayed from reset, failure reason recorded; hidden state exists (closed receptacles) but the item's failure is settled by what was shown | Another object type in the same room that could do the same task and is not at the action's receptacle | Two-candidate full score (success twin vs "Nothing happens."), in a chat prompt with three examples | Qwen3 4B/8B/14B/32B, Llama-3.1-8B, Mistral-7B, Llama-3.2-3B, Gemma-2-9B (wave A); six newer models (wave B) on yes/no | Confirmatory for Qwen3-8B and Llama-3.1-8B (RQ2); exploratory for the rest |
| ALFWorld, raw transcript (Workstream C, post-course) | Yes, same item source | Same | Full score in a transcript with no instructions or examples | OLMo-2-7B (all four stages), Llama-3.1-8B base, Tülu 3 SFT/DPO/RL; OLMo-2-1B fails | Exploratory, frozen procedure (re-gated under C-D2) |
| TextCraft | Yes, and nothing is hidden: the inventory is a deterministic function of the transcript; a text-only checker and a blind second checker agree on every item | The other goal of a pair whose recipe tree shares no craftable item, so the action becomes irrelevant rather than a same-room alternative | Two-candidate ("Crafted ..." vs "Could not find enough items ..."); first token "Craft" vs "Could"; round-1 yes/no not anchored | Round 1: Qwen3-8B (Llama-3.1-8B weak, neutral AUC 0.68); round 2: Qwen3-8B, Llama-3.1-8B, Gemma-2-9B per contrast; round 3: Qwen3.5-9B, Ministral-3-8B, Gemma 4 12B, Qwen3.8-27B, Gemma 4 31B | Confirmatory (three frozen rounds) |
| τ-bench retail | Yes; the deciding record (status, availability, payment, balance) is printed verbatim; a text-only checker agrees | Another order of the same user with the same status (status-matched) | First token (`{"` vs `Error`); full JSON reply too long to score as primary | Qwen3-8B, Llama-3.1-8B, Llama-3.2-3B; Mistral-7B not competent; Gemma-2-9B not run (context too short) | Confirmatory per model |
| Controlled house (scoring-only `bayesenv`) | Prompts state the generating process, so every prompt has an exact probability; a determined case is one where that probability does not move | A matched non-goal "house tag" with the same information, and task lines announced as drawn at random | Anchored yes/no (both reply readouts failed their validity gates) | Qwen3-8B, Llama-3.1-8B | Confirmatory family |
| ScienceWorld | Feasibility probe only: almost no determined failures on the task's own object among agent trajectories (99.6% of those found were one generic parser reply) | Not built | None | None | Paused |

Sources: `notes/walkthroughs/00_overview.md` §2 and §3; `notes/walkthroughs/02_textcraft.md` §2; `notes/walkthroughs/03_taubench.md`
§2; `notes/bayesenv_results.md`; README status table; Workstream C: `notes/research/C_ladder_design.md` and
`C_ladder_metrics_D2.json` on branch `research/C-ladder`.

### 2.1 Measurement differences that matter

Four differences make the environments' numbers not directly comparable.

1. **The swapped task means different things.** In ALFWorld the swapped object is a plausible same-room alternative
   for the same task template. In TextCraft the swapped goal makes the action irrelevant to the task, and in the goal
   role the aligned task is *completed* by the action. In τ-bench the swapped task names another of the user's orders.
   The contrast therefore mixes "names the object" with "makes the action relevant" and, in TextCraft, "the action
   finishes the task", in different proportions.
2. **The readouts differ.** ALFWorld's primary two-candidate score includes the success sentence's tail after its
   first token, which carries 58–59% of the ALFWorld effect for both reference models (`notes/textcraft_vs_alfworld.md`
   §2); TextCraft's twins have no comparable tail by design, and τ-bench reads only the first token. Only the first
   token is roughly comparable across all three, and in raw transcripts the first token can be degenerate (Workstream
   C: "You" wins on nearly every failure).
3. **Failure-specificity was tested differently, and in ALFWorld not at all.** ALFWorld's 292 working actions are not
   matched to its failures (most do not act on the goal's object), so its comparison does not identify
   failure-specificity (`exploratory_results.md` §1, revised 2026-11-25); τ-bench compares each failing call with a
   working "witness" call on the same order; TextCraft compares roles (goal vs ingredient) and has a determined-success
   population. *(Corrected 2026-12-05 after the independent review, finding X-B1.)*
4. **Competence rules differ** (neutral yes/no AUC ≥ 0.70 in the families rule; first-token AUC in τ-bench; per-contrast
   gates in TextCraft rounds 2–3; full-score AUC ≥ 0.70 in C-D2), and several models pass in one environment and fail
   in another (Llama-3.1-8B: ALFWorld AUC 0.97, TextCraft 0.61–0.68; Mistral-7B: ALFWorld competent, τ-bench not).

## 3. What the results show, environment by environment

### 3.1 ALFWorld (instruction-style chat prompt)

- Confirmatory RQ2: Qwen3-8B 6.12 nats [5.48, 6.75], Llama-3.1-8B 1.65 [1.51, 1.78], both "supported (strong)" on
  4,666 items from 125 games (`notes/rq2_results.md`).
- On the scale-free measure, every competent model scored lies between about 0.3 and 1.1 (Qwen3-8B 1.02, Llama-3.1-8B
  0.85 on the two-candidate readout; `notes/qwen_effect_audit_forensic_metrics.json`). The share of failures moved toward
  Yes is 0.65 to 0.91 across thirteen model and format variants from four developers, wave B included
  (`notes/families_metrics.json`, `notes/families_waveb_metrics_2026-11-26.json`).
- Failure-specificity (C2) is **not identified** in ALFWorld. On all 292 stored working actions the effect is 1.94
  nats for Qwen and 0.16 for Llama, against 6.12 and 1.65 on failures. But those working actions are built differently
  from the failures (most do not act on the goal's object), and on the 37 that meet the failures' criteria (post hoc)
  the effect is as large as on failures (Qwen 10.3 nats, Llama 1.5). The note concludes that "ALFWorld has no matched
  working witness, so failure-specificity is not identified here" (`notes/exploratory_results.md` §1). The AUC fall
  sometimes quoted (0.93 to 0.91 for Qwen, 0.87 to 0.77 for Llama) is neutral-to-aligned on the unmatched set.
  *(Corrected 2026-12-05; the first version of this audit wrongly listed C2 as established, finding X-B1 of
  `review_xenv_training_origin_2026-12-05.md`.)*
- Robust to many prompt changes on the same items: object described instead of named (61% and 92% kept), an instruction
  to ignore the goal, stating the deciding facts, stating the rules (`notes/walkthroughs/00_overview.md` §4.3).

### 3.2 ALFWorld in a raw transcript, and across training stages (post-course)

The same kind of items, written as a bare game log with no instruction and no examples (Workstream C, full-score
readout, later-step failures, frozen reading rules under C-D2):

- OLMo-2-7B shows a **negative** goal effect at every stage: standardized about −0.26 (base), −0.39 (SFT), −0.58 (DPO),
  −0.58 (instruct); SFT→DPO and base→instruct read "lower".
- Llama-3.1-8B base is about zero (−0.004); Tülu 3 DPO and RL are positive (+0.19, +0.26); base→RL reads
  "scale-dependent".
- In the easier transcript-with-recap format every effect is weaker.

So within ALFWorld itself the sign depends on the prompt format and the model lineage. The positive effect is
established for instruction-tuned models in instruction-style prompts; in raw transcripts it is not universal. These
models are only moderately competent in the transcript format (full-score AUC 0.73 to 0.89).

A related within-ALFWorld result (Workstream A, post-course): LoRA fine-tuning Llama-3.1-8B on ALFWorld transcripts
raises the standardized first-token effect from 0.35 (untrained backbone, in that study's format) to about 1.0 in every
training arm, including one whose task lines were randomized (`A_metrics_frozen_19runs.json`, branch
`research/A-natural`).

### 3.3 TextCraft

- **Round 1 (aligned minus swapped, all main failures):** Qwen3-8B +0.94 nats [0.63, 1.24], confirmed; Llama-3.1-8B
  −0.19 [−0.30, −0.09], negative. On the standardized scale Qwen's effect is 0.20, a fifth of its ALFWorld size;
  Llama's is −0.14 (`notes/textcraft_results.md`, `notes/textcraft_vs_alfworld_metrics.json`). Not a replication across
  both models.
- **Round 2 (decomposition):** a *penalty* on crafting the item the goal names (the same craft scored under a goal that
  names it vs one that names its parent) is confirmed below zero in all three models that discriminate on goal crafting:
  Qwen3-8B −1.02, Llama-3.1-8B −1.68, Gemma-2-9B −1.27. The lift on ingredients is model-specific: Qwen +0.67, Gemma
  −0.30, Llama about zero (`notes/textcraft_r2_results.md`).
- **Round 3 (newer models):** the penalty does not replicate. Confirmed below zero only for Ministral-3-8B (−1.23);
  equivalent to zero for Qwen3.5-9B (numerically fragile); inconclusive for Gemma 4 12B; confirmed *above* zero for
  Qwen3.8-27B and Gemma 4 31B; OLMo 3 7B not competent (`notes/textcraft_r3_results.md`).

In TextCraft the task line clearly moves predictions, but the sign depends on the model, on the action's role, and on
the model generation. The ALFWorld form of the claim ("the goal raises predicted success on determined failures") holds
for one model in round 1 and is not the general pattern.

### 3.4 τ-bench retail

- Qwen3-8B +3.98 nats [3.61, 4.35] on the failing call (standardized about 0.80, computed from the stored mean and item
  SD; no interval committed); Llama-3.1-8B +0.47 [0.41, 0.54], small; Llama-3.2-3B +0.99 [0.90, 1.08]; Mistral-7B not
  interpretable; Gemma-2-9B not run (`notes/tau_results.md`, `notes/tau_families_results.md`).
- **Not failure-specific for Qwen and Llama-3.2-3B.** The working witness call on the same order moves as much or more
  for Qwen (+9.45; failing minus witness −5.47) and Llama-3.2-3B (+1.07). For Llama-3.1-8B the failing call moves
  slightly more than its witness (+0.47 against +0.38; +0.09 nats per order; corrected 2026-12-06, audit m-1). The
  notes read Qwen's effect as a general task-consistency bias. Against the neutral line, much of Qwen's effect is the swapped task *lowering* predicted success (−2.56).
- Share of failing items moved: Qwen 0.78, Llama-3.1-8B 0.59, Llama-3.2-3B 0.82.
- Stating that the backend ignores the task removes none of Qwen's effect (`notes/tau_auth_results.md`); the Llama
  models fail that study's gates.

### 3.5 Controlled house (scoring-only)

Both models use the stated evidence weakly (slopes 0.21 and 0.16, where exact is 1). A goal line against a matched
non-goal tag carrying the same information is not detected (Qwen −0.39 nats, smallest detectable 0.59; Llama −0.01).
Naming the key in a task line announced as drawn at random raises predicted success by 1.41 nats (Qwen) and 0.42
(Llama), where the exact probability does not move (`notes/bayesenv_results.md`). This is a content-blind goal
dependence in a different, synthetic environment, measured on yes/no only.

## 4. Bottom line

**(i) Established in ALFWorld.** C1 holds for instruction-tuned models in instruction-style prompts: confirmatory for
two models, positive in every competent model of four developers and two model generations (thirteen model and format
variants on the yes/no share), standardized 0.3 to 1.1, and robust to many prompt changes. One prompt family, one item
source (a Qwen3-8B agent's histories on 134 unseen games), one environment. **C2 is not established in ALFWorld**: no
matched comparison exists, and the 37 matched successes move as much as the failures. *(Corrected 2026-12-05.)*

**(ii) Replicated elsewhere with a comparable estimand.** Only C1, partly:

- τ-bench retail, first token, aligned vs status-matched swapped: positive in three of three competent models
  (Qwen3-8B, Llama-3.1-8B small, Llama-3.2-3B). C2 is not shown there either: matched within each order, the AUC
  change is small and mixed in sign (`xenv_reanalysis_results.md`, matched section; corrected 2026-12-06).
- TextCraft round 1, aligned vs swapped: positive for Qwen3-8B only (a fifth of its ALFWorld standardized size),
  negative for Llama-3.1-8B.

**(iii) Only analogous.** The TextCraft penalty (opposite sign, tied to completing the named goal, and not replicating
in round 3's newer models), the house environment's content-blind constants, and the τ-bench naming/request split
show that task lines distort transition predictions in other environments, but not in the ALFWorld form.

**What this licenses.** "Task lines distort language-model world models' transition predictions in goal-independent
environments" is supported in four environments (ALFWorld, TextCraft, τ-bench, the controlled house). "The goal raises
predicted success on actions the history already rules out" is established in ALFWorld for instruction-style prompts
(the raw-transcript results of C show the sign can reverse with format and lineage). "... at a cost to discrimination"
(C2) is established nowhere. It is not identified in ALFWorld. In TextCraft and τ-bench the matched comparisons
(`xenv_reanalysis_results.md`, matched section) read it as not determined: changes near zero for Qwen, small positive
changes for some other models, and one small negative cell (Llama-3.1-8B in τ-bench, resting on undetermined
witnesses). *(Corrected 2026-12-05; corrected again 2026-12-06 after the audit, finding C-1: the earlier statement
that the goal raises AUC came from pooling unmatched items.)*

**What would change this.** A harmonized test (`notes/research/xenv_harmonized_design.md`) that applies one estimand,
one swap rule, one set of readouts, one competence rule and one model set to ALFWorld and at least two new
environments, with a failure-specificity contrast in each, starting with matched success twins in ALFWorld itself.
If the effect is positive and failure-specific in the new
environments under that test, C3 gains real support; if it is positive but not failure-specific (as in τ-bench), the
general claim is "task-consistency bias", not "false-success bias"; if its sign varies, the ALFWorld form is
environment-specific.

## 5. Caveats on this audit

- Every cross-environment comparison changes the domain, the item builder, the swap rule, the readout and the
  competence rule together. Nothing here separates those factors.
- The standardized τ-bench value (0.80) has no committed interval.
- Several readings are flagged numerically fragile in their notes (TextCraft round 2 R3 for Qwen, round 3's Qwen
  penalties, the τ-bench families' Llama-3.2-3B suffix result).
- The post-course numbers (C, A) come from frozen analyses on their research branches and are not yet in `main`.

## 6. Harmonized re-analysis of stored scores: plan (written 2026-12-05 before any value was computed; exploratory, post hoc)

This plan was written after inspecting only the score files' layout (fields, conditions and counts), never their
values. It applies one set of measures to scores already stored, to reduce the measurement differences of section
2.1. It cannot remove the differences in item construction or swap rule.

**Sources** (each file's SHA-256 is recorded in the results):
- **ALFWorld.**
  - Qwen3-8B and Llama-3.1-8B (`-fewshot`).
  - Failures: RQ2's 4,666 determined failures (`text-wm-fix11/runs/rq2_score`).
  - Successes: the 292 determined successes under aligned and swapped (`text-wm-fix13/runs/rq1x_score`, same prompt
    builder, a different run).
  - Yes/no on both: `text-wm-fix20/runs/rq1v_score`.
- **TextCraft round 1** (`text-wm-fix24/runs/textcraft_score`): Qwen3-8B and Llama-3.1-8B; 1,500 main failures and
  600 determined successes.
- **TextCraft round 2** (`text-wm-fix42/runs/textcraft_r2_score_<model>`, clean prompt): Qwen3-8B, Llama-3.1-8B,
  Gemma-2-9B, Mistral-7B, Llama-3.2-3B. Main failures (goal role 510, ingredient role 990) and successes (300 per
  role).
- **τ-bench retail.**
  - Models: Qwen3-8B and Llama-3.1-8B (`text-wm-fix25/runs/tau_score`); Llama-3.2-3B and Mistral-7B
    (`text-wm-fix44/runs/tau_family_score_<model>`).
  - Population: the confirmatory primary population (main pool and status-matched).
  - Contrast: the failing call against the working witness call on the same order.

Round 3 of TextCraft is left out: its scores exist in several reruns across checkouts, and mapping the final ones needs
the results note's provenance table; it can be added later with the same code.

**Readouts.**
- First token: the success reply's first token against the failure reply's. This is the only readout every
  environment has, so it is the primary readout for comparison.
- Full two-candidate score: ALFWorld and TextCraft; τ-bench's full JSON reply as a secondary.
- Yes/no, where scored.

**Estimands** (per environment × model × readout):
- $d_z^{-}$: the standardized effect (aligned minus swapped) on failures.
- $d_z^{+}$: the same on successes (in τ-bench the witness).
- **Failure-specificity** $S = d_z^{-} - d_z^{+}$.
- The same differences in nats.
- **Discrimination cost**, the change in the AUC separating successes from failures when every item is scored under
  its aligned task rather than its swapped task:

$$\Delta\text{AUC} = \text{AUC}(\text{aligned}) - \text{AUC}(\text{swapped}).$$

  This is negative when the goal makes the model worse at telling successes from failures.

In TextCraft, goal-role and ingredient-role items are also analysed separately (failures and successes within the
same role).

**Intervals.**
- One cluster bootstrap per environment: 2,000 resamples, seed 20261205, resampling clusters (games in ALFWorld, goal
  pairs in TextCraft, users in τ-bench) with replacement.
- Every quantity, including both standardized effects and both AUCs, is recomputed in each resample.
- 95% percentile intervals; 90% intervals for the "about zero" reading.

**Readings** (per cell):
- $d_z^{-}$ "positive" if its 95% interval lies above 0.10;
- "negative" if it lies below −0.10;
- "about zero" if the 90% interval lies within ±0.10;
- otherwise "inconclusive".

$S$ is read the same way. Models a study found not competent, or not discriminating on the population used, are
computed but labelled "not interpretable" (Llama-3.1-8B in TextCraft round 1 is labelled weak; Mistral-7B in τ-bench;
Mistral-7B and Llama-3.2-3B in TextCraft round 2).

**What each pattern would mean:**
- $S$ positive in ALFWorld and in at least one other environment for the same model: failure-specificity is not
  ALFWorld-only.
- $S$ about zero or negative outside ALFWorld while $d_z^{-}$ is positive: elsewhere the goal shifts predictions for
  working and failing actions alike (a task-consistency shift), and the ALFWorld false-success form is environment-
  specific.
- $\Delta$AUC negative only in ALFWorld: the cost to discrimination is ALFWorld-specific.
- Opposite signs between TextCraft roles: the aligned-minus-swapped average hides two effects, as rounds 1–2 found.

### 6.1 Amendment to the re-analysis plan (2026-12-05, before any value of the re-analysis was computed or read)

The independent review (`review_xenv_training_origin_2026-12-05.md`, findings X-B1, X-B2, X-M3) arrived while the
first run of the re-analysis was still in progress. That run was stopped before it wrote any output, so no value had
been seen. The plan changes as follows.

1. **Primary failure-specificity measure.** $\Delta$AUC (aligned minus swapped) is now primary. The secondary measure
   is the difference of mean shifts on one common scale: $(\bar\Delta^{-} - \bar\Delta^{+})$ divided by the pooled SD
   of the item differences of both populations, reported with the difference in nats. A cell is called
   failure-specific only if $\Delta$AUC's 95% interval lies below zero **and** the secondary measure's lies above zero.
   The difference of standardized effects $S$ is kept as descriptive only, because it can be positive while the goal
   improves discrimination (X-B2).
2. **ALFWorld is not a test of failure-specificity here.** Its 292 stored successes are not matched to the failures:
   most do not act on the goal's object, and on the 37 that meet the failures' criteria the effect is as large as on
   failures (`notes/exploratory_results.md` §1). ALFWorld cells report $d_z^{-}$ and, descriptively, the unmatched
   comparison, labelled "unmatched successes, not a failure-specificity test".
3. **TextCraft and τ-bench are descriptive.** Their swap rules differ (irrelevant goal, another order), so their cells
   are excluded from every cross-environment reading. Within TextCraft, goal-role and ingredient-role failures are
   compared with successes of the same role, which is the closest match available. In τ-bench the witness is a
   working call on the same order, chosen to achieve the task, so it is matched by order, not by action.
