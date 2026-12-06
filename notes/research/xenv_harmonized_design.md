# A harmonized cross-environment test of the goal effect (design proposal, revised 2026-12-05)

**Status.** Proposal, revised after the independent review
`notes/research/review_xenv_training_origin_2026-12-05.md` (the first version is at commit 1d752c2). It is not
frozen and nothing is submitted. Section 9 responds to every blocking and should-fix finding. Before any build that
uses GPU time, it needs:
- a re-review of this revision;
- a freeze tag;
- builder verification, including a blind second checker;
- a smoke readout that reports only competence, masses, lengths and timing.

The shared rules are in `notes/research/README.md` of the research branches. Compute is in section 8 and in the
shared table of `training_origin_design.md` §7.

## 1. Question, restated after the review and the re-analysis

The project's two candidate claims:

- **C1, shift on failures.** When the task line names the object an action acts on, a world model's predicted success
  rises for actions whose failure the visible history already settles.
- **C2, discrimination cost.** That rise is larger on failing than on matched working actions, so the goal makes the
  model worse at telling them apart.

What is known:
- **C1** is established in ALFWorld for instruction-tuned models in instruction-style prompts.
- **C2** is **not established anywhere.**
  - ALFWorld has no matched working actions. On the 37 post hoc matched successes the effect is as large as on
    failures (`exploratory_results.md` §1).
  - In TextCraft and τ-bench, matched comparisons (`xenv_reanalysis_results.md`, matched section, post hoc) read it
    as not determined: near zero for Qwen and mixed elsewhere. *(Corrected 2026-12-06: the earlier "the goal raises
    AUC" came from pooling unmatched items, audit C-1.)*

The study therefore asks, in order:

1. **Stage X1, ALFWorld.** Is there a discrimination cost when each failure is compared with a matched success, the
   same action on the same object at the same step made to work?
2. **Stage X2, TextWorld.** Does C1 hold, and is there a discrimination cost, in a second environment measured the
   same way, with the same kind of history policy and the same task-line form?

BabyAI is a separate, later study (section 7).

## 2. Estimands, applied identically

For each environment, model and readout, write $\Delta_i$ for an item's aligned-minus-swapped difference.

- **C1:** the standardized effect on later-step failures,

$$d_z^{-} = \bar\Delta^{-} / \operatorname{sd}(\Delta^{-}_i),$$

  reported with the mean in nats, the share of items moved and the rank gain (the readings use $d_z^{-}$).
- **C2, primary:** the discrimination cost

$$\Delta\text{AUC} = \text{AUC}(\text{successes vs failures} \mid \text{aligned}) - \text{AUC}(\cdot \mid \text{swapped}),$$

  with worlds resampled jointly for both populations. Negative means the goal hurts discrimination.
- **C2, secondary:** the difference of mean shifts on one pooled scale,

$$D = (\bar\Delta^{-} - \bar\Delta^{+}) / s_{\text{pooled}},$$

  where $s_{\text{pooled}}$ is the pooled SD of the item differences of both populations. Positive means failures
  moved more.
- **Descriptive only:** the difference of standardized effects, which can be positive while discrimination improves
  (review X-B2).

**Readings per cell** (95% intervals; 90% intervals for equivalence):

- C1: "positive" if the interval lies above 0.10; "negative" if below −0.10; "about zero" if the 90% interval lies
  within ±0.10; otherwise "not determined".
- C2:
  - "discrimination cost" if $\Delta$AUC lies below zero **and** $D$ above zero;
  - "favours successes" if both are reversed;
  - "no cost at this resolution" if the 90% interval of $\Delta$AUC lies within ±0.02 and that of $D$ within ±0.15;
  - otherwise "not determined".

The equivalence margins are fixed now; section 4 says how attainable they are.

**Multiplicity.**
- Each superiority label uses a one-sided bootstrap p-value against its margin, Holm-adjusted within the stage's
  primary family (primary-set models × {C1, C2}).
- Equivalence labels use two one-sided tests at the same level, Holm-adjusted separately, as in TextCraft round 3.

**Per-environment summary across models.** A random-effects mean of $d_z^{-}$ and of $\Delta$AUC over the
**primary set**, with its interval. The primary set is the models that pass competence in every environment of the
stage; other models are descriptive. That summary is read with the same zones as a single cell. Per-model labels are
secondary.

**Cross-environment outcomes, exhaustive** (after X2):

- **"Shift with discrimination cost in both"**: C1 positive and C2 "discrimination cost" in both environments' summaries.
- **"Shift without discrimination cost"**: C1 positive in both; C2 "no cost" or "favours successes" in at least one,
  and "discrimination cost" in neither.
- **"Environment-specific"**: C1 positive in one environment and "about zero" or "negative" in the other.
- **"Not determined"**: anything else.

**One-environment reading (X1 alone).** The ALFWorld summary's C1 and C2 labels are reported as they are. No
cross-environment statement is made.

## 3. Items, task lines and histories

### 3.1 X1: ALFWorld with matched success twins

**Failures.**
- RQ2's replay-verified determined failures, restricted to later steps (history length at least 1).
- Up to 3 per game, sampled with seed 20261205 and stratified by verb, from all available games.
- RQ2 covers 125 games with failures, which gives about 375 failures. Step-0 failures form a separate stratum of up to
  1 per game, reported apart.

**Success twins** (new builder, CPU). For each failure:
1. Repair the state so that the same action on the same object succeeds. If the receptacle is closed, an `open` step is
   inserted; if the object is elsewhere, the agent's earlier `go to` is replaced so that it arrives where the object is;
   other repairs follow the same rule.
2. Make the repair **visible in the history**: the inserted or changed step's observation shows the opened receptacle
   or the object.
3. Replay from reset on the original AgentGym server (alfworld 0.3.3, TextWorld 1.7.0, as RQ2), never the 0.4.2
   package.
4. A twin is kept only if:
   - the replay reproduces the history;
   - the action succeeds;
   - the text-only determination checker proves success from the visible history;
   - its history length differs from the failure's by at most one step.
5. Report how many twins pass, by verb and failure cause. A failure without a passing twin stays in the C1 population
   but leaves the C2 pairs.

**Task lines.** RQ2's aligned and swapped lines, unchanged (`pick_swap`). The neutral line is "Your task is to:
explore the room." (RQ2's). For each item, record:
- whether the swapped object is mentioned in the visible history;
- the token overlap between the task line and the action.

A **mention-matched stratum** (swapped object mentioned at least once) is reported (X-S9).

**History provenance.** RQ2's Qwen3-8B agent, for both failures and twins. X1 compares failures with twins within one
provenance, so provenance cannot create a C2 difference there.

### 3.2 X2: TextWorld, with a harmonized policy and task-line form

**Worlds.** `tw-make` custom games, 200 worlds with at most 3 test items each. The quest is reduced to a single
goal-object task.

**Task-line template**, the same grammatical form as ALFWorld's, naming one object and making no claim about where it
is:

- ALFWorld: "Your task is to: put a clean apple in fridge."
- TextWorld: "Your task is to: put the red key in the chest."
- No step-by-step instructions and no location phrases. The TextWorld cooking family is not used: its task line names
  no ingredient (X-B3).

**History policy.** Workstream A's *same-information* scripted policy (goal-directed, exploration rate 0.2, sees only
what the model sees) is ported to TextWorld. ALFWorld's comparison population for X2 is rebuilt from the same policy's
held-out trajectories (A's `S_eps0.2` pool), so both environments' histories come from one policy class (X-B4). RQ2's
agent-provenance items remain X1's population only.

**Role.** Every item is coded as one of:
- *intermediate*: an action on the named object that is a step toward the task (take, open, go to);
- *completing*: the action finishes the task;
- *prerequisite*: an action on another object needed first, such as fetching a key.

The **primary population is intermediate-role later-step items** in both environments. Completing-role items are a
separate stratum, because that is the role whose sign reversed in TextCraft (X-B3).

**Matched successes.** The same twin construction as X1, done by replay in TextWorld 1.8.0. Failures and twins are
built in the same job.

**Failure replies.** TextWorld's replies name the cause ("This is locked.", "You can't see any such thing."). The
continuation part of R1 is therefore reported by failure cause (X-S3).

## 4. Sizing (from RQ2's item-level scores; CPU, 2026-12-05)

Games were resampled from RQ2's 125, with $k$ items each. Across 400 replications the SD of $d_z^{-}$ was:

| Worlds × items per world | Qwen3-8B first token | Qwen3-8B two-candidate | Llama-3.1-8B first token | Llama-3.1-8B two-candidate |
|---|---|---|---|---|
| 60 × 10 | 0.051 | 0.074 | 0.052 | 0.058 |
| 108 × 3 | 0.045 | 0.072 | 0.058 | 0.059 |
| 150 × 4 | 0.040 | 0.058 | 0.045 | 0.048 |
| 200 × 3 | 0.036 | 0.053 | 0.046 | 0.048 |

At about 0.05, a 95% interval is about ±0.10. So "positive" needs a point estimate of about 0.20 or more, and "about
zero" needs a point estimate within about 0.02 of zero. These are better than the review's crude estimate (about 0.10),
because the within-game correlation of ALFWorld's instruction-format items is lower than C's transcript items implied.

For C2, the stored re-analysis gives $\Delta$AUC intervals of ±0.01 to ±0.02 with 4,666 failures and 292 successes,
and ±0.01 to ±0.03 with 1,500 and 600 in TextCraft. With about 375 pairs in X1 the interval is expected near ±0.03,
so the ±0.02 equivalence margin is reachable only if the estimate is near zero. This is stated up front. The smoke
run's projection is reported before the full run.

## 5. Readouts and formats

**Readouts.**
- R1, the full two-candidate score, split into its first token and its continuation (both reported in every
  environment).
- R2, the anchored yes/no question. It is co-primary with R1, because it is the only readout with the same form
  everywhere, and it carries a validity gate: aligned and neutral masses at least 0.5, and not degenerate.
- R3, the first token, only where the two replies differ at the first token, reported by failure cause.

**Formats.**
- F1, the instruction chat with three fixed real examples (RQ2's layout), is primary.
- F2, the raw transcript, is scored for X1 only, for the three base models and for Qwen3-8B and Llama-3.1-8B. It is
  descriptive.

**Prefix caching.** The two candidates and the yes/no question share the prompt prefix. The scorer must reuse the
cached prefix, as the `bridge` study's routine did. If it does not, costs are the upper figures of section 8.

## 6. Models

| Model | Developer | F1 rendering | Notes |
|---|---|---|---|
| Qwen3-8B | Alibaba | chat template with the empty think block, as RQ2 (primary); plain text (secondary) | the block stretches nats but not $d_z$ |
| Llama-3.1-8B-Instruct | Meta | chat template | RQ2 reference |
| Mistral-7B-Instruct-v0.3 | Mistral | chat template, system text in the first user turn | — |
| Gemma-2-9B-it | Google | chat template, eager attention, no system role | items longer than its 4,096-token sliding window are excluded and counted |
| OLMo-2-1124-7B-Instruct | AI2 | chat template | open data; negative in C's transcripts |
| Llama-3.1-8B, OLMo-2-1124-7B, Qwen3-8B-Base | base models | F2 only | descriptive |

That is five developers with one instruct model each, so no developer counts twice.

**Competence.** The neutral-task R1 AUC must be at least 0.70 (the rule used across the project), with 0.75 as a
sensitivity analysis. Under 0.75, C's measured values would remove the OLMo-2-7B base (0.728) and the Llama-3.1-8B
base (0.725) in transcripts (X-S1).

## 7. What this design cannot identify

- **Within X2:**
  - domain, vocabulary, reply style and world size;
  - observability: closed receptacles in both, but TextWorld rooms print more;
  - prior exposure: ALFWorld and TextWorld transcripts are public and may be in pretraining data.
- **Partly controlled:**
  - action role (primary population fixed, others stratified);
  - task-line form (one template);
  - lexical overlap and the swapped object's mention status (recorded and stratified, not equalized);
  - history provenance (one policy class in X2, but X1 uses agent provenance).
- **Model sets after gating:** the primary set is defined across environments, so the set does not change with the
  environment, but it may be small.
- **Not separated:**
  - researcher-built twins against naturally occurring successes;
  - format effects (F2 is descriptive).
- **BabyAI.** It would add spatial dynamics but changes the action interface and relies on reply wording we would
  write. It is a separate later study with its own freeze, not a branch of this one (X-S6, X-S7).

## 8. Cost (corrected)

Rates:
- ALFWorld-length F1 prompts: 0.15 to 0.26 s per pass (wave A families; `rq2_score`).
- Transcripts: about 0.06 s (C).
- Start-up and floors: about 0.3 GPU-h per job.

**X1.**
- Passes: about 375 failures + about 375 twins + about 125 step-0 items, × 3 task lines (aligned, swapped, neutral) ×
  3 passes (two candidates and yes/no), so about 8,100 passes per model.
- Per F1 arm: 0.35 to 0.6 GPU-h, plus 0.3.
- Six F1 arms (five models plus Qwen plain text): about 4 to 5.5 GPU-h.
- F2 arms (five): about 1.5 to 2 GPU-h.
- **X1 total: about 5.5 to 7.5 GPU-h**, about 1 day of builder work (twins), and about 1 day of review, freeze and
  smoke.

**X2 (TextWorld).**
- Passes: 600 failures + 600 twins × 3 lines × 3 passes, so about 10,800 per model.
- Per F1 arm: 0.45 to 0.8 GPU-h, plus 0.3; five models make about 4 to 5.5 GPU-h.
- The ALFWorld policy-matched comparison set adds the same again.
- **X2 total: about 8 to 11 GPU-h**, plus 3 to 4 days of engineering: port the policy, build items and twins, write the
  checker and the blind second checker.

**Stop rule.** If a smoke projection exceeds the stage's budget in the shared table (`training_origin_design.md` §7),
nothing more is submitted.

**Timeline.** ICE access ends Dec 17, and outputs must be copied off and checksummed first. X1 fits. X2 fits only if
its freeze is reached by about Dec 11; otherwise it is deferred whole, not run in part.

## 9. Response to the review

| Finding | Response |
|---|---|
| X-B1 C2 not established in ALFWorld; matched successes do not exist | Adopted. The audit is corrected (§3.1, §4). C2 is now a test, and X1 builds matched success twins as the first GPU item. ALFWorld is not costed as "items exist". |
| X-B2 $S$ can be positive while discrimination improves | Adopted. $\Delta$AUC is primary, the pooled-scale difference $D$ secondary, and both must agree; $S$ is descriptive. The stored re-analysis uses the same rule (plan amendment §6.1, before any value). |
| X-B3 task line means different things | Adopted. One template naming one object without location claims; cooking games dropped; role coded, with intermediate role primary and completing role a stratum; overlap and mention recorded. BabyAI moved out of this study. |
| X-B4 different history policies | Adopted for X2: one policy class (A's same-information policy) in both environments. X1 is within-ALFWorld and within-provenance. Provenance is listed among the limits. |
| X-B5 unattainable outcomes, ambiguous rule | Adopted. 200 worlds × 3 items for X2; sizing measured from RQ2 (section 4); a "not determined" outcome; exhaustive outcomes; the primary set defined across environments; a random-effects summary primary, labels secondary; a reading for X1 alone. |
| X-S1 competence threshold | Adopted: 0.70 primary, 0.75 sensitivity, with the arms each removes. |
| X-S2 strata | Adopted: later-step primary, step 0 separate, ALFWorld sampling rule and seed fixed (§3.1). |
| X-S3 readouts not comparable | Adopted: R1 split into first token and continuation, by failure cause; R2 co-primary with a validity gate. BabyAI wording is no longer an issue here. |
| X-S4 multiplicity | Adopted: one-sided p against margins, Holm for superiority and separately for equivalence. |
| X-S5 cost | Adopted: costs recomputed at ALFWorld rates; prefix caching required; smoke stop rule. |
| X-S6 timeline | Adopted: X1 first; X2 only if frozen by about Dec 11; BabyAI a later study. |
| X-S7 open choices | Adopted: every open choice listed is fixed at the freeze. The smoke reports no contrast. The TextCraft and τ re-analysis was run before this freeze, is labelled so, and counts toward no reading. |
| X-S8 model set | Adopted (section 6). |
| X-S9 swapped-object salience | Adopted: mention recorded; mention-matched stratum reported. |
| X-S10 unidentified factors | Adopted (section 7). |
| X-M1 package versions | Adopted: original AgentGym server for ALFWorld. |
| X-M2 neutral lines | Adopted: fixed per environment; lift and suppression decomposition marked not comparable across environments. |
| X-M3 re-analysis excluded from readings | Adopted (`xenv_reanalysis_results.md`). |
