# W2s2: the shortcut test in a coded world (design, 2026-12-13)

**Status: post hoc, NOT approved, NOT frozen, nothing run.** W2s2 was decided after W2s's results and follow-up had been
read (`W2s_results.md`, `W2s_followup.md`), so everything here is labelled post hoc. Its primary reading is
confirmatory only in the narrow sense that it is fixed here, before any coded run exists, for a new question on new
data. This note turns the proposal (`W2s2_coded_world_proposal.md`) into a full design. The owner's sprint (item 4)
asked for independent methodological review, implementation and competence-gate design; the coordinator freezes and
submits only after the owner approves an allocation from the shared 6 GPU-h pool.

**Code** (branch `research/W2s2`, created from `research/W2-format-acq` where W2 and W2s live):
- `wf/research/w2s2/coding.py`: the codebook and the coding transform, and W2s's construction run on coded data;
- `wf/research/w2s2/config.py`: seeds, run order, gate thresholds;
- `wf/research/w2s2/run.py`: a copy of W2s's runner with the differences listed in its header;
- `scripts/research/W2s2_codebook.py` (generates the codebook literal), `W2s2_check.py` (CPU data gate),
  `W2s2_calib_gate.py` (competence gate), `W2s2_analysis.py` (analysis and report), `W2s2_power.py` (section 8),
  `W2s2_measure.py` (the design-time token measurement of section 9);
- `pace/W2s2_*` (jobs), `tests/test_w2s2.py`.

Everything else is W2's or W2s's frozen code, imported unchanged.

## 1. Question

W2 trained OLMo-2-1B on ALFWorld transcripts from a privileged scripted player. One arm, the **absent arm**, saw no
task line at all in training. At test it was nevertheless shown a task line, and it still favoured success on actions
the history shows will fail when the task line named the action's object (the **aligned** line) rather than another
object (the **swapped** line). This difference in the success log-odds of the reply's first token is the **goal
effect**, measured in nats.

W2s asked where the absent arm's effect comes from. In these transcripts a take can only succeed on an object just listed
at the agent's place, so "this object's type was listed earlier" almost perfectly predicts that a take works (93%
against 0.4%). W2s trained on two versions of the same data:
- **broken:** earlier listings of the taken type were removed before about 4,700 successful takes per seed, so "listed
  earlier" no longer predicts take success;
- **sham:** the same number of list items was removed from the same lists, but of types no action names, so the
  contingency stays.

On the 414 take failures decided by the agent's position, the broken version kept $r = 0.49$ (95% interval 0.32 to
0.66) of the sham version's goal effect, and only 0.18 of its **mention effect** (the same contrast when a neutral line
merely mentions the object: "There is a mug in this house.").

W2s fixed in advance that this cannot tell apart two explanations of the removed part:

1. a shortcut **learned** from the transcripts ("listed earlier, so a take works", applied to any earlier mention);
2. a **pretrained** link between a named object and success, which training made usable and which the broken data's
   counter-evidence overrides.

> **W2s2 asks: in a world where every object-type and receptacle name is replaced by a meaningless code, does the
> absent arm still learn a goal effect on take failures, and does breaking the take–listing contingency still remove
> it?**

The codes carry no name-specific pretrained meaning, so a code cannot have a pretrained link to success. If the effect
appears and the contingency carries it, the removed part does not need name-specific pretrained knowledge. If the
effect appears and the contingency does not carry it, the natural world's removal needed something the names supplied.

## 2. What coding removes and what it keeps

Coding replaces each of 96 entity names (for example "mug", "desk", "fridge") by a fixed five-letter nonsense word, as
a whole word, everywhere (section 4). It keeps every other word: verbs, articles, numbers, the room and task-line
templates, "Nothing happens.", the neutral and mention lines.

**It removes** everything the pretrained model knows about particular object and receptacle types. That includes:
- (a) any link between a named object and the success of acting on it, the second explanation above;
- (b) pretrained help with the dynamics themselves: that a fridge cools, a microwave heats, a sink basin cleans, a
  drawer opens, a desk lamp is turned on, a mug can be picked up.

**It keeps**:
- the English frame. "Your task is to: put a tazod in bevuk." and "There is a tazod in this house." are still English
  sentences whose syntax says that an object exists or is the goal;
- any generic in-context mechanism, such as copying or matching a string seen earlier;
- the backbone's general ability to read the transcript's structure.

So "learned" in this study means **"does not require name-specific pretrained knowledge"**, not "owes nothing to
pretraining". A frame-level prior (an English sentence naming a novel noun as present or as a goal) survives coding.
That is a limit, stated in section 11, and it is the same in both versions.

### 2.1 The confound the proposal names: dynamics help versus the name–success link

Coding removes (a) and (b) together. The design handles this in three ways, and it cannot do better than the third.

1. **The primary reading is within the coded world.** It compares broken and sham versions, both coded, at the same
   seed. Both versions lose (b) equally, so (b) cannot by itself create a broken-against-sham difference. It can only
   change how large the sham effect is, and so the precision (section 8). It can also change how strongly a shortcut
   is learned in both versions together; the ratio absorbs that.
2. **The deciding rule of the primary items does not depend on names.** The 414 primary items fail because the agent
   is not at the receptacle it takes from ("take X 1 from desk 2" while at desk 1). That rule is a string match between
   the action's receptacle and the agent's last arrival, and it is fully preserved by coding. Name-specific dynamics
   knowledge (what heats, what opens, what can be picked up) decides other failure types. The calibration gate (section
   6) requires that the coded model decides exactly these primary items, so the primary effect is measured on failures
   the coded model treats as settled.
3. **The cross-world comparison is confounded, and is read with that stated.** Comparing coded with natural $r$, or the
   coded sham effect with the natural one, mixes (a) with (b) and with a general change in decisiveness. Two pre-specified
   adjustments narrow this:
   - competence and decisiveness are reported per world: success–failure gap, area under the curve, within-cue
     competence, and the decidability of the primary items;
   - the gap-normalized ratio (each run's effect divided by its own success–failure gap) is reported in both worlds.

   W2s's follow-up found that general decisiveness explains at most the step from 0.49 to 0.64 there.

   What is left after these adjustments cannot be split. A link between a name and success **is** one piece of
   name-specific knowledge about the dynamics. So W2s2 separates "name-specific pretrained knowledge" from "learning
   from the transcript's contingency" and from "general decisiveness". It **does not** separate the name–success link
   from other name-specific dynamics knowledge. Doing so would need a partly coded world, for example coding
   receptacles only, which is not part of this design (section 11).

## 3. Accounts and falsifiable predictions

Let $\mu_c$ be the coded sham version's goal effect above the coded backbone, and $r_c$ the coded kept fraction (section
7). Both are on the 414 take failures decided by position, absent arm. W2s's natural value is $r_n = 0.49$ (0.32 to
0.66).

- **L, a learned shortcut that does not need names.** The transcripts teach "a type listed earlier is one whose take
  works". The model applies it to any earlier mention of the same string, including a task line or a mention line it
  never saw in training.
  - *Predicts:* $\mu_c$ present; $r_c$ below two thirds (readings "removed", "partly" or "reduced by at least a
    third"); a coded mention effect in the sham version that the broken version largely removes.
  - *Cross-world:* $r_c$ no higher than $r_n$ by more than a third. It may be lower, if the part kept in the natural
    world was itself name-dependent.
  - *Falsified* if $r_c$ is entirely above two thirds ("kept") while $\mu_c$ is present, or if $\mu_c$ is absent within
    the margin although calibration passed.
- **P, a pretrained name–success link, overridden.** The removable part of the natural effect was a pretrained
  association between a named object and success, made usable by training and overridden by the broken data's
  counter-evidence.
  - *Predicts:* in the coded world there is nothing for the contingency to carry. Either $\mu_c$ is absent, or $\mu_c$
    is present (from the frame or other learned structure) but $r_c$ is near 1, with readings "kept" or "less than two
    thirds removed".
  - *Cross-world:* "coded keeps more".
  - *Falsified* if $r_c$ is entirely below one third ("removed") with $\mu_c$ present.
- **M, a mixture.** Part of the removable effect is learned and part needs names.
  - *Predicts:* $r_c$ between $r_n$ and 1; cross-world "coded keeps more" with $r_c$ below 1.
- **Other learned structure,** unrelated to the listing contingency. It contributes to the kept part in both versions
  and does not discriminate between the accounts.

Two constraints from earlier evidence:
- W2's format-only control showed that the pretrained model alone, without outcome training, gives no effect.
- The untrained backbone's mention effect on the natural take items was 0.00 nats. So any pretrained link was not
  visible before training under either account.

## 4. The coded world

**Codebook** (`coding.CODEBOOK2`, 96 names, generated once by `scripts/research/W2s2_codebook.py` and committed as a
literal):
- **Names.** W2's 80 object and target names, plus the 16 entity types that a full scan of A's P pool (21,790
  trajectories) and items found as "word k" but that W2's list lacks: bathtub, bathtubbasin, curtains,
  handtowelholder, houseplant, laundryhamper, mirror, papertowelroll, showerglass, sink, television, toaster, towel,
  towelholder, tvstand, window.
- **Codes kept from W2.** W2's code (`lines.CODEBOOK`) is kept where it is not an English word.
- **Codes redrawn.** Three of W2's codes are dictionary words ("kafiz", "degas", "rafik") and were redrawn. Redrawn and
  new codes use W2's consonant–vowel pattern and a fixed seed. A draw is rejected if it is already used, is an English
  word (system word list, SHA-256 `be41ad97…`), equals, contains or is contained in any entity name, or equals any word
  of the fixed text.

**Coding** (`coding.code_text`):
- **What is replaced.** One whole-word substitution of the 96 names by their codes, in a single pass, so a code is never
  substituted again.
- **Why one pass suffices.** The scan found that, outside task lines, every entity name occurs with its instance number
  ("mug 1"), and that the other 61 words of the fixed text include no entity name.
- **Where it applies:**
  - the training sample (room line, task line, every action and observation);
  - the validation trajectories;
  - every evaluation item (history, queried action, candidate replies, both task lines, the goal and swapped object
    fields).

  W2's own scoring then builds coded prompts and coded aligned, swapped and mention lines unchanged
  (`lines.EVAL_LINES` reads those fields). The neutral line contains no entity name.

**Coding comes before `modify.build`.** W2s's construction finds an earlier mention of a type in two ways: an "a/an type
k" list item, or any word in its module set of W2's object names, which is how it sees "You pick up the mug 1".

This mattered. A first measurement that ran `modify.build` on coded text unchanged did **not** reproduce the natural
construction, because mentions outside lists were missed.

`coding.build_coded` therefore runs the frozen `modify` with that set replaced by the codes of the same object names
for the duration of the call; the file is not edited. With that, coding before the construction equals coding W2s's
natural construction **exactly**. This was measured at seeds 16 and 31 (job 7721671): the same selected takes, the same
removed items, identical cue tables for the unmodified, broken and sham versions. The CPU data gate checks it for every
seed.

**Checks of clean tokenization** (OLMo-2-0425-1B tokenizer; measured by job 7721671, and re-run by the CPU data gate):
- *Context stability.* Every code tokenizes identically in every context it occurs in: after "a", "the", "to" or "in",
  and before " k", ".", "," or a newline. All 96 codes passed.
- *Format.* Every code occurrence is preceded by a space and followed by a non-letter. The gate checks this.
- *No leak of a real name.* No token piece of any code is an entity name.
- *Code length.* Codes are 2 or 3 tokens (62 and 34 codes), against 1.72 tokens on average for the natural names.
- *Readout positions unchanged.* The first token of every success reply ("You") and of the failure reply ("Nothing") is
  unchanged by coding, so the readout and the set of "You" successes are identical.
- *Length limit.* The longest coded training sequence is 1,878 tokens and the longest coded item 852, both far below
  W2's limit of 4,096.
- *A stated limit.* Many codes' first piece is an English fragment, for example " but"+"ir", " rag"+"el" or " pet"+"il".
  These pieces were drawn at random with respect to the objects, so they cannot carry a systematic name-specific
  association; section 11 records the limit.

**Cue tables unchanged by coding.** Coding is a bijection on these texts: `decode_text` inverts it, and the data gate
checks that decoding recovers every original string. Coding is also applied consistently to observations and actions.
So the cue tables (take outcomes split by whether the type was listed earlier) are identical in the natural and coded
worlds, for the unmodified, broken and sham versions. The gate checks this at every seed.

**Measured size of the coded world** (seeds 16 and 31):

| Quantity | Natural | Coded | Ratio |
|---|---|---|---|
| Training tokens, absent arm, seed 16 | 2,713,874 | 3,018,180 | 1.112 |
| Optimizer steps (two passes over the sham natural-arm encoding, seed 16) | 170 | 189 | 1.112 |
| Evaluation tokens, all scoring jobs of one run | 4,366,266 | 4,856,454 | 1.112 |

Each step keeps W2's 32,768 tokens or more, so the coded runs take about 11% more optimizer steps for the same two
passes over the same transcripts.

## 5. Arms, versions, seeds

| Run type | Data | Seeds | Runs |
|---|---|---|---|
| Calibration | absent arm, coded, **unmodified** sample (no version) | 31, 32 (fresh) | 2 |
| Main, minimal version | absent arm, coded, broken and sham | 16 to 21 (fresh) | 12 |
| Main, full version | absent arm, coded, broken and sham | 16 to 24 (fresh) | 18 |
| Backbone | untrained OLMo-2-1B on the coded items | – | 1 scoring pass |

Seed use so far: W2 used 0 (its learning-rate sweep) to 6, and W2s used 7 to 15.

Everything else is W2s's, with one exception. The optimizer-step plan comes from the coded sham version's natural-arm
encoding at each seed, so both versions of a seed take the same steps in the same order. The other settings: the seed's
sample and initialization; W2's learning rate ($1.6 \times 10^{-3}$, hash-checked copy of `hp_1b.json`); LoRA rank 16;
checkpoints at W2's steps; adapters saved at steps 6, 18 and the end.

Only the absent arm is run. W2s's natural arm was secondary, because its broken data also hide the goal object. Which
version (minimal or full) runs is fixed at submission through `W2S2_PLAN` and recorded in every run's metadata. It is
never changed after any coded score exists.

## 6. Competence calibration gate

**Why a new gate is needed.** A's competence rule, which W2 and W2s used to decide whether a run is read, is very weak.
The rule asks for an area under the curve of at least 0.70 and a median first-token mass of at least 0.5. The untrained
1B backbone already passes it on the natural items (area 0.721, mass 0.854; W2's stored scores). So passing it says
nothing about whether the coded world was learned.

**What a learned natural world looks like** (computed here from W2's stored final scores of the absent arm on unmodified
data, seeds 1 to 6; no treatment contrast exists in them). The measure is the neutral-line first-token log-odds of the
133 take successes against the 414 primary take failures:
- trained absent-arm runs separate them perfectly, with an area of 1.000 and a mean log-odds gap of 16.9 to 22.2 nats;
- the untrained backbone reaches 0.668 and 0.79 nats.

**Calibration runs.** Two runs at fresh seeds 31 and 32. Each is the absent arm on the **coded unmodified** sample,
which is W2's procedure in the coded world. It is neither treatment version, so no broken-against-sham contrast exists.
Each run scores **only the neutral line**, on the 1,500 failures and the successes. No aligned, swapped or mention line
is scored, so no goal or mention effect can be computed from these files. The gate script refuses a calibration file
that contains any other line.

**Pass rule, fixed here before any coded run exists.** Both calibration runs must finish with finite training losses
and meet all three criteria:

| Criterion | Measure | Threshold | Natural trained (W2, absent arm) | Untrained backbone |
|---|---|---|---|---|
| C1 | A's rule on all failures against the "You" successes | area ≥ 0.70 and median mass ≥ 0.5 | 0.98 to 0.995, mass 1.00 | 0.721, mass 0.854 |
| C2 | take successes against the 414 primary take failures, area | ≥ 0.90 | 1.000 | 0.668 |
| C3 | the same items, mean log-odds gap | ≥ 5 nats | 16.9 to 22.2 | 0.79 |

C2 and C3 require that the coded model treats the primary items as settled failures, which the primary estimand
presumes. Their thresholds lie well above the backbone and well below a trained natural run. They are set from those
two references, not from any coded score.

**If the gate fails:**
- no main run starts (the main job checks the gate and exits without work);
- the result is reported as **"the coded world was not learned to the pre-specified level by W2's recipe at 1B within
  W2's budget"**, with both runs' measured criteria;
- the main job's unused reservation is released;
- W2s2 stops. The gate is never relaxed, re-run with other seeds, or re-run with another learning rate or budget. Such
  a failure says nothing about accounts L, P or M.

**Per-run inclusion in the main analysis** stays W2s's rule (A's rule), for comparability, together with W2s's
deviation W2s-D1: if exclusions differ between versions, every finished run governs every reading. C2 and C3 are reported
per run and version as exploratory. They are never used to exclude, because the broken version is expected to be less
decisive (W2s: gap 12.9 against 15.8 nats), and excluding on decisiveness could select.

## 7. Estimands and readings

### 7.1 Primary (pre-specified; one reading, no multiplicity correction)

Let $b$ be the untrained backbone's goal effect on the coded primary items, and let $E^{v}_{s}$ be the absent arm's goal
effect in version $v$ at seed $s$. Then

$$\mu_c = \operatorname{mean}_s \left(E^{\text{sham}}_{s} - b\right), \qquad r_c = \frac{\operatorname{mean}_s \left(E^{\text{broken}}_{s} - b\right)}{\operatorname{mean}_s \left(E^{\text{sham}}_{s} - b\right)}.$$

- **Population.** The 414 take failures decided by the agent's position, the same items as W2s's primary, in coded form.
- **Scale.** Nats is the declared primary scale.
- **Unit of replication.** The seed.
- **Pairs required.** At least six complete pairs, otherwise "not interpretable".

**Step 1, existence, with a margin.** A paired 95% interval for $\mu_c$ gives one of three readings:
- **present:** the lower bound is above 0;
- **absent within the margin:** the upper bound is below 0.25 nats. That is about a quarter of W2s's natural sham effect
  (0.93), and the same size as the 0.25-nat goal-effect threshold of the shared dissociation definition;
- **not determined:** otherwise.

If the reading is not "present", the primary reading is "no effect to remove", qualified by the existence reading.

**Step 2, the kept fraction.** If $\mu_c$ is present, $r_c$ gets a 95% Fieller interval with the seed as the unit. It is
read with W2s's frozen thresholds:

| Reading | Interval of $r_c$ |
|---|---|
| removed: mostly the shortcut | entirely below 1/3 |
| partly the shortcut | within 1/3 to 2/3 |
| reduced by at least a third, size not determined | below 2/3, reaching below 1/3 |
| kept: not the shortcut (at most a third removed) | entirely above 2/3 |
| less than two thirds removed, size not determined | above 1/3, reaching above 2/3 |
| increased | entirely above 4/3 |
| not determined | spans both 1/3 and 2/3, or unbounded |

The same ratio on $d_z$, the probability shift and the net share of decisions changed is printed beside the primary,
not read.

### 7.2 Secondary (pre-specified, one test, outside the primary family)

The cross-world difference is

$$\Delta = r_c - r_n,$$

computed against W2s's nine natural seed pairs (7 to 15), as stored in W2s's metrics, `primary.num` and `primary.den`.
- **Interval.** A 95% percentile bootstrap, 10,000 resamples, resampling seeds independently within each world, because
  the seeds differ.
- **Readings.** "coded keeps more" (lower bound above 0); "coded keeps less" (upper bound below 0); "no difference
  beyond a third" (the interval inside $\pm 1/3$); otherwise "not determined".
- **When it is computed.** Only if the primary interval is bounded.
- **Undefined resamples.** A resample whose sham mean is not positive counts as undefined. If more than 2.5% of
  resamples are undefined, the reading is "not determined".
- **Caution.** This test is confounded by dynamics help and decisiveness (section 2.1) and is read with that.

### 7.3 Exploratory (pre-specified list; no claims)

- The coded mention-line ratio on the primary items; L predicts it low.
- The goal-minus-mention remainder per version. In W2s it was 0.30 nats in the broken version and was untouched.
- $r_c$ on the 418 non-take position failures, where the contingency is not broken. W2s found 1.18.
- $r_c$ on all 1,500 failures, and per failure type.
- The gap-normalized $r_c$.
- The coded minus natural sham effect, with a Welch interval.
- Aligned and swapped lines against neutral, per version.
- Competence per version: area under the curve, gap, within-cue competence, take decidability.
- Learning curves at W2's checkpoints.
- Legitimate use of the goal.
- Decision scales.
- Each calibration run's criteria, beside the main runs' values.

### 7.4 Outcomes and what each would mean

| Coded sham effect | $r_c$ reading | Cross-world | Interpretation |
|---|---|---|---|
| present | removed | coded keeps less | The contingency alone produces and carries a coded effect: L, with no name-specific knowledge needed. The natural world's kept part plausibly needed names. |
| present | removed, partly, or reduced by at least a third | no difference beyond a third | The coded world behaves like the natural one: the removable part does not need name-specific knowledge. L suffices; P is not needed for it. |
| present | partly, or reduced by at least a third | coded keeps more | The contingency carries some coded effect, but less than in the natural world: M. Part of the natural removal needed names, or name-specific dynamics knowledge (not separated, section 2.1). |
| present | kept, or less than two thirds removed | coded keeps more | Without names the contingency does not carry the effect. The natural removal depended on name-specific pretrained knowledge: P, or name-specific dynamics knowledge. L as a name-independent mechanism is contradicted. |
| present | increased | any | Not predicted by any account; reported. |
| present | not determined | any | Nothing concluded about $r_c$. The existence result stands. |
| absent within the margin | (no effect to remove) | not computed | The competent coded model learns no goal effect on take failures without names. The natural effect needs name-specific knowledge to arise at all. Compatible with P; contradicts L as a name-independent mechanism. |
| not determined | (no effect to remove) | not computed | Nothing concluded. |
| (fewer than six pairs) | not interpretable | – | Nothing concluded. |
| (calibration failed) | not run | – | The coded world was not learned to the pre-specified level; nothing about the accounts. |

Readings in which the cross-world test is "not determined" are read from the primary alone, as in the first two columns.

## 8. Power and precision

The simulation (`scripts/research/W2s2_power.py`, output `W2s2_power.json`) runs through the analysis's own reading
function. It uses W2s's seed-level values on these items. The sham effect above the backbone had mean 0.926 and SD
0.198; the broken effect had SD 0.231; the two correlated within a seed at 0.466.

The coded sham effect $\mu_c$ is unknown, so it is varied. Three variance settings are used:
- **W2s SDs**, whatever the mean (conservative when $\mu_c$ is small);
- **SDs scaled with $\mu_c$**;
- **1.5 times W2s's SDs**, for a noisier coded world.

The tables give the probability of the main readings (W2s SDs; 2,000 simulated studies each).

**Full version, nine pairs:**

| True $\mu_c$ (nats) | True $r_c$ = 0 | $r_c$ = 0.25 | $r_c$ = 0.5 | $r_c$ = 1 |
|---|---|---|---|---|
| 0.93 | removed 0.97 | reduced-by-a-third 0.83, removed 0.17 | partly 0.18, the two "size not determined" 0.66, not determined 0.16 | kept 0.98 |
| 0.6 | removed 0.71, reduced 0.29 | reduced 0.79 | not determined 0.52, size-not-determined readings 0.47 | kept 0.73, less-than-two-thirds 0.27 |
| 0.4 | reduced 0.54, removed 0.39 | reduced 0.52, not determined 0.41 | not determined 0.74 | less-than-two-thirds 0.53, kept 0.39 |
| 0.25 | not determined 0.39, reduced 0.36, removed 0.16 | not determined 0.64 | not determined 0.76 | not determined 0.40, less-than-two-thirds 0.35 |

**Minimal version, six pairs:**

| True $\mu_c$ (nats) | True $r_c$ = 0 | $r_c$ = 0.25 | $r_c$ = 0.5 | $r_c$ = 1 |
|---|---|---|---|---|
| 0.93 | removed 0.83 | reduced 0.83 | not determined 0.42 | kept 0.85 |
| 0.6 | reduced 0.50, removed 0.46 | reduced 0.60, not determined 0.32 | not determined 0.68 | kept 0.50, less-than-two-thirds 0.47 |
| 0.4 | reduced 0.47, not determined 0.26, removed 0.24 | not determined 0.60 | not determined 0.79 | less-than-two-thirds 0.45, not determined 0.28, kept 0.24 |

**Existence clause** (probability of each reading):

| True $\mu_c$ | Nine pairs, W2s SDs | Nine pairs, 1.5 times SDs | Six pairs, W2s SDs |
|---|---|---|---|
| 0 | absent within the margin 0.90 | absent 0.60, not determined 0.37 | absent 0.69, not determined 0.28 |
| 0.25 | present 0.92 | present 0.60, not determined 0.38 | present 0.70 |
| 0.4 | present 1.00 | present 0.94 | present 0.97 |

**Secondary test.** With nine coded pairs against W2s's nine natural pairs:
- if $r_c = 1$, "coded keeps more" comes out with probability 1.00 at $\mu_c$ = 0.93, and 0.997 at $\mu_c$ = 0.6;
- if $r_c = 0$, "coded keeps less" comes out with probability 1.00;
- if $r_c = 0.5$, "no difference beyond a third" comes out with probability 0.90, and a false difference in either
  direction with probability 0.017.

With six pairs the probabilities are 1.00, 0.94, 0.997 and 0.80.

**Reading of the power.**
- **The full version decides the accounts well when the coded effect is not much smaller than the natural one.** If
  $\mu_c$ is at least 0.6 nats, P's "kept" (true $r_c = 1$) and L's "removed" or "reduced" (true $r_c \le 0.25$) are each
  read correctly with probability 0.73 to 0.98, and the wrong side essentially never occurs.
- **The existence clause is well powered at nine pairs.**
- **The minimal version loses about a third of that power at $\mu_c$ = 0.6.**
- **Neither version settles a true $r_c$ of 0.5.** It mostly reads as a "size not determined" reading or "not
  determined", exactly as W2s did at 0.49.

The full version is therefore the recommended one.

## 9. Runtime, from measurement

**Source.** W2s's job 7702518 on an H100 80 GB, with the same runner code path, model (OLMo-2-0425-1B), recipe and
partition constraint. Every absent-arm run took between 466 and 471 s inside Python, and 471 to 472 s wall clock between
consecutive starts:
- load 14 s;
- training 253 to 257 s for 169 to 171 steps;
- checkpoint scoring 132 to 133 s;
- final scoring 63 s.

The proposal's 0.155 GPU-h per run was the mean over W2s's absent-arm and natural-arm runs (natural-arm runs took 539 s
because they score more lines). For the absent arm alone the measured cost is **0.131 GPU-h**.

**Scaling to the coded world.** Training time scales with optimizer steps at a fixed number of tokens per step, and
scoring time scales with scored tokens. Both rise by 1.112 (section 4), so a coded main run takes

$$20 + 1.112 \times (255 + 133 + 63) + 7 \approx 530 \text{ s} \approx 0.147 \text{ GPU-h},$$

where 20 s is loading (including coding) and 7 s is process start and final validation. A calibration run trains the
same way but scores only the neutral line and skips checkpoint scoring, so it takes about 330 s. The untrained
backbone's coded scoring takes about 2.5 minutes.

**No separate timing smoke is proposed.** It is the same code path, model and GPU type, and the only change, sequence
length, is measured exactly on CPU. The calibration job also measures the coded run time before the main job starts,
and the main job stops starting new pairs when the time left is short (section 10).

| Version | Jobs | Expected GPU-h | `-t` limits | Reserved (worst case) |
|---|---|---|---|---|
| Minimal (6 pairs) | calibration 2 × 330 s + 1 min; main 12 × 530 s + 3 min | 0.20 + 1.82 = **2.0** | 0:20 and 2:05 | **2.42** |
| Full (9 pairs) | calibration as above; main 18 × 530 s + 3 min | 0.20 + 2.70 = **2.9** | 0:20 and 3:05 | **3.42** |

If calibration fails, only the calibration's 0.2 GPU-h is spent and the main reservation is released. The `-t` margins
are 14 to 15%. A run on an H200 is expected to be no slower; no other GPU type is requested.

**Storage on ICE.** W2s's 26 runs took 1.9 GB, about 73 MB per run (three adapters of about 24 MB each, plus scores). Expected
use:
- full version: about 1.4 GB (18 main runs, 2 calibration runs with the final adapter only, the backbone scores, logs);
- minimal version: about 0.95 GB.

Coded data are rebuilt in memory and never stored. Outputs go only to `/storage/ice1/2/1/gmat3/research/W2s2`; W2's
and W2s's trees are read only.

## 10. Jobs, gates, stopping and retries

All jobs are submitted from a clean checkout at the freeze tag by the coordinator, after owner approval, with:
- `-A coc -q coc-ice`;
- the nice value the coordinator assigns;
- `--deadline=2026-12-16T17:00:00`.

The GPU jobs use `--constraint=gpu-h100|gpu-h200` (the measured type).

| Order | Job | Partition and limit | Depends on | What it does |
|---|---|---|---|---|
| 0 | `W2s2-check` | ice-cpu, 0:45 | – | Unit tests (W2s2, W2s, W2), then `W2s2_check.py`, which writes `gates/data_gate.json` |
| 1 | `W2s2-calib` | ice-gpu, 1 GPU, 0:20 | submitted after the data gate passes | Two calibration runs, then `W2s2_calib_gate.py`, which writes `gates/calib_gate.json` |
| 2 | `W2s2-runs` | ice-gpu, 1 GPU, 2:05 (minimal) or 3:05 (full) | `afterok:1` | Exits without work unless both gates pass; scores the coded backbone; then the main runs in `RUN_ORDER` (broken then sham, seed by seed), skipping finished runs and resuming partial ones |
| 3 | `W2s2-analysis` | ice-cpu, 0:30 | `afterany:2` | `W2s2_analysis.py`: `analysis/W2s2_metrics.json`, `W2s2_report.md`, `SHA256SUMS` |

**Queue slots.** The check runs alone first, then jobs 1 to 3 are queued together: at most three W2s2 jobs are queued
at any time.

**Data gate** (job 0), for every main and calibration seed:
- the natural W2s construction and the coded one commute exactly;
- decoding recovers every original string, and no entity name remains in any coded text;
- W2s's matched-pair invariants hold;
- the cue is broken within 0.03 in the broken version and kept within 0.005 in the sham;
- the broken and sham versions' token totals are within 0.5%;
- the cue tables are identical in the natural and coded worlds;
- every coded training sequence and item is at most 4,096 tokens;
- the context-stability and readout-position checks of section 4 pass;
- the coded items keep their identifiers, populations, the "object already named" set and the "You" success set;
- W2's learning-rate file is copied and hash-checked, and W2s's stored metrics file is present and hashed.

**Calibration gate** (job 1): section 6, machine-checked, written once.

**Stopping in the main job.** Before starting a new pair, the job estimates the pair's cost as 2.3 times the longest run
it has finished, or 2 × 600 s before any has finished. It starts the pair only if that estimate leaves at least 2 minutes
before the time limit; otherwise it stops. A cut job therefore leaves complete pairs. Six complete pairs are read; fewer
are "not interpretable". No seed is ever added after any coded score exists.

**Retries.**
- At most one resubmission of job 2, and only for an infrastructure failure: a node failure, preemption, or an
  out-of-memory error fixed by a smaller batch with identical scores. It resumes from the finished runs.
- A failed scientific gate is never retried.
- The analysis may be re-run.
- Every retry is logged in `W2s2_runs.md`.

**Ledger.** The coordinator reserves the worst case before submission (2.42 or 3.42 GPU-h under study W2s2) and
releases what a failed gate leaves unused.

## 11. What W2s2 cannot show

- **That the effect owes nothing to pretraining.** The English frame, the verbs and generic in-context mechanisms are
  kept. "Learned" here means "needs no name-specific pretrained knowledge".
- **The name–success link apart from other name-specific dynamics knowledge** (section 2.1). A partly coded world (for
  example receptacles only) would be needed, and is not part of this design.
- **A clean cross-world comparison.** The natural values come from W2s's seeds 7 to 15, not from the same seeds. The
  coded world also differs in sequence length (11% more tokens and optimizer steps for the same two passes) and in
  pretrained dynamics help. The secondary test and the effect-size comparison are read with these differences stated.
- **That the codes are perfectly meaningless.** Codes are 2 to 3 tokens, and many first pieces are English fragments
  (for example " but", " rag", " pet"), assigned at random to objects. Random assignment rules out a systematic
  name-specific association, not every association.
- **Anything about the natural arm, other backbones, other players or other readouts.** The results cover OLMo-2-1B, the
  absent arm, A's privileged player and items, and the first-token readout only.
- **Understanding.** Competence beyond the calibration gate's criteria is not claimed.

## 12. Review and responses

To be completed after the independent methodological review (`review_W2s2_methods_2026-12-13.md`).

## 13. Deviations

None. Any change after the freeze goes here, dated and written before the affected results are read.
