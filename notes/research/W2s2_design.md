# W2s2: the shortcut test in a coded world (design, 2026-12-13)

**Status: post hoc, NOT approved, NOT frozen, nothing run.** W2s2 was decided after W2s's results and follow-up had been
read (`W2s_results.md`, `W2s_followup.md`), so everything here is labelled post hoc. Its primary reading is confirmatory
only in a narrow sense: it is fixed here, before any coded run exists, for a new question on new data.

This note turns the proposal (`W2s2_coded_world_proposal.md`) into a full design. It is revised after one independent
methodological review (`review_W2s2_methods_2026-12-13.md`, saved verbatim; responses in section 12). The owner's sprint
(item 4) asked for methodological review, implementation and the design of a competence gate. The coordinator freezes
and submits only after the owner approves an allocation from the shared 6 GPU-h pool.

**Code** (branch `research/W2s2`, created from `research/W2-format-acq`, where W2 and W2s live):
- `wf/research/w2s2/coding.py`: the codebook, the coding transform, and W2s's construction run on coded data;
- `wf/research/w2s2/config.py`: seeds, run order, gate thresholds;
- `wf/research/w2s2/run.py`: a copy of W2s's runner, with its differences listed in its header;
- `scripts/research/`:
  - `W2s2_codebook.py`: generates the codebook literal;
  - `W2s2_check.py`: the CPU data gate;
  - `W2s2_calib_gate.py`: the competence gate;
  - `W2s2_analysis.py`: the analysis and report;
  - `W2s2_power.py`: the power simulation (section 8);
  - `W2s2_measure.py`: the design-time token measurement (section 9);
- `pace/W2s2_*`: the job scripts;
- `tests/test_w2s2.py`: the unit tests.

Everything else is W2's or W2s's frozen code, imported unchanged.

## 1. Question

W2 trained OLMo-2-1B on ALFWorld transcripts from a privileged scripted player.

One arm, the **absent arm**, saw no task line at all in training. At test it was nevertheless shown a task line, and it
still favoured success on actions the history shows will fail when that line named the action's object (the
**aligned** line) rather than another object (the **swapped** line). The difference in the success log-odds of the
reply's first token between these two lines is the **goal effect**, measured in nats.

W2s asked where the absent arm's effect comes from. In these transcripts a take can only succeed on an object just
listed at the agent's place, so "this object's type was listed earlier" almost perfectly predicts that a take works
(93% against 0.4%). W2s trained on two versions of the same data:
- **broken:** earlier listings of the taken type were removed before about 4,700 successful takes per seed, so "listed
  earlier" no longer predicts take success;
- **sham:** the same number of list items was removed from the same lists, but of types that no action names.

On the 414 take failures decided by the agent's position, the broken version kept $r = 0.49$ (95% interval 0.32 to
0.66) of the sham version's goal effect. It kept only 0.18 of the sham version's **mention effect**: the same contrast
when a neutral line merely mentions the object ("There is a mug in this house.").

W2s fixed in advance that this cannot tell apart two explanations of the removed part:

1. a shortcut **learned** from the transcripts ("listed earlier, so a take works", applied to any earlier mention);
2. a **pretrained** link between a named object and success, which training made usable and which the broken data's
   counter-evidence overrides.

> **W2s2 asks: in a world where every object-type and receptacle name is replaced by a meaningless code, does the
> absent arm still learn a goal effect on take failures, and does breaking the take–listing contingency still remove
> it?**

A code carries no name-specific pretrained meaning, so it cannot have a name-specific pretrained link to success. There
are two informative outcomes:
- the effect appears and the contingency carries it: a route that does not need name-specific knowledge is
  **sufficient** for a contingency-dependent effect;
- the effect appears and the contingency does not carry it, while the coded model demonstrably responds to a mention of
  a code: what the natural world's contingency carried needed something the names supplied, or something coding
  changed.

What W2s2 can and cannot attribute is set out in sections 2 and 3.

## 2. What coding removes and what it keeps

Coding replaces each of 96 entity names (for example "mug", "desk", "fridge") by a fixed five-letter nonsense word. It
works on whole words, everywhere (section 4). Every other word is kept: verbs, articles, numbers, the room and
task-line templates, "Nothing happens.", the neutral line and the mention line.

**It removes** what the pretrained model knows about particular object and receptacle types **by name**:
- (a) any name-specific link between a named object and the success of acting on it, the second explanation above;
- (b) name-specific help with the dynamics: that a "fridge" cools, a "microwave" heats, a "drawer" opens, a "mug" can
  be picked up.

**It reduces (b) rather than removing it** (review S2). The kept verb frames restore function in context:
- "heat vonus 1 with …", "cool … with …" and "clean … with …" mark the appliance;
- "open X 1" and "The X 1 is open." mark a container;
- "use X 1" and "You turn on the X 1." mark a lamp, and the test template "look at X under the Y" marks Y as a lamp.

The coded model can learn these functions from the transcripts.

**It keeps:**
- the English frame. "Your task is to: put a … in …." and "There is a … in this house." are English sentences whose
  syntax says that an object is the goal or exists;
- generic in-context mechanisms, such as copying or matching a string seen earlier;
- the backbone's general ability to read the transcript's structure.

So in this study **"name-free" means "needs no name-specific pretrained knowledge"**, not "owes nothing to pretraining".
A **frame-level pretrained prior**, roughly that a noun named in an English sentence is present or available, applies to
codes as much as to names. It survives coding in both versions alike.

**Coding also changes the input beyond meaning** (review S1). Codes are new strings: each is exactly two tokens, while
natural names average 1.72 tokens (1.42 on the goal objects of the primary items). The coded transcripts are 6.6%
longer, and the loss, which falls on observation tokens, falls partly on predicting the code pieces. The codebook was
redrawn so that no two codes share a first token (section 4). A model may still need more training to bind a new
two-token string into a stable type representation than to use a pretrained single-token name. This is listed below as
an alternative explanation in its own right.

### 2.1 The confound the proposal names: dynamics help versus the name–success link

Coding removes (a) and reduces (b) together. The design handles this in three ways, and the third has a limit that
cannot be removed.

1. **The primary reading is within the coded world.** It compares broken and sham versions, both coded, at the same
   seed, so the loss of name-specific dynamics help is common to both. It cannot by itself create a broken-against-sham
   difference.

   It can, however, change the **composition** of the sham effect, and $r_c$ (the coded kept fraction, section 7) is a
   composition measure (review S2). For example, with less name-based knowledge the coded model might rely more on the
   listing cue, which would lower $r_c$ for reasons unrelated to a name–success link. So $r_c$ is interpreted as "the
   share of the coded effect that the contingency carries", not as an estimate of the natural share.
2. **The deciding rule of the primary items does not depend on names, and the gate checks that the coded model uses
   it.** The 414 primary items fail because the agent is not at the receptacle it takes from ("take X 1 from desk 2"
   while at desk 1). That rule is a string match between the action's receptacle and the agent's last arrival, and
   coding preserves it fully.

   The review (F2) showed that the "object already named" cue alone separates these failures from take successes at an
   area under the curve of 0.96 to 0.98, so a decidability check on all 414 items could be passed through the very cue
   the broken version removes. The calibration gate therefore adds **C2′**: take successes against the 30 primary
   failures whose object **is** named earlier. On those items the cue points the wrong way, so only the position rule
   separates them (section 6).

   The broken version removes the cue, so the design also checks that the coded **broken** models still decide the
   primary items. This **decisiveness condition** (section 7.2) is read from the neutral line only.
3. **The cross-world comparison is confounded, and is read as such.** Comparing coded with natural $r$, or the coded
   sham effect with the natural one, mixes four things:
   - (a);
   - what is left of (b);
   - tokenization and length;
   - general decisiveness.

   The gap-normalized ratio (each run's effect divided by its own success–failure gap) and per-world competence narrow
   the last of these. W2s's follow-up found that general decisiveness explains at most the step from 0.49 to 0.64 in
   the natural world.

   W2s2 **is designed to remove the name-specific route. It does not separate** the name–success link from other
   name-specific dynamics knowledge, from tokenization and lexicalization, or from a change in the effect's
   composition. A link between a name and success is itself one piece of name-specific knowledge. Separating it would
   need a partly coded world, for example coding receptacles only, which this design does not include (section 11).

## 3. Accounts and falsifiable predictions

Notation used in this section and later:
- $\mu_c$: the coded sham version's goal effect above the coded backbone;
- $r_c$: the coded kept fraction;
- $m_c$: the coded sham version's mention effect above the coded backbone (the **manipulation check**, section 7.2).

All three are measured on the 414 take failures decided by position, in the absent arm. W2s's natural value is
$r_n = 0.49$ (0.32 to 0.66).

- **L: a contingency-dependent route that needs no name-specific knowledge.** The transcripts teach "a type listed
  earlier is one whose take works", and the model applies it to any earlier mention of the same string.
  - *Predicts:* $m_c$ present; $\mu_c$ present; $r_c$ below two thirds; the coded mention effect largely removed in the
    broken version.
  - *Falsified* if $r_c$ is entirely above two thirds ("kept") while $\mu_c$ and $m_c$ are both present.
  - *What it cannot be told apart from (review F1a): **F**, a frame-level pretrained prior overridden.* A
    name-independent prior that a named noun is present could be made usable by training and overridden by the broken
    data, and it predicts exactly what L predicts. W2s2 does not separate L from F. Both need no name-specific
    knowledge.
- **P: a name-specific pretrained link, overridden.** The removable part of the natural effect was a pretrained
  association between a named object and success, made usable by training and overridden by the broken data.
  - *Predicts:* in the coded world the contingency has nothing name-specific to carry. With $m_c$ present, either
    $\mu_c$ is absent or $r_c$ is near 1 ("kept", or "less than two thirds removed").
  - *Falsified* if $r_c$ is entirely below one third ("removed") with $\mu_c$ present.
- **T: lexicalization or learnability (review F1c).** The contingency is learned, but carrying it from "vonus 1" in
  lists to a bare "vonus" in a test line needs a stable type representation. Pretrained names have one; new two-token
  codes may not acquire one within about 181 LoRA steps.
  - *Predicts* the same as P for $\mu_c$ and $r_c$.
  - *Distinguished from P only partly, by the manipulation check:* if $m_c$ is absent, the coded model is not shown to
    treat a code mention as a cue at all, and nothing is said about P.
- **M: a mixture.** Part of the removable effect is name-free, and part needs names or is lost to coding.
  - *Predicts* an $r_c$ between the readings of L and P.
- **Other learned structure,** unrelated to the listing contingency. It adds to the kept part in both versions and does
  not discriminate between the accounts.

**What any outcome licenses about the natural world.** A coded result shows what is **sufficient** or **necessary in
the coded world**. With names available, the natural model may use a name-specific route even when a name-free route
exists (review F1b). So a coded result never by itself says which route the natural model used. The interpretations in
section 7.4 are written to that standard.

**Constraints from earlier evidence.**
- W2's format-only control showed that the pretrained model alone, without outcome training, gives no effect.
- The untrained backbone's mention effect on the natural take items was 0.00 nats.

## 4. The coded world

### 4.1 The codebook

`coding.CODEBOOK2` holds 96 names. It was generated once by `scripts/research/W2s2_codebook.py`, using the OLMo-2-0425-1B
tokenizer on ICE, and is committed as a literal.

**Names.** W2's 80 object and target names, plus 16 entity types that a full scan of A's P pool (21,790 trajectories)
and items found as "word k" but W2's list lacks: bathtub, bathtubbasin, curtains, handtowelholder, houseplant,
laundryhamper, mirror, papertowelroll, showerglass, sink, television, toaster, towel, towelholder, tvstand, window.

**Rules** (tightened after review S1, before any run). Every code is a consonant–vowel–consonant–vowel–consonant word
from W2's alphabet, and is accepted only if all of the following hold:
- with a leading space it is **exactly two tokens**, and **no two codes share a first token**;
- it is not an English word, and neither of its two pieces is an English word of three or more letters. The word list
  is the system list, SHA-256 `be41ad97…`. A few common fragments it lacks pass, for example " mom", " mis" and " tak";
- it does not equal, contain or lie inside any entity name, and is not a word of the fixed text;
- it tokenizes identically in every context listed in `coding.CONTEXTS`. These include after "a", "the", "to", "in",
  "take" and "use", after a sentence-initial "The", and before " k", ".", ",", " is", " in", " and" or a newline (review
  M6).

W2's own code (`lines.CODEBOOK`) was tried first for each name and is kept for the 22 names where it meets these rules.
The other codes were drawn from a fixed seed.

The first draft's codebook (2 or 3 tokens per code, with 14 first tokens shared by 35 types) was replaced.

### 4.2 Coding

`coding.code_text` replaces the 96 names by their codes in a single whole-word pass, so a code is never substituted
again.

One pass is enough because of two facts from the scan:
- outside task lines, every entity name occurs with its instance number ("mug 1");
- the other 61 words of the fixed text include no entity name.

The coding is applied to:
- the training sample (room line, task line, every action and observation);
- the validation trajectories;
- every evaluation item: its history, queried action, candidate replies, both task lines, and the goal-object and
  swapped-object fields.

W2's own scoring then builds coded prompts and coded aligned, swapped and mention lines without any change, because
`lines.EVAL_LINES` reads those fields. The neutral line contains no entity name.

### 4.3 Coding comes before `modify.build`

W2s's construction finds an earlier mention of a type in two ways:
- an "a type k" list item;
- any word in its module set of W2's object names. This is how it sees "You pick up the mug 1" and "take mug 1 from
  desk 1".

On coded text that set finds nothing. A first measurement confirmed that running the frozen construction on coded text
unchanged does **not** reproduce the natural construction.

`coding.build_coded` therefore runs the frozen `modify` with that set replaced by the codes of the same names, for the
duration of the call only. The frozen file is not edited, and the set is restored even on error (unit test). The target
count is a verbatim copy of W2s's formula; the data gate asserts that the two are equal at every seed.

With this, coding before the construction equals coding W2s's natural construction **exactly**: the same selected
takes, the same removed items, and identical cue tables.

**Where this was checked:**
- the measurement jobs at seeds 16 and 31;
- the development run of the data gate at all eleven seeds (section 10);
- a unit test that also shows the unpatched set fails on coded text.

### 4.4 Checks of clean tokenization and invariance

All of these are checked by the data gate. The development run passed every check at every seed (section 10).

- *Code format.* Every code is two tokens, first tokens are unique, and every code is stable in every listed context.
- *Clean occurrences.* Every code occurrence, in every coded training text and item, is preceded by a space and
  followed by a non-letter.
- *Exact inversion.* Decoding recovers every original string, and no entity name remains in any coded text or
  evaluation line.
- *Readout unchanged.* The first token of every reply is unchanged, so the "You" successes and the readout positions are
  identical. Item identifiers and metadata (failure reason, verb, outcome class) are unchanged.
- *Cue sets unchanged.* The "object already named" sets are unchanged, both W2's analysis rule and the runner's
  checkpoint rule.
- *Length limit.* Every coded training sequence and every scoring job is at most 4,096 tokens. The longest are 1,811
  and 811 tokens.

### 4.5 Measured size of the coded world

Job 7721887, with the final codebook:

| Quantity | Natural | Coded | Ratio |
|---|---|---|---|
| Training tokens, absent arm, seed 16 | 2,713,874 | 2,893,230 | 1.066 |
| Optimizer steps (two passes over the sham natural-arm encoding), seed 16 | 170 | 181 | 1.065 |
| Optimizer steps, seed 31 | 171 | 182 | 1.064 |
| Evaluation tokens, all scoring jobs of one run | 4,366,266 | 4,709,564 | 1.079 |

The development run of the data gate (section 10) found the coded broken and sham versions' token totals **identical**
at all eleven seeds; for example, at seed 16 both are 2,957,724 natural-arm tokens. Every code has the same length
in characters and tokens, so removing the same number of items removes the same number of tokens. W2s's residual
mismatch 3 (a 0.05% token difference) therefore disappears in the coded world.

## 5. Arms, versions, seeds

| Run type | Data | Seeds | Runs |
|---|---|---|---|
| Calibration | absent arm, coded, **unmodified** sample (no treatment version) | 31, 32 (fresh) | 2 |
| Smoke of the main path | 3 steps of the coded broken version at seed 16, under `smoke/`, never read | 16 | 1 |
| Main, full version (**recommended**) | absent arm, coded, broken and sham | 16 to 24 (fresh) | 18 |
| Main, minimal version | absent arm, coded, broken and sham | 16 to 21 (fresh) | 12 |
| Backbone | untrained OLMo-2-1B on the coded items | – | 1 scoring pass |

Seed use so far: W2 used 0 (its learning-rate sweep) to 6, and W2s used 7 to 15.

Everything else is W2s's, with one exception. The optimizer-step plan comes from the coded sham version's natural-arm
encoding at each seed, so both versions of a seed take the same steps in the same order. The settings that stay W2s's:
- the seed's sample and initialization;
- W2's learning rate ($1.6 \times 10^{-3}$, from a hash-checked copy of `hp_1b.json`);
- LoRA rank 16;
- checkpoints at W2's steps;
- adapters saved at steps 6, 18 and the end.

Only the absent arm is run. W2s's natural arm was secondary, because its broken data also hide the goal object.

**Plan choice (review M4).** The design recommends the full version (section 8). The coordinator fixes the version at
the owner's allocation, before submission. It is passed as `W2S2_PLAN` to every job, including the analysis, recorded
in every run's metadata and in the report, and never changed after any coded score exists.

## 6. Competence calibration gate

**Why a new gate is needed.** A's competence rule, which W2 and W2s used to decide whether a run is read, is very weak:
it asks for an area under the curve of at least 0.70 and a median first-token mass of at least 0.5. The untrained 1B
backbone already passes it on the natural items (area 0.721, mass 0.854). Passing it says nothing about whether the
coded world was learned.

**Reference values.** These were computed from W2's stored final scores of the absent arm on unmodified data (seeds 1
to 6), from W2s's runs, and from W2's untrained backbone. No treatment contrast exists in any of them.

The measures are areas under the curve and gaps of the neutral-line first-token log-odds. They use 133 take successes
(reply opens "You") against two sets of failures:
- the 414 primary take failures (C2 and C3);
- the 30 of those whose object is named earlier in the history (C2′).

**Calibration runs.** Two runs at fresh seeds 31 and 32. Each trains the absent arm on the **coded unmodified** sample,
which is W2's procedure in the coded world and neither treatment version. Each run scores **only the neutral line**, on
the 1,500 failures and the successes:
- no aligned, swapped or mention line is scored, so no goal or mention effect can be computed from these files;
- the gate script refuses any calibration file that contains another line.

**Pass rule, fixed before any coded run exists.** Both calibration runs must finish with finite training losses and
meet all four criteria:

| Criterion | Measure | Threshold | Natural trained (W2 absent arm; W2s runs) | Untrained backbone |
|---|---|---|---|---|
| C1 | A's rule, all failures against the "You" successes | area ≥ 0.70 and median mass ≥ 0.5 | 0.98 to 0.995, mass 1.00 | 0.721, mass 0.854 |
| C2 | take successes against the 414 primary take failures | area ≥ 0.90 | 1.000; W2s broken 0.998 to 1.000 | 0.668 |
| C2′ | take successes against the 30 primary failures whose object is named earlier | area ≥ 0.90 | 0.996 to 1.000; W2s broken 0.996 to 1.000 | 0.694 |
| C3 | C2's items, mean log-odds gap | ≥ 5 nats | 16.9 to 22.2; W2s broken 15.2 to 18.9 | 0.79 |

C2′ is the criterion the listing cue cannot pass (review F2). A planted model that learned only the cue fails it (area
about 0.5) while reaching 0.77 on C2. The thresholds lie well above the backbone and well below a trained natural run.
They are set from those references, not from any coded score. C2′ rests on 30 failures and 133 successes, a small
population; this is stated.

**If the gate fails:**
- the main job exits without work, and no main run starts;
- the result is reported as **"the coded world was not learned to the pre-specified level by W2's recipe at 1B within
  W2's budget"**, with both runs' criteria;
- the main reservation is released;
- W2s2 stops. The gate is never relaxed, and never re-run with other seeds, another learning rate or another budget.
  Such a failure says nothing about the accounts.

**Infrastructure failure of the calibration job** (a node failure, preemption, or a crashed calibration run): one
resubmission with the same seeds, resuming finished runs, logged in the run record (review S6).

The competence gate is written **only when both calibration runs have finished**. If a run crashed, the job exits 1 and
writes nothing, so a crash can never be recorded as "not learned" (implementation review F2). A gate file, once written,
is never rewritten.

**Timing condition (coordinator, 2026-12-13; derivation corrected after the confirming implementation review, S1).**
The main job's limits were costed from H100 timings:
- a coded main run takes 510 s;
- the coded backbone scoring takes 180 s;
- start-up takes 60 s.

When both calibration runs have finished, the calibration job also writes `timing_gate.json` (once).

**The measured slowdown $f$.** It is the larger of the two calibration runs' summed training-step times, each divided by
its budget of 272 s (1.066 × 255 s, the H100 training time scaled to the coded token count). The measurement uses
`train_metrics.jsonl`. A calibration run keeps no training state, so a resumed calibration run restarts and its file
holds one attempt. A timing taken from a partial attempt therefore cannot understate (review M2).

**When the condition passes.** It passes only if $f$ is at most the largest slowdown at which the main job's own stop rule
still lets every planned pair start and finish, given $n$ pairs and the limit $L$ in seconds:

$$60 + 180 f + (2n - 2) \cdot 510 f + 2.3 \cdot 510 f \le L - 120.$$

The left side is start-up, backbone scoring, every run before the last one, and the stop rule's need before the last
broken run. This gives the following allowed slowdowns, set in `config.f_max`:

| Plan | $n$ | $L$ | Allowed slowdown |
|---|---|---|---|
| Minimal | 6 | 7,200 s | 1.088 |
| Full | 9 | 10,800 s | 1.116 |

A planted test simulates the stop rule. At the allowed slowdown every planned pair finishes, and 1% above it the
condition fails.

**Recording and failure.** The GPU of every run is recorded in its `DONE.json` and printed in the report. If the
condition fails, the main job does not start. This is an engineering outcome, not a scientific one. The coordinator
decides on a re-costed submission by a logged deviation, before any main run exists.

**Divergence (confirming review M1).** A run whose training loss becomes non-finite writes `DIVERGED.json`.
- For a calibration run, this counts as a finished run that fails the competence gate ("finite losses: no"). It is a
  scientific result and is never retried.
- A diverged main run is likewise recorded, never retried, and reported. Its pair is incomplete.

**Smoke of the main path** (review S6). The smoke runs only if the competence gate passed (implementation review M9).
It trains 3 steps of the coded broken version at seed 16 under `smoke/`, with checkpoint scoring at every step and the
full final plan.

`smoke_gate.json` is written only if the smoke process finished. It records finite losses, checkpoint scoring at every
step, and final records present. A crash leaves no gate and is an infrastructure failure. Because the smoke's scores
are never read, the smoke may be re-run after an infrastructure failure, or after a fix logged as a deviation
(implementation review F2). Its adapters are deleted. The main job needs this gate too.

**Per-run inclusion in the main analysis** stays W2s's rule (A's rule), for comparability, together with W2s's deviation
W2s-D1: if exclusions differ between versions, every finished run governs every reading. The report calls these runs
"passing A's rule", not "competent", because the untrained backbone also passes it (review M8). C2, C2′ and C3 are never
used to exclude a run: the broken version is expected to be less decisive, and excluding on decisiveness could select.
They enter instead through the study-level decisiveness condition (section 7.2).

## 7. Estimands and readings

### 7.1 Primary (pre-specified; one reading, no multiplicity correction)

Let $b$ be the untrained backbone's goal effect on the coded primary items, and let $E^{v}_{s}$ be the absent arm's goal
effect in version $v$ at seed $s$. Then

$$\mu_c = \operatorname{mean}_s \left(E^{\text{sham}}_{s} - b\right), \qquad r_c = \frac{\operatorname{mean}_s \left(E^{\text{broken}}_{s} - b\right)}{\operatorname{mean}_s \left(E^{\text{sham}}_{s} - b\right)}.$$

- **Population.** The 414 take failures decided by the agent's position, which are W2s's primary items, in coded form.
- **Scale.** Nats is the declared primary scale.
- **Unit of replication.** The seed.
- **Pairs required.** At least six complete pairs are needed; otherwise the reading is "not interpretable".

**Step 1: existence, with an absolute and a relative margin.** A paired 95% interval for $\mu_c$ gives one of three
readings:
- **present:** the lower bound is above 0;
- **absent within the margin:** the upper bound is below 0.25 nats, **and** the upper bound of the gap-normalized sham
  effect is below $0.27 \times 0.0598 = 0.0161$ (review S5). Here 0.0598 is W2s's natural gap-normalized sham effect,
  pinned in `config.NAT_GAPNORM_SHAM` and re-computed by the data gate. The 0.25-nat margin is about a quarter of W2s's
  natural sham effect (0.93 nats). The relative clause keeps the same quarter for a coded model that is less decisive.
  The relative clause can only turn "absent" into "not determined". If the gap-normalized values cannot be computed
  (any run's gap missing or not positive), the clause counts as not met (implementation review F1);
- **not determined:** otherwise.

If the reading is not "present", the primary reading is "no effect to remove", qualified by the existence reading.

**Step 2: the kept fraction.** If $\mu_c$ is present, $r_c$ gets a 95% Fieller interval with the seed as the unit. It is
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

The reading labels are W2s's and are kept for comparability. "The shortcut" in them means "the contingency-dependent
part", never a claim that the transcripts produced it (section 3).

The same ratio on $d_z$, the probability shift and the net share of decisions changed is printed beside the primary.
These are printed, not read. The report also states for how many seeds the broken effect is below the sham effect
(review M5).

### 7.2 Co-readings that qualify the interpretation (pre-specified; they never change the primary reading)

1. **Manipulation check (review F1).** $m_c$ is the coded sham version's mention effect on the primary items, above the
   coded backbone, with a paired 95% interval. It reads "present" if the lower bound is above 0, "absent within the
   margin" if the upper bound is below 0.25 nats, and "not determined" otherwise.

   It shows whether a mention of a code moves the prediction at all. L predicts it present. It conditions the
   P-leaning rows of section 7.4. Its broken-over-sham kept fraction is printed as well.
2. **Gap-normalized $r_c$ (review S4).** Each run's effect above the backbone is divided by its own success–failure gap,
   then the same Fieller interval and reading are applied. It is printed beside the primary.
3. **Decisiveness condition (review S4).** It is **met** if the coded broken runs' mean C2′ is at least 0.90 and their
   mean C3 is at least 5 nats, on the neutral line. If it is not met, the primary is reported with the qualifier "the
   broken coded models do not treat the primary items as settled; a low ratio is not read as removal of the shortcut",
   and rows R1 and R2 are not interpreted.

### 7.3 Secondary (pre-specified, one test, outside the primary family)

The cross-world difference is

$$\Delta = r_c - r_n,$$

computed against W2s's nine natural seed pairs (seeds 7 to 15), as stored in W2s's metrics (`primary.num` and
`primary.den`).

The seeds of the two worlds are independent, so each world's kept fraction gets a delta-method variance from its own
paired seed values:

$$\widehat{V}(r) = \frac{s^2_{\text{num}} - 2 r\, s_{\text{num,den}} + r^2 s^2_{\text{den}}}{k\, \bar d^{\,2}},$$

where $s^2_{\text{num}}$ and $s^2_{\text{den}}$ are the seed variances of the broken and sham effects,
$s_{\text{num,den}}$ is their covariance, $k$ is the number of seeds, and $\bar d$ is the mean sham effect. The 95%
interval for $\Delta$ uses Welch–Satterthwaite degrees of freedom. This replaces the first draft's percentile bootstrap,
which the review showed under-covers (S3).

Simulated with both worlds sampled (section 8), the total false-difference rate at a true difference of zero is 0.04
to 0.05. The "no difference beyond a third" reading appears at most 0.026 of the time at a true difference of a third.

- **Readings:**
  - "coded keeps more": the lower bound is above 0;
  - "coded keeps less": the upper bound is below 0;
  - "no difference beyond a third": the interval lies inside $\pm 1/3$;
  - "not determined": otherwise.
- **When it is computed.** Only if the primary interval is bounded.
- **How it is read.** It is worded as **consistent with** several explanations (section 2.1), and the account
  attribution in section 7.4 does not depend on it.

### 7.4 Outcomes and what each would mean

The report prints the matching row, computed by `W2s2_analysis.interpret`.

| Row | Condition | Pre-specified interpretation |
|---|---|---|
| R1 | $\mu_c$ present; $r_c$ "removed" | In the coded world the effect depends on the take–listing contingency, and no name-specific knowledge is needed for that. This does not separate a learned shortcut (L) from a name-independent frame-level prior that the counter-evidence overrides (F). It shows a name-free route is **sufficient**, not that the natural effect used it. |
| R2 | $\mu_c$ present; $r_c$ "partly" or "reduced by at least a third" | Part of the coded effect depends on the contingency without names; its size is not settled. As R1 for that part. |
| R3 | $\mu_c$ present; $r_c$ "kept" or "less than two thirds removed"; $m_c$ present | Without names the contingency does not carry the coded effect, although the coded model responds to a mention of a code. Consistent with P (a name-specific link), with name-specific dynamics knowledge, or with T (a shortcut that needs lexicalized entity representations). Not separated. L as the whole story is contradicted. |
| R3x | as R3, but $m_c$ not present | The contingency does not carry the coded effect, and the coded model is not shown to respond to a mention of a code. It may not have learned a mention-level cue at all. **Nothing about P.** |
| R4 | $\mu_c$ present; $r_c$ "increased" | Not predicted by any account; reported. |
| R5 | $\mu_c$ present; $r_c$ "not determined" | Nothing concluded about the kept fraction; the existence result stands. |
| R6 | $\mu_c$ absent within the margin; $m_c$ present | A coded goal effect, if any, is below 0.25 nats and small relative to the coded models' decisiveness, although the coded model responds to a mention of a code. Consistent with P, name-specific dynamics knowledge, or T. Not separated. |
| R6x | $\mu_c$ absent within the margin; $m_c$ not present | A coded effect, if any, is below the margin, and the mention-level cue may not have been learned. **Nothing about P.** |
| R7 | $\mu_c$ not determined | Nothing concluded. |
| R8 | fewer than six complete pairs | Not interpretable. |
| – | calibration gate failed | Not run. The coded world was not learned to the pre-specified level; nothing about the accounts. |

**Default rules:**
- **Rows and the secondary test.** Every row stands whatever the secondary test reads (review M1).
- **When the secondary agrees with the natural world.** A secondary reading of "no difference beyond a third" adds only
  that $r_c$ lies within a third of $r_n$, an interval that at $r_n = 0.49$ spans about 0.16 to 0.82. It is never read as
  "the worlds behave the same".
- **When the secondary differs.** "Coded keeps more" or "coded keeps less" is consistent with name-specific knowledge,
  with tokenization and length, with decisiveness, or with a change in the effect's composition (section 2.1).
- **Decisiveness.** If the decisiveness condition is not met, R1 and R2 are reported with its qualifier and not
  interpreted.

### 7.5 Exploratory (pre-specified list; no claims)

- **Other failure sets:**
  - $r_c$ on the 418 non-take position failures, where the contingency is not broken (W2s found 1.18);
  - $r_c$ on all 1,500 failures and on each failure type.
- **Composition of the effect:**
  - the goal-minus-mention remainder per version (W2s's was 0.30 nats in the broken version, and untouched);
  - aligned and swapped lines against neutral, per version.
- **Comparisons with the natural world:**
  - the coded minus natural sham effect, with a Welch interval;
  - legitimate use of the goal.
- **Per goal type (review M5).** Backbone, broken and sham effects for each goal type on the primary items, because the
  codes are fixed per type.
- **Competence and calibration:**
  - competence per version: the area under the curve of A's rule, within-cue competence, C2, C2′, C3, and the gap;
  - each calibration run's criteria beside the main runs' values.
- **Learning curves** at W2's checkpoints. Across worlds, curves are compared by fraction of training, not by step,
  because coded runs take about 6.5% more steps (review M7).

## 8. Power and precision

The simulation is `scripts/research/W2s2_power.py`, with output in `W2s2_power.json` (cell sizes recorded in each
entry). It runs through the analysis's own reading functions.

**Variance model.** W2s's seed-level values on the primary items:
- the sham effect above the backbone has mean 0.926 and SD 0.198;
- the broken effect has SD 0.231;
- the two correlate within a seed at 0.466.

**Settings.** The coded sham effect $\mu_c$ is unknown, so it is varied. Three variance settings are used:
- **W2s SDs**, whatever the mean;
- **SDs scaled with $\mu_c$**, which makes power independent of $\mu_c$. This setting is an optimistic bound (review M2);
- **1.5 times W2s's SDs**.

With 8 degrees of freedom, W2s's SDs are themselves uncertain, by a factor of about 0.68 to 1.92. So the 1.5× setting is
not a worst case. The power simulation uses the absolute existence margin only; the relative clause can only lower the
chance of "absent".

The tables below use W2s SDs, with 2,000 simulated studies per cell.

**Full version, nine pairs:**

| True $\mu_c$ (nats) | True $r_c$ = 0 | $r_c$ = 0.25 | $r_c$ = 0.5 | $r_c$ = 1 |
|---|---|---|---|---|
| 0.93 | removed 0.97 | reduced-by-a-third 0.82, removed 0.17 | the two "size not determined" readings 0.69, partly 0.16, not determined 0.16 | kept 0.98 |
| 0.6 | removed 0.72, reduced 0.28 | reduced 0.80 | not determined 0.53, size-not-determined readings 0.46 | kept 0.71, less-than-two-thirds 0.29 |
| 0.4 | reduced 0.53, removed 0.39 | reduced 0.52, not determined 0.41 | not determined 0.72 | less-than-two-thirds 0.52, kept 0.40 |
| 0.25 | not determined 0.39, reduced 0.37, removed 0.15, no effect 0.10 | not determined 0.65 | not determined 0.76 | not determined 0.40, less-than-two-thirds 0.34 |

**Minimal version, six pairs:**

| True $\mu_c$ (nats) | True $r_c$ = 0 | $r_c$ = 0.25 | $r_c$ = 0.5 | $r_c$ = 1 |
|---|---|---|---|---|
| 0.93 | removed 0.83 | reduced 0.83 | not determined 0.42 | kept 0.85 |
| 0.6 | reduced 0.50, removed 0.46 | reduced 0.60, not determined 0.32 | not determined 0.68 | kept 0.50, less-than-two-thirds 0.47 |
| 0.4 | reduced 0.47, not determined 0.26, removed 0.24 | not determined 0.60 | not determined 0.79 | less-than-two-thirds 0.45, not determined 0.28, kept 0.24 |

**Existence clause** (the probability of each reading; now recorded in the JSON):

| True $\mu_c$ | Nine pairs, W2s SDs | Nine pairs, 1.5 times SDs | Six pairs, W2s SDs |
|---|---|---|---|
| 0 | absent 0.90, not determined 0.07 | absent 0.56, not determined 0.40 | absent 0.70, not determined 0.28 |
| 0.1 | absent 0.43, not determined 0.29, present 0.28 | absent 0.28, not determined 0.58 | absent 0.30, not determined 0.52 |
| 0.25 | present 0.91 | present 0.60, not determined 0.38 | present 0.68, not determined 0.30 |
| 0.4 | present 1.00 | present 0.94 | present 0.97 |

A real but small coded effect of 0.1 nats reads "absent within the margin" in 43% of nine-pair studies, which is why R6
claims only "below 0.25 nats", never "no effect" (review S5).

**Manipulation check.** On the natural sham runs the mention effect was 0.75 nats (95% interval 0.54 to 0.96). If the
coded effect is of that order, the check is present with high probability, as for $\mu_c$ in the existence table. If
the coded effect is near zero, R3x and R6x apply.

**Secondary test**, with both worlds sampled (natural: nine pairs at $r_n = 0.5$; 2,000 studies per cell):

| Coded pairs, $\mu_c$ | True $\Delta$ = 0 | $\Delta$ = 1/3 | $\Delta$ = 0.5 ($r_c$ = 1) | $\Delta$ = −0.5 ($r_c$ = 0) |
|---|---|---|---|---|
| 9, 0.93 | false difference 0.041; within a third 0.66 | keeps more 0.85; within a third 0.019 | keeps more 0.996 | keeps less 0.99 |
| 9, 0.6 | false 0.050; within a third 0.30 | keeps more 0.61; within a third 0.018 | keeps more 0.91 | keeps less 0.91 |
| 9, 0.4 | false 0.042; within a third 0.06 | – | keeps more 0.61 | – |
| 6, 0.93 | false 0.047; within a third 0.47 | keeps more 0.71; within a third 0.022 | keeps more 0.96 | keeps less 0.96 |
| 6, 0.6 | false 0.058; within a third 0.13 | keeps more 0.44; within a third 0.017 | keeps more 0.72 | keeps less 0.69 |

**Reading of the power:**
- **Where the full version decides well.** If $\mu_c$ is at least 0.6 nats, P's "kept" (true $r_c = 1$) and L's or F's
  "removed" or "reduced" (true $r_c \le 0.25$) are each read correctly with probability 0.71 to 0.98, and the wrong side
  essentially never occurs.
- **Existence.** The existence clause is well powered at nine pairs.
- **The minimal version** loses about a third of the power at $\mu_c$ = 0.6.
- **What neither version settles.** A true $r_c$ of 0.5 reads as a "size not determined" reading or as "not determined",
  as W2s's did.
- **The secondary test** keeps its nominal error rates, but detects only large differences unless $\mu_c$ is near the
  natural value.

The full version is recommended.

## 9. Runtime, from measurement

**Source.** W2s's job 7702518 on an H100 80 GB, with the same runner code path, model (OLMo-2-0425-1B), recipe and
partition constraint. All 18 absent-arm runs took 466 to 471 s inside Python, and 471 to 472 s wall clock between starts
(checked independently by the reviewer, M3):
- loading: 14 s;
- training: 253 to 257 s for 169 to 171 steps;
- checkpoint scoring: 132 to 133 s;
- final scoring: 63 s.

**Correction (review M3).** The proposal's 0.155 GPU-h per run was W2's per-run figure. For the absent arm alone the
measured cost is **0.131 GPU-h**.

**Scaling to the coded world.** Training time scales with optimizer steps at a fixed number of tokens per step (1.066).
Scoring time scales with scored tokens (1.079, used for both checkpoint and final scoring). A coded main run therefore
takes

$$20 + 1.066 \times 255 + 1.079 \times (133 + 63) + 7 \approx 510 \text{ s} \approx 0.142 \text{ GPU-h},$$

where 20 s is loading (including coding) and 7 s is process start and final validation.

Other jobs:
- **Calibration run:** trains the same way but scores only the neutral line and skips checkpoint scoring, so about
  305 s.
- **Smoke:** about 150 s.
- **Untrained backbone's coded scoring:** about 2.5 minutes.

**GPU type.** No H200 run was measured. Both GPU jobs are constrained to H100 or H200. The timing condition (section
6) decides from the calibration runs' measured training compute, on whichever GPU the job received, whether the main
job's own stop rule can complete every planned pair within its limit.

**No separate timing smoke is proposed.** It is the same code path, model and GPU type, and the only change, sequence
length, is measured exactly on CPU. The calibration job measures the coded run time before the main job starts. The main
job also stops starting new pairs when the time left is short (section 10).

| Version | Jobs | Expected GPU-h | `-t` limits | Reserved (worst case) |
|---|---|---|---|---|
| Minimal (6 pairs) | calibration: 2 × 305 s + smoke 150 s + 1 min; main: 12 × 510 s + 3 min | 0.23 + 1.75 = **2.0** | 0:25 and 2:00 | **2.42** |
| Full (9 pairs) | calibration as above; main: 18 × 510 s + 3 min | 0.23 + 2.60 = **2.8** | 0:25 and 3:00 | **3.42** |

The main job's `-t` margins are 14 to 15%. The calibration job's limit was raised from 0:20 to 0:25 (implementation
review M11), a margin of about 80%. The calibration job has no stopping rule of its own; a cut leaves no gate and is
resubmittable. If calibration fails, about 0.23
GPU-h is spent and the main reservation is released.

**Storage on ICE.** W2s's 26 runs took 1.9 GB, about 73 MB per run (three adapters of about 24 MB each, plus scores).
Expected use:
- full version: about 1.4 GB (18 main runs, 2 calibration runs with the final adapter only, the backbone's scores,
  logs);
- minimal version: about 0.95 GB.

Coded data are rebuilt in memory and never stored. Outputs go only to `/storage/ice1/2/1/gmat3/research/W2s2`. W2's
and W2s's trees are read only.

## 10. Jobs, gates, stopping and retries

All jobs are submitted from a clean checkout at the freeze tag, by the coordinator after owner approval, with
`pace/W2s2_submit.sh`. Every job carries:
- `-A coc -q coc-ice`;
- `--nice=0` (`W2S2_NICE`, default 0; the coordinator's setting of 2026-12-13);
- `--deadline=2026-12-16T17:00:00`.

The GPU jobs use `--constraint=gpu-h100|gpu-h200`, the measured type. Variables are passed as
`VAR=… sbatch --export=ALL`, never inside `--export`.

`sub()` rebuilds the job environment explicitly (implementation review S2):
- it unsets the development and override variables (`W2S2_DEV`, `W2S2_W2S_METRICS`, `W2S2_W2_RUNS`, `W2_A_IN`,
  `W2_OUT`, `W2S2_OUT`);
- it sets `W2S2_ROOT`, `W2S2_CODE`, `W2S2_PLAN` and `W2S2_LIMIT_S`.

`W2s2_env.sh` refuses `W2S2_DEV` outside the development tree.

| Order | Job | Partition and limit | Depends on | What it does |
|---|---|---|---|---|
| 0 | `W2s2-check` | ice-cpu, 0:45 | – | Unit tests (W2s2, W2s, W2), then `W2s2_check.py`, which writes `gates/data_gate.json` |
| 1 | `W2s2-calib` | ice-gpu, 1 GPU, 0:25 | submitted after the data gate passes | Two calibration runs; then, if both finished, `calib_gate.json` and `timing_gate.json`; then, if the competence gate passed, the 3-step smoke and `smoke_gate.json`. Exit 1 means an infrastructure failure with no gate written |
| 2 | `W2s2-runs` | ice-gpu, 1 GPU, 2:00 (minimal) or 3:00 (full) | `afterany:1` | Exits without work unless the data, calibration, timing and smoke gates all pass; scores the coded backbone; runs `RUN_ORDER` (broken then sham, seed by seed), skipping finished runs and resuming partial ones |
| 3 | `W2s2-analysis` | ice-cpu, 0:30 | `afterany:2` | `W2s2_analysis.py`. If the study stopped at a gate, it writes the pre-specified gate report (implementation review M8). Otherwise it checks that W2s's metrics still match the hash recorded by the data gate (M2) and that every run was made under `W2S2_PLAN` (M7), then writes `analysis/W2s2_metrics.json`, `W2s2_report.md` and `SHA256SUMS` |

**Why `afterany` (review S6).** With `afterany` and the gate files, a failed gate or a crashed calibration job makes
job 2 exit at once instead of pending forever.

**Queue slots.** The check runs alone, then jobs 1 to 3 are queued together, so at most three W2s2 jobs are queued at
any time.

**Data gate.** Section 4.4 and the script's header list its checks.

**Development runs.** The data gate was run on development trees on 2026-12-13. These runs are not gates of record.
- CPU job 7721880 ran the code before the implementation review.
- CPU job 7722043 ran it after the fixes, with the mention check added. All 114 checks passed at all eleven seeds, and
  31 unit tests passed, in 487 s.
- CPU job 7722165 ran it after the confirming review's fixes, with the vocabulary check added. All 115 checks passed at
  all eleven seeds, and 31 unit tests passed, in 493 s.

Details are in the run record. The gate of record is written once, by job 0 at the freeze tag.

**Stopping in the main job (no run starts too late to finish).**
- **The run-time estimate.** It starts at 510 s times the measured slowdown $f$ and rises to the longest run the job has
  finished. Starting from $f$, rather than from zero, means a resumed partial run cannot make the estimate too short
  (confirming review M3).
- **The need before each run.** Before a broken run, which starts a new pair, the need is 2.3 times the estimate. Before
  a sham run it is 1.15 times the estimate.
- **The test.** A run starts only if its need leaves at least 120 s before `W2S2_LIMIT_S`, the job's `-t`.

A cut job therefore leaves complete pairs. Six complete pairs are read; fewer are "not interpretable".

**Status file (confirming review S2).** The main job's last step writes `status/runs_end.json`. It lists every planned
run as complete, diverged or missing, any failed runs, whether the stop rule ended the loop, and whether the backbone was
scored. The file is removed when the job starts, so a killed job leaves none.

**Retries.** There is exactly **one** resubmission of the whole chain, in total (confirming review M7):
- **What it covers.** It is used for an infrastructure failure of the calibration job, or whenever planned main runs are
  missing after the main job ends. The cause of missing runs may be infrastructure (a node failure, preemption, or an
  out-of-memory error fixed by a smaller batch with identical scores), a failed run, or a stop-rule stop.
- **Mandatory when planned runs are missing.** When planned main runs are missing and the resubmission has not been
  used, the resubmission is **mandatory**, and it is made **before any reading exists**. In that state the analysis
  writes "no reading computed; resubmission pending" and computes nothing (planted test). The decision to complete the
  planned seeds is therefore never made with a result in view.
- **After the resubmission.** The analysis reads whatever complete pairs exist and lists the missing and diverged runs.
  No seed outside `RUN_ORDER` is ever added.
- **What a failure stops.** A failure of a main run or of the backbone scoring stops that unit only; the job continues
  with the next.
- **How it is made.** `pace/W2s2_submit.sh resubmit` resubmits the chain with the same limits, skipping finished or
  diverged runs and existing gates. It refuses while any earlier W2s2 job is still queued or running, and it refuses a
  second resubmission.
- **Bookkeeping.** Only successful submissions are logged in `jobs.txt`, and a partially submitted chain is cancelled
  (confirming review M6).
- **Scientific gates:** a failed scientific gate is never retried.
- **Analysis:** it may be re-run.
- **Record:** every retry is logged in `W2s2_runs.md`.

**Ledger.** The coordinator reserves the worst case before submission (2.42 or 3.42 GPU-h, study W2s2) and releases
whatever a failed gate leaves unused.

### 10.1 Smoke plan and order of events (all after the owner's approval and the coordinator's freeze)

| Step | Who | What | Cost |
|---|---|---|---|
| 1 | coordinator | Freeze tag `research-W2s2-design-frozen-2026-12-XX` at the reviewed commit; clean ICE checkout at `research/W2s2/code`; ledger reservation (2.42 or 3.42 GPU-h) | – |
| 2 | coordinator | `W2S2_PLAN=<plan> pace/W2s2_submit.sh check`: unit tests and the data gate of record (CPU, about 7 minutes) | CPU |
| 3 | coordinator | After `data_gate.json` passes: `W2S2_PLAN=<plan> pace/W2s2_submit.sh chain` | – |
| 4 | job 1 | Calibration runs, then the competence and timing gates, then the main-path smoke (the smoke of this study) | about 0.23 GPU-h |
| 5 | job 2 | Starts only if all four gates pass; otherwise exits at once | 1.75 or 2.60 GPU-h |
| 6 | job 3 | Analysis or the gate report | CPU |

No separate timing smoke is needed. The calibration runs are the timing measurement, and the timing condition is
machine-checked before the main job does anything. The development runs of the data gate (section 10) are the CPU smoke
of the data path.

## 11. What W2s2 cannot show

- **That the effect owes nothing to pretraining.** The English frame, the verbs and generic in-context mechanisms are
  kept. "Name-free" means "needs no name-specific pretrained knowledge". A frame-level prior (F) cannot be told apart from
  a learned shortcut (L).
- **Which route the natural model used.** A coded result shows sufficiency or what happens in the coded world. With
  names available, the natural model may use a name-specific route even where a name-free one exists.
- **The name–success link apart from other name-specific knowledge, from tokenization and lexicalization (T), or from a
  change in the effect's composition** (section 2.1). Separating them would need a partly coded world, for example
  receptacles only, which is not part of this design.
- **A clean cross-world comparison.** The natural values come from W2s's seeds 7 to 15. The coded world also differs in:
  - sequence length: 6.6% more training tokens and steps for the same two passes;
  - the share of the loss on entity-string pieces;
  - name-specific dynamics help.
- **Perfectly meaningless codes.** Every code is two tokens with a unique first piece, and pieces that are English words
  of three or more letters in the system list were rejected. A few common fragments the list lacks remain (for example
  " mom", " mis", " tak"). Two-letter pieces pass the rule, and two of them are also words of the transcript's frame:
  diningtable's code "gozek" begins with " go", and fork's code "tosem" begins with " to" (implementation review M13).
  These were all assigned at random to objects, which rules out a systematic name-specific association, not every
  association.
- **Anything about the natural arm, other backbones, other players or other readouts.** The results cover OLMo-2-1B, the
  absent arm, A's privileged player and items, and the first-token readout only.
- **Understanding.** Nothing beyond the calibration gate's criteria is claimed about competence.

## 12. Review and responses

One fresh, independent methodological reviewer read the draft at commit 2870851. The review is saved verbatim:
[review_W2s2_methods_2026-12-13.md](review_W2s2_methods_2026-12-13.md). Every finding was accepted and is answered below.

| Finding | Response |
|---|---|
| F1a: "removed" does not show a learned shortcut; a frame-level prior is equally consistent | Accepted. Account F added beside L and stated as not separated (section 3). R1 and R2 now say "a name-free route is sufficient", in the reviewer's wording (section 7.4). |
| F1b: sufficiency turned into a natural-world claim; "no difference beyond a third" over-read | Accepted. Section 3 states what a coded result licenses about the natural world. The rows make no natural-world attribution. The secondary reading "within a third" is never read as "the worlds behave the same" (section 7.4, default rules). |
| F1c: "kept" and "absent" also follow from lexicalization or learnability, or from a cue never learned | Accepted. Account T added. A manipulation check, the coded sham mention effect, is pre-specified (section 7.2). R3 and R6 are P-compatible only when it is present; otherwise R3x and R6x say "nothing about P". |
| F1, item 4: "separates" is a disentanglement claim | Accepted. Section 2.1 now says the design "is designed to remove the name-specific route; it does not separate …". |
| F2: C2 and C3 can be passed through the listing cue | Accepted. C2′ added: take successes against the 30 primary failures whose object is named earlier, threshold 0.90, from references only (natural 0.996 to 1.000; backbone 0.694; recomputed here). A planted cue-only model fails it (section 6). Section 2.1 cites C2′. |
| F3: the data gate, tests and job scripts did not exist | Implemented: `W2s2_check.py`, `tests/test_w2s2.py` and `pace/W2s2_*`. The data gate passed every check at all eleven seeds on a development tree (CPU job 7721880). An independent implementation review follows before any freeze. |
| S1: shared first tokens, longer codes, more loss on entity tokens | Fix 1 taken: the codebook was redrawn with the real tokenizer. Every code is exactly two tokens, no two codes share a first token, and no piece of three or more letters is an English word (section 4.1). Token inflation fell from 11% to 6.6%. The loss-mass shift and lexicalization (T) are stated in sections 2 and 11. |
| S2: the ratio does not absorb a change of composition; coding reduces rather than removes dynamics help | Accepted. Section 2 now says verb frames restore function in context. Section 2.1, item 1, states the composition caveat and reads $r_c$ only as "the share of the coded effect the contingency carries". |
| S3: the secondary bootstrap is anti-conservative; error rates are computed against a fixed reference; the table depends on it | Accepted. It is replaced by a delta-method interval with Welch degrees of freedom, with error rates simulated with both worlds sampled: 0.04 to 0.05 total false difference, and at most 0.026 false equivalence at a difference of a third. Power is reported at $\mu_c$ of 0.93, 0.6 and 0.4 (section 8). The row attribution no longer depends on it, and it is worded "consistent with" (section 7.3). |
| S4: the decisiveness of the main runs on the primary items is not checked | Accepted. The study-level decisiveness condition (the broken version's mean C2′ ≥ 0.90 and mean C3 ≥ 5 nats) qualifies the reading without excluding runs. The gap-normalized $r_c$ is a pre-specified co-reading (section 7.2). |
| S5: the absolute 0.25-nat margin and R6's wording | Accepted. "Absent" now also needs the gap-normalized upper bound below 0.27 × 0.0598. R6 reads "below 0.25 nats", conditioned on the manipulation check. Power at $\mu_c$ = 0.1 is reported (section 8). |
| S6: no smoke of the main path; `afterok` deadlock; no calibration retry | Accepted. A 3-step smoke of the main path and `smoke_gate.json` were added to the calibration job, which exits 0. The main job uses `afterany` and reads all three gates. One infrastructure resubmission of the calibration job is allowed (sections 6 and 10). |
| M1: outcome combinations without a row | Default rules added: rows never depend on the secondary test (section 7.4). |
| M2: the existence table was not in the JSON; the scaled setting is optimistic; the SDs are uncertain | The existence breakdown and the cell sizes are now written to `W2s2_power.json`. Both caveats are stated (section 8). |
| M3: the provenance of 0.155; the H200 assumption | Corrected (section 9). |
| M4: fix the plan; the analysis job needs `W2S2_PLAN` | The design recommends the full version. The coordinator fixes it at allocation, before submission. `W2S2_PLAN` is required by every job, including the analysis, through `W2s2_env.sh` (section 5). |
| M5: per-unit heterogeneity | Each seed's direction and the per-goal-type effects are in the report (sections 7.1 and 7.5). |
| M6: "The …" and "… is" contexts | Added to `coding.CONTEXTS`. They are checked for every code by the codebook generator and the data gate. |
| M7: curves across worlds | Compared by fraction of training (section 7.5); the report says so. |
| M8: "competent" | The report says "passing A's rule" and notes that the backbone passes it too (section 6). |
| M9: provenance of the margin | Justified directly as about a quarter of W2s's natural sham effect, with a relative clause (section 7.1). The reference to the project's shared dissociation definition (coordinator's addendum 3, not in this repository) was dropped. |

### 12.1 Implementation review and responses

One fresh, independent implementation reviewer read commit f503fe4. The review is saved verbatim:
[review_W2s2_implementation_2026-12-13.md](review_W2s2_implementation_2026-12-13.md). It found the coding transform, the
coded construction and the runner sound, with no name leaks on a full scan of the real pool and items. Every finding was
fixed. The fixes received a confirming review (section 12.2).

| Finding | Fix |
|---|---|
| F1: the relative margin was dropped when any gap was below 1 nat | Gap-normalized values are computed whenever every gap is positive. If they cannot be computed, "absent" reads "not determined". Two planted cases with small sham gaps (settle 0.6 and 0.45) must read "not determined" and do. |
| F2: an infrastructure failure wrote a permanent failed gate | The competence gate is written only when both calibration runs have finished; otherwise the job exits 1 with no gate. The seed list is assigned first, so a failure aborts. The smoke gate is written only if the smoke process finished. The smoke may be re-run after an infrastructure failure (section 6). |
| S1: R1 and R2 were printed when the decisiveness condition failed | `row_interpreted: false`; the report prints the row "not interpreted". Planted assertion added. |
| S2: development settings could reach frozen jobs | `sub()` unsets the development and override variables and sets the job environment explicitly. `env.sh` refuses `W2S2_DEV` outside the development tree. |
| M1: a vacuous regex branch | Rewritten without word boundaries; tested on space-free, glued and suffixed forms. |
| M2: the W2s metrics hash was never verified | The analysis refuses to run if W2s's metrics differ from the hash in `data/check.json`. After the confirming review (M4), it also refuses if `check.json` differs from the hash stored in the write-once `data_gate.json`. |
| M3: two weak checks | `names_left` added for the validation trajectories; coded, natural and W2s target counts asserted equal. |
| M4: W2s's round trip missing | Restored. |
| M5: the relative clause read a band | It reads the upper bound only. |
| M6: a stale "11%"; calibration criteria missing from the report | "6.5%"; the report prints each calibration run's criteria, the timing gate, and the GPU of every run. |
| M7: a silent plan default | No default: the runner and the analysis refuse to run without `W2S2_PLAN`, and the analysis asserts that every run was made under it. |
| M8: the analysis crashed after a failed gate | It writes the pre-specified gate report (planted test). |
| M9: smoke after a failed gate | The smoke runs only after a passed competence gate. |
| M10: no resubmission path; base scoring could end the main job | `submit.sh resubmit` (once). Base-scoring failure is logged and the runs continue. |
| M11: the calibration limit had no margin | Raised to 0:25. |
| M12: planted gaps | Cases added for R2 via "reduced …", R3 via "less than two thirds …", small gaps, uninterpreted R1, and the gate reports. |
| M13: " go" and " to" pieces | Stated in section 11. |

**The coordinator's requests of 2026-12-13, also met here:**
- the H100 or H200 constraint, with the GPU recorded per run, and the timing condition (sections 6 and 9);
- the per-run stopping rule (section 10);
- a per-seed check that the mentions seen by the construction, and the cue tables, equal the natural ones under the
  decoding map. It covers the unmodified, broken and sham versions, in the data gate at every seed and in a unit test;
- `--nice=0`.

### 12.2 Confirming implementation review and responses

A second fresh reviewer checked the fixes at commit 1ad85e6. The review is saved verbatim:
[review_W2s2_implementation_confirming_2026-12-13.md](review_W2s2_implementation_confirming_2026-12-13.md).

**What it confirmed.**
- All four fatal and serious findings of the first review are resolved, and 12 of its 13 minor ones; the 13th, M2, is
  completed under M4 below.
- The mention-set swap is sound, and no counterexample could be found. On real data, removing the swap broke both the
  commutation check and the mention-profile check, while the modification counts alone stayed identical. This is why
  the full equality checks are needed.

It raised two new serious findings and nine minor ones. All are fixed:

| Finding | Fix |
|---|---|
| S1: the timing threshold of 1.14 did not guarantee that the stop rule completes the plan (under the minimal plan it admitted slowdowns ending at five pairs) | The allowed slowdown is now derived from the stop rule itself, per plan: 1.088 (minimal) and 1.116 (full). It is measured from the calibration runs' training compute, and a planted stop-rule simulation shows every pair fits at the threshold (section 6). |
| S2: after an incomplete main job, the analysis would read the surviving pairs before the resubmission decision | Status file `status/runs_end.json`. When planned runs are missing, the one resubmission is mandatory and made before any reading; the analysis writes "no reading computed" until then (planted test). "No seed outside `RUN_ORDER` is ever added" (section 10). |
| M1: a diverged calibration run was treated as infrastructure and could be retried | `DIVERGED.json`: a finished, failing run, never retried (planted test). |
| M2: the timing record could understate | The record is written in a `finally` for every attempt, and the timing condition uses training compute from one attempt (section 6). |
| M3: the stop rule's estimate could be too short after a resume | The estimate is initialized from the measured slowdown. |
| M4: the link between `check.json` and the data gate was unverified | The analysis requires `check.json` to match the data gate's stored hash. |
| M5: the leak check was narrower than claimed | The data gate checks that every word of every coded text, lower-cased, is a frame word or a code: samples at every seed, items, and evaluation lines. |
| M6: submission bookkeeping | Only successful submissions are logged; a partial chain is cancelled; `resubmit` waits until earlier jobs have ended. |
| M7: the design and the code disagreed on resubmissions | One resubmission of the chain in total (section 10). |
| M8: two stop states had no report | A branch for a missing timing gate; the main-status logic covers a main job that never ran or never scored the backbone. |
| M9: the smoke ran after a failed timing condition | The smoke needs both gates. |
| M10: a broken table in the run record | Fixed. |
| M11: "mention counts" overstated | Relabelled as the sets of types per field. |

The fixes are limited to these items, and each is covered by a planted or unit test. As the reviewer recommended, no
further full review was requested. The data gate was re-run on a development tree after these fixes (section 10 and the
run record).

## 13. Deviations

None. Any change after the freeze goes here, dated, and written before the affected results are read.
