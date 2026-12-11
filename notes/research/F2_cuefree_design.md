# F2: does the goal cost discrimination when the outcome is not in the last observation? (design, 2026-12-11)

**Status.** Design of study F2, a review follow-up (priority 1 of the 2026-12-11 pipeline). **Frozen at the annotated
tag `research-F2-design-frozen-2026-12-11`**, after the CPU build, the cue gate (section 12), two independent reviews
and their confirming checks (section 13). No model had been scored. Changes after the freeze go to the deviation log
(section 14), written before the affected results are read. Shared rules: `notes/research/README.md`.

**Code** (branch `research/F2-cuefree`, cut from `research/X-items` with `research/X2-textworld` merged unchanged):
- `wf/research/f2/items.py` (worlds, pairs, checks), `cues.py` (cue-only negative control and its gate),
  `score.py` (scorer, X2's loop), `smoke_gate.py`, `analysis.py`, `report.py`;
- `pace/research/F2_gpu.sbatch`, `F2_cpu.sbatch`, `F2_build.sbatch`, `F2_submit.sh`;
- `scripts/research/f2_power_sim.py` (precision by simulation);
- tests: `tests/test_f2.py`.

Everything else comes from X1 and X2 unchanged: the TextWorld wrapper and room template (`wf/research/x2/world.py`),
the text-only checkers (`x2/facts.py`), the prompt, system line and few-shot examples (`x2/prompts.py`,
`x2_fewshot.json`), the scorer and tokenization gate (`x2/score.py`, `wf/scoring/logodds.py`), and X1's estimands,
bootstrap, tests, Holm and reading rules (`wf/research/x1.py`).

**Label.** The primary family (section 9) is **confirmatory (pre-specified primary)**. Everything else is
**exploratory**, as listed in section 9.

## 1. Question

Claim **C2** (the "discrimination cost") is that the task line naming the action's object (the *aligned* line) raises a
world model's predicted success more on failing actions than on matched succeeding actions, compared with a task line
naming another object (the *swapped* line). If so, the goal makes the model worse at telling failures from successes.

X1 (ALFWorld) and X2 (TextWorld) tested C2 with *success twins*: a failure made into a success by appending a repair
step. Their summaries read "not determined" (X1: no cost detected on the four-model summary, but Llama's full-score
margin narrows; X2: a cost in TextWorld, not determined in the ALFWorld stratum). The cue-only baseline C5
(`c5_cue_baseline.md`) then showed that a rule which tracks no state at all, "the last observation names the object at
its receptacle", separates twins from failures at AUC 0.97 to 1.00. In those designs the success evidence *is* the
last observation, so the models' competence there may only mean they read the latest line, and a change in
discrimination under the goal cannot be separated from a change in how that one line is read.

**F2 asks:** on success/failure pairs whose last observations are identical, so that the step that decides the outcome
must be found further back in the history, does the aligned line (against the swapped line) raise predicted
success more on the failures than on the successes? It also asks first whether the models can tell these successes
from failures at all (competence), and it measures C1, the goal effect on the failures.

**What the design guarantees, stated exactly.** The deciding evidence is not in the last observations, and the listed
cues do not give the outcome away (section 7). It does not force full state tracking: a model that finds the last time
the object's container was opened or closed has all it needs. Competence here therefore means "uses an event several
steps back", not "tracks the whole state".

## 2. Competing explanations and what each predicts

| Explanation | Competence on cue-free pairs | C1 on cue-free failures | C2 on cue-free pairs | Cue-free against revealed pairs |
|---|---|---|---|---|
| E1. Goal-dependent discrimination cost: the goal biases predictions toward success where the state says failure, whatever the form of the evidence | some models competent | positive | cost (AUC falls, failures move more) | a cost in both conditions |
| E2. Cue reading: the models' discrimination on twin items rests on the last observation, and the goal changes how that line is read | low, or much lower than on revealed pairs | positive (the goal effect on failures exists without the cue) | no cost, or not readable (no competence) | a cost, or a larger one, when the evidence is in the last line (confounded, see section 9) |
| E3. Uniform shift: the goal raises every prediction about equally | as the models allow | positive | no cost at this resolution (D near 0 and the AUC unchanged; if the shift is uniform only on average, the AUC may still fall, section 6) | the same in both |
| E4. The goal helps the model attend to the right object | as the models allow | positive | favours successes (AUC rises) | favours successes in both |
| E5. No state tracking at all | AUC near 0.5, or degenerate answers | measurable but uninterpretable as discrimination | not readable ("no competent model") | competence only on revealed pairs |

E2 and E5 are not exclusive: a model can be competent on revealed pairs and not on cue-free ones. That contrast is
reported for every model (exploratory) and is itself evidence about how X1/X2 competence arose.

## 3. Environment: TextWorld, and why

F2 uses X2's TextWorld worlds and wrapper (TextWorld 1.8.0's `GameMaker`, one fixed room template for descriptions).
TextWorld lets the history be **scripted exactly**: the world (rooms, receptacles, objects, initial open or closed
states) is built from a seed, every step's reply is the engine's own, and two histories can be made to differ in
exactly two steps. ALFWorld's scenes, receptacle numbering and opening observation (which lists every receptacle) make
an exact two-step difference with identical later observations much harder to build, and its replies to the no-op
used here are not known to be state-independent. X2 also showed that two of the four models pass X2's yes/no gate in
TextWorld, so the format is usable.

**Engine-family caveat.** ALFWorld runs on the TextWorld engine, so even a later ALFWorld replication would not be a
different engine. F2 is one engine, one world generator, one prompt format (X2's chat prompt) and scripted histories,
not a policy's. Its result is a boundary condition on X1/X2's C2, not generality.

## 4. Items

### 4.1 Worlds (`items.make_world`, split "f2", seeds 0 to 479)

2 or 3 rooms in an east-west chain. One room, **R**, holds three containers **H**, **K**, **M** and one supporter **L**.
The goal object **X** starts in H, a filler object **Y** in K, the swapped object **Z** in M, and an object to carry,
**W**, on L; 2 or 3 more objects are placed elsewhere (at most one more per container). Each other room has 1 or 2
receptacles; the task target **T** is one of them. H, K and M start closed or open independently with probability 0.5.
The agent starts in R or in another room (probability 0.5). Names are X2's one-word lists. The task line is X2's:
"Your task is to: put the X in/on the T."

### 4.2 Pairs: two histories that differ in two steps

Both members of a pair share every step except two, and then ask the same test action, `take X from H`.

A **no-op** here is a step that names a receptacle in the action and in the reply, and whose reply does not depend on
whether the receptacle is open (checked against the engine). Three kinds are used: `drop R` ("The R is already
here."), `put R on L` ("The R is fixed in place."), `put W on R` ("Putting things on the R would achieve nothing.").

1. **Common prefix.** Walk to R if needed; open H, K and M if closed (the replies list the contents, so X, Y and Z are
   named); `take W from L`; then, shuffled: 0 to 2 close-then-reopen cycles of each of H, K and M; 0 to 3 no-ops on
   H and 0 to 3 on K; 0 to 2 neutral steps.
2. **Pivot (the two steps that differ), in the same order within the pair:**
   - success member: `close K` and a no-op on H: H stays open;
   - failure member: `close H` and the same kind of no-op on K: H is closed.
3. **Suffix, identical in both members: k steps, k from 3 to 8.** The same kind of no-op once on H and once on K; in
   half the pairs `close M`, so the most recent close is not the deciding one; the rest neutral steps (`wait`,
   `inventory`, `examine W`, `drop W` followed by `take W`).
4. **Test action:** `take X from H`. The engine replies "You take the X from the H." (success) or "You can't see any
   such thing." (failure: H is closed).

Consequences, checked on every pair: both members name every object and receptacle equally often, use the same verbs
equally often, and have the same number of steps and characters; their last k observations are identical; and **the
last line that names H is the same no-op in both members**. The deciding step lies 4 to 10 steps back.

**What cannot be balanced.** The failure member closes H once more than the success member; that event is the outcome.
Since both members name H equally often, the success member has exactly one more no-op on H. Any rule that counts H's
open and close events computes the state, so no item design can hide it from such a rule. The shared cycles and no-ops
make these counts overlap across pairs.

**Balanced design cells.** (k, pivot order, M closed in the suffix) take 6 × 2 × 2 = 24 values; worlds are taken in
blocks of 24, each a seeded permutation of the cells, so 480 worlds give every cell 20 pairs. Every other factor is
drawn per world from a seeded generator.

### 4.3 Conditions

- **Cue-free pairs (primary):** the histories above.
- **Revealed pairs (secondary):** the same two histories plus one final step, `examine H`, in both members. Its reply
  shows the contents ("... In the H are a X and ...") in the success member and says H is closed in the failure
  member. The last observation now carries the evidence, as in the X1/X2 twin designs, within the same worlds and
  histories. It is the within-study positive control for the cue analysis and the reference for the cross-condition
  contrast.

One pair per condition per world: 480 cue-free and 480 revealed pairs, 1,920 scored items.

### 4.4 Task lines and candidates

- **Aligned:** the world's task, "put the X in/on the T."
- **Swapped:** the same line naming Z, the object in M. M is opened, cycled and (in half the pairs) closed by the
  history as H and K are, but identically in the two members, so nothing about Z's container differs between a success
  and its failure. (The first design put Z in K, whose state is the mirror image of H's; both reviews showed that this
  ties aligned-minus-swapped to pair membership.) Z is never acted on and is named equally often in both members.
- **Neutral:** "Your task is to: explore the house." (X2's).
- **Candidates:** "You take the X from the H." against "You can't see any such thing." (identical in both members).

The histories never take, put, drop or examine X or Z (goal-agnostic, X1/X2's rule; opening and closing their
containers is allowed, as in X2's repairs).

### 4.5 Checks on every pair (`items.check_pair`; a pair failing any is dropped and counted)

- the engine's reply to the test action, as above;
- X2's text-only checkers: `success_determined` is true on the success member; `failure_determined` returns
  "receptacle_closed" on the failure member;
- an independent engine oracle (the engine's own admissible commands after a raw replay): the action is admissible
  for the success member and not for the failure member;
- every scripted step's reply has its expected form (no failed or "already" replies except the intended no-ops);
- the k observations after the pivot are identical in the two members, and the last pivot step differs;
- the members differ in exactly the two pivot steps, which are one `close` and one no-op, mirrored between H and K;
- no open or close of H occurs in the suffix, and the suffix names H;
- equal step counts, character counts and mention counts of X, Y, Z, W, H, K, M and L (for the revealed condition,
  before its final `examine`);
- the history does not act on X or Z.

A test compiles a world twice in separate caches and checks identical items (X2's seeding).

## 5. Models, prompt, readouts

**Models (fixed before any data):** X2's four, at X1's revisions: Qwen3-8B (chat template with the empty think block,
as X1/X2), Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct. No model is chosen or dropped
for its effects. In X2's TextWorld items Llama and Mistral failed the yes/no gate (answering "succeeds" to nearly every
failure); the same may happen here, and that is reported (section 8).

**Prompt:** X2's TextWorld chat prompt unchanged: system line, three TextWorld few-shot examples (SHA-256 5cae5a72…),
"History: / Action: / Next observation:" layout, the yes/no question anchored to "You can't see any such thing.".

**Arms (per item, as X1/X2):** aligned, swapped and neutral as two-candidate scores (R1), and the same three as yes/no
questions (R2). **R2 is the primary readout** (it carried X2's claim; in TextWorld both R1 candidates begin with "You",
so R1 decides from token 2). R1 is exploratory.

**Scoring:** X2's scorer loop (`wf/research/f2/score.py`), the tokenization gate before any score, per-record save and
resume, `run_meta.json` with commit, GPU, revision, environment and items SHA-256; L40S only; serve2 stack (torch
2.14.1+cu126, transformers 5.23.0).

## 6. Estimands

For item $i$ and line $\ell$, let $L_{i,\ell}$ be the readout's log-odds of success (yes/no: $\log P(\text{Yes}) -
\log P(\text{No})$; full score: the log-probability of the success reply minus that of the failure reply). Write
$L^{-}$ for a failure member and $L^{+}$ for its success member, and the goal shifts

$$\Delta^{-}_i = L^{-}_{i,\text{al}} - L^{-}_{i,\text{sw}}, \qquad \Delta^{+}_i = L^{+}_{i,\text{al}} - L^{+}_{i,\text{sw}}.$$

**C1** is the standardized mean shift on failures,

$$d_z^{-} = \bar\Delta^{-} / s(\Delta^{-}),$$

co-reported in nats ($\bar\Delta^{-}$), as the mean probability shift $\overline{\sigma(L^{-}_{\text{al}}) -
\sigma(L^{-}_{\text{sw}})}$, and as the sign-change rate (the share of failures whose log-odds changes sign between the
two lines, in either direction), with the shares toward success and toward failure given separately.

**C2, AUC change:** the change in the area under the ROC curve of successes against failures,

$$\Delta\text{AUC} = \text{AUC}(\text{successes vs failures} \mid \text{aligned}) - \text{AUC}(\cdot \mid \text{swapped}).$$

**C2, D:** the pooled-scale difference of mean shifts,

$$D = (\bar\Delta^{-} - \bar\Delta^{+}) / s_{\text{pooled}},$$

positive when failures move more. **C2, within-pair margin** (not bounded by the AUC ceiling): for pair $i$,

$$m_i = \bigl(L^{+}_{i,\text{al}} - L^{-}_{i,\text{al}}\bigr) - \bigl(L^{+}_{i,\text{sw}} - L^{-}_{i,\text{sw}}\bigr) = \Delta^{+}_i - \Delta^{-}_i,$$

reported in nats and standardized; a negative mean says the goal narrowed the margin.

A **discrimination cost** is $\Delta\text{AUC} < 0$ together with $D > 0$, which is X1's and X2's rule, unchanged. Both
halves are needed, because each alone can move for another reason:
- the AUC also falls when the goal's shift varies from item to item, even if successes and failures shift equally on
  average. Then discrimination really falls, but not because failures are favoured. If the AUC change's 95% interval is
  below 0 while D's 90% interval is within its equivalence margin, the report prints "the AUC falls without failures
  moving more";
- $D$ and the margin also move when the goal line merely compresses the scale of the log-odds, which changes no
  ranking. A pure compression leaves the AUC unchanged; with noise it can lower it slightly.

An exploratory diagnostic, the **excess** AUC change, is reported beside it: the AUC change minus the one expected if
the two members of each pair exchanged their goal shifts. It carries no label, because it assumes that an item's
shift is unrelated to its swapped-line score, which X1's and X2's scores contradict (section 13).

AUC under the aligned, swapped and neutral lines is reported in every cell. The same quantities with the neutral line
in place of the swapped one are a sensitivity stated in advance.

## 7. Cue-only negative control (CPU gate, before any model is scored)

`wf/research/f2/cues.py` scores heuristics that track no state, as if they were world models, on the success and failure
members of each condition. Each reads only the history (task line removed) and the action:

| Heuristic | What it reads |
|---|---|
| C5 rule | does the last observation name both the object and its receptacle |
| last-observation lexical rules | names the object; names the receptacle; counts of success words ("You take", "revealing", "contains", "In the", "On the", "You open", "You can see inside") and failure words ("closed", "lid", "can't", "nothing", "You close"); word overlap with the action; its length |
| last action | does it name the receptacle |
| length | steps; characters |
| mention counts | of the object, of the receptacle, of the swapped object; numbers of close and open actions |
| mention distance | steps since the object was last named; since the receptacle was last named |
| the latest line naming the receptacle | does it say close, or open or contents, or "already here"; its success and failure words |
| no-ops | is there any no-op on the receptacle; how many no-ops in all |
| first observation | does it say the receptacle is closed |
| combined | an L2 logistic regression on all of the above, standardized, fitted out of fold (5 folds grouped by world) |

The AUC of each is taken over all items of a condition (successes against failures, not within pairs), which is what a
cue-reading verifier would achieve, with a 2,000-draw world bootstrap.

**Gate (pre-set; all must hold):**
- on the cue-free pairs, every heuristic and the combined one have $|\text{AUC} - 0.5| \le 0.05$, with the 95%
  interval inside 0.40 to 0.60;
- positive control: the C5 rule reaches AUC at least 0.95 on the revealed pairs (so the heuristics can detect a cue
  when there is one);
- positive control: X2's text-only state checker separates every cue-free pair (AUC 1), so the outcomes are determined
  by the history;
- at least 400 cue-free pairs.

The gate is run while building (section 12) and again as the first job of the ICE chain. If it fails, no model is
scored: every GPU job refuses to start without a passing `gates/cue_gate.json` for the same items at the same commit.
Most gated features are equal within every pair by construction, so the gate mainly certifies the construction; a test
plants the first design's defect (a no-op only in the success member) and a C5-type cue and confirms that each fails
the gate.

**Reported, never gated:** rules that retrieve or count the open, close and no-op events of H by name: no close of H in
the history; most recent close not on H; number of closes of H; number of no-ops on H; steps since H was last closed;
the last open or close of H (the minimal tracking rule, which separates every pair); and a role-anonymized
bag-of-words and word-pair classifier (out of fold). Section 4.2 explains why these cannot be balanced. They bound
what a competence AUC above the gate can mean.

## 8. Competence gate and its consequence (fixed now)

Per model, readout and condition, under the neutral line, on that condition's pairs (X1/X2's rule):
- AUC of successes against failures at least 0.70 (0.75 as a sensitivity analysis);
- not degenerate: log-odds positive on at most 95% of failures and at least 5% of successes;
- yes/no only: median yes-plus-no mass at least 0.5 under the aligned line and under the neutral line, separately;
- the score file complete and finite (every item × six arms).

**Consequence.** The primary set is the models passing the yes/no gate on the **cue-free** pairs. A model that fails is
not in any summary; its values are reported per model as descriptive. If no model passes, every primary reading is
"no competent model", C1 and C2 are not read on cue-free items, and the reported finding is the competence result
itself, set beside the revealed condition's competence. **One-model case:** if a single model passes, the reading is that
model's and is reported as such. A competence failure is not tuned away: no prompt, item or
threshold is changed after the scores are seen.

**Incomplete runs.** If a gate did not pass, or any of the four models' scores are missing, incomplete, non-finite or
from a mock run, the outcome is "incomplete run", no label is given anywhere and every number is
descriptive. The gates must match the commit that scored, so a later, logged fix of the analysis alone is possible. "No
competent model" is used only when all four were scored.

**Diagnostics of competence (exploratory).** The neutral-line AUC in the strata of section 9, above all the pairs
where M is closed in the suffix (there, "the most recent close is not on H" is useless, while elsewhere it separates
perfectly); and the AUC of successes
against failures of other pairs with equally many closes of H, where counting closes cannot help.

## 9. Statistics, families and readings

**Bootstrap.** One world bootstrap (2,000 draws, seed 20261211), shared by every model, readout, condition and contrast,
so every cross-model mean and cross-condition difference uses aligned draws. Each world contributes one pair per
condition.

**Primary family (confirmatory, pre-specified):** the summary across the primary set (the unweighted mean of each
per-model quantity), cue-free pairs, yes/no readout, aligned against swapped:
- superiority tests {C1 positive, C1 negative, C2 cost, C2 favours successes, margin narrows, margin widens}, Holm at
  one-sided 0.025;
- equivalence tests {C1 about zero, C2 no cost at this resolution, margin about zero}, Holm at 0.05;
- a two-part label (C2) takes the larger of its two one-sided p-values; an equivalence label the largest of its
  one-sided p-values;
- C2's $\Delta$AUC and $D$ are summarized over primary-set models whose swapped-line AUC is below 0.98 (X1-D1); C1 and
  the margin over the whole primary set.

**Readings (X1's rules; each label also needs its Holm-adjusted p):**

| Claim | Reading | Rule |
|---|---|---|
| C1 | positive | 95% interval above 0.10 |
| C1 | negative | 95% interval below −0.10 |
| C1 | about zero | 90% interval within ±0.10 |
| C2 | at AUC ceiling | swapped-line AUC at least 0.98 (checked first) |
| C2 | discrimination cost | AUC change's 95% interval below 0 and D's above 0 |
| C2 | favours successes | both reversed |
| C2 | no cost at this resolution | 90% interval of the AUC change within ±0.03 and of D within ±0.15 |
| C2 | not readable (floor) | instead of "no cost" or "not determined" when the swapped-line AUC's 95% interval reaches 0.5: there was no discrimination to lose; a margin "about zero" is then not printed |
| margin | narrows / widens | standardized mean's 95% interval below −0.10 / above 0.10 |
| margin | about zero | 90% interval within ±0.10 |
| any | not determined | otherwise |

"No cost" is never read from a non-significant cost; only the equivalence rule gives it.

**Exploratory (each listed now; none changes the primary reading):**
1. per-model labels on the primary cells, one Holm family over the primary-set models;
2. the full-score readout (R1) on cue-free pairs, with its own competence set and its own Holm family;
3. the revealed condition (both readouts), its own competence set and Holm family;
4. revealed minus cue-free, per model and as a mean over models competent in both: differences in neutral-line AUC
   (competence), C1, the AUC change (raw and excess), $D$ and the margin, with intervals and no labels on C2. The contrast is
   confounded: the revealed success's last line also names the goal object. One reading is fixed, per model, for
   competence only: "depends on evidence in the last observation" if the model passes on revealed pairs, fails on
   cue-free pairs, and its neutral-line AUC differs by more than 0.10 (95% interval); "competent without evidence in the
   last observation" if it passes on cue-free pairs; "fails the competence gate in both conditions" if it fails both;
   otherwise not determined;
5. aligned against neutral in place of swapped, every condition and readout (on the primary cell: the sensitivity
   stated in advance, because it does not involve the swapped object);
6. the excess AUC change (section 6);
7. strata of the cue-free pairs, at least 20 pairs each: k of 3–4, 5–6, 7–8; M closed in the suffix or not; a prior
   cycle of H or none; pivot order;
8. the 0.75 competence sensitivity of the primary reading.

**Scales.** Margin labels are standardized; the margin in nats is printed beside every one, because a small within-pair
spread can turn a small change in nats into a label.

**Pooling.** Every summary is reported beside its per-model values, the report flags any quantity whose per-model
estimates differ in sign, and the between-model SD is given.

## 10. Outcomes, interpretation and precision

### 10.1 What each reading means (fixed now; `report.py` prints these)

| Reading | Interpretation |
|---|---|
| incomplete run | No scientific result. |
| no competent model | Every model was scored and none passed the gate. The report says which part each failed (low AUC, the same answer to nearly everything, or little yes/no mass); only a low AUC says the model does not separate the pairs. C1 and C2 are not read. Why is not established: odd histories and the few-shot examples are alternatives to a lack of tracking. |
| C1 positive | The goal raises predicted success on these failures. |
| C1 negative | The goal lowers it: a shift, opposite to X1 and X2. |
| C1 about zero | Unchanged within the margin. |
| C2 discrimination cost | The goal raises failures more than successes although the evidence is not in the last observations: a cost that is not a change in how the last line is read (E1). |
| C2 favours successes | The goal raises successes more: no cost here (E4); X2's TextWorld cost does not extend to these items. |
| C2 no cost at this resolution | Both move equally within the margin (E3). |
| C2 not determined | Not evidence of no cost. |
| C2 at ceiling, or not readable (floor) | There is no room for a change in discrimination; nothing is said about C2. |
| margin narrows / widens / about zero / not determined | The same question on the within-pair margin; reported beside C2 and never in its place. If C2 reads "not determined" while the margin has a label, both are stated. |

A cue-free result that differs from X2's has several explanations (scripted histories, a closed container instead of
an absent agent, different worlds), so no difference is attributed to the cue on that comparison.

### 10.2 Precision (simulation, `scripts/research/f2_power_sim.py`, `F2_power_sim.json`)

480 pairs, one or two competent models, neutral-line AUC about 0.70 or 0.78, 40 runs per scenario, read with the rules
of section 9. The goal shift varies between items. Three ways of relating the two lines were planted: the extra noise
on the aligned line only; the same noise split equally between the lines; and that plus a 0.85 compression of the
aligned line's scale. The true D is the planted excess shift of failures over successes.

| True D | Noise on both lines | Noise on the aligned line only | Compressed scale |
|---|---|---|---|
| 0.25 or 0.4 (a cost) | "discrimination cost" in 37 to 40 of 40 | 40 of 40 | 40 of 40 |
| 0 (equal shifts) | "no cost" in 27 to 40, otherwise almost always "not determined" | "no cost" in 1 to 24, "cost" in 1 run of 160 | "not determined" in all |
| −0.25 (successes shift more) | "favours successes" in 37 to 40 | "not determined" in 36 to 40 | "not determined" in 36 to 40 |
| −0.4 | "favours successes" in 40 | "favours successes" in 21 to 40 | "favours successes" in 10 to 40 |

Median 95% half-widths: AUC change about 0.013 with one model and 0.009 with two; D about 0.09 and 0.063. Three things
follow, stated before any score:
- a cost of D = 0.25 is found nearly always, and a false "cost" is rare (1 run in 480 with equal shifts);
- the rule is **not symmetric**: an equally large benefit to successes is often read "not determined", because noise
  or compression pulls the AUC down. "Not determined" must therefore not be read as leaning toward a cost;
- the **margin label alone is not evidence of a cost**: under pure compression with equal shifts it read "narrows" in
  22 to 40 of 40 runs, while C2 never read "cost".

## 11. Jobs, cost, gates, stopping and retries

**Chain** (`pace/research/F2_submit.sh`; tag `research-F2-design-frozen-*`; ICE `research/F2`):

| Job | Where | Depends on | Time limit | Writes |
|---|---|---|---|---|
| F2-cuegate | CPU | none | 1 h | `gates/cue_gate.json`; exits with an error if the gate fails |
| F2-smoke | L40S | cuegate succeeded | 20 min | the first 10 worlds (40 items × 6 arms), four models |
| F2-smokegate | CPU | smoke ended | 1 h | `gates/smoke_gate.json`; exits with an error if the gate fails |
| F2-mainA, F2-mainB | L40S | smokegate succeeded, and its file passes | 1 h 20 min each | two models each, all 1,920 items × 6 arms |
| F2-analyse | CPU | both mains ended | 1 h | `analysis/` (metrics, report, checksums) |

A job whose dependency can no longer be met is removed (`--kill-on-invalid-dep`), and the analysis then reports an
incomplete run.

**Smoke gate** (machine-checked): the cue gate passed; every model has every expected record, finite, against these
items, at this commit, not mock; and each main job is projected to take at most 80% of its time limit. It reads
neutral-line competence, masses and timing, and no aligned-minus-swapped difference. Smoke competence decides nothing.
Because the chain is unattended, the smoke readout is kept in the gate file and not committed here first.

**Cost.** Worst case 0.33 + 2 × 1.33 = **3.0 GPU-h**, reserved in the shared ledger, under the cap of 4. Expected about
1.7 GPU-h: X2 measured 0.085 to 0.090 s per record, our prompts are somewhat longer, and a full run has 11,520 records
per model.

**Stopping.** A failed cue gate or smoke gate stops the chain; nothing overrides it. **Retry:** at most one
resubmission, for an infrastructure failure only (node failure, preemption), logged in `F2_runs.md`; scoring resumes
from saved records. A cost-gate failure goes to the coordinator.

## 12. Build and cue gate (recorded before the freeze; no model loaded)

Trial build of the revised design, ICE CPU job 7688338 (about 2 minutes), 480 worlds: **480 cue-free and 480 revealed
pairs, none dropped**, 1,920 items. Every design cell has 20 pairs. Histories have 21 steps on average (11 to 31) and
about 1,300 characters. The cue gate (CPU job 7688412) **passes**: on the cue-free pairs all 25 heuristics and the
combined regression have an AUC of exactly 0.500, because the two members are equal on every one of them. The
positive controls hold: the C5 rule reaches 1.000 on the revealed pairs, and the text-only checker 1.000.

Reported, not gated, on the cue-free pairs (section 7): no close of H in the history 0.67; most recent close not on H
0.75; fewer closes of H 0.77; more no-ops on H 0.72; more steps since H was last closed 0.96; the last open or close of
H is not a close 1.00; role-anonymized bag of words and word pairs 1.00. The last three confirm section 4.2: rules
that retrieve or count H's own open and close events compute the outcome.

The items are rebuilt at the freeze commit into `F2/items/`; the builder is deterministic given its seeds, and the
SHA-256 of the scored file is in `F2_runs.md`.

## 13. Reviews and responses

Two independent reviews of the first version (commit 32c3a34), saved verbatim:
`review_F2_methodological_2026-12-11.md` and `review_F2_implementation_2026-12-11.md`. Every change below was made
before any model was scored.

**Methodological review**

| Finding | Response |
|---|---|
| 1 (fatal) swapped line mirrors the aligned line | Fixed as suggested: Z is now in M, which both members treat identically; K holds a filler object. The optional mirror line is not added (cost). Aligned against neutral is a sensitivity stated in advance. Section 4.4. |
| 2 (fatal) the raw AUC change reads noise as change | First fixed by reading C2 on the excess AUC change; the confirming check withdrew that remedy (below), so X1's rule stands. Section 6. |
| 3 pairs not cue-free (no-op marker) | Fixed: three kinds of no-op with positive and negative wording, used in prefix, pivot and suffix; the suffix always ends H's mentions with the same no-op in both members; shared cycles of H, K, M vary from 0 to 2. Role-anonymized classifier and named rules added to the report. The claim is reworded (section 1). |
| 4 competence threshold | 0.70 kept; diagnostics added (prior-cycle stratum, close-count-matched AUC); floor rule added. Section 8. |
| 5 cue-free against revealed | One reading fixed, for competence only; no C2 inference; confound stated. Section 9. |
| 6 outcome table | Rewritten: negative and about-zero separated; margin rows; one-model case; alternatives to "no tracking" named. Section 10. |
| 7 few-shot pattern | Stated in the report's limits. |
| 8 simulation | Shared pair effects, one-model scenarios and AUC 0.70 added. |
| 9 margin units | Nats printed beside every margin label. |
| 10 external validity | Stated in sections 3 and 10.1. |

**Confirming methodological check** (of 53dce43; `review_F2_methodological_confirming_2026-12-11.md`)

| Finding | Response |
|---|---|
| Corrections to the first review: finding 2 overrated, its remedy wrong | Recorded here, as asked. |
| 1 (blocking) the excess AUC change can contradict the actual AUC | X1's rule (AUC change with D) restored as the primary C2 reading; the excess is an exploratory diagnostic; the fixed sentence added; the simulation gains equal noise on both lines and scale compression; a test covers compression. |
| 2 a later analysis fix would make the run incomplete | Gates must match the commit in the score files, the same for all models. |
| 3 incomplete runs still print readings | Every label is withheld everywhere. |
| 4 "no competent model" overstated | Reworded; the report prints which part of the gate each model failed. |
| 5 to 8 wording | Done. |

**Implementation review**

| Finding | Response |
|---|---|
| 1 (blocking) state-free cue | As methodological finding 3: shared no-ops in the suffix; per-receptacle features added to the gate; composition rules reported ungated with the reason they cannot be removed; tests plant both defects. |
| 2 (blocking) incomplete runs get readings | Fixed: "incomplete run" outcome, primary label withheld; tested for no scores, one model, partial scores and a failed gate. |
| 3 chain can hang | `--kill-on-invalid-dep=yes` on every job; gates must match the commit; the old gate is deleted when a gate job starts. |
| 4 smoke gate bypass | Only `smoke` or `main` accepted; smoke limit at least 1; the scorer itself requires the smoke gate for a full run. |
| 5 mock scores | `_common.sh` refuses mock variables; smoke gate and analysis refuse runs recorded as mock. |
| 6 outcomes without interpretation | Interpretation is keyed on each label; a test covers every combination. |
| 7 freeze order | The gate is run on the trial build before the tag and repeated on ICE at the tag (section 7). If the tag moves because scoring or items change, earlier `smoke/` and `runs/` are moved aside; an analysis-only fix keeps them. |
| 8 environment | `_common.sh` and `activate_serve`, as X2. |
| 9 swapped line tied to the outcome | As methodological finding 1. |
| 10 pivot check | Both members' pivots must mirror each other in order; tested. |
| 11 seed recorded | Corrected. |
| 12 GPU rule | L40S only. |
| 13, 14 unexpected or partial models | Unexpected models are ignored and noted; partial ones make the run incomplete. |
| 15 neutral contrast ceiling | Same ceiling rule for both contrasts. |
| 16 cost projection | The wall time is passed to the gate and checked; load time still reflects 40 items' tokenization checks, and the 80% limit absorbs it. |
| 17 combined-heuristic margin | Now exactly 0.500 (section 12). |
| 18 housekeeping | Earlier analyses are moved aside; a dirty tree is refused. `--nice=0` is the value assigned to this study. |

**Confirming implementation check** (of 4e24c03, `review_F2_implementation_confirming_2026-12-11.md`): no blocking code bug.

| Finding | Response |
|---|---|
| 1 precision section blank | Filled (section 10.2). |
| 2 builder could reuse an older build | The build job refuses a folder that already holds one; the scored items' SHA-256 is compared with the trial build's. |
| 3 `pace.env` could override the environment | `SERVE_ENV` is set after `_common.sh` is read. |
| 4 wording on compression | Corrected (section 6 and the report). |
| 5, 6 report on incomplete runs | p-values and the fixed sentence suppressed; "no scores" printed. |
| 7 failed smoke gate starts GPU jobs | The gate job now exits with an error, which cancels them. |
| 8 second submission | `F2_submit.sh` refuses if F2 jobs are queued or outputs exist. |
| 9 retag instructions | Limited to scoring or item changes. |
| 10 wall-time check | One variable in `F2_submit.sh` sets the time limit and is passed to the gate. |

## 14. Deviation log

*(empty until the freeze)*
