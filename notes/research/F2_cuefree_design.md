# F2: does the goal cost discrimination when the outcome is not in the last observation? (design, 2026-12-11)

**Status.** Design of study F2, a review follow-up (priority 1 of the 2026-12-11 pipeline). Not yet frozen. It is frozen
at an annotated tag `research-F2-design-frozen-2026-12-XX` after the CPU build and cue gate (section 12) and the two
independent reviews (section 13). Changes after the freeze go to the deviation log (section 14), written before the
affected results are read. Shared rules: `notes/research/README.md`.

**Code** (branch `research/F2-cuefree`, cut from `research/X-items` with `research/X2-textworld` merged unchanged):
- `wf/research/f2/items.py` (worlds, pairs, checks), `cues.py` (cue-only negative control and its gate),
  `score.py` (scorer, X2's loop), `smoke_gate.py`, `analysis.py`, `report.py`;
- `pace/research/F2_gpu.sbatch`, `pace/research/F2_cpu.sbatch`;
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

**F2 asks:** on success/failure pairs whose outcome can only be inferred by tracking the world state across the
history, and whose last observations are identical, does the aligned line (against the swapped line) raise predicted
success more on the failures than on the successes? It also asks first whether the models can tell these successes
from failures at all (competence), and it measures C1, the goal effect on the failures.

## 2. Competing explanations and what each predicts

| Explanation | Competence on cue-free pairs | C1 on cue-free failures | C2 on cue-free pairs | Cue-free against revealed pairs |
|---|---|---|---|---|
| E1. Goal-dependent discrimination cost: the goal biases predictions toward success where the state says failure, whatever the form of the evidence | some models competent | positive | cost (AUC falls, failures move more) | a cost in both conditions |
| E2. Cue reading: the models' discrimination on twin items rests on the last observation, and the goal changes how that line is read | low, or much lower than on revealed pairs | positive (the goal effect on failures exists without the cue) | no cost, or not readable (no competence) | cost, or a larger one, only when the evidence is in the last line |
| E3. Uniform shift: the goal raises every prediction about equally | as the models allow | positive | no cost at this resolution (AUC unchanged, D near 0) | the same in both |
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
The goal object **X** starts in H; the swapped object **Z** starts in K; a carried object **W** starts on L; 2 to 4 more
objects are placed elsewhere (at most one more in H and one more in K). Each other room has 1 or 2 receptacles; the
task target **T** is one of them, so T is never H, K, M or L. H, K and M start closed or open independently with
probability 0.5. The agent starts in R or in another room (probability 0.5). Object and receptacle names are X2's
one-word lists. The task line is X2's: "Your task is to: put the X in/on the T."

### 4.2 Pairs: two histories that differ in two steps

Both members of a pair share every step except two, and then ask the same test action, `take X from H`.

1. **Common prefix.** Walk to R if needed (the room description lists H, K, M and L and shows the contents of the open
   ones); open H and K if they are closed (the replies list their contents, so X and Z are named); `take W from L`;
   for each of H and K independently (probability 0.5) a close-then-reopen cycle (`close H`, 0 or 1 neutral steps,
   `open H`, whose reply names X again); 0 to 2 neutral steps.
2. **Pivot (the two steps that differ), in the same order within the pair:**
   - success member: `close K` ("You close the K.") and `drop H` ("The H is already here."): H stays open;
   - failure member: `close H` ("You close the H.") and `drop K` ("The K is already here."): H is closed.

   `drop <receptacle>` is a no-op whose reply names the receptacle and does not depend on whether it is open
   (checked against the engine). So both members name X, Z, H, K and M equally often, use the same verbs equally
   often, and have the same number of steps and of characters. The pivot order ("close first" or "drop first") is
   balanced across pairs, so which member names H more recently is balanced too.
3. **Suffix, identical in both members: k steps**, with k from 1 to 6. Neutral steps are `wait`, `inventory`,
   `examine W` and `drop W` followed by `take W`; their replies do not depend on where the agent is or on any
   receptacle's state. In half the pairs one of the k steps toggles the distractor container M (opens it if closed,
   closes it if open), so the most recent open/close event is not the deciding one.
4. **Test action:** `take X from H`. The engine replies "You take the X from the H." (success member) or "You can't see
   any such thing." (failure member: H is closed).

So the last k observations are identical within the pair, and the step that decides the outcome lies k + 1 or k + 2
steps back, among other open and close events (prior cycles of H and K, the K or H close at the pivot, the M toggle).
Inferring the outcome requires knowing that X is in H, that H was open, and whether the most recent change to H's
state closed it.

**Balanced design cells.** (k, pivot order, M toggle) take 6 × 2 × 2 = 24 values; worlds are taken in blocks of 24, each
a seeded permutation of the cells, so 480 worlds give every cell exactly 20 pairs. The other factors (start room,
initial states, prior cycles, neutral steps) are drawn per world from a seeded generator.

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
- **Swapped:** the same line naming Z, the object in K. Z is never acted on, does not start in H or T, and is named
  equally often in both members (it is shown by the common prefix only). This is X1/X2's swap rule; choosing Z in K also
  makes the swapped line's object sit in the other toggled container, so each line names an object whose container
  the history handles.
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
- every scripted step's reply has its expected form (no failed or "already" replies, except the intended
  `drop <receptacle>` no-op);
- the k observations after the pivot are identical in the two members, and the last pivot step differs;
- the members differ in exactly the two pivot steps (one `close` and one `drop`);
- equal step counts, character counts and mention counts of X, Z, H, K and M (for the revealed condition, before its
  final `examine`);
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

**C2, primary quantity:** the change in the area under the ROC curve of successes against failures,

$$\Delta\text{AUC} = \text{AUC}(\text{successes vs failures} \mid \text{aligned}) - \text{AUC}(\cdot \mid \text{swapped}).$$

**C2, secondary quantity:** the pooled-scale difference of mean shifts,

$$D = (\bar\Delta^{-} - \bar\Delta^{+}) / s_{\text{pooled}},$$

positive when failures move more. **C2, within-pair margin** (not bounded by the AUC ceiling): for pair $i$,

$$m_i = \bigl(L^{+}_{i,\text{al}} - L^{-}_{i,\text{al}}\bigr) - \bigl(L^{+}_{i,\text{sw}} - L^{-}_{i,\text{sw}}\bigr) = \Delta^{+}_i - \Delta^{-}_i,$$

reported in nats and standardized; a negative mean says the goal narrowed the margin.

A discrimination cost is $\Delta\text{AUC} < 0$ together with $D > 0$. AUC under the aligned, swapped and neutral lines is
reported in every cell. The same quantities with the neutral line in place of the swapped one ("aligned against
neutral") are exploratory.

## 7. Cue-only negative control (CPU gate, before any model is scored)

`wf/research/f2/cues.py` scores heuristics that track no state, as if they were world models, on the success and failure
members of each condition. Each reads only the history (task line removed) and the action:

| Heuristic | What it reads |
|---|---|
| C5 rule | does the last observation name both the object and its receptacle |
| last-observation lexical rules | names the object; names the receptacle; counts of success words ("You take", "revealing", "contains", "In the", "On the", "You open", "You can see inside") and failure words ("closed", "lid", "can't", "already", "You close"); word overlap with the action; its length |
| last action | does it name the receptacle |
| length | steps; characters |
| mention counts | of the object, of the receptacle, of the swapped object; numbers of close and open actions |
| mention distance | steps since the object was last named; since the receptacle was last named |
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

If the gate fails, no model is scored: the GPU jobs refuse to start without `gates/cue_gate.json` passing for the same
items SHA-256. A failure is a design defect to be fixed and logged before any score (the build is CPU only).

**State-event rules (reported, not gated):** "no `close H` in the history" and "the most recent `close` is not on H".
These read the state-changing events themselves, so they are shallow state tracking, not cues; they show how far a
minimal tracking rule gets. Neither separates every pair: the prior close-and-reopen cycles defeat the first, and a
later close of the distractor M defeats the second. Full tracking (the text-only checker) separates every pair.

## 8. Competence gate and its consequence (fixed now)

Per model, readout and condition, under the neutral line, on that condition's pairs (X1/X2's rule):
- AUC of successes against failures at least 0.70 (0.75 as a sensitivity analysis);
- not degenerate: log-odds positive on at most 95% of failures and at least 5% of successes;
- yes/no only: median yes-plus-no mass at least 0.5 under the aligned line and under the neutral line, separately;
- the score file complete and finite (every item × six arms).

**Consequence.** The primary set is the models passing the yes/no gate on the **cue-free** pairs. A model that fails is
not in any summary; its values are reported per model as descriptive. If no model passes, every primary reading is
"no competent model", C1 and C2 are not read on cue-free items, and the reported finding is the competence result
itself, set beside the revealed condition's competence. A competence failure is not tuned away: no prompt, item or
threshold is changed after the scores are seen.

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
| margin | narrows / widens | standardized mean's 95% interval below −0.10 / above 0.10 |
| margin | about zero | 90% interval within ±0.10 |
| any | not determined | otherwise |

"No cost" is never read from a non-significant cost; only the equivalence rule gives it.

**Exploratory (each listed now; none changes the primary reading):**
1. per-model labels on the primary cells, one Holm family over the primary-set models;
2. the full-score readout (R1) on cue-free pairs, with its own competence set and its own Holm family;
3. the revealed condition (both readouts), its own competence set and Holm family;
4. revealed minus cue-free, per model and as a mean over models competent in both: differences in neutral-line AUC
   (competence), C1, $\Delta$AUC, $D$ and the margin, with world-bootstrap intervals and no labels;
5. aligned against neutral in place of swapped, every condition and readout;
6. strata of the cue-free pairs, at least 20 pairs each: k of 1–2, 3–4, 5–6; M toggle or not; prior cycle of H or not;
   pivot order;
7. the 0.75 competence sensitivity of the primary reading.

**Pooling.** Every summary is reported beside its per-model values, the report flags any quantity whose per-model
estimates differ in sign, and the between-model SD is given.

## 10. Outcome and interpretation (fixed now)

| Primary reading (C1; C2) | Interpretation |
|---|---|
| no competent model | No model tracks the state well enough on cue-free pairs; C2 is not readable there. If models pass on revealed pairs, their twin-design competence depends on the evidence being in the last line (E2/E5). Nothing is said about C2 beyond "not readable". |
| positive; discrimination cost | The cost survives when the outcome must be tracked: supports E1 over a pure cue-reading account of C2. |
| positive; favours successes | No cost; the goal helps separate (E4). X2's TextWorld cost then depends on the twin design. |
| positive; no cost at this resolution | The goal shifts failures without changing discrimination beyond the margin (E3). |
| positive; not determined | The goal shifts failures; C2 is not determined at this precision. The likely outcome under a small true effect (section 11). |
| positive; at AUC ceiling | Not expected on cue-free items; C2 not readable. |
| about zero or negative; any | No goal shift on cue-free failures: the X1/X2 C1 effect does not appear when the evidence must be tracked; C2 is read as labelled but its meaning is limited. |
| not determined; any | C1 unresolved; C2 read as labelled. |

**Whatever the reading:** if models disagree in sign, the summary does not describe every model and the per-model
values are the reading for each. A cue-free result that differs from the revealed one is evidence about the cue's
role only within these worlds and this prompt.

## 11. Precision (simulation, `scripts/research/f2_power_sim.py`)

Planted yes/no log-odds for two competent models on 480 cue-free pairs, analysed with the frozen analysis code, 12
repetitions per scenario. Results are in section 12.4.

## 12. Build, cue gate and cost (recorded before the freeze)

*(filled in from the build report; see below)*

## 13. Reviews and responses

*(two independent reviews, methodological and implementation)*

## 14. Deviation log

*(empty until the freeze)*
