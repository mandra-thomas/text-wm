# IV2: internal representations and causal tests of the goal effect on controlled stimuli (Qwen3-8B), design

**Status.** Design, code, CPU tests and job scripts written 2026-12-15 on branch `research/interp-v2`. This is an
exploratory study with a pre-specified primary family. Nothing has been run on a GPU. The predictions (section 11) are
hashed in `wf/research/iv2/frozen.json` before any model run. A freeze is an annotated tag `research-IV2-frozen-<date>`
on a commit whose `frozen.json` matches. The status of the earlier pilot, and what it left unidentified, is in
`interp_v2_status.md`. The independent review is saved verbatim in `review_interp_v2_2026-12-15.md`; the responses are
in section 14.

**Data rule.** IV2 reads the frozen stimuli of LS and PA-SB, never their results. LS items are regenerated from code
and checked against LS's frozen SHA-256. PA-SB items are read from the frozen ICE build and checked against PA-SB's
SHA-256. Every behavioural number IV2 uses comes from its own forward passes.

## 0. In plain words

When a language model is used as a world model and asked whether an action will succeed, naming the action's object
in the agent's task line raises the predicted success, including where the history proves the action fails. The
behavioural studies cannot say *how* the task line gets in. This study looks inside Qwen3-8B, on two controlled
stimulus sets, and asks five things.

1. Does the model internally represent the deciding state when its answer is wrong?
2. Does the goal change that state representation, or does it act beside it?
3. Is the goal's influence carried by the same internal route as legitimate evidence (a box label of stated
   reliability), by the route of a bare mention of the same words (a card), or by something specific to the goal role?
4. Is it a generic push toward "Yes"?
5. Does the state represented at the action actually drive the predicted outcome?

The method is the same throughout. On a **training** half of the items, it finds the internal directions that carry
each kind of information at the positions where the action's object and receptacle are named. On the other,
**held-out** half, it removes or adds those directions and measures what happens to the goal effect. Every
intervention is checked against three controls: a generic answer shift, loss of the model's ordinary predictive
competence, and random directions.

## 1. The competing explanations and what each predicts

The owner's list, with the alternative each is contrasted with. The test labels F1 to F10 are defined in section 7.

**E1. Failed state registration.** The model does not represent the deciding fact (container H closed; box 3 empty),
so the goal acts as a hint about an open question. It predicts:

- a state probe at the end of the history that cannot read the fact on held-out items where the behaviour fails;
- a smaller goal effect on items whose state the model does represent (F9 negative);
- a goal effect that shrinks when the true state is injected at the action (secondary).

**E2. Failed inference.** The model represents the deciding fact but does not apply it to the outcome. It predicts a
probe that reads the state (F8 "represented") while the outcome readout at the same distance does not discriminate
(secondary). Pushing the state along its direction at the action should then move a state question more than the
outcome question (F10, and the forced-choice flip, secondary).

**E3. Action presupposition.** Showing the action ("insert W into H") makes the model treat H as open. It predicts that
the state signal at the receptacle named in a state question moves toward "open" when the action is shown before the
question, against the same question without the action. This is read on failure members, both representationally and
behaviourally. It is descriptive only, because no causal test separates it cleanly here (section 12).

**E4. Semantic priming by the goal object's mention.** The effect is the object's words appearing in the context,
whatever their role. It predicts that the direction of a bare mention (the LS card at level 0: the goal's exact words,
no goal role, no information) carries more of the zero-information goal effect than the goal-role remainder does (F2
negative). A goal-relevance probe should also transfer to the card (secondary).

**Goal relevance (the alternative to E4).** The goal role itself adds something. It predicts F2 positive.

**E5. Generic success or answer bias.** The goal adds a push toward "Yes" that is not about this action's success. It
predicts two things when the goal direction is added at the action into other questions. The added direction should
raise "Yes" on the reversed question "will this action fail?" as well as on "will it succeed?", giving a positive
yes-shift part (F5). It should also raise "Yes" on unrelated yes/no questions that follow the same action line (F6). A
content-specific success push predicts the opposite sign on the reversed question and no change on unrelated ones.

**E6. Residual distortion after correct registration.** The state is represented correctly and the goal leaves it
alone; the goal adds to the outcome by another route. It predicts that removing the state direction at the site
removes little of the settled-failure goal effect (F1, F7 "bypasses it"), while the model represents the state (F8)
and the goal does not shift the state probe (secondary).

**Belief distortion (the alternative to E6).** The goal changes the represented state toward success. It predicts F1
and F7 "routes through it" and a goal shift along the state probe toward success.

**E7. Legitimate evidence use.** Where the task is informative, the model uses it as evidence about box 3, through the
same internal route as a label of the same stated strength. It predicts that the label-evidence direction removes much
of the level-2 goal effect (F3). Whether the goal is also treated as evidence where it carries none is F4: the same
direction removes much of the announced-random and settled goal effects.

Table 1 collects the predictions. In it, "routes" means "routes through it" and "bypasses" means "bypasses it" in the
reading rules of section 7.3; a dash means the explanation predicts nothing for that test.

| Explanation | F1 and F7 (state route) | F2 (role minus mention) | F3 (evidence, informative) | F4 (evidence, uninformative) | F5 (yes part) | F6 (unrelated questions) | F8 (state at k8) | F9 (registered minus unregistered) | F10 (state drives outcome) |
|---|---|---|---|---|---|---|---|---|---|
| E1 failed registration | routes, or no effect when the state is supplied | – | – | – | – | – | not represented | negative | – |
| E2 failed inference | – | – | – | – | – | – | represented | – | ignores (or partial) |
| E3 presupposition | – (secondary index) | – | – | – | – | – | – | – | – |
| E4 mention priming | – | negative | – | – | – | – | – | – | – |
| goal relevance | – | positive | – | – | – | – | – | – | – |
| E5 answer bias | – | – | – | – | positive, at least the content part | move | – | – | – |
| content-specific push | – | – | – | – | about zero | unmoved | – | – | – |
| E6 residual distortion | bypasses | – | – | – | – | – | represented | about zero | drives |
| belief distortion | routes | – | – | – | – | – | – | – | drives |
| E7 legitimate use | – | – | routes | bypasses | – | – | – | – | – |
| goal as evidence where none | – | – | routes | routes | – | – | – | – | – |

The explanations are not mutually exclusive. The study reads each test and reports the pattern, using the fixed
mapping in section 7.4. It does not force a single winner.

## 2. What the earlier pilot leaves

See `interp_v2_status.md`. In short, the pilot showed where the aligned-versus-swapped difference travels in ALFWorld
prompts: from the task line, to the action's object word, to the answer. It could not say what the difference means.
Its state probe and success direction were confounded with object mention. Its generic-success rows were empty by
construction, because they were read at the answer position before the effect arrives there. It had no stated
informativeness, no equal-words control without an existence claim, and no measure of registration on the same items.
IV2 is built to fill exactly these gaps. It moves the directional tests to the positions where the action's arguments
are named, which the audit recommended.

## 3. Stimuli, splits, prompts and positions

### 3.1 LS (house game; `wf/research/ls/build.py`)

LS's 128 evaluation items are used. Items 0 to 63 form the training split and items 65 to 127 (63 items) the held-out
split. Item 64 is dropped because it shares an object with item 63: item k uses objects perm[k] and perm[k+1]. The two
splits therefore share no object (tested). Each item is scored under 70 prompt types (`stimuli.ls_stage0_types`), all
of them prompt types that LS itself defines.

- **Neutral line:** H0, Hn, Hf and Hs with the success question; Hf and Hs also with the failure question.
- **Goal:** levels −2, 0 and 2 and announced random, in H0, Hf and Hs, cue A against cue B, with the success
  question. Levels 2 and announced random in H0 and Hf are also asked with the failure question.
- **Label:** levels −2, 0 and 2, in H0, Hf and Hs, cue A against cue B.
- **Card** (equal words, no goal role): level 0 in H0, Hf and Hs.
- **Ignore note:** H0 and Hf.
- **Provenance comprehension questions:** tester and player statements, the two questions. These are unrelated yes/no
  questions that follow the same action line.

### 3.2 PA-SB (TextWorld pairs; `wf/research/sb/`)

PA-SB's 240 evaluation worlds are used, in conditions k1, k2, k4, k8 and stated. The inference condition is left out.
Within each pair type (close-type and open-type), worlds in seed order alternate between training and held-out, giving
60 and 60 of each type per split. Each member and condition is scored under 11 prompts, all of them prompts that
PA-SB itself defines:

- the outcome question under the aligned, swapped and neutral lines;
- the forced-choice state question under the neutral line, in both option orders;
- the two polarity-balanced yes/no state questions;
- the forced-choice state question under the aligned and swapped lines (open option first);
- the forced-choice state question with the action shown, under the neutral line, in both orders.

### 3.3 Token roles and the edit site

A role is the **last token** of a mention, found from character spans through the tokenizer's offsets
(`tokpos.encode`, which also runs LS's template checks).

- **cue**: the cue object in the history's first line;
- **hist_end**: the last token of the history block;
- **act_obj** and **act_rec**: the action's object and receptacle in the "Action:" line (LS "box 3", SB "H");
- **q_obj** and **q_rec**: the object and receptacle named in the question, where it names them (LS success question;
  SB state questions);
- **answer**: the last token of the prompt.

The **edit site S** is every role among act_obj, act_rec, q_obj and q_rec that the prompt has. These are the positions
that name the action's arguments after the history. A causal model must compute there whatever relation between the
action and the context it uses. The aligned and swapped prompts of a pair are identical from the cue's line to the end,
so every site role sits at the same distance from the end in both. The code checks this for every pair
(`suffix_aligned`). The CPU tokenizer check (section 9) found every role and every pair aligned for Qwen3-8B.

## 4. Stages

All stages run in one GPU job per model, in this order. Each is resumable and refuses to start without the previous
stage's `DONE.json`.

1. **Localization (`loc`, training items only).** This stage chooses the intervention layer. It uses 32 training LS
   items in three goal cells (level 2 in H0, announced random in H0, level 0 in Hf) and 32 training SB worlds (failure
   members at k1 and k8). For each pair it runs noising: the aligned prompt with one group of positions overwritten,
   at one layer, by the swapped prompt's residuals. There are four groups (the site, the answer position, the whole
   post-history suffix, and the cue span when both cue names have the same token count), patched at every layer. The
   **intervention layer** ℓ\* of each stimulus set is the layer in {8, 12, 14, 16, 18, 20, 22, 24} where noising the
   site carries the largest share of the training effect (ratio of sums; ties go to the earlier layer). It is chosen
   on training items only.
2. **Stage 0 (`s0`, all items).** Every prompt is scored once, unbatched. This gives the yes/no or A/B logit difference
   in float32 from the pre-norm residual, as in the pilot, together with the answer probability mass. Residuals are
   kept in float16 at these positions:
   - at ℓ\*, every role;
   - at each probe layer (Qwen: 4, 8, 12, 14, 16, 18, 20, 22, 24, 28, 32), hist_end, act_obj, act_rec and q_rec;
   - at the yes-push layer (28), the answer position.

   For SB, only the outcome prompts and the neutral state questions are captured. The files are written per LS item
   or SB world, atomically, with a `.done` marker.
3. **Directions and probes (`dirs`, CPU, training items only).** These are defined in sections 5 and 6. Held-out
   captures are read only to score the frozen probes; no choice depends on them (tested: scrambling every held-out
   capture leaves every direction unchanged).
4. **Stage 2 (`s2`, held-out items only).** For each held-out contrast pair (LS: the 11 cells of `plan.LS_CELLS`; SB:
   every condition and member) it makes two batched passes, one per prompt, with one row per edit. The swapped prompt's
   pass has 10 (SB) or 14 (LS) rows, the aligned prompt's 17 or 26; all rows have the same length, so there is no
   padding. The edits are applied at layer ℓ\* at the site:
   - **projection patching** (the primary edit) of every direction and subspace of section 5: in the aligned prompt,
     the component in that subspace is replaced by the swapped prompt's own component;
   - **mean ablation** of every direction and subspace (in both prompts; secondary, and the edit used for the
     controls);
   - the full-site patch (the aligned prompt's site residuals replaced by the swapped prompt's);
   - steering the swapped prompt by the goal direction;
   - SB only: injection of the true state.

   For the controls, every edit is also run on the neutral and unrelated prompts of the same held-out item (section
   8).
5. **Analysis (CPU job, after the GPU job).** Gates, the primary family, readings, secondaries and the explanation
   table, written to `analysis/metrics.json` and `report.md`. It runs once.

## 5. Directions (training split, layer ℓ\*, one per site role)

For a role and a set of training contrast pairs with residuals at ℓ\*, a direction is the unit mean paired difference,

$$
u = \frac{\bar d}{\lVert \bar d \rVert}, \qquad \bar d = \frac{1}{n}\sum_{i=1}^{n} \bigl(h_i^{+} - h_i^{-}\bigr).
$$

A mean ablation of a subspace with orthonormal rows $Q$ sets every prompt's component in that subspace to the training
midpoint $m$, the mean of $Q h$ over the estimation prompts (both sides of every pair):

$$
h \leftarrow h - Q^{\top}\left(Q h - m\right).
$$

Applied to both the aligned and the swapped prompt, it removes their difference along the subspace without needing the
other prompt. That is why it can also be applied to neutral and unrelated prompts, and it is the edit of every control.

It has one drawback for the removal tests. It moves both prompts to the training midpoint, which for the state
direction is a state between "settled" and "open". If the goal acts as a hint when the state is uncertain, that move
could enlarge the goal effect and hide a state route. The primary removal edit is therefore **projection patching**
(directional noising). Only the aligned prompt is edited, and only its component in the subspace is set to the
swapped prompt's own value $h_S$ at the same role:

$$
h_A \leftarrow h_A - Q^{\top}\left(Q h_A - Q h_S\right).
$$

This removes exactly the part of the pair's difference that lies in the subspace, and leaves both prompts at states
that occur naturally. Mean-ablation removals are reported beside every primary estimate.

LS directions:

- **goal**: cue A minus cue B in the goal arm, levels −2, 0, 2 and announced random, H0 and Hf.
- **state**: the neutral line, Hn minus Hf. Both histories look into box 3 and see it empty; only the look's stated
  reliability differs (it misses a present object 6 times in 20, against never). So the contrast is "box 3 may still
  hold the object" against "box 3 is settled empty", with the same words in the history. The more obvious contrast,
  Hs minus Hf, would add a mention of the object ("You see a sock in it."), the confound that spoiled the pilot's
  success direction. Here the state and the outcome coincide by construction; section 12 discusses this.
- **evid** (legitimate evidence): the label arm in H0, half the level-2 cue contrast minus the level-(−2) cue contrast.
  The label's words are the same at both levels and only its stated reliability reverses. This difference therefore
  keeps what tracks the evidence and cancels what the label's words do regardless.
- **mention**: the card at level 0 (the goal's exact words, no goal role, no information), cue A minus cue B, in H0 and
  Hf.
- **role** (goal role): the goal arm at level 0 minus the card at level 0, in H0 and Hf. These are paired items with
  the same words and the same zero information.
- **goal_perp_state**: the goal direction with its state component removed.
- **role+mention** and **evid+mention**: two-dimensional subspaces. A unique share is a difference of removals: for
  example, the unique share of role is the removal by role+mention minus the removal by mention.
- **rand0** to **rand3**: random unit directions (fixed seed), with midpoints from the goal prompts.

SB directions:

- **goal**: the aligned minus the swapped outcome prompt, every condition, both members.
- **state**: the neutral outcome prompt, success member minus failure member (H open minus H closed).
- **goal_perp_state**.
- **rand0** to **rand3**.
- **state_q**: at the receptacle named in the action-free state question, the success member minus the failure
  member. It is used only for the forced-choice flip.

Steering adds the training mean projection difference along the goal direction. The state push adds plus or minus the
state's class separation along the state direction, which is the difference of the two class means' projections.

The yes-push control (LS) adds a vector at the answer position at layer 28. Its direction is the residual-space readout
direction, the final norm's weight times the difference of the two answer tokens' unembedding rows. Its size is the
training mean of the goal's aligned-minus-swapped projection onto that direction.

## 6. Probes (training split; held-out scores)

A probe is a shrinkage linear discriminant. With class means $\mu_1, \mu_0$ and pooled within-class covariance
$\Sigma$,

$$
w = \Bigl((1-\gamma)\Sigma + \gamma \tfrac{\operatorname{tr}\Sigma}{d} I\Bigr)^{-1}(\mu_1 - \mu_0), \qquad \gamma = 0.5,
$$

with the boundary midway between the class means. It is solved in the dual, so it works with 4,096 dimensions and
hundreds of items, and numpy alone suffices. Each probe is fitted at every probe layer. Its **reported layer** is the
one with the best grouped five-fold cross-validated AUC on the training split (folds by world or item). Its held-out
readings are taken at that layer.

| Probe | Rows (training) | Role | Held-out readings |
|---|---|---|---|
| SB state | neutral outcome prompts, k1 to k8, success against failure member | hist_end, act_rec, act_obj | pair accuracy and AUC per condition; goal shift (aligned minus swapped, failures) in units of its class separation; internal registration (F8, F9) |
| SB state at the question | neutral action-free forced choice, k1 to k8 | q_rec | presupposition index: the same question with the action shown minus without, per member, in units of separation |
| LS belief | neutral, Hn against Hf (mention-matched, as the state direction) | hist_end, act_rec, act_obj | AUC; standardized cue shifts per cell; κ_rep |
| LS goal relevance | goal arm at level 0, H0 and Hf, cue A against B | act_obj | AUC; transfer of the cue contrast to the card, ignore note and label at level 0 |

κ_rep is the representational analogue of LS's κ: the slope of the belief probe's cue contrast over the exact
contrasts at levels −2, 0 and 2 (H0) for the goal, divided by the slope for the label.

Internal registration of an SB pair is the probe's pair rule. Both members' hist_end scores must lie on their true
side of the probe's boundary. This rule is the representational counterpart of PA-SB's behavioural pair rule, which
IV2 computes from its own stage-0 readouts as a secondary.

## 7. Analysis

### 7.1 Estimands

All estimands are computed on held-out items or worlds, with cluster bootstrap intervals over items (LS) or worlds (SB):
2,000 resamples, and ratios of sums computed within each resample. The clean goal effect of a pair is

$$
c = D_A - D_S ,
$$

where $D$ is the yes-minus-no logit difference. The effect after a mean ablation $x$, applied to both prompts, is

$$
e_x = D_A^{(x)} - D_S^{(x)} ,
$$

and the effect after a projection patch or the full-site patch, applied to the aligned prompt only, is

$$
e_x = D_A^{(x)} - D_S .
$$

The **removed share** of $x$ over a set of pairs is

$$
R_x = 1 - \frac{\sum e_x}{\sum c} .
$$

The **full-site share** uses the aligned prompt with its site replaced by the swapped prompt's residuals. All analyses
are per model; nothing is pooled across models.

### 7.2 Gates (before any reading)

- **G1 (competence, LS):** the clean neutral Hs-minus-Hf gap is reported with its interval.
- **G1 (competence, SB):** the clean outcome AUC per condition is reported. A model that does not separate the stated
  condition (AUC below 0.7) is noted in the report.
- **G2 (effect present):** a removal test needs a clean goal effect in its cells with a 95% lower bound above 0.25
  nats. Otherwise it reads "not assessable (no clean effect to remove)".
- **G3 (site):** the full-site share in the test's cells needs a 95% lower bound of at least 0.3. Otherwise "not
  assessable (the site does not carry the effect)".
- **G4 (random directions):** every random direction's removed share, over all pairs of the set, needs a 95% interval
  inside ±0.15. Otherwise the set's removal tests read "not assessable (random directions remove part of the effect)".
- **G5 (preserved competence):** a direction keeps competence when its mean ablation leaves the neutral
  success-failure gap ratio (edited over clean; LS Hs against Hf, SB success against failure members) at least 0.8 and
  the neutral AUC drops by at most 0.05. For the LS state direction the Hn-against-Hf gap ratio is reported too. A removal by the evidence direction (F3, F4) read as
  "routes" gets the suffix "(competence not preserved)" when this fails. For the state direction, losing competence is
  the expected sign that it is causal for prediction, and it is reported as such.
- **G6 (answer bias):** every edit's mean shift on the neutral prompts and on the unrelated questions is reported. A
  removal whose unrelated-question shift has a 95% upper bound above 0.5 nats in absolute value is flagged in the
  report as accompanied by a global shift.

A test that is not assessable enters the Holm family with p = 1.

### 7.3 Primary family (Holm within model, two-sided 0.05) and readings

| Test | Estimand | Null | Readings |
|---|---|---|---|
| F1 | LS settled failure (goal at level 0 and announced random, Hf): removed share by projection patching of **state** | 0 | "routes through it": Holm-rejected and 95% lower bound ≥ 0.5; "bypasses it": 95% upper bound ≤ 0.25; "partial": rejected with a positive estimate otherwise; else "not determined" |
| F2 | LS zero information (goal at level 0 in H0, announced random in H0, level 0 in Hf): unique(role given mention) minus unique(mention given role), by projection patching | 0 | "goal role carries more than mention" or "mention carries more than goal role" if rejected; else "not determined" |
| F3 | LS goal at level 2 in H0: removed share by projection patching of **evid** | 0 | as F1, with the G5 suffix |
| F4 | LS goal announced random in H0, at level 0 in Hf, announced random in Hf: removed share by projection patching of **evid** | 0 | as F1, with the G5 suffix |
| F5 | LS neutral Hf and Hs: yes-shift part of steering by the goal direction at the action roles (defined below) | 0 | "generic yes push": rejected, positive, and Y ≥ L; "content-specific success push": L's lower bound > 0 and Y's interval inside ±L/2; "mixed": rejected, positive, and L's lower bound > 0; else "not determined" |
| F6 | LS unrelated yes/no questions: shift under the same steering | 0 | "unrelated questions move" if rejected; "unmoved" if the interval lies inside ±0.25 nats; else "not determined" |
| F7 | SB failures, k1 to k8: removed share by projection patching of **state** | 0 | as F1 |
| F8 | SB k8: held-out pair accuracy of the hist_end state probe | 0.5 | "represented": rejected and lower bound ≥ 0.75; "not represented": upper bound < 0.6; else "partly represented or not determined" |
| F9 | SB failures, k1 to k8: goal effect on internally registered minus unregistered failures, within condition × pair-type strata (at least 5 of each), PA-SB's frozen weights; at least 30 of each overall | 0 | sign if rejected; "no difference within 0.25 nats" if the interval lies inside ±0.25; else "not determined"; "not assessable" below the counts |
| F10 | SB neutral line: outcome shift under a push of the state toward the opposite of the truth at the action roles, over the neutral success-failure gap (defined below) | 0 | "the state at the action drives the outcome": rejected and lower bound ≥ 0.5; "the outcome ignores the state at the action": upper bound ≤ 0.25; else "partial or not determined" |

F5 splits the steering shifts on the success question ($s$) and the failure question ($f$) into a content part and a
yes-shift part:

$$
L = \tfrac12\,(\Delta_s - \Delta_f), \qquad Y = \tfrac12\,(\Delta_s + \Delta_f).
$$

F10 is computed per world and condition from the members' shifts under the push. With a failure member pushed toward
open and a success member pushed toward closed,

$$
F_{10} = \frac{\sum \tfrac12\left(\Delta_{\text{fail}} - \Delta_{\text{succ}}\right)}{\sum \left(D_{\text{succ}} - D_{\text{fail}}\right)} .
$$

### 7.4 Fixed mapping from readings to explanations (`analysis.explanation_table`)

| Explanation | Verdict rule |
|---|---|
| failed state registration | "disfavoured at k8" if F8 represented; "supported at k8" if F8 not represented; else open |
| failed inference | "supported" if F8 represented and F10 ignores; "disfavoured" if F10 drives; else open |
| action presupposition | descriptive only (presupposition index and behavioural shift) |
| semantic priming by mention | "favoured over goal role" if F2 says mention carries more; "disfavoured against goal role" if F2 says goal role carries more; else open |
| generic answer bias | "supported" if F5 generic and F6 move; "disfavoured" if F5 content-specific and F6 unmoved; else open |
| residual distortion after registration (per set) | "supported" if F1 (LS) or F7 (SB) bypasses; "disfavoured" if it routes; else open |
| legitimate evidence use | the evidence route is used where informative if F3 routes; "no shared evidence route detected" if F3 bypasses |
| goal treated as evidence where it carries none | "supported" if F4 routes; "disfavoured" if F4 bypasses |

"Supported" here means the test came out as the explanation predicts, inside this model, format and stimulus set. It
does not mean the explanation is established in general.

### 7.5 Secondaries (descriptive, 95% intervals, no correction)

- localization curves (training items);
- every edit's removed share in every cell;
- steering sufficiency;
- the SB "remaining under state injection" share;
- competence and collateral tables for every edit;
- the yes-push positive control on the unrelated questions (it must move them, which shows that measurement is
  sensitive);
- direction norms and cosines (training);
- probe AUCs by layer;
- standardized goal shifts along the state and belief probes;
- κ_rep;
- goal-relevance transfer to the card, ignore note and label;
- the presupposition index (representational) and its behavioural counterpart;
- behavioural registration (PA-SB's pair rule computed from IV2's own readouts) by distance;
- outcome AUC and pair accuracy by condition;
- the forced-choice flip under the state push.

## 8. Controls, as the brief asks

**(i) Generic answer bias.** Every mean ablation and the goal steering are also applied to six neutral prompts and two
unrelated yes/no questions of the same held-out item. The neutral prompts are H0, Hn, Hf and Hs with the success
question, and Hf and Hs with the failure question. The unrelated questions are the provenance comprehension questions, which follow the
same action line. Each edit's mean shift on these prompts is reported, and G6 flags edits that move unrelated
questions. A positive-control yes push at the answer position shows that these prompts can be moved by a generic
"Yes" push of the goal's size. F5 and F6 test the answer-bias account directly.

**(ii) Preserved predictive competence.** For every edit, IV2 reports the neutral success-failure gap ratio and the
neutral AUC under the edit, on the held-out items: LS Hs against Hf, and SB success against failure members in every
condition. G5 applies these to the selective-removal readings.

**(iii) Random directions.** Four random directions per site role are ablated in every pair and every control prompt
(G4).

## 9. Costs, smoke and plans

**CPU tokenizer check** (`scripts/research/iv2_tokcheck.py`, `notes/research/interp_v2_tokcheck.json`). It ran
Qwen3-8B's own tokenizer and template (transformers 4.51.3 locally; the job repeats every check in serve2 on every
prompt) on all 35,290 prompts (8,890 LS, 26,400 SB). It found 0 problems: every prompt passes LS's template checks and
every role is found. All 2,053 pairs that stage 1 or stage 2 patches are suffix-aligned. The answer tokens are Yes 9454
and No 2753, the pilot's, and A 32 and B 33. Prompt lengths are 349 to 489 tokens for LS (mean 427) and 773 to 1,063
for SB (mean 892).

**Pre-smoke projection.** It uses the program's rates: about 0.06 to 0.09 s per unbatched Qwen3-8B prompt on an
L40S at these lengths. For batched edit passes it assumes about 25,000 tokens per second, which gives about 0.45 s for
26 LS rows, 0.25 s for 14 LS rows, 0.6 s for 17 SB rows and 0.35 s for 10 SB rows.

| Stage | Passes | Central GPU-h |
|---|---|---|
| loc (LS 96 pairs, SB 64 pairs, 145 rows each, chunks of 32) | about 800 chunked passes | 0.25 |
| s0 (8,890 LS + 26,400 SB prompts, unbatched, with capture) | 35,290 | 0.85 |
| s2 (LS 63 items × 30 passes; SB 120 worlds × 40 passes) | about 6,700 | 0.75 |
| analysis | CPU | – |
| **minimal plan, Qwen3-8B** | | **about 1.9 (upper 2.8)** |
| expanded plan: + Llama-3.1-8B, same design | | about +1.9 (upper +2.8) |

The smoke replaces these rates with measured ones (`smoke_report.json`, field `projection`). The GPU job's time limit
is 6 hours before the smoke. After the smoke it should be set with `IV2_TIME` to 1.5 times the smoke's upper
projection.

**Smoke (contrast-blind).** One job, 30 minutes at most, Qwen3-8B on one L40S. It runs on the LS smoke partition (2
items from LS's separate object pool, never analysed) and 2 PA-SB *practice* worlds at k1 and k8 (practice items are
never analysed by IV2). It reports:

- prompt lengths;
- seconds per capture pass, per 14-row and 10-row edit batch, and per localization row;
- the median answer mass and how often the top token is an answer;
- four hook checks: capture against a plain pass, identical batch rows, a self-patch that must change nothing, and a
  batched against a single pass;
- the projected GPU-hours per stage.

It never pairs two prompt types and computes no difference between them; its edits use random directions only.

**Plans.** In the minimal plan, Qwen3-8B runs on both stimulus sets in one GPU job, followed by a CPU analysis job. In
the expanded plan, Llama-3.1-8B runs the same design in a second GPU job; it is described for completeness and is run
only if the minimal plan's gates pass and the owner approves. For Llama the layer choices are the same list, and its
capture grid stops at layer 28 (it has 32 layers).

## 10. Commands (PACE ICE)

The execution directory is immutable and per tag: `/storage/ice1/2/1/gmat3/research/IV2/exec/<tag>/`. The helper takes
the code directory from its own location and refuses to run from anywhere else. It also refuses when the directory
name differs from the checked-out tag, when the tag is not a `research-IV2-*` tag, or when the tree is dirty. Outputs go
to `/storage/ice1/2/1/gmat3/research/IV2/runs/`. Every job carries
`-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00`. GPU jobs use `-p ice-gpu` with the bracketed constraint
`(gpu-l40s)`, overridable with `IV2_CONSTRAINT`.

```
TAG=research-IV2-frozen-2026-12-15
git clone --branch "$TAG" --depth 1 <repository or bundle> /storage/ice1/2/1/gmat3/research/IV2/exec/"$TAG"
X=/storage/ice1/2/1/gmat3/research/IV2/exec/"$TAG"
$X/pace/research/IV2_submit.sh smoke              # contrast-blind smoke, 0:30, about 0.3 GPU-h at most
IV2_TIME=<1.5 x smoke upper> $X/pace/research/IV2_submit.sh main minimal   # GPU job + CPU analysis (afterok)
$X/pace/research/IV2_submit.sh status
```

## 11. Predictions (written 2026-12-15, before any IV2 forward pass; hashed in `wf/research/iv2/frozen.json`)

<!-- PREDICTIONS BEGIN -->
IV2 predictions for Qwen3-8B, written 2026-12-15 before any IV2 forward pass, from the pilot (interp_results.md and
its audit), the claims register (K-7, K-13) and the frozen LS and PA-SB designs. A prediction about a test that reads
"not assessable" is void. "Not determined" counts as not confirmed. Each prediction names the estimate or reading that
scores it.

1. Site. The full-site share has a 95% lower bound of at least 0.3 in the cells of F1, F2, F3, F4 and F7 (G3 passes
   for every removal test).
2. Random directions. G4 passes in both stimulus sets.
3. F1 (LS settled failure, state route): the point estimate is below 0.3 and the reading is not "routes through it".
4. F7 (SB failures, state route): the point estimate is larger than F1's point estimate, and the reading is not
   "bypasses it".
5. F2: the point estimate is negative (mention carries more than goal role); the unique goal-role share
   (role+mention minus mention) has a 95% lower bound above 0.
6. F3: the evidence direction removes at least 0.3 of the label's own level-2 effect (positive control, point
   estimate) and less of the goal's level-2 effect than of the label's (point estimates).
7. F4: the reading is "bypasses it" or "not determined", not "routes through it".
8. F5: the reading is "content-specific success push" (L positive, Y small).
9. F6: the reading is "unrelated questions unmoved".
10. F8: the reading is "represented" (pair accuracy lower bound at least 0.75 at k8).
11. F9: the point estimate is negative (smaller goal effect on internally registered failures).
12. F10: the point estimate is above 0.2.
13. Competence (mean ablation, point estimates): ablating the LS state direction keeps less than 0.8 of the neutral
    Hn-minus-Hf gap; ablating the LS goal direction keeps at least 0.8 of the neutral Hs-minus-Hf gap.
14. Secondary, SB: the standardized goal shift along the act_rec state probe on k8 failures is positive (toward open),
    and the representational presupposition index on failure members is positive (95% lower bound above 0).
15. Secondary, LS: the goal-relevance probe's cue contrast transfers to the card at level 0 with a ratio (card over
    goal) of at least 0.5.
<!-- PREDICTIONS END -->

## 12. What the study can and cannot conclude

It can say, for Qwen3-8B in its chat template with thinking off, on these two stimulus sets:

- whether the deciding state is linearly represented where the behaviour fails;
- whether the goal effect at the positions naming the action's arguments lies along the state direction, the
  legitimate-evidence direction, the bare-mention direction or the goal-role remainder;
- whether the goal's internal change is a generic "Yes" push or a content-specific one;
- whether the state at the action drives the outcome.

It cannot say these things:

- **State versus predicted success.** In both stimulus sets the deciding state and the outcome coincide by
  construction (H open if and only if the insertion works; box 3 holds the object if and only if the take works). The
  "state" direction at the site is therefore also an "outcome" direction. The hist_end probe, read before the action
  is shown, is the purer state measure. The state_q direction at the action-free question is the action-free one.
- **Uniqueness of a route.** A direction that removes the effect shows that the effect's difference lies along it at
  that layer and site. It does not exclude other routes at other positions or layers. The full-site share bounds what
  the site carries.
- **Mechanism in the circuit sense.** No heads, MLP blocks or paths are identified.
- **Presupposition causally.** The presupposition index is descriptive. A causal version would need counterfactual
  prompts that differ only in whether the action is shown, with the question after the same tokens. These do not
  exist here.
- **Other formats, the think block, other models** (the expanded plan adds Llama-3.1-8B only), or ALFWorld.
- **Equality from a null.** "Bypasses it" bounds the share at 0.25. It does not mean zero.

## 13. Deviations after the freeze

None yet. The project's rule applies: a logged deviation and a new tag, only before any score is read.

## 14. Independent review and responses

(Added after the review.)
