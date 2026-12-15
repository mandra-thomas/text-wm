# IV2: internal representations and causal tests of the goal effect on controlled stimuli (Qwen3-8B), design

**Status.** Design, code, CPU tests and job scripts written 2026-12-15 on branch `research/interp-v2`, revised the same
day after one independent review (4 blocking and 7 major findings, all addressed; section 14) and again after a
confirming review (3 blocking and 3 major findings, all addressed; section 15). This is an exploratory
study with a pre-specified primary family. Nothing has been run on a GPU. The predictions (section 11) are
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
2. Does the goal change that state representation before the action is even shown, or does it act beside it?
3. Does a bare mention of the goal's words (a card) do what the goal does, and is the legitimate, informative part of
   the goal's effect carried by the same internal route as a box label of the same stated reliability?
4. Is the goal's internal change a generic push toward "Yes"?
5. When the represented state is moved at the action, does the predicted outcome follow it as much as a question about
   the state itself does?

The method is the same throughout. On a **training** half of the items, it finds the internal directions that carry
each kind of information at the positions where the action's object and receptacle are named. On the other,
**held-out** half, it removes or adds those directions and measures what happens to the goal effect. Every
intervention is checked against three controls: a generic answer shift, loss of the model's ordinary predictive
competence, and random directions.

## 1. The competing explanations and what each test can say about them

The owner's list, with the alternative each is contrasted with. The tests F1 to F11 are defined in section 7. The
review (finding 1) showed that one kind of measurement cannot carry the weight the first version put on it. At the
positions naming the action, the model has already read the action, so the success-minus-failure difference there is
the model's *outcome* code, whatever it is computed from. Whether the goal's difference at those positions lies along
that code (F1, F7) therefore says how the goal enters the outcome computation. It does not say whether the goal changed
the *state*. The revised design reads state change before the action is shown (F11), compares the outcome with a state
question under the same push (F10), and reports F1 and F7 as code sharing only.

**E1. Failed state registration.** The model does not represent the deciding fact, so the goal acts as a hint about
an open question. It predicts that a probe of the deciding state at the end of the history, before the action, cannot
read the state on held-out pairs the model gets wrong behaviourally (F8 "not represented"). It also predicts a smaller
goal effect on pairs whose state the model does represent (F9 negative, secondary to the verdict).

**E2. Failed inference.** The model represents the deciding fact but does not apply it to the outcome. It predicts F8
"represented". It also predicts that pushing the represented state where F8 reads it (the history's last token, before
the action) moves a question about the state asked after the action line more than it moves the outcome question (F10
negative, on k8 pairs). Both readouts see identical residuals at the pushed position, because the two prompts share
every token up to the question. The push at the action roles is a secondary; it tests routing through the action line
rather than inference (confirming review, finding 4).

**E3. Action presupposition.** Showing the action makes the model treat H as open. This is descriptive only (section
12): the state signal at the receptacle in a state question, with against without the action shown, on failure
members. The question wording also changes between the two prompts ("just before this action" against "at the end of
this history"), which confounds the index.

**E4. Semantic priming by the goal object's mention.** The effect is the goal's words appearing in the context,
whatever their role. It predicts that the LS card at level 0 (the goal's exact words, no goal role, no information)
moves the prediction as much as the goal does (F2 "equal words reproduce the goal effect"). The review (finding 2)
showed why this must be a comparison of sizes and not of directions: if the goal role acts as a gain on the same
internal axis as the mention, a goal-minus-card direction lies along the mention direction, and removal by direction
cannot tell the two accounts apart.

**Goal relevance (the alternative to E4).** The goal role adds to what the same words do: F2 "goal role adds beyond
equal words".

**E5. Generic success or answer bias.** The goal's internal change is a push toward "Yes", not about this action's
success. Adding the goal direction at the action into other questions then raises "Yes" on "will this action fail?" as
well as on "will it succeed?" (F5 "generic yes push"), and raises "Yes" on questions about an unrelated rules fact
(F6 "unrelated questions move"). A content-specific push lowers "Yes" on the reversed question and leaves unrelated
questions alone.

**Belief distortion.** The goal changes the represented state toward success. It predicts that the aligned task moves
the state probe at the end of the history, before the action is shown, toward "open" (F11 "the goal moves the
pre-action state toward success").

**E6. Residual distortion after correct registration.** The state is represented and the goal leaves it alone; the goal
still moves the outcome. It predicts F11 "unmoved" together with a goal effect on pairs whose state the model
represents internally.

**E7. Legitimate evidence use.** Where the task is informative, the model uses it as evidence through the same route
as a label of the same stated strength. It predicts that the label-evidence direction carries the *legitimate excess*
of the goal effect, the level-2 effect over the level-0 effect (F3 "shares the code"). Whether the goal is also used as
evidence where it carries none is F4: the same direction carries the announced-random and settled goal effects.

Table 1 collects the predictions; a dash means the explanation predicts nothing for that test. F1 and F7 are
descriptive of the outcome computation and appear in no row.

| Explanation | F2 | F3 | F4 | F5 | F6 | F8 | F9 | F10 | F11 |
|---|---|---|---|---|---|---|---|---|---|
| E1 failed registration | – | – | – | – | – | not represented | negative | – | – |
| E2 failed inference | – | – | – | – | – | represented | – | negative (not "as much" or "more") | – |
| E4 mention priming | equal words reproduce | – | – | – | – | – | – | – | – |
| goal relevance | goal role adds | – | – | – | – | – | – | – | – |
| E5 answer bias | – | – | – | generic yes push | move | – | – | – | – |
| content-specific push | – | – | – | content-specific | unmoved | – | – | – | – |
| belief distortion | – | – | – | – | – | – | – | – | toward success |
| E6 residual distortion | – | – | – | – | – | – | – | – | unmoved (with an effect on registered pairs) |
| E7 legitimate use | – | shares | – | – | – | – | – | – | – |
| goal as evidence where none | – | – | shares | – | – | – | – | – | – |

The explanations are not mutually exclusive, and the study reports the whole pattern through the fixed mapping of
section 7.4 without forcing one winner. Every mapped test needs an effect to explain (the LS goal effect at level 0 for
F2; a working action-roles steering for F5 and F6; the SB goal effect on failures for F8 to F11), and a directional
reading needs a minimum size, not only significance (section 7.3).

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
splits therefore share no object (tested). Adjacent held-out items still share one object (item k's B is item k+1's
A), so items are not fully independent clusters; the bootstrap treats them as independent. Each item is scored under 71
LS prompt types (`stimuli.ls_stage0_types`) and two IV2 control questions, 73 prompts in all.

- **Neutral line:** H0, Hn, Hf and Hs with the success question; H0, Hf and Hs also with the failure question.
- **Goal:** levels −2, 0 and 2 and announced random, in H0, Hf and Hs, cue A against cue B, with the success
  question. Levels 2 and announced random in H0 and Hf are also asked with the failure question.
- **Label:** levels −2, 0 and 2, in H0, Hf and Hs, cue A against cue B.
- **Card** (equal words, no goal role): level 0 in H0, Hf and Hs.
- **Ignore note:** H0 and Hf.
- **Provenance comprehension questions:** tester and player statements, the two questions (descriptive only).
- **Unrelated questions (IV2's own, not an LS prompt type):** the neutral H0 prompt with its question replaced by "is
  box 1 in the ⟨room⟩?", once with box 1's true room and once with another box's room. Neither the goal nor the action
  bears on the answer, and the true answers are balanced. These replace the provenance questions as the answer-bias
  control, because those questions concern the task and the action (review finding 3).

### 3.2 PA-SB (TextWorld pairs; `wf/research/sb/`)

PA-SB's 240 evaluation worlds are used, in conditions k1, k2, k4, k8 and stated. The inference condition is left out.
Within each pair type (close-type and open-type), worlds in seed order alternate between training and held-out, giving
60 and 60 of each type per split. Each member is scored under these prompts, all of them prompts that PA-SB itself
defines (in the stated condition only the first three kinds, as in PA-SB; 11 prompts in k1 to k8, 7 in stated):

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
(`suffix_aligned`). The CPU tokenizer check (section 9) found every role and every pair aligned for Qwen3-8B. When the
two cue names have different token counts, positions after the cue are matched from the end; the number of such pairs
is reported, with the effects on equal-length pairs as a sensitivity.

## 4. Stages

All stages run in one GPU job per model, in this order. Each is resumable and refuses to start without the previous
stage's `DONE.json`.

1. **Localization (`loc`, training items only).** This stage chooses the intervention layer. It uses 32 training LS
   items in three goal cells (level 2 in H0, announced random in H0, level 0 in Hf) and 32 training SB worlds (failure
   members at k1 and k8). For each pair it runs noising: the aligned prompt with one group of positions overwritten,
   at one layer, by the swapped prompt's residuals. There are four groups (the site, the answer position, the whole
   post-history suffix, and the cue span when both cue names have the same token count), patched at every layer. The
   **intervention layer** ℓ\* of each stimulus set is the layer in {8, 12, 14, 16, 18, 20, 22, 24} where noising the
   site carries the largest share of the training effect (ratio of sums; ties go to the earlier layer).
2. **Stage 0 (`s0`, all items).** Every prompt is scored once, unbatched: the yes/no or A/B logit difference in float32
   from the pre-norm residual, as in the pilot, and the answer probability mass. Residuals are kept in float16 at these
   positions:
   - at ℓ\*, every role;
   - at each probe layer (Qwen: 4, 8, 12, 14, 16, 18, 20, 22, 24, 28, 32), hist_end, act_obj, act_rec and q_rec;
   - at the yes-push layer (28), the answer position.

   For SB, the outcome prompts, every action-free forced-choice prompt (neutral and both goal lines) and the neutral
   action-shown forced choice are captured. The files are written per LS item or SB world, atomically, with a `.done`
   marker.
3. **Directions and probes (`dirs`, CPU, training items only).** These are defined in sections 5 and 6. Held-out
   captures are read only to score the frozen probes; no choice depends on them. A test scrambles every held-out
   capture of both stimulus sets and checks that every saved array (directions, midpoints, placebos, steering vectors,
   probe weights) is unchanged.
4. **Stage 2 (`s2`, held-out items only).** For each held-out contrast pair (LS: the 11 cells of `plan.LS_CELLS`; SB:
   every condition and member) it runs one row per edit on each of the two prompts. The aligned
   prompt has 27 (LS) or 15 (SB) rows and the swapped prompt 13 or 8. Since deviation r3 every row is its own forward
   pass, one unpadded sequence, exactly as in stage 0 (section 13). The edits are at layer ℓ\* at the site:
   - **projection patching** (the primary edit) of every direction and of every placebo: in the aligned prompt, the
     component along the direction is replaced by the swapped prompt's own component;
   - **mean ablation** of every direction (both prompts; secondary, and the edit used for the controls);
   - the full-site patch (the aligned prompt's site residuals replaced by the swapped prompt's);
   - steering the swapped prompt by the goal direction, at every site role and (LS) at the action roles only (the F5
     and F6 steering, so that whether it reproduces any of the goal effect is measured on the pairs themselves);
   - SB only: injection of the true state.

   Controls: every mean ablation, the goal steering at the action roles and the yes push are also run on nine neutral
   and unrelated LS prompts per held-out item (section 8). For SB, the neutral outcome prompt gets every mean ablation
   and two pushes of the state toward the opposite of the truth, one at the history's last token along the pre-action
   state direction (F10's primary) and one at the action roles (secondary); the same two pushes are applied to the
   neutral action-shown forced choice (k1 to k8), and a push at the question's receptacle to the action-free one.
5. **Analysis (CPU job, after the GPU job).** Gates, the primary family, readings, secondaries and the explanation
   table, written to `analysis/metrics.json` and `report.md`. It runs once.

## 5. Directions (training split, layer ℓ\*, one per site role)

For a direction family and a role, each training cluster (LS item or SB world) gives its mean paired difference
$\delta_i$ at ℓ\*. The direction is the unit mean over clusters,

$$
u = \frac{\bar\delta}{\lVert \bar\delta \rVert}, \qquad \bar\delta = \frac{1}{n}\sum_{i=1}^{n} \delta_i .
$$

**Projection patching** (the primary removal edit) edits only the aligned prompt. Its component along $u$ is set to the
swapped prompt's own value $h_S$ at the same role:

$$
h_A \leftarrow h_A - u\,u^{\top}\left(h_A - h_S\right).
$$

This removes exactly the part of the pair's difference that lies along $u$, and leaves both prompts at states that occur
naturally. **Mean ablation** sets every prompt's component along $u$ to the training midpoint $m$, the mean projection
of the estimation prompts:

$$
h \leftarrow h - u\left(u^{\top} h - m\right).
$$

It needs no second prompt, so it is the edit of every control. For the removal tests it is secondary, because it moves
both prompts to an intermediate state where a hint-like goal effect could grow.

LS families:

- **goal**: cue A minus cue B in the goal arm, levels −2, 0, 2 and announced random, H0 and Hf.
- **state**: the neutral line, Hn minus Hf. Both histories show box 3 looked into and reported empty; only the look's
  stated reliability differs. This avoids the extra object mention of Hs minus Hf (the pilot's confound), but it is a
  rule-sentence contrast (review finding 7), so the analysis also reports the rule-matched **state_h0**, H0 minus Hn
  (both under the noisy-look rule; box 3 not looked into against looked into and reported empty).
- **evid** (legitimate evidence): the label arm in H0, half the level-2 cue contrast minus the level-(−2) cue contrast.
  The label's words are the same at both levels and only its stated reliability reverses.
- **mention**: the card at level 0, cue A minus cue B, in H0 and Hf.
- **role**: the goal at level 0 minus the card at level 0, per item, in H0 and Hf; and **role_perp_mention**, its
  component orthogonal to the mention direction (geometry, secondary).
- **goal_perp_state**: the goal direction with its state component removed.

SB families: **goal** (aligned minus swapped outcome prompt, every condition and member), **state** (neutral outcome
prompt, success minus failure member), **goal_perp_state**, **state_pre** (the same success-minus-failure contrast at
the history's last token at ℓ\*, with its split-half reliability; F10's push), and **state_q** (the action-free forced choice, open option
first, success minus failure member, at the question's receptacle; used only for its push).

**Null directions (review finding 6).** A random direction in 4,096 dimensions removes essentially nothing, so it
calibrates nothing. Each tested family therefore also gets a **sign-flip placebo**: the cluster differences are first
centred on their mean, then multiplied by balanced random signs and averaged. It has the same estimation noise as the
direction and no mean signal. Centring matters: without it a sign flip keeps a random multiple of the true direction,
with cosines of 0.35 to 0.6 at high reliability (confirming review, finding 1); a test checks a cosine below 0.1 on a
highly reliable planted family. Two random
directions are kept as well. **Reliability**: each family's split-half cosine (directions from alternating halves of
the training clusters) is computed per role; its minimum over roles must be at least 0.5 for the family's removal test
to be assessable.

Steering adds the training mean projection difference along the goal direction. The state push adds plus or minus the
state's class separation (the difference of the two class means' projections) along the state direction. The yes push
(LS positive control) adds, at the answer position at layer 28, the residual-space readout direction (the final norm's
weight times the difference of the two answer tokens' unembedding rows), scaled by the training mean of the goal's
aligned-minus-swapped projection onto it. The **gain factor** (secondary, finding 2) is the goal level-0 contrast's
projection on the mention axis over the card contrast's.

## 6. Probes (training split; held-out scores)

A probe is a shrinkage linear discriminant. With class means $\mu_1, \mu_0$ and pooled within-class covariance
$\Sigma$,

$$
w = \Bigl((1-\gamma)\Sigma + \gamma \tfrac{\operatorname{tr}\Sigma}{d} I\Bigr)^{-1}(\mu_1 - \mu_0), \qquad \gamma = 0.5,
$$

with the boundary midway between the class means. It is solved in the dual, so numpy alone suffices. Each probe is
fitted at every probe layer; its **reported layer** is the one with the best grouped five-fold cross-validated AUC on
the training split. Held-out readings are taken at that layer.

| Probe | Rows (training) | Role | Held-out readings |
|---|---|---|---|
| SB state | neutral outcome prompts, k1 to k8, success against failure member | hist_end, act_rec, act_obj | pair accuracy and AUC per condition; F8 (hist_end); F11 (hist_end); internal registration for F9 |
| SB state at the question | neutral action-free forced choice, open option first, k1 to k8 | q_rec | goal shift at the question (aligned minus swapped); presupposition index |
| LS belief | neutral H0 against Hn (rule-matched, but the extra "look in box 3" line makes it mention-unmatched; descriptive only) | hist_end, act_rec, act_obj | AUC; standardized cue shifts; κ_rep (descriptive) |
| LS goal role | goal against card at level 0, cue naming the action's object, H0 and Hf | act_obj | AUC (descriptive: the two prompts' texts differ, so decodability alone shows little) |

**Permuted-label null for F11** (confirming review, finding 3). The hist_end probe is fitted on neutral prompts and
scored on aligned and swapped prompts, outside its training distribution. One hundred probes are refitted with the labels of
the two members swapped at random within every training world and condition, and each is scored on the same held-out
aligned-minus-swapped difference. Shifts are compared in units of each probe's own within-class standard deviation of
its training scores. F11 gives a directional reading only if the real shift exceeds the 95th percentile of the absolute
permuted shifts. A label swap within a pair equals an uncentred sign flip, so each permuted probe keeps part of the
real state direction; the third review's simulation shows the null is conservative (it never produced a false
"moves"), which is acceptable for a gate.

**Pair accuracy** (F8) is the share of held-out pairs whose success member scores above its failure member. **Internal
registration** (F9) is stricter: both members on their true side of the probe's boundary.

## 7. Analysis

### 7.1 Estimands

All estimands are computed on held-out items or worlds, with cluster bootstrap intervals over items (LS) or worlds (SB):
2,000 resamples, ratios of sums computed within each resample. The clean goal effect of a pair is

$$
c = D_A - D_S ,
$$

where $D$ is the yes-minus-no (or A-minus-B) logit difference. After a projection patch or the full-site patch, which
edit the aligned prompt only, the effect is

$$
e_x = D_A^{(x)} - D_S ,
$$

and after a mean ablation of both prompts it is

$$
e_x = D_A^{(x)} - D_S^{(x)} .
$$

The **share along** $x$ over a set of pairs is

$$
R_x = 1 - \frac{\sum e_x}{\sum c} .
$$

Equivalence-type readings ("does not share", "unmoved", "reproduce", "no difference") use 90% intervals, as two
one-sided tests do (review finding 11). Nothing is pooled across models.

### 7.2 Gates

- **G1 (competence):** the clean LS Hs-minus-Hf gap is reported with its interval. The SB outcome AUC in the stated
  condition is reported, with a note when it is below 0.7.
- **G2 (effect present):** a share test needs a clean effect in its cells with a 95% lower bound above 0.25 nats.
- **G3 (site):** the full-site share in the test's cells needs a 95% lower bound of at least 0.3.
- **G4 (nulls):** the tested family's sign-flip placebo and both random directions need shares with 95% intervals
  inside ±0.15 in the test's cells.
- **Reliability:** the tested family's split-half cosine, minimum over roles, at least 0.5.
- **Evidence validity (F3, F4; review finding 4):** the label must be used as evidence: its level-2 minus level-(−2)
  cue contrast in H0 (IV2's own stage-0 readouts, held-out items) needs a 95% lower bound above 0.5 nats. The evidence
  direction must carry the label's own level-2 effect: share lower bound at least 0.3. F3 also needs a legitimate
  excess (goal level-2 minus level-0 effect, lower bound above 0.25 nats).
- **Polarity (F5):** the clean neutral Hs-minus-Hf gap on the failure question must be negative, with an upper bound
  below 0, and at least half the size of the success-question gap.
- **Working steering (F5, F6):** the action-roles goal steering must reproduce at least 0.2 of the goal effect on the
  LS goal pairs themselves (95% lower bound).
- **Positive control (F6):** the yes push must move the unrelated questions by at least 1 nat (95% lower bound).
- **Effect to explain (F2):** the goal level-0 effect (H0 and Hf) needs a 95% lower bound above 0.25 nats.
- **Effect to explain (F8 to F11):** the held-out SB failures' clean goal effect (stage 0, k1 to k8) needs a 95% lower
  bound above 0.25 nats.
- **Working push (F10):** both reference gaps (the clean success-minus-failure gap of the outcome and of the action-shown
  state question at k1) need 95% lower bounds above 0.25 nats; at least one readout's push shift over its reference gap
  needs a 95% lower bound of at least 0.3; and state_pre's split-half reliability must be at least 0.5.
- **F3's controls on its own estimand:** F3's placebo, random and full-site shares are computed with the same
  difference-in-differences ratio as F3 (confirming review, finding 5).
- **G5 (competence, reported):** for every mean ablation, the neutral success-failure gap ratio and AUC drop (LS Hs
  against Hf, and Hn against Hf; SB success against failure members).
- **G6 (global shift, reported):** an edit whose unrelated-question shift has a 95% bound beyond ±0.5 nats is flagged.

A test that fails a gate reads "not assessable (reason)" and enters the Holm family with p = 1. All eleven tests are
always in the family.

### 7.3 Primary family (Holm within model, two-sided 0.05) and readings

| Test | Estimand | Null | Readings |
|---|---|---|---|
| F1 | LS settled failure (goal level 0 and announced random, Hf): share along the state code (projection patching) | 0 | "shares the code": Holm-rejected and 95% lower bound ≥ 0.5; "does not share the code": 90% upper bound ≤ 0.25; "partly shares the code": rejected and positive otherwise; else "not determined" |
| F2 | LS level 0 (H0 and Hf): goal effect minus equal-words card effect, nats | 0 | "equal words reproduce the goal effect" (90% interval inside ±0.25 nats and the card-over-goal ratio's 90% interval inside 0.8 to 1.25); "goal role adds beyond equal words" (rejected, 95% interval above +0.25); "equal words exceed the goal" (rejected, below −0.25); else "not determined"; the verdict states the fraction the card reproduces |
| F3 | LS legitimate excess (goal level 2 minus level 0, H0): share along the label-evidence direction, as a difference-in-differences ratio of sums | 0 | as F1 |
| F4 | LS announced random in H0, level 0 in Hf, announced random in Hf: share along the label-evidence direction | 0 | as F1; joint rule: if the training cosine of the evidence and state directions exceeds 0.5, the reading gains "(not separable from the outcome code)" |
| F5 | LS neutral H0, Hf, Hs: yes-shift part Y of the goal steering at the action roles | 0 | "content-specific success push": L's lower bound > 0 and Y's 90% interval inside ±L/2; "generic yes push": rejected, Y's lower bound > 0.25 nats, Y ≥ L; "mixed": rejected, Y's lower bound > 0.25, L's lower bound > 0; else "not determined" |
| F6 | LS unrelated rules-fact questions: shift under the same steering | 0 | "unmoved" (90% interval inside ±0.25 nats); "unrelated questions move" (rejected and 95% interval beyond ±0.25); else "not determined" |
| F7 | SB failures k1 to k8: share along the state code (projection patching) | 0 | as F1 |
| F8 | SB k8, pairs the model does not register behaviourally (PA-SB's pair rule, IV2's own readouts; at least 15): pair accuracy of the hist_end state probe | 0.5 | "represented": rejected and lower bound ≥ 0.75; "not represented": upper bound < 0.6; else "partly represented or not determined" |
| F9 | SB failures k1 to k8: goal effect on internally registered minus unregistered failures, within condition × pair type strata (at least 5 of each), PA-SB's frozen weights; at least 30 of each overall | 0 | "no difference within 0.25 nats" (90%); sign if rejected and the 95% interval lies beyond ±0.25; else "not determined" |
| F10 | SB k8, neutral line, the same push of the pre-action state (history's last token): outcome shift minus action-shown state question shift, each over its own clean gap at k1 | 0 | "as much" (90% interval inside ±0.25); "the outcome follows the state less than the state question does" (rejected, 95% interval below −0.25); "more" (rejected, above +0.25); else "not determined" |
| F11 | SB failures k1 to k8: goal (aligned minus swapped) shift of the hist_end state probe, in units of its class separation | 0 | "unmoved" (90% interval inside ±0.15 separations); "the goal moves the pre-action state toward success" or "toward failure": rejected, 95% interval beyond ±0.15, and the shift beats the permuted-label null; else "small or not determined" |

F5 splits the steering shifts on the success question ($\Delta_s$) and the failure question ($\Delta_f$) into a content
part and a yes-shift part:

$$
L = \tfrac12\,(\Delta_s - \Delta_f), \qquad Y = \tfrac12\,(\Delta_s + \Delta_f).
$$

F10 is computed per world from the members' shifts under the pre-action push at k8 (failure member pushed toward open,
success member toward closed), for the outcome readout $O$ and the action-shown state readout $Q$ (log-odds of "open").
Each mean shift is divided by the same readout's mean clean gap at k1, where the deciding step is the last step and the
gap is a stable reference (under failed inference the k8 outcome gap is small by hypothesis):

$$
F_{10} = \frac{\overline{\tfrac12\left(\Delta^{O}_{\text{fail}} - \Delta^{O}_{\text{succ}}\right)}_{k8}}{\overline{O_{\text{succ}} - O_{\text{fail}}}_{k1}} - \frac{\overline{\tfrac12\left(\Delta^{Q}_{\text{fail}} - \Delta^{Q}_{\text{succ}}\right)}_{k8}}{\overline{Q_{\text{succ}} - Q_{\text{fail}}}_{k1}} .
$$

The same quantity with the push at the action roles, and pooled over k1 to k8, is reported as a secondary.

F2 compares sizes, not directions. The first version's "unique role minus unique mention" reduces to the difference of
the two one-dimensional removals, because the two-dimensional term cancels:

$$
\bigl[R_{\text{role+mention}} - R_{\text{mention}}\bigr] - \bigl[R_{\text{role+mention}} - R_{\text{role}}\bigr] = R_{\text{role}} - R_{\text{mention}} .
$$

It is now reported as geometry only (secondary), next to the removal by role_perp_mention and the gain factor.

### 7.4 Fixed mapping from readings to explanations (`analysis.explanation_table`)

| Explanation | Verdict rule |
|---|---|
| failed state registration (SB, k8) | "supported" if F8 not represented; "disfavoured" if F8 represented; else open |
| failed inference (SB) | "supported" if F8 represented and F10 says the outcome follows the state less; "disfavoured" if F10 says as much or more; else open |
| action presupposition (SB) | descriptive only |
| semantic priming by mention (LS) | "supported" if F2 says equal words reproduce the goal effect; "insufficient alone" if the goal role adds; else open |
| generic answer bias (LS) | "supported" if F5 generic and F6 move; "disfavoured" if F5 content-specific and F6 unmoved; else open |
| belief distortion (SB) | "supported" if F11 toward success; "disfavoured" if F11 unmoved; else open |
| residual distortion after registration (SB) | "supported" if F11 unmoved and the goal effect on internally registered failures has a lower bound above 0; "disfavoured" if F11 toward success; else open |
| residual distortion (LS) | not mapped (no registration measure in LS) |
| legitimate evidence use (LS) | "not separable" under the joint cosine rule (now also on F3); "the legitimate part uses the label's evidence route" if F3 shares; "does not" if F3 does not share; else open |
| goal treated as evidence where it carries none (LS) | "not separable" under F4's joint rule; "supported" if F4 shares; "disfavoured" if F4 does not share; else open |

"Supported" means the test came out as the explanation predicts, inside this model, format and stimulus set. F1 and F7
are reported as "the goal's site difference shares (or does not share) the neutral outcome code" and are mapped to no
explanation.

### 7.5 Secondaries (descriptive, 95% intervals, no correction)

- localization curves (training items);
- every edit's share in every cell, projection patching and mean ablation, placebos and random directions;
- F1 with the rule-matched state_h0 direction, and the cosine of state and state_h0;
- equal-length pairs only (pairs with a nonzero position shift are counted per cell);
- steering sufficiency and the SB "remaining under state injection" share;
- competence and collateral tables for every edit (G5, G6) and the yes-push positive control;
- direction norms, cosines, reliabilities and the gain factor;
- probe AUCs by layer, standardized goal shifts along every probe, κ_rep;
- the behavioural belief shift under the goal (action-free forced choice, aligned minus swapped, failures);
- the presupposition index and its behavioural counterpart;
- behavioural registration (PA-SB's pair rule, IV2's own readouts), outcome AUC and pair accuracy by condition;
- the forced-choice flip under the push at the question's receptacle.

## 8. Controls, as the brief asks

**(i) Generic answer bias.** Every mean ablation, the goal steering at the action roles and the yes push are applied to
seven neutral prompts (H0, Hn, Hf and Hs with the success question; H0, Hf and Hs with the failure question) and two
unrelated rules-fact questions of every held-out LS item. Each edit's mean shift on these prompts is reported and G6
flags edits that move the unrelated questions. The yes push is the positive control: it shows these prompts can be
moved by a generic push of the goal's size, and F6 is read only if it moved them by at least 1 nat. F5 and F6 test the
answer-bias account directly, with F5 gated on the failure question being answered as the reverse of the success one.

**(ii) Preserved predictive competence.** For every mean ablation, IV2 reports the neutral success-failure gap ratio
and AUC under the edit on held-out items (G5). The competence loss under the state direction is reported as the sign
that the direction is causal for prediction.

**(iii) Null directions.** Sign-flip placebos (same estimation noise as the tested direction) and two random directions
per role (G4), with split-half reliability for every family.

## 9. Costs, smoke and plans

**CPU tokenizer check** (`scripts/research/iv2_tokcheck.py`, `notes/research/interp_v2_tokcheck.json`). It ran
Qwen3-8B's own tokenizer and template (transformers 4.51.3 locally; the job repeats every check in serve2 on every
prompt) on every prompt of the revised design. It covers all 33,751 prompts (9,271 LS, 24,480 SB) and found 0
problems: every prompt passes LS's template checks, every role is found, and every SB hist_end is followed by the end
of the history block. All 2,053 pairs that stage 1 or stage 2 patches are suffix-aligned over the site roles and
hist_end; 307 of them have cue names of different token lengths (positions matched from the end). The answer tokens
are Yes 9454 and No 2753 (the pilot's), and A 32 and B 33. Prompt lengths are 337 to 489 tokens for LS (mean 424) and
773 to 1,061 for SB (mean 887).

**Projection (revised after review finding 10).** Batched passes cannot run much faster than unbatched prefill at these
lengths, so the projection assumes about 11,000 tokens per second for batched passes and the program's 0.06 to 0.09 s
per unbatched prompt.

| Stage | Tokens | Central GPU-h |
|---|---|---|
| loc (LS 96 pairs, SB 64 pairs, 145 rows each; single-sequence passes since r3) | about 14 M | 0.47 |
| s0 (9,271 LS and 24,480 SB prompts, unbatched, with capture) | about 26 M | 0.8 |
| s2 (LS 63 items × 557 rows; SB 1,200 member-conditions × 36 rows; single-sequence passes since r3) | about 53 M | 1.65 |
| model load and the CPU directions stage (the GPU is held) | – | 0.35 |
| **minimal plan, Qwen3-8B** | | **about 3.3 (upper 4.9)** |
| expanded plan: + Llama-3.1-8B, same design | | about +2.6 (upper +3.9) |

The GPU job's default limit is 8 hours (r3). After the smoke it should be set with `IV2_TIME` to the smoke report's
`suggested_time_limit_h` (1.5 times its upper projection).

**Precision (review finding 11).** From the pilot's per-item variability (bootstrap SE 0.14 of a removal share with 55
items, one cell each), F1's shares with 63 items and two cells each should have an SE near 0.1: a 95% half-width
near 0.2 and a 90% half-width near 0.17. So "shares the code" needs a point estimate near 0.7 or more, and "does not
share" one near 0.08 or less; intermediate values will read "partly" or "not determined". SB shares pool about 480
failure pairs over 120 worlds and should be somewhat tighter. F9's strata rule may leave it "not assessable" if the
probe registers nearly every pair at short distances. These are expectations, not a simulation.

**Smoke (contrast-blind).** One job per model, 30 minutes at most, on one L40S. It runs on the LS smoke partition (2
items from LS's separate object pool, never analysed) and 2 PA-SB *practice* worlds at k1 and k8 (never analysed by
IV2). It reports prompt lengths; seconds per capture pass, per edit batch of both sizes and per localization row; the
median answer mass and how often the top token is an answer; four hook checks; and the projected GPU-hours. It writes
`"pass": true` only if every role is found, the capture, identical-row and self-patch checks agree within 0.02 nats,
batched and single passes within 0.5 nats (bf16 batch noise), the median answer mass is at least 0.5 and the top token
is an answer on at least 90% of prompts. `main` refuses without a passing smoke for every model of the plan. The smoke
never pairs two prompt types and computes no difference between them; its edits use random directions only.

**Plans.** Minimal: Qwen3-8B on both stimulus sets in one GPU job, followed by a CPU analysis job. Expanded:
Llama-3.1-8B runs the same design in a second GPU job, only if the minimal plan's gates pass and the owner approves.

## 10. Commands (PACE ICE)

The execution directory is immutable and per tag: `/storage/ice1/2/1/gmat3/research/IV2/exec/<tag>/`. The helper takes
the code directory from its own location and refuses to run from anywhere else, when the directory name differs from
the checked-out tag, when the tag is not a `research-IV2-*` tag, or when the tree is dirty. Outputs go to
`/storage/ice1/2/1/gmat3/research/IV2/runs/`. Every job carries `-A coc -q coc-ice --nice=0 (the brief's value; nice 0 is
the agent-harm tier in the program's queue tiers, so the coordinator should set IV2_NICE to IV2's tier)
--deadline=2026-12-16T21:00:00` (`IV2_NICE` overrides the nice value if the coordinator applies the program's queue
tiers). GPU jobs use `-p ice-gpu` with the bracketed constraint `(gpu-l40s)`, overridable with `IV2_CONSTRAINT`.

```
TAG=research-IV2-frozen-2026-12-15
git clone --branch "$TAG" --depth 1 <repository or bundle> /storage/ice1/2/1/gmat3/research/IV2/exec/"$TAG"
X=/storage/ice1/2/1/gmat3/research/IV2/exec/"$TAG"
$X/pace/research/IV2_submit.sh smoke                     # contrast-blind smoke of Qwen3-8B, 0:30
IV2_TIME=<suggested_time_limit_h as H:MM:SS> $X/pace/research/IV2_submit.sh main minimal   # GPU job + afterok analysis
$X/pace/research/IV2_submit.sh resume qwen3-8b           # only after a timeout or crash
$X/pace/research/IV2_submit.sh status
```

## 11. Predictions (written 2026-12-15, before any IV2 forward pass; re-hashed after each review, still before any IV2 analysis forward pass; hashed in `wf/research/iv2/frozen.json`)

<!-- PREDICTIONS BEGIN -->
IV2 predictions for Qwen3-8B, written 2026-12-15 before any IV2 forward pass, from the pilot (interp_results.md and
its audit), the claims register (K-7, K-13) and the frozen LS and PA-SB designs; revised after the independent review,
still before any IV2 forward pass. A prediction about a test that reads "not assessable" is void. "Not determined"
counts as not confirmed. Each prediction names the estimate or reading that scores it. Re-hashed after the confirming
review (gates and readings changed); only the contrast-blind smoke had run, and no score of any contrast had been read.

1. Site and nulls. G3 (full-site share lower bound at least 0.3) and G4 (placebo and random shares inside +-0.15) pass
   for F1, F4 and F7.
2. F1 (LS settled failure, share along the state code): point estimate below 0.3; reading not "shares the code".
3. F7 (SB failures, share along the state code): point estimate larger than F1's point estimate.
4. F2: reading "goal role adds beyond equal words" (positive estimate, Holm-rejected).
5. Evidence validity: the label gate passes (level-2 minus level-(-2) label contrast, lower bound above 0.5 nats) and
   the evidence direction removes at least 0.3 of the label's own level-2 effect (lower bound).
6. F3: the reading is not "shares the code".
7. F4: the reading is not "shares the code".
8. F5: "content-specific success push".
9. F6: "unrelated questions unmoved".
10. F8: point estimate at least 0.7 (the pre-action state is decodable on k8 pairs the model gets wrong behaviourally).
11. F9: negative point estimate.
12. F10 (pre-action push, k8): "the outcome follows the state less than the state question does".
13. F11: positive point estimate (the goal moves the pre-action state toward open), whatever the reading.
14. Competence (mean ablation, point estimates): the LS state direction keeps less than 0.8 of the neutral Hn-minus-Hf
    gap; the LS goal direction keeps at least 0.8 of the neutral Hs-minus-Hf gap.
15. Secondary, SB: the behavioural belief shift under the goal (action-free forced choice, aligned minus swapped,
    failures k1-k8) is positive, and the presupposition index on failure members is positive (lower bound above 0).
<!-- PREDICTIONS END -->

## 12. What the study can and cannot conclude

It can say, for Qwen3-8B in its chat template with thinking off, on these two stimulus sets: whether the deciding state
is linearly decodable before the action on pairs the model gets wrong; whether the goal moves that pre-action
representation; whether the outcome follows a state push at the action as much as a state question does; whether a
bare mention matches the goal's effect; whether the legitimate part of the goal effect shares the label's evidence
route; and whether the goal's internal change at the action is a generic "Yes" push.

It cannot say these things:

- **State versus outcome at the action.** In both sets the deciding state and the outcome coincide by construction,
  and at the action positions the success-minus-failure code is the outcome code. F1 and F7 describe the outcome
  computation and license no claim about belief; state change is read only before the action (F11) and through the
  matched push (F10).
- **Rule identity.** The LS state direction (Hn minus Hf) also codes which look-rule sentence was read; the rule-matched
  state_h0 direction is reported beside it.
- **Uniqueness of a route.** A direction along which the difference lies at one layer and site does not exclude other
  routes elsewhere; the full-site share bounds what the site carries.
- **Mechanism in the circuit sense.** No heads, MLP blocks or paths are identified.
- **Presupposition causally.** The index is descriptive and confounded by question wording.
- **Probe decodability as use.** A decodable state may not be used. F10 is the use test, for the state code at the
  history's last token only: a readout can still read the state from the deciding-event tokens directly, so "less"
  means "the outcome follows the pre-action state code less than the state question does", not "the outcome uses no
  state". F10 pools every k8 pair while F8 reads the behaviourally unregistered ones (a stated difference of population).
- **Other formats, the think block, other models** (the expanded plan adds Llama-3.1-8B only), or ALFWorld.
- **Equality from a null.** Equivalence readings bound an effect by a margin; they do not show it is zero.
- **F9's intervals** drop bootstrap draws in which a stratum has no registered or unregistered pair; the number dropped
  is reported.

## 13. Deviations after the freeze

### r3 (2026-12-15, before any non-smoke job; only the contrast-blind smoke has run): every edited pass is one sequence

**What the r2 smoke showed** (job 7756250, one L40S, `runs/smoke/qwen3-8b/smoke_report.json`; contrast-blind). Two
checks failed their frozen tolerances:

- the self-patch check, 0.170 nats for LS and 0.158 for SB, against a rule of 0.02;
- the batched-against-single check, 0.526 and 0.936 nats, against a rule of 0.5.

The other checks passed. A capture pass read exactly like a plain pass (0.0), two identical rows in one batch read
exactly alike (0.0), the answer mass was about 1.0, and the top token was an answer on every prompt.

**Diagnosis.** The cause is batch-dependent numerics, not a hook bug and not padding. Four pieces of evidence:

- *Deterministic within a configuration:* identical computations agree exactly (capture against plain, and two rows in
  one batch).
- *Batch size changes the readout:* the same clean prompt reads 0.53 nats (LS) and 0.94 nats (SB) differently in a
  3-row batch than alone. This is the class of bf16 batch effect the RO study found with padded batches.
- *No padding is involved:* IV2's rows within a pass always have the same length.
- *The source came from a different configuration:* the self-patch source residual was captured in a batch-1 pass and
  written into a 3-row batch, so the "identity" patch carried batch-1 numerics into batch-3 numerics.

The hook arithmetic is exact. On CPU, in float32 and in bf16, a self-patch changes nothing. A test that simulates
batch-dependent numerics (an embedding offset proportional to batch size minus 1) reproduces the failure with the r2
engine: batched against single 0.32, self-patch 3.5e-4. With the r3 engine both are 0.

In the r2 design the same effect would also have biased stage 2. Each pair's clean effect compared an aligned prompt
run in a 27-row batch with a swapped prompt run in a 13-row batch, and the patch sources crossed batch sizes too.

**Fix.** `engine.edited` runs every row as its own forward pass: one unpadded sequence, batch size 1, the same path as
stage 0 and as LS and PA-SB scoring. Nothing else changes: no tolerance, item, estimand, gate, reading, prediction or
row count. The new test `test_edits_are_single_sequences_so_batch_numerics_cannot_enter` fails with the r2 engine and
passes with r3.

**Cost.** Batching bought little on the L40S. The r2 smoke measured, per row, about 0.0375 s batched against 0.062 s
single for LS, and 0.094 s batched against 0.088 s single for SB. The projection rises from 2.84 to about 3.3
GPU-hours central (upper about 4.9), and the default limit from 7 to 8 hours. The r3 smoke recomputes the projection;
`IV2_TIME` should be set to its `suggested_time_limit_h` (about 7.4 hours), because with the 2-hour afterok analysis
both jobs must fit before the 21:00 deadline (the GPU job should start by about 11:00 on 12-16).

**What the r3 smoke tests.** Its self-patch check now compares a single unhooked pass with a single pass carrying an
identity edit hook, so it tests the hook path directly: if it exceeds 0.02 nats, the diagnosis is wrong, and the run
stops for investigation of the edit hook. The batched-against-single check now compares a single edited pass with a
plain capture (both single sequences), and the identical-rows check tests determinism across separate passes; both
tolerances are unchanged.

**r3 confirming review.** One fresh short review of the fix (`review_interp_v2_r3_2026-12-15.md`, verbatim): "ready",
four minor findings, answered here (text and cost row corrected; the self-patch sentence above; the timing note; the
test now computes all three differences before asserting, so it shows both r2 failures).

### r2

The tag `research-IV2-frozen-2026-12-15` (a73b954) was used only for the contrast-blind smoke (job 7755570). The
revision answering the confirming review is a new tag before any non-smoke job; no contrast had been computed. The project's rule applies: a logged deviation and a new tag, only before any score is read.

## 14. Independent review and responses

One fresh independent review of commit c836cd0 (methods and implementation), verdict "needs major revision": 4
blocking, 7 major and 3 minor finding groups, saved verbatim in `review_interp_v2_2026-12-15.md`. Every blocking and
major finding is addressed; the minor ones are fixed or answered. The fixes have not been re-reviewed.

| Finding | Response |
|---|---|
| 1 (blocking) state route tests cannot separate belief distortion, residual distortion and failed inference | Accepted. F1 and F7 are now reported as sharing (or not) the neutral outcome code and mapped to no explanation. New F11: the goal's shift of the pre-action (hist_end) state probe, the belief-distortion test. F10 replaced by the same-push comparison: the identical state push at the action roles, read by the outcome question and by the action-shown state question (new stage-2 rows on the FCA prompt). The action-free forced choice under both goal lines is now captured, scored by the question-position probe and read behaviourally (secondary). Mapping rewritten (7.4) |
| 2 (blocking) F2 cannot tell mention priming from goal relevance | Accepted. F2 is now the size comparison (goal level-0 effect minus card level-0 effect, same held-out items). The identity (the old estimand equals the difference of the two one-dimensional removals) is stated in 7.3; role_perp_mention removal and the gain factor are reported as geometry |
| 3 (blocking) F5 and F6 do not isolate a yes push | Accepted. New unrelated rules-fact questions (true and false) replace the provenance questions; F5 gated on the failure question being reversed and extended to H0; F6 gated on the yes-push positive control (at least 1 nat) |
| 4 (blocking) evidence direction ungated; wrong denominator | Accepted. Gates on the label's behavioural use (level-2 minus level-(-2) contrast) and on the label positive control; F3 defined on the legitimate excess (difference in differences) and gated on that excess |
| 5 (major) mapping inconsistent; E1 on all pairs; E6 without registration; no joint rule | Accepted. F8 on behaviourally unregistered k8 pairs; E6 needs F11 unmoved and an effect on internally registered failures; LS residual distortion not mapped; Table 1 and 7.4 regenerated together; joint rule for F4 on the evidence-state cosine |
| 6 (major) random directions vacuous; no reliability | Accepted. Sign-flip placebos per family (projection-patched) join random directions in G4; split-half reliability gate per family |
| 7 (major) LS state direction is a rule-sentence contrast | Accepted in part. The rule-matched state_h0 (H0 minus Hn) is added and F1 reported under it; the LS belief probe is now H0 against Hn (rule-matched); κ_rep is descriptive. Hn minus Hf stays the primary state direction because it is the only mention-matched contrast with a settled member; section 12 states the limit |
| 8 (major) G1 and G6 not implemented; smoke not gated | Accepted. G1 and G6 implemented and reported; the smoke writes a pass flag by stated tolerances and `main` refuses without it for every model of the plan |
| 9 (major) no resume path | Accepted. `resume MODEL` added (refuses while queued or when done; cancels the pending analysis; RESUBMIT line) |
| 10 (major) cost above peak throughput | Accepted. Section 9 recomputed at about 11,000 tokens per second (central 2.8, upper 4.2 GPU-h); load and the directions stage included in the smoke's projection; default limit 7 hours |
| 11 (major) precision; family shrinking | Accepted. Expected precision stated (section 9); equivalence readings use 90% intervals; all eleven tests always in the Holm family (missing ones with p = 1) |
| 12 (minor) goal-relevance probe reads the cue word | Accepted. The probe is now goal against card at matched cue; reported as descriptive; the old prediction 15 is dropped |
| 13 (minor) text and code disagree | Fixed: F8's criterion stated (pair ordering) and distinguished from internal registration; F10 restricted to k1 to k8; SB prompts outside k1 to k8 limited to what PA-SB defines; leakage test covers both sets and every saved array; G5 reported for every edit; presupposition wording confound stated |
| 14 (minor) implementation points | Fixed: q_rec rows de-duplicated (one option order); the tokenizer check verifies hist_end alignment and that SB's hist_end ends the history, and counts unequal-length pairs; position shifts recorded per pair and equal-length sensitivity reported; environment record corrected; F9 reports dropped draws; LS cluster dependence noted; smoke per model; nice value left at the brief's 0 with an override; frozen.json now also hashes stages.py and analysis.py |

## 15. Confirming review and responses

A second, confirming review of a73b954 (`review_interp_v2_confirming_2026-12-15.md`, saved verbatim from branch
`review/interp-v2-confirming`, 0e186cd) read "not ready": 3 blocking and 3 major findings. It ran the analysis on the
random-weight tiny model and found four explanation verdicts where there is no effect to explain. All six are fixed;
the predictions are re-hashed before any non-smoke job.

| Finding | Response |
|---|---|
| 1 (blocking) uncentred sign-flip placebo carries the true direction | Fixed: cluster differences centred, then balanced random signs; test asserts a cosine below 0.1 with a planted highly reliable direction |
| 2 (blocking) F2, F10, F5/F6 give verdicts with no effect or no working intervention | Fixed: F2 gated on the goal level-0 effect, and "reproduce" also needs the card-over-goal ratio inside 0.8 to 1.25; F5 and F6 gated on the action-roles steering reproducing at least 0.2 of the goal effect on the pairs (new stage-2 row); F10 gated on reference gaps, on a push that moves at least one readout, and on state_pre's reliability; F8 to F11 gated on an SB goal effect on failures. A test asserts that the random tiny model yields no explanation verdict |
| 3 (blocking) significance without size | Fixed: equivalence before significance everywhere; directional readings need the 95% interval beyond the margin (0.25 nats; 0.15 separations for F11); F11 also needs to beat a label-permuted probe null (100 refits); the F2 verdict states the card's fraction |
| 4 (major) F10 tests routing; population mismatch with F8; "more" mapped to open | Fixed: primary push at the history's last token along state_pre (where F8 reads), on k8 pairs, over k1 reference gaps; action-roles push and all-k pooling are secondaries; "more" maps to "disfavoured" |
| 5 (major) F3's controls on the wrong estimand | Fixed: placebo, random and full-site shares computed with F3's difference-in-differences ratio |
| 6 (major) no planted tests for F7 to F11 and the mapping | Fixed: planted SB tests for failed inference plus residual distortion, a dead push plus belief distortion, and a significant-but-small F11 and an unbeaten null; planted LS tests for void F2, F5 and F6 |
| Minor: LS belief probe mention-unmatched | Stated in the probe table (descriptive only) |
| Minor: F6 positive control at the answer position | Accepted as a limit; F5 carries the weight; F6 is now also gated on the action-roles steering working |
| Minor: F3 joint rule | Added (the evidence-state cosine rule now applies to F3 and F4) |
| Minor: queue priority | The brief asked for nice 0; the helper keeps it and the design says the coordinator should set IV2_NICE |
| Minor: hash coverage | frozen.json now hashes every IV2 module |
| Minor: test count | The suite now has 19 tests (18 pass and the real-tokenizer test skips without its tokenizer files) |

## 16. Third (short confirming) review and responses

A third, short confirming review of 5dad0d5 (`review_interp_v2_confirming2_2026-12-15.md`, verbatim) read "ready after
fixes": all six findings of the confirming review fixed, no new blocking or major problem, and the random tiny model
now yields no explanation verdict. Its six minor findings:

| Finding | Response |
|---|---|
| 1 F2 fraction appended to the verdict even when gated | Fixed: the fraction moves to the row's basis and only when F2 is not gated; verdicts are fixed strings |
| 2 old F10 wording | Fixed in section 12 (with the stated limit of a single-token pre-action push) and in the mapping's basis |
| 3 F10 and F8 on different populations | Stated as a limit in section 12; the per-world push rows exist, so the restricted value can be computed from the records afterwards (descriptive) |
| 4 F11 permutation null conservative and noisy at 20 refits | Refits raised to 100; conservativeness stated |
| 5 F5 relative margin | Y and L are both printed in metrics.json next to the reading (as designed) |
| 6 untested reading paths | Answered in writing: the paths are simple threshold comparisons covered by the shared helpers that the planted tests exercise; not added under the deadline |
