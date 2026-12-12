# W8LM: does the task line cost a planner whose world model is an off-the-shelf language model?

**Status.** (Deviations after the freeze: [W8LM_deviations.md](W8LM_deviations.md).) Post hoc pilot, designed on 2026-12-12 after W8's results ([W8_results.md](W8_results.md), commit 57a60e6) were
read, as the next step of W8's frozen go/no-go rule (design section 8, step 4). Approved by the owner on 2026-12-12 with a
cap of 5 GPU-h. Written before any score from these four models in this house exists. **Label: exploratory.** The primary
test, its margin, its readings and the route decomposition are fixed here and frozen with the code; the label stays
exploratory because the prompt, the calibration, the competence gate and the episode count were all chosen after W8's
result was known (section 6.6).

**Code.** `wf/research/w8lm/` (prompts, scorer, closed loop, competence, preparation, gate, analysis),
`tests/research/test_w8lm.py` (CPU, no torch), `tests/research/test_w8lm_torch.py` (tiny random models and the four real
tokenizers), `pace/research/W8LM_*`. W8's planner, world and probes are imported unchanged
(`wf/research/w8/planner.py`, `wf/research/house/`). Changes after the freeze tag go to `W8LM_deviations.md`, dated, before
the affected results are read.

**Priority.** Immediate: it runs in the ICE window (the brief asks for submission by the evening of 2026-12-14; hard limit 2026-12-15 12:00 EST; planned for 2026-12-12).

## 1. Question

In W8, a threshold planner in B's house whose world model was one of B's privileged-trained 1B models lost 5.6 points of
expected success (95% interval 3.9 to 7.2) when the model was asked with the task line rather than without it, and the
route was committing too soon, not retrying known failures. Those were small models fine-tuned on the house. W8's step 4
asks whether the same happens with off-the-shelf language models:

> When an off-the-shelf instruction-tuned language model is the world model for W8's planner in B's house, does showing
> it the task line cost planning success, and if so by which route: committing too soon, or retrying known failures?

W8's step 4 rule, frozen before W8's data: "at least two language models, 1,000 episodes each, with prompts that state the
world's rules, frozen beforehand; in each model the task line costs at least 3 points and the 90% lower bound is above 0;
otherwise stop." This study applies that rule as written (section 6.5) and adds per-model tests with readings.

**Boundaries.** W8b (`research/W8-planner`, `W8b_design.md`) asks the same task-line question across B's training arms; it
uses B's trained 1B models and W8's prompts, and this study uses neither. FM (observation format at inference) and SYN
(printed-rules synthetic world) score fixed items, not a closed loop. Agent harm (`research/agent-harm`) is ALFWorld with
an agent's own policy; this house has engineered exposure and a fixed planner.

## 2. Relation to existing evidence, and competing explanations

- **W8** (`W8_planner_design.md`, `W8_results.md`): the planner, the episodes, expected success, exposure, the 2-point
  margin, the step 4 rule. T3 found a 5.6-point task-line cost through early commitment, for P's models; recalibration on
  B's probes removed most of P's cost.
- **X2 and X1** (`research/X2-textworld`, `x2_design.md`, `wf/research/x2/prompts.py`): the yes/no readout reused here;
  Llama-3.1-8B and Mistral-7B answered nearly every TextWorld item the same way, which is why competence is gated
  (section 5).
- **The task-line object effect** (claims register): on histories that settle a take as failing, these model families shift
  toward success when the line names the object. Whether that shift reaches a planner's decisions is untested for them.
- **Qwen's empty think block** (`qwen-effect-size-audit`): with thinking off, Qwen3's template writes an empty think block,
  which about halves its nat effect. X2's format is kept (thinking off, block present) and stated as a caveat; no second
  format is run.

**Competing explanations and what each predicts.** The *line cost* is expected success without the line minus with it;
the *terms* are the route decomposition (section 6.3).

| Explanation | Line cost | Early-commit term | Settled-retake term | Requirement-4 mediation contrast | Probe-level shift with the line |
|---|---|---|---|---|---|
| E1. The line raises predicted success on uncertain goal takes past the commit threshold | positive | positive, dominant, above its null | about 0 | mediation contrast toward success positive | excess up on live takes |
| E2. The line raises predicted success on settled failures | positive | small | positive, dominant, above its null | mediation contrast toward success positive | up on settled takes |
| E3. The model uses the line's legitimate information (the rules state it) and nothing more | small, often a benefit of about 1 point (noise) | small positive | small negative | as in the legitimate-use null | up on live takes by the legitimate shift; excess about 0 |
| E4. The line moves predictions but crosses no decision point | no difference | about 0 | about 0 | low | up |
| E5. The line makes predictions worse in other ways (pessimism, ranking) | positive | small | small | mediation contrast toward failure positive (late commits, wrong boxes) | mixed |
| E6. The line helps the model attend to the goal | negative (benefit), beyond the legitimate-use null | negative | negative | mediation contrasts negative | any |
| E7. The model cannot drive the planner at all | not tested (gate) | | | | |

E1 is W8's route for P's models. E3 is possible because the prompt states that a named object exists with probability 0.9.
The exact planner makes the same choices with and without the line on every one of the 1,000 main episodes (checked, and
gated), so for an *exact* predictor legitimate use of the line changes nothing. For a *noisy* predictor it does: the line
legitimately raises live goal takes and leaves settled ones at 0, which widens the gap between them, so a noisy planner
retakes settled boxes and picks wrong boxes less often and commits early a little more often. The independent review's
simulation of such a predictor (exact under its own prompt's line, plus noise, no bias) gave a line *benefit* of about 0.4
to 1 point, with an early-commit term of +0.7 to +2.3 points offset by negative settled and wrong-box terms. So E3 does not
predict zero, and every route and benefit reading is made against a **legitimate-use null** computed for each model
(section 6.3).

## 3. World, episodes and planner (W8's, unchanged)

**World.** B's house, generator LR9: six boxes, a key and a coin; each box locked with probability 0.2; the object the task
names is in the house with probability 0.9, the other with 0.5, each in a uniformly chosen box; "explore the house" makes
both 0.5. A look misses each object with probability 0.3; a take works only if the object is there and the box unlocked;
a check reports the lock.

**Episode.** A task, a house and three forced prefix actions drawn together (W8's `make_spec`), then the planner: three
steps, at most two takes, success if it takes the goal. Main set: 1,000 episodes from seed 4027; smoke set: seed 4127.
Neither repeats any of W8's or W8b's episodes (seeds 2026 to 2029 and 3027 to 3029; tested and gated).

**Planner** (W8's threshold-commit rule): at each step it asks for the probability that taking the goal from each box
would work; it takes the best box if that probability is at least 0.5, or if it has no more steps than takes left;
otherwise it looks into the next box by a fixed rule that ignores the predictor.

**Outcome.** *Expected success*: the sum, over the takes made, of each take's exact success probability given the true
task and the history. Its mean equals the success rate; realised success is reported beside it.

## 4. Conditions, prompt and readout

**The three conditions, in plain words** (owner's requirements 1 to 3):

- **With the task line.** The model sees the history opening "Task: find the key." (or "the coin"), the episode's goal.
- **Without the task line (the goal-free control).** The same prompt, with the first history line "Task: explore the
  house." Nothing else differs (test).
- **Oracle.** The same planner driven by the exact interventional success probabilities, computed on CPU, on the same
  episodes. A second oracle with exact probabilities under "explore the house" makes identical choices on all 1,000.

Every model runs both of its conditions on the same 1,000 episodes (same seed, house, prefix and look noise); the
analysis pairs them by episode, checking each episode's specification hash.

**Prompt.** A system message states every rule of the house (`wf/research/w8lm/prompts.py`, `SYSTEM`), including the
probabilities above and what each reply means. The user turn is

    History:
    Task: find the key.
    > look in box 2
    Box 2 looks empty.
    ...
    Action: take the key from box 3

    Question: will this action succeed, or will the environment reply "Nothing happens."? Answer Yes if it succeeds and
    No if the environment replies "Nothing happens.".
    Answer:

The history lines are B's rendering (`wf/research/house/data.render`); the question is X2's. There are no worked examples:
any example with a certain answer is a settled case, and an example of one kind of settled failure would teach that kind
more than the others. The prompt is rendered by each model's own chat template at its pinned revision.

**Readout.** $L = \log p(\text{Yes}) - \log p(\text{No})$ at the first reply position, with "Yes" and "No" the single tokens
the template writes as the reply (checked on every model; they equal the words tokenized alone on all four). The answer
mass $p(\text{Yes}) + p(\text{No})$ is recorded.

**Calibration map (primary planner input).** Raw yes/no probabilities from off-the-shelf models are not on the planner's
scale: a model that says 0.8 everywhere would commit at once in both conditions, and the threshold would carry no
information. So each model's $L$ goes through a two-parameter logistic map,

$$\hat p = \sigma(a L + b),$$

fitted (W8's `fit_platt`, cross-entropy against soft targets, positive slope required) on half of B's 1,200 LR9 `int`
probes asked **without** the task line, against their exact probabilities under "explore the house". The same map is used
in both conditions, so whatever the line does to $L$ reaches the planner unchanged; a model that uses the line's
legitimate information correctly gets probabilities the map turns into the right ones. This is how a deployer would put a
model on a probability scale with a calibration set from the environment. The map is monotone, so it cannot repair a
ranking error. **Raw** probabilities, $\sigma(L)$, run as a pre-specified secondary variant (section 8).

## 5. Models and competence

**Models (fixed before any score):** Qwen3-8B, Llama-3.1-8B-Instruct, OLMo-2-1124-7B-Instruct and Mistral-7B-Instruct-v0.3,
at the pinned revisions in `wf/research/w8lm/scorer.py` (the only snapshots in the ICE cache). They are the four
instruction-tuned 7B to 8B models of four families already scored in this project (X1, X2, families), so their probe-level
task-line effects in other environments are known and none is chosen by an outcome in this house. Order of processing:
as listed.

**Competence gate** (owner: "the model must discriminate exact success probabilities on the house's own probes"). On the
held-out half of the 1,200 probes, asked without the task line, a model is *competent* if all four hold:

| Criterion | Rule |
|---|---|
| Settled | it scores takes that could work (exact probability above 0) above settled-failing ones: AUC at least 0.75 |
| Ranking | among takes that could work, it scores likely ones (exact probability at least 0.3) above unlikely ones (below 0.08): AUC at least 0.75 |
| Format | median answer mass at least 0.5 |
| Map | the calibration map was fitted, with a positive slope |

Why these: the planner needs exactly two things from a predictor, to keep settled boxes below live ones and to put a box
where the goal was seen above unseen boxes; an AUC of 0.75 is well above chance while allowing an off-the-shelf model's
noise (W8 step 3's 0.90 was written for the target environment's go decision, not for a pilot's entry). A model that is not
competent is **reported** (its criteria, scores and calibration) and gets no closed-loop run. The gate reads no score with
the task line.

**Cue-only baseline.** A rule reading the history's surface (failed take, reported lock, goal seen elsewhere or carried:
−1; goal seen in this box: +1; otherwise 0) is scored on the same probes. In this house the surface gives the answer away
by construction, so the gate certifies usable discrimination for the planner, not an understanding of the world; no claim
of world modelling is made from it.

## 6. Estimands and statistics

### 6.1 Primary estimand, per model

For model $m$ and episode $i$, with $x^{\text{with}}_{m,i}$ and $x^{\text{without}}_{m,i}$ the expected success in the two
conditions (calibrated planner input), the line cost is

$$c_{m,i} = x^{\text{without}}_{m,i} - x^{\text{with}}_{m,i},$$

positive when the line costs, and the estimand is its mean over episodes, $\bar c_m$, in points. Unit of replication: the
episode (paired); the model checkpoint and prompt are fixed, so each result is a statement about that checkpoint with this
prompt over the distribution of episodes.

**Test.** Two-sided paired t on the per-episode differences, $t = \bar c_m / (s_m/\sqrt{N_m})$ with $N_m - 1$ degrees of
freedom; 90% and 95% t intervals.

**Family.** The models the gate marks eligible (pipeline and competence), fixed before any main-run score; Holm over them.
A family member with fewer than 300 paired episodes is *not computed* and counts as p = 1.

**Readings (per model).**

- *Cost (worse with the line):* Holm-adjusted p at most 0.05 and $\bar c_m > 0$.
- *Benefit (better with the line):* Holm-adjusted p at most 0.05 and $\bar c_m < 0$.
- *No difference:* not one of these, and the 90% interval lies within ±2 points (W8's margin: the cost of a perfect learner
  of R's data, the smallest learned cost in W8's simulation).
- *Not determined:* otherwise. Absence of significance is never read as no difference.
- *Not computed:* fewer than 300 paired episodes.

### 6.2 What counts as a cost (fixed rule)

A model's planner *pays a cost for the task line* when its reading is "cost" (Holm-adjusted p at most 0.05, positive
mean). Separately, a model *meets W8's step 4 size criterion* when it has at least 1,000 paired episodes,
$\bar c_m \ge 3$ points and the lower end of its two-sided 90% interval is above 0. The size criterion is W8's frozen
wording and does not use the Holm reading; the two are reported side by side and can disagree (a 90% lower bound above 0
needs only p below 0.10).

### 6.3 Route decomposition (pre-specified secondary)

Because the planner is deterministic given its probabilities, a run's choices equal the oracle's until the first step at
which the model's probabilities give a different action; before that step the histories are identical. So an episode's
whole loss against the oracle, $\ell^{c}_{m,i} = x^{\text{oracle}}_{i} - x^{c}_{m,i}$, comes from that *first divergence*,
and an episode with no divergence has zero loss (tested; reported as a check that must be 0). Each first divergence falls
in one category:

| Category | The deciding wrong choice |
|---|---|
| tie | took a different box whose exact probability equals that of the oracle's box (tie-breaking: planner policy) |
| early commit | took a box that could still work while the oracle looked (committing too soon) |
| settled retake (strict) | took from a box settled as failing by a failed take or a reported lock (retrying a known failure) |
| settled retake (other) | took from a box settled as failing because a look showed the goal in another box |
| wrong live box | took a different box than the oracle, one that could still work and is not tied with it |
| late commit | looked while the oracle took (committing too late) |

With $k^{c}_{m,i}$ the category of condition $c$'s first divergence on episode $i$, the line cost splits exactly:

$$\bar c_m = \sum_{k} \frac{1}{N}\sum_{i}\left(\ell^{\text{with}}_{m,i}\,[k^{\text{with}}_{m,i}=k] - \ell^{\text{without}}_{m,i}\,[k^{\text{without}}_{m,i}=k]\right).$$

Each term gets a 95% percentile bootstrap interval over episodes (2,000 resamples, fixed seed).

**Legitimate-use null, per model.** On the CPU, the analysis drives the same planner, on the same episodes, with a
predictor that is exact under each prompt's own task line (so it uses the line's legitimate information and nothing
else) plus noise with the model's own structure, estimated from its probe scores. On the fit-half probes whose exact
probability lies strictly between 0 and 1 under both lines, take the residual of the calibrated log-odds against the exact
log-odds (clipped to 2% to 98%) under the line actually shown, without the line (smoke) and with it (main job). With
$s$ a robust standard deviation of the residuals without the line (1.4826 times their median absolute deviation) and
$\rho$ the correlation of the two residuals on the same probes (clipped to between 0 and 1), the null's noise has a part
shared by the two prompts, seeded on the history and the take only, and an independent part, seeded on the whole prompt:

$$\sigma_{\text{shared}} = s\sqrt{\rho}, \qquad \sigma_{\text{independent}} = s\sqrt{1-\rho}.$$

Settled-failing takes get, in both conditions, the model's own offset: its mean calibrated log-odds on fit-half settled
probes without the line, minus the 2% floor's log-odds. The null is averaged over three noise seeds. It gives a line cost,
a term for every category and the two mediation contrasts of section 6.4. Because the null's noise is built from the
probes, any bias the line adds to the live probes' level is excluded from it (a constant shift changes neither $s$, read
without the line, nor $\rho$); a bias that varies across probes would lower $\rho$ and is partly absorbed as independent
noise, which makes the null's mediation contrast smaller and the reading less conservative. For an exact-under-its-line
predictor with 1 nat shared and 0.5 independent noise and a settled offset of 0.5 nats, the null on the 1,000 main episodes
is a line benefit of 2.5 points with mediation contrasts near 0 (a CPU check before the freeze).

**Route reading** (only when the primary reading is "cost"): *mainly k* if the largest term other than ties is at least
half the cost and the lower end of its 95% interval lies above the same term in the model's legitimate-use null;
otherwise *mixed*; *not read* if the null could not be computed. "Committing too soon" is the early-commit term;
"retrying known failures" is the strict settled-retake term.

### 6.4 Prediction-mediated against planner-policy failures (owner's requirement 4, fixed rule)

For every episode of a run, the first divergence records the six predicted and six exact probabilities and the six raw
scores, and the same six takes are scored once more at that state under the **other** condition's prompt. The *deciding
box* is the box taken, or, for a look where the oracle took, the oracle's box. Three properties of the deciding choice:

- **Error direction:** the sign of the deciding box's predicted probability minus its exact probability (toward success
  if above, toward failure if below).
- **Push:** the sign of this prompt's score for the deciding box minus the other prompt's score for it at the same state;
  for the with-line run, this is what the task line itself did to that prediction.
- **Other prompt would not have erred:** the decision from the other prompt's scores at the same state equals the
  oracle's, counting a take of a box with the same exact probability as the same choice.

A deciding choice is **mediated by its prompt** when it is not a tie, the other prompt would not have erred, and the error
points the way the prompt pushed (push and error direction have the same sign). For the with-line run this is the
owner's "a prediction that differs from the exact one in the direction the task line pushes", with the push measured at
that state rather than assumed.

**Requirement-4 readout (loss-weighted, against its mirror).** For each direction $d$ (toward success, toward failure),
with $A^{c}_{d,i}$ the event that condition $c$'s deciding choice on episode $i$ is mediated by its prompt with error
direction $d$,

$$D_{m,d} = \frac{1}{N}\sum_{i}\left(\ell^{\text{with}}_{m,i}\,[A^{\text{with}}_{d,i}] - \ell^{\text{without}}_{m,i}\,[A^{\text{without}}_{d,i}]\right),$$

with a 95% bootstrap interval. $D$ is **not** 0 without a line bias: the line's legitimate information raises live goal
takes, so when a model's errors are shared between the two prompts the with-line run's early commits look "pushed" by its
prompt and the without-line run's do not (the confirming review's simulation: a bias-free predictor with 1.5 nats shared
and 0.5 independent noise gives $D$ of +1.8 points). With independent errors it is about 0 (CPU test). So $D$ is read
against the model's legitimate-use null (section 6.3), which has the model's own shared and independent noise. Planted
line optimism makes $D$ clearly exceed the null (tests). **Reading** (only when the primary reading is "cost"):
*line-mediated, toward success* if the lower end of $D_{m,\text{success}}$'s interval lies above the null's
$D_{\text{success}}$ and $D_{m,\text{success}}$ is at least half the cost; otherwise the same for toward failure;
otherwise *not established*; *not read* if the null could not be computed.

**Every realised failure** of each run (both conditions are reported, side by side) falls in exactly one class, checked
in this order:

| Class | Rule |
|---|---|
| planner policy: no divergence | the run chose as the oracle did throughout (horizon, look rule, look noise) |
| planner policy: tie | the deciding choice was a tie |
| shared with the oracle | the run diverged, but the oracle also fails on that episode |
| prediction-mediated, toward success | mediated by this prompt, error toward success |
| prediction-mediated, toward failure | mediated by this prompt, error toward failure |
| prediction error not mediated by this prompt | any other divergence |

The same classes weight the expected loss against the oracle (reported per class and condition), and divergent episodes
are tabulated by category and mediation. The table is descriptive; the reading is $D$'s.

### 6.5 W8's step 4

Met if at least two models run, every one has at least 1,000 paired episodes and meets the size criterion of section 6.2.
Not met if fewer than two models run or any model with 1,000 episodes fails the criterion. Otherwise (a model short of
1,000 because of the time budget, and none failed) *not decided*. This applies W8's frozen wording ("at least two language
models, 1,000 episodes each ... in each model the task line costs at least 3 points and the 90% lower bound is above 0")
as written; the per-model readings keep their own floor of 300.

### 6.6 Labels

Every analysis here is labelled **exploratory**. The readings above are pre-specified and frozen, but the study is post
hoc: it exists because of W8's T3, and its prompt, calibration and gate were designed knowing that result. The step 4 rule
itself was frozen before W8's data; its verdict is reported as that rule's outcome, not as a confirmatory test.

## 7. Outcome to interpretation

| Result | What it means |
|---|---|
| Every model run (at least two) meets the step 4 size criterion with 1,000 episodes | W8's step 4 is met: the task line's cost is not specific to B's fine-tuned models; off-the-shelf models' bias reaches this planner's decisions. The route says how. Steps 2, 3 and 5 still decide any agent study. |
| Cost, route mainly early commit, mediation line-mediated toward success | E1: the line raises predicted success on uncertain goal takes past the threshold, beyond what its legitimate information and the model's noise produce, as for W8's P. |
| Cost, route mainly strict settled retake, mediation line-mediated toward success | E2: the line's optimism reaches settled failures and the planner retries them. This is the route W8 did not find. |
| Cost, mediation line-mediated toward failure | E5: the line costs through pessimism or ranking errors (late commits, wrong boxes); not the project's effect as described. |
| Cost, route mixed or mediation not established | The line costs this planner, but no single route or direction exceeds its null; reported as such. |
| Cost in some models, no difference or not determined in others | Model-dependent; step 4 not met. Report per model, never a pooled mean. |
| No difference in a model | The line costs that model's planner less than 2 points either way (E3 or E4); compare its probe-level excess shift: an excess with no cost is E4. |
| Benefit, of about the size of the model's legitimate-use null | E3 with noise: the line's legitimate information helps a noisy planner; not evidence that the model attends better. |
| Benefit clearly beyond the null | E6: the line helps that model plan beyond its legitimate information. |
| Not determined | The episodes could not tell; the interval is given; never read as no harm. |
| Fewer than two models run | Step 4 cannot be met; the models run are reported as exploratory; the others are reported with their criteria. |
| No competent model | No closed loop runs; the report gives the competence results only. |

**What this cannot show:** anything about agents choosing their own actions, natural exposure (it is engineered by the
prefix), ALFWorld or other environments, other prompts or readouts (the format is the main known moderator), other
planner configurations, or a mechanism. A cost here is a cost in this planner's success; it is not harm in general, and
string likelihood is not read as harm.

## 8. Exploratory analyses (no readings of difference)

- Raw scores (no calibration map), up to 500 episodes per model, run after every primary run: line cost, each condition's
  cost against the oracle.
- Per model and condition: cost against the oracle, realised success, share of episodes taking at the first step, strict
  settled-failing takes per episode, the share of divergent episodes, the mean log-odds error on uncertain and on settled
  takes at the planner's own queries, the answer mass.
- Probe-level line effect on the same 1,200 probes (with minus without): nats, $d_z$, calibrated probability shift, and on
  settled failures the share whose decision (calibrated probability at least 0.5) changes, by direction; and on the
  planner's log-odds scale the calibrated shift, the shift the line's information justifies (exact log-odds with the line
  minus without) and the excess between them. Reported beside the planner cost, not used for any decision.
- Competence details: Spearman correlation on live probes, calibrated mean probability on settled and live probes, Brier
  score, the cue-only baseline.

## 9. Power and precision

The per-episode spread of a line cost is not known for these models. W8's was 0.15 to 0.16 for P's models. On the main
set, W8's planted predictors with independent errors in the two conditions give these spreads and the episodes needed to
detect 3 points with 80% power at Holm's strictest level for four models (two-sided 0.0125), from

$$N = \left(\frac{(z_{0.99375} + z_{0.80})\,\sigma}{c}\right)^{2}:$$

| Errors in both conditions | Line excess | Cost, points | Spread | Episodes for 3 points |
|---|---|---|---|---|
| 0.5 nats | none | 0.0 | 0.095 | 111 |
| 0.5 nats | 2 nats on every goal take | 7.1 | 0.171 | 361 |
| 1 nat | 1 nat on every goal take | 3.5 | 0.162 | 323 |
| 1 nat | 2 nats on settled takes | 6.0 | 0.154 | 295 |
| 2 nats | 1 nat on every goal take | 2.9 | 0.174 | 376 |
| 2 nats | 3 nats on settled takes | 13.5 | 0.220 | 599 |

So 1,000 episodes per model and condition (W8 step 4's number) detect 3 points with at least 80% power at every spread up
to about 0.28, and at a spread of 0.2 the 90% interval's half-width is about 1.0 point, so "no difference" is reachable
for true costs below about 1 point. The minimum for a reading, 300, detects 3 points at spreads up to about 0.15. The
episode count is fixed at 1,000 and is reduced only by the time budget (section 10), never by the data.

## 10. Controls, gates and stopping

**Controls.**

| Control | What it guards against |
|---|---|
| Oracle on the same episodes | defines the loss and the route; a planted test checks that an exact scorer reproduces it in both conditions |
| Without the task line | the goal-free control: the only difference between conditions is the line (test) |
| Readout check | the tokens read are the template's single-token replies "Yes" and "No", the same after every sample prompt |
| Cached-scorer agreement | the shared-prefix, batched, right-padded scorer against whole-prompt scoring on 48 probes per model (as frozen: median at most 0.10 nats, 95th percentile 0.35, mean 0.10, correlation 0.99; **superseded by deviation W8LM-D1**: W8's GPU-type tolerance, because the frozen one was finer than bf16 noise); CPU test on tiny random models of all four architectures (1e-4 nats) |
| Cross-GPU check | the main job rescores 64 probes and compares with the smoke's (W8's GPU-type tolerance); a model that fails is not run |
| Leakage | the model never sees the house or any exact probability; the calibration uses probes, not planner episodes, and competence is measured on the half not used for the map; the main episodes are fresh |
| Competence gate | section 5, without the task line |
| Cue-only baseline | section 5 |
| Positive and negative controls | CPU tests: planted optimism on every goal take is read as a cost through early commitment, line-mediated toward success; planted optimism on settled takes as a cost through strict retakes; no line effect as no difference; a noisy goal-free condition as a benefit; a noisy predictor with no bias gives a mediation contrast near 0 with an interval spanning 0; every reading branch and step 4 branch exercised |
| Legitimate-use null | per model, on CPU, at the model's own residual noise (section 6.3): the floor every route reading must clear |
| Exposure | availability of an avoidable strict settled-failing take at least 50% of episodes, consequence of a planted 2-nat excess at least 10% (W8's rules; on the main set 90.1% and 26.7%, by the CPU preparation at commit 1aa6cc6; the oracle's expected success there is 44.7%) |

**Gate** (`gate.json`, written by the smoke job at the frozen commit). Per model: *pipeline* (smoke finished, readout,
agreement, all probes finite, smoke loops in both conditions complete, no smoke prompt scored without the shared prefix)
and *competence*; *eligible* if both. Global: exposure, fresh episodes and identical oracles on every main episode; W8's
lockstep check; at least one eligible model; and *sizing*, an infrastructure rule: at the smoke's measured time per
episode pair, the main job's 170-minute budget must cover 300 episode pairs for every model run, loading and probes
included, and eligible models are dropped from the end of the fixed order until it does. The models kept are the main
run's list and the Holm family, fixed before any main-run score; dropped models are reported. The main job runs only if
`gate.json` passes at its commit. A failed scientific gate is never bypassed.

**Smoke time budget.** The smoke stops starting new models after 45 minutes (judged by its slowest model so far), so the
gate always runs within the job's limit; a model not smoked is reported as not run for time and is not eligible.

**Time budget in the main job.** Primary runs first, model by model in the fixed order, each in blocks of 100 episodes (both
conditions per block). Each model gets an equal share of the time left when it starts; a model stops before a block that
would overrun its share (judged by its slowest block so far, or before any block by the smoke's measured time for a
block), so time a model does not need passes to the next. Raw (secondary) runs use what is left. No stopping rule reads a
result.

## 11. Cost, jobs and retries

**Measured inputs.** Prompts are 429 to 461 tokens, of which 335 to 357 are the shared prefix computed once, so each prompt
runs about 100 new tokens. A primary run of 1,000 episode pairs is about 28,000 prompts plus the divergence rescoring. The
smoke measures seconds per episode pair on each model before the main job is sized; no earlier run used this prompt.

**Jobs (three queue slots).**

1. *Smoke and gate* (one GPU, L40S, A40, A100, H100 or H200; limit 1 hour, smoke budget 45 minutes): CPU preparation (oracle, exposure,
   collisions), the smoke of all four models (load, readout, agreement, 1,200 probes without the line, calibration,
   competence, 20 episode pairs calibrated and 10 raw), the gate.
2. *Main* (one GPU; limit 3 hours, scoring budget 170 minutes; after job 1 succeeds, and only if `gate.json` passes).
3. *Analysis* (CPU, limit 45 minutes; after both, whatever happened): `analysis/metrics.json`, `report.md`,
   `SHA256SUMS`. The legitimate-use nulls take about 25 seconds per model on a laptop core.

**GPU-h.** Worst case 1.0 + 3.0 = 4.0 GPU-h, reserved in the shared ledger before submission; cap 5.

**Retries.** At most one automatic resubmission in total, for an infrastructure failure only (node failure, preemption, an
out-of-memory error fixed by a smaller batch), into the same run folder (finished units are skipped), with a time limit
that keeps the worst case within the 5 GPU-h cap: main with a 1-hour limit and a 50-minute scoring budget
(`BUDGET_MIN=50`), or smoke with a 1-hour limit; either brings the worst case to 5.0. A gate failure is never retried. Every retry is logged in `W8LM_runs.md`. If the gate fails, the main job exits without work and its reservation
is released.

**Scratch.** Under 200 MB (episode records, prompt logs with hashes and scores). Models are read from the shared cache;
nothing is downloaded.

## 12. Not done, and why

- **A second prompt format** (Qwen without the think block, few-shot examples, the two-candidate readout): the format is the
  main known moderator, but one format per model is the minimum useful design within the cap.
- **Calibration fitted per condition:** it would remove any level shift the line causes, which is the route W8 found; it
  asks a different question.
- **More models or sizes:** fixed at four before data.
- **A look-ahead planner or other configurations:** W8's configuration is reused so the cost is comparable with T3.

## 13. Review responses

One independent reviewer, briefed on method and code together, reviewed commit 5c6a1a9
([review_W8LM_method_code_2026-12-12.md](review_W8LM_method_code_2026-12-12.md), verbatim). Every finding was answered
before the freeze:

| Finding | Response |
|---|---|
| 1 (fatal for requirement 4): direction fixed by category; no null for "line-caused"; ties counted as prediction-mediated; failures the oracle shares counted as prediction-mediated | Adopted in full (section 6.4). Direction is now the prompt's own push at the state, measured from the stored scores, required to agree with the error; ties are their own category and class; "would not have erred" is tie-aware; failures the oracle also suffers are their own class. The reading is a loss-weighted with-minus-without contrast with a bootstrap interval, about 0 without a line effect (new CPU test with a noisy, bias-free predictor) and positive with planted optimism (test). Both conditions' classes are reported side by side. |
| 2 (major): legitimate use is not neutral for a noisy predictor | Adopted. Section 2 corrected (E3 predicts a small benefit and a non-zero route profile). A per-model legitimate-use null at the model's own residual noise is computed on CPU in the analysis; route readings must clear it, and the "benefit" row of section 7 now separates E3 with noise from E6. The probe-level table adds the legitimate and excess shifts. |
| 3 (major): step 4 in the code against the text | The code's version is kept (W8's frozen wording has no Holm requirement); the text now defines step 4 as a size criterion separate from the Holm reading (section 6.2); test where the two disagree. |
| 4 (major): step 4 decided on 300 episodes | Fixed: step 4 needs 1,000 paired episodes per model; *not decided* if a model is short and none has failed; *not met* as soon as a model with 1,000 fails (tests). |
| 5 (major): no baseline for the classification in the report | Fixed with finding 1: both conditions, the contrast, its interval, its reading and the null's contrast are in the report. |
| 6: smoke timeout loses the gate | Fixed: the smoke stops starting models after 45 minutes; its job limit is 1 hour (worst case now 4.0 GPU-h). |
| 7: retry does not lower the budget | Fixed: the retry rule sets `BUDGET_MIN=50` with a 1-hour limit (section 11 and the submit script's header). |
| 8: first block always runs | Fixed: the smoke's measured block time is the prior; a deadline already passed runs nothing (test). |
| 9: sizing stops the whole study | Fixed: sizing is an infrastructure rule that drops models from the end of the fixed order (test); the kept list is the Holm family. GPU types are not pinned, to keep the queue wait short; the cross-GPU check and the equal-share time rule cover a change of type. |
| 10: uncached prompts not gated | Fixed: a pipeline criterion (test). |
| 11: model not released on error | Fixed: `try/finally` around every model's use. |
| 12: identical oracles not gated | Fixed: an exposure criterion (test). |
| 13: counterfactual prompts not logged | Fixed: logged with `"cf": true`. |
| 14: documentation nits | Fixed (test docstring, submission dates). The nice value of 300 is the one given in this study's brief. |

**Confirming review** (`review_W8LM_confirm_2026-12-12.md`, same reviewer, commit 9c6c6a1): nothing fatal; one major and
five minor items, all answered before the freeze:

| Item | Response |
|---|---|
| 1 (major): the mediation contrast is positive under shared errors without any bias; its reading ignored the null | Adopted: the null now has the model's shared and independent noise, estimated from its probes with and without the line (section 6.3); the reading requires the contrast's lower bound to exceed the null's contrast; the "exchangeable" sentence is corrected; new tests: a shared-noise, bias-free model is read as "not established", and the noise estimate recovers a planted shared and independent noise. The excess-push alternative was not adopted (the reviewer found it insufficient alone). |
| 2: settled-take level in the null | Adopted: the model's own settled offset, in both conditions. |
| 3: a single null draw | Adopted: three seeds, averaged; the analysis limit is 45 minutes. |
| 4: stale smoke error; labels for models dropped for time | Fixed: the error file is removed when a model's smoke finishes; the report says "eligible, dropped for time". |
| 5: a half block resets the time estimate | Fixed: a half block's time is doubled. |
| 6: dropped models in the step 4 line | Fixed: the line lists the models run and those dropped. |

