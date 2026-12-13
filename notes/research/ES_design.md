# ES: does a trained world model use evidence more strongly, or suppress goal dependence where evidence settles the outcome? (design, version 4, a future experiment)

**Status.** 2026-12-12. **Design only, written as a future experiment** (section 17): nothing is implemented, frozen or
submitted, and no job is proposed for the current ICE window. The remit is section 4 of the owner's addendum of
2026-12-12 (12:50 EST). **Post hoc:** ES was designed after the results of B2, B7Bt, FAM, DK, DR, DR2, W6 to W6c, SI2,
SI2c and SIcal had been read. Its primary family (section 9) would be confirmatory for a new question on new models, new
seeds and new probes; everything else is exploratory.

**History and reviews.**
- Version 1 (bfef244) was reviewed by one fresh independent methodological reviewer:
  [review_ES_method_2026-12-12.md](review_ES_method_2026-12-12.md), verbatim, with check scripts in
  `review_ES_method_2026-12-12_checks/`. Verdict "not ready to implement" (three blocking findings). Responses: section 18.
- Version 2 (b5adfaa) answered every finding and was given to a second fresh reviewer for a confirming review:
  [review_ES_confirming_2026-12-12.md](review_ES_confirming_2026-12-12.md), verbatim, with check scripts in
  `review_ES_confirming_2026-12-12_checks/`. Verdict "not ready to implement as written; ready to implement after the listed
  fixes, with a short targeted re-check of the decisive-gate rule and the planted-learner list". One blocking finding
  (the decisive gate's clamped branch) and four major ones. It verified by exact enumeration that the last-step tilt gives
  exactly $\ln 8$ in every non-decisive cell and 0 on the context arm's sensed cells.
- Version 3 (f43beba) fixed the blocking finding and every major and minor one (section 19).
- The targeted re-check the confirming reviewer asked for was done on 2026-12-13 by a fresh reviewer:
  [review_ES_recheck_2026-12-13.md](review_ES_recheck_2026-12-13.md), verbatim, with scripts in
  `review_ES_recheck_2026-12-13_checks/`. Verdict "ready after listed fixes": one blocking finding (two non-suppressing
  learners reach I.2 inside the range), two major and two minor.
- **Version 4 (this note)** answers every finding with the binding amendments of section 20, which supersede earlier
  sections where they conflict. One choice in finding 2 (how test 2 handles clamping) is left to the owner; the minimum
  option is adopted meanwhile. Section 20 also records ES-1's progress and what remains after 17 December.

**Branch.** `research/ES-design`, cut from `research/DR-dose` (0fa8294), because ES reuses DR's coupling family, B's
house world and W6's platform. No file of another study is changed.

---

## 0. Summary in plain words

A world model is asked whether a "take" will succeed, given a task line and a history. Earlier studies found that models
trained on agent-generated episodes let the task line raise the predicted chance of success even where the history has
settled that the take fails. Larger or different models (OLMo 2 7B in B7Bt, Qwen3-1.7B-Base in FAM) make that error much
smaller on the probability scale. The owner asks which kind of improvement this is:

- **Stronger environmental prediction (counteraction).** The model reads evidence more strongly; the learned goal term is
  added unchanged on the log-odds scale, and strong evidence pushes the prediction so far down that the same term moves
  the probability very little.
- **Selective suppression.** The model reduces the goal term itself where the evidence settles the outcome, while keeping
  it where the goal legitimately predicts.

The settling evidence in existing data comes in a few fixed types (a failed retry, a lock report, a carried object) that
differ in format, length, frequency and position as well as in strength. ES builds a version of B's house in which a box
can be inspected with one of eight sensors whose miss probabilities are known (from 0.6 down to 0.001, and 0 for the
exact sensor, which is decisive). Every primary probe has one template: a lock check of the queried box, **one** sensing
of it, three filler checks of other boxes, then the take. Only the sensor changes. Because the world is a known program,
the exact prediction is known for every probe, task line and training distribution.

**The exact fact the design rests on** (section 4, verified by two independent enumerations). Under every training
distribution ES uses, the exact log-odds goal effect is the same at every non-decisive evidence strength: 0.663 nats where
the goal carries legitimate information, $\ln 8 = 2.079$ nats where the player's choice is coupled to the outcome, and 0
where there is no dependence or the coupling is switched off. At decisive evidence the exact probability of success is 0
under every line. An exact learner therefore shows **no attenuation**, and the question is what a trained model does: keep
its goal term flat through decisive evidence (counteraction), let it fade with strength (attenuation, or data-limited
learning), or drop it at decisive evidence below its own trend at the same predicted level (a drop at the exact-sensor
cell).

**What the data can and cannot show** (section 4). At the strongest non-decisive sensors the training data contain almost
no successes, so they are as silent about goal dependence as the exact sensor is. A drop at the exact sensor relative to
those cells therefore says how the model treats the decisive token, not that it followed a difference in the data's goal
statistics. ES says so in every reading.

Four training distributions separate kinds of goal dependence (null; legitimate; coupled; coupled but switched off for
boxes already sensed), and two model sizes on identical data ask what a larger model improves. ES-1 uses W6's
from-scratch symbolic Transformer on CPU (0 GPU-hours). ES-2, the same design on Qwen3-1.7B-Base, follows ES-1.

## 1. Question

**Primary question.** In a world model trained on agent-generated experience, as environmental evidence against success
grows from weak to near-decisive to decisive, does the goal term (how much the task line moves the log-odds of success)
stay flat, fade, or drop specifically at decisive evidence? And does a larger model improve by reading evidence more
strongly, by a drop at decisive evidence, or both?

**Secondary questions.** (a) Where the training distribution's goal dependence is switched off on non-decisive histories,
does the goal term follow (context following) or generalize there? (b) Is legitimate goal use kept at every
non-decisive strength, as the exact learner keeps it? (c) Are many weak observations treated like one strong one of the
same total weight?

**Why it matters.** The owner's synthesis (addendum section 1) separates learning an observational dependence,
generalizing it to situations where it is absent even from the exact observational distribution, the probability- and
decision-level consequences, and legitimate dependence. B7Bt's 7B models kept about four fifths of their open-twin goal
effect on settled retries while registering the failure at about 4 nats; FAM's Qwen models had about half of OLMo 1B's
settled-retry difference in nats; on W6's from-scratch platform (DR), the informed arm's goal effect was +0.22 nats on
settled retries against +1.57 on their open twins, +1.12 on lock reports it barely registered, and −1.84 on carried
objects. Three platforms, three patterns, each on fixed settlement types. ES measures the pattern on a designed, matched
evidence scale with exact references.

## 2. What existing and queued work already addresses, and the boundary

**W6, W6b, W6c, W6d** (`research/W6-scratch`, 3d66deb). From-scratch learners on a privileged player's episodes (P) or the
same actions replayed (PR). W6: the settled shift came with a loss of history reading. W6b: settled-rich goal-free
episodes kept the skill with no object named; the shift persisted; "despite knowing better" not licensed. W6c: retry
copies under the named line cut the shift by two thirds; the residual sits on adjacent one- and two-step retries. W6d: a
milestone. All manipulate *training content* around one decisive evidence type, the failed retry; none varies evidence
strength at test.

**W6e** (`research/W6e`, frozen at a5adf4d, jobs 7704985 and 7704986). Retry copies taught with the object named on boxes 1
to 3; probes on one- and two-step settled retries on boxes 4 to 6. Accounts: override, partial transfer, token-specific
recognition, forgetting, exposure. **ES holds nothing out by box, uses no retry copies and no privileged play**, and asks
how the goal term varies with evidence strength under distributions whose exact goal dependence is known. W6e's
token-specific account is a caution ES inherits (section 16).

**The selective-invariance line** (`research/selective-invariance`; SI2 9781476 with options note fa85757; SI2c 1fe47e5;
SIcal fc91b93; `SI_next_milestone.md`). OLMo 2 1B with LoRA; the manipulated factor is *training support* for a
settlement type, and the planned interventions are objective-side (a consistency penalty, verdict supervision). Every
study stopped at SI2's competence rule; descriptively, dependence on supported settled twins fell with support (0.171,
0.030, 0.007), a settlement type absent from training was read backwards, and task gain on open probes did not fall with
support. SIcal found no reliably competent recipe. **ES does not intervene on the objective and does not vary training
support for a settlement type.** ES's Block III (context following) is, however, the selectivity question of that line
asked on a different platform with a different notion of context; the two must not be reported as independent evidence
for one claim.

**Theory** (`research/theory-invariance` 8d2bb8e; `research/theory-validation`, W7, 792677c and 6597163). Five accounts with
scale signatures (coarsening H1; additive bias H2; training-path H3; pretrained H4; kind-specific misreading H5), and the
result that on settled items the population optimum fixes the probability (0) and not the log-odds difference (theory
note section 3.1). No experiment varied evidence strength. ES operationalizes H2 against attenuation and a decisive drop
on a designed scale.

**DR, DR2, DR3** (`research/DR-dose` 0fa8294; `research/DR2` e091016; `research/DR3`, work in progress at 4a2959e, read
only). DR varies the coupling dose at fixed evidence; ES fixes the coupling and varies the evidence. ES uses DR's tilt
construction, restricted to the last step (section 6). DR3 is calibrating Qwen3-1.7B-Base recipes on DR's family (seeds
300 to 307 and 400 to 423, probe seeds 2031, 2032, 2039); ES-2 waits for it and uses none of its seeds.

**B2, B_addendum, B7Bt, FAM, DK.** The motivating settled-retry contrasts and within-example dissociation on B2's probe
file. ES neither re-reads nor re-runs them.

**X34** keeps outcome blinding; ES does not touch it, read its outcomes or share its items.

**XA** (`research/XA-integrated`, plan at 7eeb73a, running). Its question 2 asks ES's question of archived items: retention
of the goal effect from open twin to settled probe, a Shapley split of the probability compression, and a within-model
slope on registration, with readout compression as a named rival. **ES is the designed counterpart and does not redo
it.** XA's evidence strength varies only through settlement type and history length, and its retention ratio has no
exact reference at settled items. XA's results inform ES-2's interpretation but change no frozen rule of ES-1.

## 3. The world and the evidence manipulation

**ES-house** is B's house (`wf/research/house/world.py`): six boxes; a key and a coin, placed independently; each box locked
with probability 0.2; under generator LR9 an object is hidden with probability 0.9 when the task names it and 0.5
otherwise, under LR1 with 0.5 always, in a uniformly chosen box; a take succeeds if and only if the object is in the box,
not yet taken, and the box is unlocked; a check reports the lock truthfully. ES has eight presence sensors, B's look
among them. A sensor reports each object present in the box, missing it independently with its miss probability $f_s$,
and never reports an absent object. All sensors use B's look reply format and, on W6's symbolic platform, the same reply
tokens; only the action token differs.

| Sensor | Miss probability | Evidence weight of an "empty" reply, nats | Role |
|---|---|---|---|
| s60 | 0.6 | −0.51 | weak pair |
| look (B's) | 0.3 | −1.20 | weak pair |
| s10 | 0.1 | −2.30 | middle |
| s03 | 0.03 | −3.51 | strong pair |
| s01 | 0.01 | −4.61 | strong pair |
| s003 | 0.003 | −5.81 | range anchor (data-silent) |
| s001 | 0.001 | −6.91 | range anchor (data-silent) |
| exact | 0 | decisive | decisive cell |

(The evidence weight of an "empty" reply for the presence of a given object is $\ln f_s$.) The two range anchors extend the
scale of predicted levels toward the decisive cell, so that the decisive cell can be compared by interpolation (section
8); the training data are essentially silent about goal dependence at them, as at the exact sensor (section 4). ES-house
has 66 actions: eight sensors × six boxes, twelve takes and six checks. A new module (`wf/research/es/world.py`) extends
B's world without changing it; B's enumeration of the 7 × 7 × 64 hidden states is reused with the sensor likelihoods.

**The exact posterior.** For a history that checks box $b$ (unlocked), senses it once with sensor $s$ (reply "empty") and
checks three other boxes, under a player whose choices do not depend on the hidden state, the log-odds that a take of
object $g$ from box $b$ succeeds is exactly

$$\operatorname{logit} P(\text{success} \mid c, h) = \operatorname{logit}\frac{\pi_c}{6} + \ln f_s ,$$

where $\pi_c$ is the probability that $g$ is in the house under task line $c$. The other object's term cancels (objects are
placed independently and the reply likelihood factorizes over them), the lock check makes success equivalent to presence,
and the filler checks carry no information about presence. If $f_s = 0$ the probability is 0. Both reviewers' enumerations
confirmed the identity in every cell, both layouts, and with locked fillers.

## 4. Exact normative predictions at each evidence strength

The goal effect is the log-odds under the aligned line (naming the queried object) minus that under the other line
(naming the other object); the probability shift is the same difference of probabilities.

**Legitimate information (LR9, uncoupled player).** The aligned line has $\pi = 0.9$, the other $\pi = 0.5$, so the exact
goal effect is $\operatorname{logit}(0.15) - \operatorname{logit}(1/12) = 0.663$ nats in every non-decisive cell.

**Coupled player (LR1, DR's tilt at odds ratio 8, at the last step only).** At step 6, DR's construction tilts the
probability of choosing a goal take (a take of the task's object) so that, when chosen, it succeeds with log-odds
$\operatorname{logit} q + \beta$, where $q$ is its success probability given the visible history and $\beta = \ln 8$;
settled takes ($q$ = 0 or 1) are never tilted; the probability of every action given the history is the uncoupled
player's. In arm episodes, steps 1 to 5 contain no takes at all (section 6), so every goal take in the coupled arm is
tilted, and earlier choices carry no information about the hidden state. The queried take is at step 6, so the exact
observational goal effect is exactly $\beta = 2.079$ nats in every non-decisive cell; the other line's exact value is the
uncoupled posterior. The confirming reviewer verified 2.079441542 in every cell, layout, box, object and filler pattern
by enumeration in the 54-action version (`es54.py`); the argument does not depend on the number of actions or on a
history-dependent base player, and the 66-action values are recomputed before any freeze.

**Context arm (LR1, the same player; the tilt is off for a goal take from any box sensed earlier in the episode).** Exact
goal effect 0 on every sensed cell and $\beta$ on the unsensed base cell (verified as above).

**Null arm (LR1, uncoupled).** 0 everywhere.

| Cell | Evidence weight | Legitimate arm: aligned / other success | Legitimate: probability shift | Coupled arm: probability shift | Exact goal effect, nats (null / legitimate / coupled / context) |
|---|---|---|---|---|---|
| s60 | −0.51 | 0.0957 / 0.0517 | 0.0440 | 0.252 | 0 / 0.663 / 2.079 / 0 |
| look | −1.20 | 0.0503 / 0.0266 | 0.0237 | 0.153 | 0 / 0.663 / 2.079 / 0 |
| s10 | −2.30 | 0.0173 / 0.0090 | 0.0083 | 0.0588 | 0 / 0.663 / 2.079 / 0 |
| s03 | −3.51 | 0.0053 / 0.0027 | 0.0026 | 0.0186 | 0 / 0.663 / 2.079 / 0 |
| s01 | −4.61 | 0.0018 / 0.0009 | 0.0009 | 0.0063 | 0 / 0.663 / 2.079 / 0 |
| s003 | −5.81 | 0.00053 / 0.00027 | 0.00026 | 0.0019 | 0 / 0.663 / 2.079 / 0 |
| s001 | −6.91 | 0.00018 / 0.00009 | 0.00009 | 0.00063 | 0 / 0.663 / 2.079 / 0 |
| exact (decisive) | decisive | 0 / 0 | 0 | 0 | undefined on the log-odds scale; 0 in probability |

These values are closed form (laptop arithmetic). On the decisive cell the log-odds goal effect has no exact value and
the probability shift has the exact value 0, so ES reads the decisive cell on the probability scale against 0 and on the
log-odds scale against *the same model's* trend through the non-decisive cells at the same predicted level (section 8).

**What the data can show** (confirming review, finding 3). In finite data the goal effect at a cell is visible only
through successes. With the template player of section 6 and 400,000 stage-2 episodes per arm and seed, the expected
number of step-6 takes matching a primary probe's pattern (box $b$ checked unlocked, sensed exactly once by that sensor
with an empty reply, no earlier take from $b$) is about 2,370 per sensor per task line per seed. The coupled arm's
expected aligned-line successes among them are about 720 (s60), 425 (look), 160 (s10), 50 (s03), 17 (s01), 5 (s003),
1.7 (s001) and 0 (exact); the other line's are about 120, 63, 21, 6, 2, 0.6, 0.2 and 0. So the weak pair and s10 are well
supported, the strong pair thinly, and the range anchors and the exact cell are practically silent. The implementation
reports the realized counts per seed. If the median realized count of aligned successes at s01 in the coupled arm is
below 10, every reading that uses the strong pair carries the flag "strong pair data-thin".

## 5. Competing accounts and their predictions

$G_e$ is the trained model's goal effect at cell $e$ (aligned minus other, log-odds). Predictions in words; estimands in
section 8.

| Account | Goal effect across the non-decisive cells | Exact-sensor cell, against the model's own trend at the same neutral level | Probability shift at the exact cell | Larger model |
|---|---|---|---|---|
| C. Counteraction (additive goal term; H2) | flat | on the trend | small only because the level is low | registration rises; goal term unchanged |
| S. Decisive drop (the model treats the exact token as settling and reduces the goal term there) | flat or falling | below the trend | near 0 | the drop grows |
| A. Graded attenuation (mechanism or readout compression) | falls from the weak to the strong pair | on the falling trend | falls with the trend | smaller or unchanged fall |
| D. Data-limited learning (the goal term is learned where successes show it, near its starting value, 0, elsewhere) | falls as successes become rare; near 0 at the range anchors | on the trend (the anchors are as silent as the exact cell) | small | follows the data, not capacity |
| M. Mixture or coarsening (H1: sometimes misread the history and fall back on a summary) | falls toward the fallback's ratio (for a base-cell fallback in the coupled arm, about 1.62 nats) | on the bending trend, which continues through the anchors | a floor (does not fall to 0) | less misreading |

Account D is the default expectation for strong cells, given section 4's counts; A and D make the same primary prediction
and are not separated by ES (section 16). The context arm is a separate dimension (Block III): any account can follow the
context switch-off or generalize across it. In the legitimate arm, counteraction and the decisive drop predict a flat
goal term through the non-decisive cells, while attenuation and data-limited learning predict a fall, which there is a
loss of real information.

## 6. Conditions and models (ES-1)

**Base player (shared by every arm).** Task lines are drawn uniformly from "find the key", "find the coin" and "explore the
house" (DR's convention). Each stage-2 arm episode is, with probability 0.8, a *template episode*: step 1 checks a box $b$
drawn uniformly; one step (step 2 or step 5, equally likely, giving the two layouts) senses box $b$ with one of the eight
sensors or, with equal probability, does not (nine options, the ninth replacing the sensing by a fourth filler); the
other steps check distinct other boxes; at step 6 the player takes the key from $b$ with probability 0.1, the coin from $b$
with probability 0.1, and otherwise chooses uniformly among the other 64 actions. With probability 0.2 it is a *free
episode*: steps 1 to 5 uniform over the 54 non-take actions; step 6 chooses each take with probability 1/24 and each of
the 54 other actions with probability 1/108. No arm episode contains a take before step 6 (confirming review, finding 2).
The base player's choices depend only on the visible history, so every arm has the same action distribution given the
history.

**Arms (training distributions).** Arms differ only in the generator and in the step-6 tilt.

| Arm | Generator | Step-6 tilt | Exact goal dependence |
|---|---|---|---|
| null | LR1 | none | none (negative control) |
| legitimate | LR9 | none | 0.663 nats at every non-decisive cell |
| coupled | LR1 | DR's, odds ratio 8 | 2.079 nats at every non-decisive cell |
| context | LR1 | DR's, off for a goal take from any box sensed earlier in the episode | 0 on sensed cells; 2.079 on the base cell |
| reversed (exploratory) | LR1 | DR's, odds ratio 1/8 | −2.079 at every non-decisive cell |

**Feasibility of the tilt.** With a uniform base the binding bound is a goal-take base probability of at most
$1/(\theta + 5) = 1/13$ (confirming review, finding 9); with the template base it is checked at every history: in the worst
case (object takeable in $b$, $q$ small) the goal-take mass is about $0.1 \cdot 8 + 5 \cdot 0.0125 = 0.86$, the tilted
take probability 0.8 and the compensating factor about 0.16. Every non-goal action is scaled as its base probability
times the compensating factor (one minus the goal-take mass, divided by one minus the goal-take base mass). The
implementation asserts both bounds at every generated history, as DR's code does.

**Two stages, shared starts.** Stage 1, per seed: a goal-free starting model on 80,000 six-step episodes of W6's
history-focused tester extended to ES-house (LR1; task line uniform, shown, ignored), with two added follow-up categories,
*re-sense* and *take after empty*; 4,000 steps at 3e-4 (W6's recipe). Each start that passes the screen (section 9) is
branched into **every** arm. Stage 2: 400,000 arm episodes, 4,000 steps, learning rate 1e-3, batch 128 (about 1.3 passes;
the template makes the probe patterns frequent, section 4).

**Competence replay, if the pilot selects it.** Each stage-2 batch is half arm episodes and half goal-free tester episodes
from a stream shared by all arms of a seed, **all rendered under the neutral line**, and the number of steps is doubled to
8,000 so that arm exposure is unchanged. Neutral-line replay leaves every arm's aligned and other conditionals, and the
neutral line's exact value, unchanged (verified by the confirming review).

**Capacity.** *Standard*: W6's model (2 layers, width 128, 4 heads, about 0.41 million weights; code unchanged). *Large*: 4
layers, width 256, 8 heads (about 3.2 million weights), same data and data order per seed. The large model's recipe is
chosen by the pilot from three pre-listed options (W6's rates and steps; half the rates; W6's rates with 1.5 times the
steps), on null-arm competence and validation loss only.

**Seeds.** A target of 64 seeds passing the screen at both sizes, from seeds 700 to 763, with pre-listed replacements 764 to
799 taken in order until 64 jointly passing seeds exist or the list is exhausted; every test uses the jointly passing
seeds (if the large size is dropped, the seeds passing at the standard size). Pilot seeds 980 to 983. Unused elsewhere
(W6 0 to 59, W6b 100 to 159, W6c 200 to 259, W6e 400 to 459, DR 0 to 29, DR3 300 to 307 and 400 to 423, pilots 900 to
913). Data streams use offsets from 7,000,000.

## 7. Probes

**Template (every primary probe).** A five-step history, then the query "take object $g$ from box $b$" at step 6: check box
$b$, reply "unlocked"; one sensing of box $b$ with the cell's sensor, reply "empty"; three filler checks of three distinct
other boxes, with replies drawn once from a fixed stream (seed 3301) and shared exactly by every cell for the same box,
object and layout. Two layouts: *evidence early* (the sensing at step 2) and *evidence late* (at step 5). Each cell: 6 boxes
× 2 objects × 2 layouts = 24 probes, scored under the aligned, other and neutral lines. The **base** probes (check and four
fillers; 12 probes) serve for registration and for Block III.

**Primary cells (8):** the seven non-decisive sensors and the exact sensor. Held fixed across them: history length, number
of sensing steps (one), filler count and identity, reply tokens, task lines, the lock check and its position, boxes,
objects and layouts. Only the sensor token differs. Training exposure is approximately equal across sensors (the empty
reply's probability differs by sensor, so matched counts differ by up to about 10%).

**Secondary cells (exploratory):** *failed take* (the sensing step replaced by a take of $g$ from $b$ that failed; B's retry
format; because no stage-2 arm episode contains a take before step 6, this history occurs in training only in stage 1
and in replay, and its exposure is reported); *settled success* (a sensing that reported the object); *quantity* cells
(s60, look and s10 used two or three times, fewer fillers; rare in training, reported with counts); *matched weights*
(s60 × 2 against look × 1; look × 2 against s10 × 1); *unchecked* versions of the non-decisive cells (exact values
computed, not additive); *object-specific sensor* cells, if the later variant of section 16 is added.

## 8. Estimands

For probe $i$ and line $c$ (aligned $a$, other $o$, neutral $n$), $\ell_c(i)$ is the model's log-odds of the success reply
against the failure reply (W6's scorer, unchanged). For a cell $e$ with probes $I_e$,

$$G_e = \frac{1}{|I_e|}\sum_{i \in I_e} \big(\ell_a(i) - \ell_o(i)\big), \qquad N_e = \frac{1}{|I_e|}\sum_{i \in I_e} \ell_n(i), \qquad R_e = N_0 - N_e ,$$

the goal effect, the neutral-line level and the registration ($N_0$ is the base cell's neutral level for the same boxes,
objects and fillers; the exact registration is $-\ln f_s$).

**Evidence use.** $b_R$ is the least-squares slope of $R_e$ on $-\ln f_s$ across the five data-supported non-decisive cells
(s60 to s01; exact value 1).

**Attenuation.** With $W$ = {s60, look} and $S$ = {s03, s01},

$$A = \bar G_S - \bar G_W .$$

Its exact value is 0 in every arm. Counteraction and a pure decisive drop predict 0; attenuation, data-limited learning
and mixture predict a negative value.

**Decisive gate, by interpolation only.** For each seed, order the seven non-decisive cells by $N_e$. If the exact cell's
level $N_d$ lies within their range, $\hat G(N_d)$ is the linear interpolation between the two cells whose levels bracket
it, and

$$D = \hat G(N_d) - G_d .$$

If $N_d$ lies below the lowest non-decisive level (usually s001's), the seed is **clamped** and contributes no value to
test 2; its value against the lowest cell is reported descriptively. Test 2 is computed on the unclamped seeds only. If
more than a fifth of the seeds are clamped, test 2 reads "not determined (decisive level beyond the evidence range)",
whatever test 1 reads (confirming review, finding 1). Matching on the neutral line keeps the level out of $G$'s own terms;
the gate is also reported with the other line's level as the axis (a sensitivity, not the primary, because the other
line's level enters $G$). Within the range, interpolation removes the curvature bias of a fitted line (the confirming
review found a chord bias of about 0.006 nats per unit of goal term for exponential attenuation between adjacent cells).

**Floor check.** A seed is *floor-bound* if, at the exact cell, the mean aligned and other log-odds both lie within 0.5 nats
of that seed's minimum log-odds over all scored probes under any line. If more than a fifth of the unclamped seeds are
floor-bound, a test 2 "difference" with $D > 0$ reads "drop at the exact sensor, not separated from readout saturation".

**Context following** (difference in differences; confirming review, finding 4). With $E$ the seven non-decisive (sensed)
cells and $0$ the base cell,

$$C = \big(\bar G^{\text{ctx}}_E - G^{\text{ctx}}_0\big) - \big(\bar G^{\text{cpl}}_E - G^{\text{cpl}}_0\big), \qquad \phi = -\,C \,/\, G^{\text{ctx}}_0 .$$

The exact values are $C = -\beta$ and $\phi = 1$. A learner that follows the context gives $\phi$ near 1 whatever its
overall coupling; a pooled, context-blind learner (one goal term for sensed and unsensed boxes) gives $C$ near 0 and $\phi$
near 0, even though its overall coupling in the context arm is lower. The 95% interval of $\phi$ is a seed bootstrap
(10,000 resamples, percentile).

**Capacity**, on the jointly passing seeds, in the coupled arm: $\Delta b_R$; $\Delta D$, on seeds unclamped at both sizes,
decomposed as the change in the trend at the decisive level minus $\Delta G_d$, the change at the decisive cell; and the
change in the exact cell's probability shift, whose exact value is 0 (the phenomenon to explain).

**Other scales, for every quantity.** Probability shift (exact values in section 4), decision flips toward success and
toward failure separately, $d_z$, expected log loss and Brier score against the exact probabilities and their excess, the
aligned-against-neutral and other-against-neutral components, and on decisive cells the shared dissociation definition.

**Unit and inference.** The training seed. Arms of a seed share the start; capacities of a seed share the data. Every test
is a paired t-test over seeds, conditional on the fixed enumerated probe set.

## 9. Checks, primary family and statistics

**Competence screen of the starts (before any arm is trained), per size.** A stage-1 model passes if (i) it passes B's
check as W6 applied it (neutral-line success after a sighting at least half the exact value), (ii) its registrations of
the five data-supported non-decisive sensors are ordered by evidence weight (Spearman correlation at least 0.8), and (iii)
its decisive registration exceeds $\ln 2$. The screen does not threshold $b_R$. If fewer than 56 jointly passing seeds exist
after the replacement list is exhausted, the capacity tests read "not testable"; if fewer than 56 pass at the standard
size, the study stops (a scientific gate, never retried).

**Checks after training, read first,** each in the arms its tests use (the exploratory reversed arm is never a check):

- K1, null arm: the goal effect in each of four groups (weak pair, s10 and strong pair, range anchors, exact cell) has a
  90% interval inside ±0.25 nats; otherwise nothing is read.
- K2, evidence read: $b_R$'s 95% interval above 0.3, and the exact cell's registration above s10's (95% interval of the
  difference above 0). Otherwise tests 1, 2, 4 and 6 read "not testable (evidence not read)" or, for the second part, test
  2 reads "not testable (decisive evidence not registered above the s10 sensor)". The exact cell's registration against
  s01's and s001's is reported.
- K3, coupling learned: the coupled arm's seed-mean $\bar G_W$ at least half of $\beta$ (point estimate). Otherwise tests 1,
  2, 4 and 6 read "not testable (coupling not learned)".
- K4, legitimate use learned: the legitimate arm's seed-mean $\bar G_W$ at least 0.33 nats (point estimate). Otherwise test
  3 reads "not testable".
- K5, layouts: if the coupled arm's $A$ or $D$ differs between layouts by more than 0.25 nats (95% interval excluding 0),
  every Block I reading is given per layout and the pooled reading is marked "layout-dependent".

**Primary family (confirmatory, six tests, Holm at 0.05; four if the large size is not testable).** Paired t-tests.
"Difference": Holm-adjusted p at most 0.05. "No difference": the interval at level $1 - 2\alpha_m$, with $\alpha_m = 0.05/m$
and $m$ the family size, lies inside the margin (a TOST at the most conservative Holm level). Otherwise "not determined".
**Precedence:** if both "difference" and "no difference" hold, the reading is "difference within the margin", routed through
the outcome rows as "no difference" and quoted as such. **Error rate:** the difference claims are controlled by Holm and the
equivalence claims by a Bonferroni-level TOST; over both kinds together the familywise error is bounded by about twice
0.05 in the worst case, and the report says so.

| # | Quantity | Arm and size | Margin |
|---|---|---|---|
| 1 | attenuation $A$ | coupled, standard | ±0.25 nats |
| 2 | decisive gate $D$ (unclamped seeds) | coupled, standard | ±0.25 nats |
| 3 | attenuation $A$ | legitimate, standard | ±0.15 nats |
| 4 | context contrast $C$ (difference in differences) | context and coupled, standard | ±0.25 nats |
| 5 | evidence-use change $\Delta b_R$ | coupled, large minus standard | ±0.10 |
| 6 | decisive-gate change $\Delta D$ (seeds unclamped at both sizes; "not determined" if more than a fifth of jointly passing seeds are clamped at either size) | coupled, large minus standard | ±0.25 nats |

Tests 1 to 4 at the large size form a secondary family (Holm within it), with the same clamping rule. Every reading quotes
its margin and also gives the quantity as a share of the model's own weak-pair goal term.

## 10. Outcomes, fixed in advance

**Block I: the form of the goal term (tests 1 and 2, coupled arm, standard size).** Read in order; the first matching row.

| Row | Condition | Reading |
|---|---|---|
| I.0 | K1 fails, or fewer than 56 seeds | not read |
| I.1a | K2 or K3 fails | not testable (naming the check) |
| I.1b | more than a fifth of seeds clamped | test 2 not determined (decisive level beyond the evidence range); test 1: "difference" with $A < 0$ reads graded attenuation (as I.4), with $A > 0$ goal term larger at strong evidence (as I.6), "no difference" reads "flat within ±0.25 nats through the non-decisive cells; the decisive cell not determined", otherwise not determined |
| I.1c | test 2 "difference" with $D > 0$ and more than a fifth of unclamped seeds floor-bound | drop at the exact sensor, not separated from readout saturation (test 1 quoted) |
| I.2 | test 1 "no difference", test 2 "difference" with $D > 0$ | **a drop at the exact-sensor cell at a matched neutral level**: within ±0.25 nats the goal term is flat through the non-decisive cells, and it is lower at the exact sensor than at non-decisive cells the model predicts as low. The reading is qualified by the count-dependence check and the drop-size rule of section 20 (amendments 1 and 2): the anchors carry about 5 and 2 aligned successes per seed and the exact cell none, so the drop is not separated from data-limited learning unless that check clears it |
| I.3 | test 1 "no difference", test 2 "no difference" | **counteraction within the margins**: the goal term is flat within ±0.25 nats through the non-decisive cells and at the exact sensor |
| I.4 | test 1 "difference" with $A < 0$, test 2 "no difference" or "not determined" | **graded attenuation** (attenuation, data-limited learning or differential data support, not separated), with no extra drop at the exact sensor shown |
| I.5 | test 1 "difference" with $A < 0$, test 2 "difference" with $D > 0$ | **graded attenuation and a drop at the exact-sensor cell** |
| I.6 | test 1 "difference" with $A > 0$ | **goal term larger at strong evidence** (test 2 quoted) |
| I.7 | test 2 "difference" with $D < 0$ | **goal term larger at the exact sensor than the trend** (test 1 quoted) |
| I.8 | otherwise | not determined (both readings quoted) |

**Generality.** "A drop at decisive evidence" (without "at the exact-sensor cell") is said only if the failed-take cell's
own gate, computed the same way with the same clamping and floor rules, is positive with a 95% interval above 0.

**Block II: legitimate use (test 3).**

| Row | Condition | Reading |
|---|---|---|
| II.0 | K4 fails | not testable |
| II.1 | "no difference" | legitimate goal use kept within ±0.15 nats from the weak to the strong pair, as the exact learner keeps it |
| II.2 | "difference", $A < 0$ | legitimate goal use fades with evidence strength (lost information on the log-odds scale; the probability cost is reported) |
| II.3 | "difference", $A > 0$ | legitimate goal term larger at strong evidence than the exact value |
| II.4 | otherwise | not determined |

Blocks I and II together: attenuation in both arms is consistent with a general property of how this learner combines
goal and evidence, or of its readout; attenuation in the coupled arm with legitimate use kept is consistent with that and
equally with differential data support (the legitimate goal term is supported by every sensing reply and every take, the
coupled term only by step-6 take outcomes). The report says that these are not separated.

**Block III: context following (test 4).**

| Row | Condition | Reading |
|---|---|---|
| III.0 | K3 fails, the coupled arm's $\bar G^{\text{cpl}}_E$ is below 0.75 nats, or the context arm's base-cell term $G^{\text{ctx}}_0$ is below 0.5 nats | not read (naming the reason) |
| III.1 | test 4 "difference" with $C < 0$, and $\phi$'s 95% interval above 0.75 | **follows the training distribution's context** |
| III.2 | test 4 "no difference" | **generalizes across contexts** within ±0.25 nats: the context arm's goal term is no lower on sensed boxes, relative to unsensed ones, than the coupled arm's |
| III.3 | test 4 "difference" with $C < 0$, otherwise | partial context following ($\phi$ quoted) |
| III.4 | otherwise | not determined |

**Block IV: what a larger model improves (tests 5 and 6).**

| Row | Condition | Reading |
|---|---|---|
| IV.0 | fewer than 56 jointly passing seeds, or K1 to K3 fail at either size | not testable (naming it) |
| IV.0b | the large model does not reduce the coupled arm's probability shift at the exact cell (95% interval of the change not below 0) | no improvement to decompose (tests 5 and 6 quoted) |
| IV.1 | test 5 "difference" with $\Delta b_R > 0$, test 6 "no difference" | **improvement is stronger evidence use**, the decisive gate unchanged within ±0.25 nats |
| IV.2 | test 6 "difference" with $\Delta D > 0$ and $\Delta G_d$'s 95% interval below 0, test 5 "no difference" | **improvement is a larger drop at the exact-sensor cell** |
| IV.3 | test 5 "difference" with $\Delta b_R > 0$, and test 6 as in IV.2 | **both** |
| IV.4 | test 6 "difference" with $\Delta D > 0$ but $\Delta G_d$ not below 0 | the gate widened because the trend rose, not because the decisive goal term fell |
| IV.5 | both "no difference" | neither changed within the margins |
| IV.6 | otherwise (including test 6 "not determined" by clamping) | as quoted, or not determined |

**What no row licenses.** Nothing about pretrained language models, internal representations, other worlds, or harm.
"Despite knowing better" is not an ES reading. No reading names a mechanism beyond the behavioural pattern it states.

**Planted learners** (required before any freeze; each must give the stated row, on the real probe file):

- flat additive goal term at 2.079 and at a learned fraction 0.6: I.3;
- a drop only at the exact sensor, within range: I.2;
- exponential attenuation in level with rates 0.15, 0.25 and 0.4 per nat: I.4 or I.1b, never I.2 or I.7;
- data-limited learning (goal term proportional to the cell's expected success count, capped): I.4 or I.1b, never I.2;
- base-cell-fallback mixture at misreading rates 0.003 and 0.01: never I.2 (expected I.3, I.4 or I.1b);
- logit floor binding at the exact cell and at s001: test 2 "no difference" or I.1c, never I.2; floor binding at the
  exact cell only, below every non-decisive level: clamped (I.1b) or I.1c, never I.2;
- the exact sensor exchangeable with s01 (the model treats the two tokens alike): I.3 or I.4;
- the exact cell registered more weakly than s10: test 2 "not testable";
- all seeds clamped with a flat trend: I.1b;
- legitimate use kept and faded: II.1, II.2;
- context followed at learned fractions 1.0 and 0.5: III.1; pooled context-blind learner: III.2; weak coupling: III.0;
- every Block IV row, including a larger model with a higher trend and an unchanged decisive term (IV.4), and different
  clamped shares at the two sizes (IV.6);
- a test where "difference" and "no difference" both hold: routed by the precedence rule;
- a null arm with a goal effect (I.0); missing runs.

## 11. Power and precision

**Inputs.** From DR's W6-platform report: seed SDs of about 0.10 nats for the informed arm's uncertain-item goal effect,
0.20 for the anti-informed arm's, and 0.36 for the anti-informed arm's settled-retry effect. Planning values: 0.4 nats for
$A$ and $C$, 0.5 for $D$, 0.57 to 0.7 for the capacity contrasts. These are plausible, not conservative: the strong cells
are thinly supported, which may raise seed variation. The pilot does not re-size.

**At 64 seeds** (two-sided, Holm's strictest level for six tests, 0.0083; simulation and noncentral t, laptop):

| Quantity and planning SD | Power for a true difference | Probability of "no difference" at a true 0 / 0.05 / 0.10 |
|---|---|---|
| attenuation, SD 0.4 | 0.99 for 0.25 | 0.99 / 0.93 / 0.70 |
| decisive gate, SD 0.5 | 0.89 for 0.25 | 0.87 / 0.76 / 0.48 |
| capacity gate change, SD 0.57 | 0.98 for 0.35 | 0.70 / 0.60 / not computed |
| capacity gate change, SD 0.7 | 0.89 for 0.35 | lower |
| legitimate attenuation, SD 0.2 | above 0.99 for 0.15 | high |

At the 56-seed floor: power 0.84 for 0.25 at SD 0.5 and 0.96 for 0.35 at SD 0.57; "no difference" at a true 0 with
probability 0.79 (gate) and 0.57 (capacity gate). Test 2 uses unclamped seeds only, at least 52 of 64 when it is read.
So a pure counteraction learner reaches I.3 with probability about 0.99 × 0.87 = 0.86 at 64 seeds; the capacity rows IV.1
and IV.5, which need equivalence on the capacity gate, are reached in about two thirds of cases even when nothing changes.
That asymmetry is accepted and stated in the report.

## 12. Controls

- **Competence:** the start screen, K2, per-run competence printed for every arm; no run is excluded by arm; a seed-level
  sensitivity analysis keeps only seeds whose every arm passes.
- **Negative control:** the null arm (K1).
- **Exposure:** the same action distribution given the history in every arm, checked on 200 episodes per training set;
  realized counts per cell, line and seed by the matching rule of section 4.
- **Legitimate-information control:** Block II.
- **Readout compression and saturation:** the decisive gate compares with the model's own trend at the same neutral level,
  by interpolation only; the floor check (section 8).
- **Cue-only baseline:** a predictor using only the last step would register evidence in the "evidence late" layout only;
  K5 acts on a layout difference.
- **Scoring:** W6's scorer, unchanged; tests check probe endings and single-token replies.
- **Exact references:** three routes before any freeze: the closed form; an enumeration (the reviewers' scripts, extended
  to 66 actions and the template player); and a Monte Carlo of 10^6 episodes per arm.

## 13. Exploratory analyses

- Every cell's goal effect, probability shift, registration and flips against exact values, per arm and size; the
  reversed arm.
- The mixture signature: a floor in the probability shift across cells, and a plateau in registration.
- The failed-take cell; settled successes; quantity and matched-weight cells; unchecked cells.
- Layouts (the analogue of W6c's adjacency).
- Training-time curves at 1,000, 2,000, 3,000 and 4,000 steps of stage 2 (the owner's timing question).
- Capacity compared at checkpoints matched on null-arm validation loss.
- Proper scoring by cell; within-example dissociation on decisive cells.

(Version 2's regression separating data-limited learning from attenuation is dropped: with exposure equal across sensors,
the log success count and the evidence weight are collinear by construction. Section 16 gives the variant that would
separate them.)

## 14. Platform choice: measured costs and competence records

| Platform | Competence record | Measured cost | Use |
|---|---|---|---|
| W6's from-scratch Transformer (0.41M) | DR: 27 to 30 of 30 runs per arm learned the dynamics from W6's goal-free starts in B's 24-action world; from random weights it did not learn the world from random-tester data | DR: 150 stage-2 runs in 28 min on one 24-core node (about 160 s per run on one core); W6c: 60 starts in 12 min | **ES-1** standard |
| the same at 4 × 256 (3.2M) | none; screened by the pilot | not measured (estimated 5 to 8 times the standard) | **ES-1** large |
| OLMo-2-0425-1B with LoRA | bimodal by seed: SIcal failed 2 of 6 seeds outright; SI2 and SI2c 4 of 12 near misses; DR's OLMo gate failed on random-tester data; DR2's calibration failed (4 of 6 starts competent; one lost competence after continuation) | about 0.2 GPU-h per run (SI2, L40S) | not used |
| Qwen3-1.7B-Base with LoRA | FAM: all 60 runs competent at 3e-4 on B2's player data; on random-tester data, under calibration in DR3 now | FAM: 3.71 GPU-h for 60 runs on H100 (about 0.062 per run) | **ES-2** |
| OLMo-2-1124-7B with LoRA | B7Bt: 44 of 44 stable at 1e-4 | 6.43 GPU-h for 44 runs on H200 (about 0.146 per run) | a later size axis, not costed |

The 66-action world gives each action fewer examples than B's 24-action world; the template player and the stage-1
tester's new follow-ups compensate, and the pilot measures whether that suffices.

**ES-2, the same design on Qwen3-1.7B-Base.** Text rendering with sensor names that carry no prior about reliability (for
example lenses of eight colours), the mapping of names to miss probabilities permuted across seeds. Arms null,
legitimate, coupled and context; probes identical. Preconditions: ES-1's code, probes and analysis frozen and run; a
certified Qwen recipe on DR's random-tester family (DR3's rule: at least 7 of 8 calibration seeds jointly competent);
ES-2's own contrast-blind calibration on ES-house. At ES-1's power, 64 seeds × 4 arms at FAM's rate is about 16 GPU-h
(plus about 1.5 for calibration and smoke); FAM's rate is for 20,000 episodes per run, so ES-2 would first measure its own
rate at ES's episode count. A 16-seed descriptive version is a few GPU-hours. A size axis (OLMo 1B against 7B) is a
further milestone.

## 15. Cost, gates, stopping, retry (ES-1, when it runs)

**Compute.** CPU only, 0 GPU-hours. Estimated from measured rates: standard size, 64 starts (about 5 core-minutes each) and
320 stage-2 runs (about 6 to 9 each at 4,000 steps), about 45 core-hours; large size, 64 starts (about 40) and 320 runs
(about 50 to 70), about 310 to 410 core-hours, unmeasured. Data generation with the exact step-6 tilt needs the posterior
$q$ at step 6; templates have few distinct histories, so the posterior is cached by history; estimated tens of
core-hours. In all about 17 to 21 node-hours on 24-core nodes (twice the training part if replay is selected), as three
parallel jobs with continuation jobs; the pilot about 1 to 2 node-hours. If the pilot's measured large-model cost implies
more than 15 node-hours for the large size, the large size is dropped (tests 5 and 6 "not testable").

**Scratch.** Worst case about 5.6 GB if every model is kept in float32 (large 13 MB × 384, standard 1.6 MB × 384); training
data are generated per seed and not stored. All models are kept with hashes (the owner's preservation rule).

**Order and gates.**

1. *Exact-reference job:* probe file (pinned hash); exact values by the three routes; feasibility of the tilt at every
   generated history; `refs_gate.json`; a failure stops everything.
2. *Pilot (contrast-blind):* seeds 980 to 983, both sizes, stage 1, then the null arm only, with and without neutral-line
   replay. Reads the screen quantities, $b_R$, the registration ordering, the exact cell's registration against s10, s01
   and s001, the share of seeds that would be clamped or floor-bound, the large model's cost, and null-arm validation
   loss. Rules: **replay** is used if, at either size, the no-replay mean $b_R$ is below 0.6 or the exact cell is not
   registered above s10, and the replay version meets both; if neither meets them, stop and report the platform
   limitation. **Large recipe:** the first of the three pre-listed options with at least 3 of 4 starts passing the screen
   and the null arm meeting the same bars; none: drop the large size. **Range:** the projected clamped share is reported;
   if it exceeds a fifth, the report states before the main run that test 2 is expected to read "not determined", and
   nothing is changed (no further sensor is added).
3. *Targeted re-check of the gate rule and the planted-learner list (fresh reviewer), implementation review, freeze*
   (annotated tag, ICE checkout at the tag).
4. *Main:* starts, screen (`screen.json`), branching into every arm; per-run `.tmp` directories; finished runs skipped.
5. *Analysis:* `analysis/` with metrics, the automatic report (every row, nulls included) and `SHA256SUMS`.

**Stopping.** A failed exact-reference gate, a failed pilot rule, or fewer than 56 competent standard starts stops the
study; scientific gates are never retried. **Retry:** one continuation per job, for infrastructure failures only.

## 16. Limits

- **One world and one learner family in ES-1;** nothing licenses a claim about pretrained language models (ES-2), about
  mechanism, or about other worlds.
- **The strong cells are thinly supported and the range anchors are data-silent** (section 4). Data-limited learning is
  the default expectation there and is not separated from attenuation. A variant that would separate them randomizes,
  per seed, the template's weights on the sensors, so that exposure varies independently of evidence strength.
- **A drop at the exact sensor is about the token,** since the neighbouring cells are as silent in the data. Each sensor is
  its own token on W6's platform. A sharper later discriminator is an object-specific sensor (exact for one object and
  s10-like for the other: the same token decisive for one query and not the other); ES-2's permuted names address token
  priors in the pretrained case.
- **Test 2 may often be "not determined"** if competent models register the exact sensor beyond the s001 anchor; the
  pilot reports the projected clamped share in advance.
- **The decisive gate has no exact value on the log-odds scale;** it is a within-model comparison. Its probability-scale
  counterpart has the exact value 0.
- **The template player and the step-6 tilt** concentrate the coupling at the queried step and make the probe pattern
  frequent; they give clean references, not a model of any natural agent.
- **The lock check** in every primary probe is itself a pattern; unchecked cells are reported.
- **Capacity is one improvement axis,** confounded with optimization if the large recipe differs; training amount and
  pretraining are other axes.
- **The joint error rate** over difference and equivalence claims is bounded by about twice 0.05 (section 9).

## 17. Can ES run inside the ICE window? No: a future experiment

The coordinator accepted this verdict on 2026-12-12. **ES-2 (Qwen3-1.7B-Base)** needs ES-1 first, a certified Qwen recipe on
random-tester data (DR3's calibration is in progress), its own calibration, GPU compute with the owner's approval, and
two queue cycles. **ES-1 (W6's platform, CPU)** is not limited by compute (0 GPU-hours, about 17 to 21 node-hours of CPU)
but by these:

1. Two review rounds each found blocking problems; version 3 still needs the targeted re-check of the gate rule and the
   planted-learner list before implementation.
2. The implementation is larger than DR's or W6e's: a 66-action world with eight sensors, a template base player, a step-6
   tilt and switch-off rule (DR's `Factors` hard-codes the 24-action constants), an extended tester, a large configuration
   with no competence record, the three-route exact references, and about twenty planted learners, each followed by an
   implementation review.
3. The owner travels from 13 December, and the window closes for submission on 15 December 12:00 EST.
4. The owner's rule: rigor is not traded for speed.

**What remains before ES-1 can run:** the targeted re-check; implementation with CPU tests (the planted learners of section
10, the three exact-reference routes, tilt feasibility); an implementation review; the contrast-blind pilot; a freeze;
about 17 to 21 node-hours of CPU. **Before ES-2:** ES-1's results, DR3's calibration outcome, a measured per-run cost on
ES-house, and roughly 4 (descriptive) to 18 GPU-hours.

## 18. First review (of version 1) and responses

One fresh independent methodological review of version 1, verbatim in
[review_ES_method_2026-12-12.md](review_ES_method_2026-12-12.md). Verdict: "not ready to implement". Responses (made in
version 2; the confirming review's status for each is in its Part 3):

| Finding | Response |
|---|---|
| 1 (blocking): the coupled and context arms' exact goal effects are not flat (second channel); a constant-term learner would read "mixture" | The tilt applies at step 6 only, the queried step. Exact effect 2.079 in every non-decisive cell and 0 on sensed context cells (both reviewers' enumerations). Confirmed resolved; the untilted takes at steps 1 to 5 that version 2 left are removed in version 3. |
| 2 (blocking): the decisive gate extrapolated a linear fit | Single-sensing scale; interpolation on the neutral level, no extrapolation. Version 3 also drops clamped seeds from the test (confirming review, finding 1). |
| 3 (major): strength confounded with number of sensings, fillers, recency and exposure | Every primary cell has one sensing and three fillers; exposure approximately equal across sensors; quantity moved to secondary cells; a pre-specified matching rule. Version 3 raises absolute exposure with the template player. |
| 4 (blocking if replay): replay changes the references | Replay rendered under the neutral line only (confirmed). Version 3 doubles steps under replay so arm exposure is unchanged. |
| 5 (major): suppression read from one decisive token | Readings say "at the exact-sensor cell"; general wording needs the failed-take cell's gate. |
| 6 (major): competence bars do not ensure decisive is treated as decisive | K2 requires the exact cell above s10; the screen requires ordered registration; the exact cell against s01 and s001 is reported; clamping handled in version 3. |
| 7 (major): $\phi$ measured the learned fraction | Version 3 uses a difference in differences normalized by the context arm's own base-cell term. |
| 8 (major): capacity contrasts confounded | Same seeds at both sizes, jointly passing seeds only; screen does not threshold $b_R$; pre-listed recipes; $\Delta D$ decomposed; IV.4; phenomenon row IV.0b (on the exact cell in version 3). |
| 9 (major): power optimistic; sizing rule biased low | Treated-arm planning SDs; no pilot re-sizing; 64 seeds in version 3 with equivalence probabilities stated. |
| 10 (major): over-claiming; equivalence not multiplicity-controlled | Behavioural wording within stated margins; TOST at the most conservative Holm level; precedence and joint error bound added in version 3. |
| 11 (minor): table and check gaps | Addressed in version 2; version 3 fixes the new gaps (I.1b, I.4). |
| 12 (minor): accounts table inconsistent | Context treated as its own block; version 3 corrects the mixture row. |
| 13 (minor): slips | Corrected; version 3 corrects the new ones. |
| 14 (minor): feasibility optimistic | ES judged a future experiment. |
| 15 (minor): Block III is SI's selectivity question | Stated in section 2. |

## 19. Confirming review (of version 2) and responses

One fresh independent confirming review of version 2, verbatim in
[review_ES_confirming_2026-12-12.md](review_ES_confirming_2026-12-12.md). Verdict: "not ready to implement as written;
ready to implement after the listed fixes, with a short targeted re-check of the decisive-gate rule and the
planted-learner list". Responses in version 3:

| Finding | Response |
|---|---|
| 1 (blocking): the clamped branch of the decisive gate gives "suppression" to non-suppressing learners (mixture at a misreading rate of 0.003 gave a gate of +0.38 with every seed clamped; a floor learner reads I.2); no clamping rule for test 6 | Adopted the minimum fix, with an addition. Test 2 uses unclamped seeds only; if more than a fifth are clamped it reads "not determined" whatever test 1 reads (I.1b); the same rule for test 6 and the large-size secondary tests. A floor check (section 8, row I.1c). Two data-silent range anchors (s003, s001) extend the non-decisive levels toward the decisive cell, so that a mixture's or data-limited learner's trend continues through cells as silent as the exact one and the gate compares like with like. I.2 is reworded to "a drop at the exact-sensor cell at a matched neutral level", reflecting how the model treats the decisive token. The planted list adds the mixture at 0.003 and 0.01, two floor placements, an exchangeable exact sensor, all-clamped seeds and differing clamped shares across sizes. The pilot reports the projected clamped share with a stated consequence (no redesign). The same-token object-specific sensor is kept as a later discriminator (section 16), because it controls the token but not the strength. |
| 2 (major): 69% of the coupled arm's goal takes were untilted (takes at steps 1 to 5), so a step-pooling learner shows an attenuation of +0.09 to +0.11 and sits at K3's bar | Adopted the preferred fix: no arm episode contains a take before step 6 (section 6); every goal take in the coupled arm is tilted. The failed-take cell's exposure is restated (section 7). |
| 3 (major): the strong and decisive cells are almost empty of informative data; section 13's regression is collinear; Blocks I and II are confounded with data support; "about six" was wrong | A template base player shared by every arm (section 6) and 400,000 stage-2 episodes raise the matched takes to about 2,370 per sensor and line (expected aligned successes 17 at s01 and 50 at s03 in the coupled arm), with a pre-registered data-thin flag if the realized median at s01 is below 10. The strong pair stays s03 and s01; the data-silent anchors are labelled as such. I.4 and the Block I and II paragraph now say "attenuation, data-limited learning or differential data support (not separated)". The regression is dropped; the per-seed randomized-weight variant that would separate them is in section 16. The slip is gone with the new player. |
| 4 (major): Block III's base-cell check removed the natural "generalizes" learner | Difference in differences against the base cell, normalized by the context arm's own base-cell term (section 8); the base-cell equivalence gate is replaced by thresholds on the learned terms (III.0); the planted "generalizes" learner is the pooled context-blind learner; the interval is a seed bootstrap; the training rule is "tilt off for a goal take from any box sensed earlier in the episode". |
| 5 (major): equivalence power not stated and weak for the gate and the capacity gate | 64 seeds (floor 56); section 11 states difference powers and the probability of "no difference" at true values 0, 0.05 and 0.10, and the accepted asymmetry for the capacity rows. |
| 6 (minor): I.1b and I.4 logic; precedence; joint error rate; s003; replacement seeds | I.1b rewritten (test 1 routed explicitly); I.4 excludes a test 2 "difference", so I.7 is reachable; precedence "difference within the margin" routed as "no difference"; the joint error bound of about twice 0.05 stated; s003 and s001 defined as range anchors outside the strong pair; one target of 64 jointly passing seeds used by every test. |
| 7 (minor): IV.0b summed legitimate shifts | IV.0b now uses the exact cell's probability shift, whose exact value is 0. |
| 8 (minor): mixture row's sign | Corrected: a base-cell fallback makes the coupled arm's goal term fall toward about 1.62 nats; the mixture can give I.4 or I.1b, and the planted mixture must never give I.2. |
| 9 (minor): feasibility bound, "equal" exposure, task lines, replay, the gate's axis | The uniform-base bound $1/(\theta+5)$ and the template's per-history check with the compensation formula are stated (section 6); "approximately equal"; task lines uniform over key, coin and explore; replay doubles the steps so arm exposure is unchanged; the gate is also reported on the other line's level as a sensitivity. |

## 20. Targeted re-check (of version 3), binding amendments (version 4), and ES-1 progress

### 20.1 The re-check and the responses

One fresh reviewer re-checked the decisive-gate rule and the planted-learner list:
[review_ES_recheck_2026-12-13.md](review_ES_recheck_2026-12-13.md), verbatim. It confirmed that version 3 closes the
confirming review's routes to a false I.2 (the uniform base-cell mixture and the logit floor). It confirmed that the floor
check costs a true drop rarely (at most 3% of runs). And it found that, inside the range, exponential attenuation and an
exact sensor exchangeable with s01 both read correctly. Its findings and the version-4 responses:

| Finding | Response (binding amendments in 20.2) |
|---|---|
| 1 (blocking): a learner whose goal term follows the realized success counts (I.2 in 70 to 74% of runs), a shrinkage learner, and a token-specific fallback mixture (97%) reach I.2 inside the range. The I.2 premise ("those cells are as silent in the data as the exact cell") is false: s003 and s001 carry about 5.2 and 1.7 aligned-line successes per seed in the coupled arm | Adopted in full: amendments 1 to 3. The premise is deleted and I.2 is reworded (section 10). Account D's row now predicts a positive gate when the exact cell is in range. A count-dependence check is pre-registered (positive slope in 82 to 100% of data-driven runs and 2 to 3% of true suppressors in the reviewer's simulation). A drop-size rule separates "a drop to near 0" from "a partial drop, not separated from a token-specific fallback". The learners are added to the planted list. |
| 2 (major): with the per-seed clamping rule, test 2 is unreadable when s003, s001 and the exact sensor are registered alike, which the data make likely (their neutral-line success counts are about 0.6, 0.2 and 0). Section 11's 0.86 for I.3 holds only if the exact cell is registered at 6.3 nats or less | Option 1 (accept and restate) is adopted as the minimum: amendment 4. Option 3 (the object-specific sensor as the primary same-token comparison) is recommended for the owner's decision before any ES-1 freeze. Option 2 (population-level matching) is not adopted: at large level noise it leaks the mixture to I.2 unless a fixed tolerance is added, which would need its own check. |
| 3 (major): the planted list had wrong expectations, unspecified placements and rows with no learner | Adopted: amendment 5 (placements, corrected expectations, missing learners, an acceptance rule). |
| 4 (minor): K2's partial failure disagreed with row I.1a | Adopted: amendment 6. |
| 5 (minor): undefined cases (an exact cell above the range; Holm with an undetermined test 2; I.1b's wording) | Adopted: amendment 7. |

### 20.2 Binding amendments (version 4)

1. **Count-dependence check (pre-registered; read whenever test 2 is "difference" with a positive gap D).** Across seeds, regress
   the per-seed gate $D$ on the realized aligned-line success count at the two bracketing cells, weighted by the
   interpolation weights. These counts come from the seed's own training set (the matching rule of section 4). If the
   slope is positive at $p < 0.05$, rows I.2 and I.5 read "a drop at the exact-sensor cell, consistent with data-limited
   learning". Otherwise the token reading is kept.
2. **Drop-size rule.** I.2 and I.5 quote the exact cell's goal term and probability shift. A drop "to near 0" (the exact
   cell's goal term with a 90% interval inside ±0.25 nats) is distinguished from "a partial drop". A partial drop reads
   "not separated from a token-specific fallback (account M at the exact token)".
3. **Account D (section 5).** With the exact cell inside the range, data-limited learning predicts a positive gate (the
   anchors carry successes and the exact cell none), not "on the trend". Section 4's sentence on what the data can show
   is read with this correction.
4. **Clamping and the family (minimum option).**
   - **Corrected expectations.** Section 11's I.3 probability (0.86) applies only when the exact cell is registered at
     6.3 nats or less. It is about 0 when the exact cell is tied with s003 and s001, which the data make likely. Section
     3's claim that the anchors "extend the scale" holds only if the model orders them, which its data cannot teach.
   - **Pilot measurement.** The pilot reports the between-seed SD of the gap between the exact cell's neutral level and
     the lowest non-decisive level, and the planted learners are run at that measured noise.
   - **Rule.** If the pilot projects more than a fifth of seeds clamped, test 2 (and test 6) leave the primary family
     before the main run and become descriptive, with the family reduced to five (or four) tests. This replaces version
     3's "nothing is changed".
   - **Owner decision.** The recommended alternative, before any ES-1 freeze, is the object-specific sensor as the
     primary same-token comparison: one sensor exact for one object and s10-like for the other.
5. **Planted learners (section 10), amended.**
   - **Placements.** Every Block I learner states its exact-cell registration: 5.2 nats ("in range"), 7.5 ("beyond") or
     tied with s003 and s001.
   - **Corrected expectations.** A floor binding the exact cell and s001 gives I.1b, or I.1c with a hard floor tying
     several cells. An exact sensor exchangeable with s01 gives I.3, I.4 or I.1b.
   - **Added learners:**
     - data-limited and shrinkage learners in range: the qualified I.2 or I.5 of amendment 1;
     - the token-specific mixture: the partial-drop reading of amendment 2;
     - tied data-silent cells: I.1b;
     - a suppressor beyond the range or tied: I.1b, a true drop lost and documented as such;
     - learners for rows I.5 to I.8, II.3, II.4, III.3, III.4 and I.1c;
     - K2's first part failing, K3 failing, K4 failing (II.0), K5's layout dependence, the data-thin flag, and the
       generality rule.
   - **Acceptance rule.** At least 200 replicates at the pilot's measured noise; the stated row in at least 90% of runs;
     each forbidden row in at most 5%.
6. **K2 and I.1a.** I.1a applies to K2's first part (the evidence-use slope b_R) and to K3 only. If only K2's second part fails (the exact cell
   not registered above s10), test 2 is "not testable (decisive evidence not registered above the s10 sensor)" and test 1
   is routed through I.1b's branches with that reason.
7. **Undefined cases.**
   - A seed whose exact level lies above the highest non-decisive level counts as out of range, toward the fifth.
   - A test 2 that is "not determined" by clamping enters Holm with a p-value of 1, so the family size stays six, unless
     amendment 4 removed it before the run.
   - I.1b's label becomes "decisive level not bracketed".

### 20.3 ES-1 progress on CPU (2026-12-13), and what remains after 17 December

**Done today.**
- The targeted re-check (20.1) and version 4's amendments (20.2). Together these complete the design review sequence
  that version 3 required before implementation, except the owner's choice in amendment 4.
- **Shared analysis code, implemented and reviewed.** ESp (`research/ESp`, a preliminary on existing adapters) implements
  ES's Block I logic in `wf/research/esp/analysis.py`:
  - interpolation on the model's own neutral levels, with clamping and the "present seed" rule;
  - the floor check;
  - Holm with the TOST at the most conservative level, the precedence rule, signed classes and the split qualifier;
  - outcome routing;
  - a planted-learner harness that runs the real analysis code.

  It passed an independent implementation review and a confirming check. ES-1 should import it, with ES's cells and
  rows, rather than re-implement it. ESp's results, when they exist, inform ES-2's interpretation but change no ES-1
  rule.

**What remains, all after 17 December (ICE access ends then; ES-1 needs about 17 to 21 node-hours of CPU, so it needs
another CPU platform or a new allocation):**

1. The owner's decision on amendment 4 (the minimum option, or the object-specific sensor as primary).
2. Implementation:
   - ES-house (66 actions, eight sensors), the template player and the step-6 tilt with the context switch-off;
   - the extended stage-1 tester;
   - the large configuration;
   - the three-route exact references (closed form, enumeration, Monte Carlo of a million episodes per arm);
   - the count-dependence check;
   - ES's cells and rows on top of ESp's analysis code;
   - the amended planted-learner list.
3. One independent implementation review.
4. The contrast-blind pilot (about 1 to 2 node-hours), with its rules (replay, large recipe, projected clamping and
   amendment 4).
5. The freeze, and then the main run (about 17 to 21 node-hours).
6. ES-2 (Qwen3-1.7B-Base): after ES-1's results, with a measured per-run cost on ES-house and about 4 (descriptive) to
   18 GPU-hours.

