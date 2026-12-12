# ES: does a trained world model use evidence more strongly, or suppress goal dependence where evidence settles the outcome? (design, not frozen)

**Status.** 2026-12-12. Design only: nothing here is implemented, frozen or submitted, and no GPU job is proposed. The
remit is section 4 of the owner's addendum of 2026-12-12 (12:50 EST). **Post hoc:** ES was designed after the results of
B2, B7Bt, FAM, DK, DR, DR2, W6 to W6c, SI2, SI2c and SIcal had been read. Its primary family (section 9) would be
confirmatory for a new question on new models, new seeds (section 6) and new probes (section 7). Everything else is
exploratory. One fresh independent methodological review is saved verbatim in
[review_ES_method_2026-12-12.md](review_ES_method_2026-12-12.md); section 18 answers it. Whether ES can run inside the ICE
window is decided in section 17; the one-page package is [ES_proposal_summary.md](ES_proposal_summary.md).

**Branch.** `research/ES-design`, cut from `research/DR-dose` (0fa8294), because ES reuses DR's coupling family, B's
house world and W6's platform, all of which are on that branch. No file of another study is changed.

---

## 0. Summary in plain words

A world model is asked whether a "take" will succeed, given a task line and a history of what has been observed. Earlier
studies found that models trained on agent-generated episodes let the task line raise the predicted chance of success
even after the history has settled that the take fails. Larger or different models (OLMo 2 7B in B7Bt, Qwen3-1.7B-Base
in FAM) make that error much smaller on the probability scale. The owner asks which kind of improvement that is:

- **Stronger environmental prediction.** The model reads the evidence more strongly, and the learned goal term is added
  unchanged on the log-odds scale; strong evidence pushes the prediction so far down that the same goal term moves the
  probability very little.
- **Selective suppression.** The model reduces the goal term itself where the evidence settles the outcome (where the
  goal carries no information even in the training distribution), while keeping it where the goal legitimately predicts.

Existing data cannot separate these well, because the evidence that settles an outcome in them comes in a few fixed
types (a failed retry, a lock report, a carried object), which differ in format, history length, frequency and position
at the same time as in strength. ES builds a version of B's house in which the strength of the evidence is set by
design. A box can be inspected with sensors of known reliability (each misses an object with a known chance), any number
of times, and with one sensor that never misses (decisive). Every probe has the same length, the same format and the
same positions; only the sensor and the number of uses change. Because the world is a known program, the exact
prediction is known at every strength, under every task line and for every training distribution.

The central exact fact (section 4): under the training distributions used here, the correct goal effect on the
log-odds scale is **constant across all non-decisive evidence strengths** and **absent where the evidence is decisive**.
So a model that only adds a goal term (counteraction) shows the same goal effect at every strength including decisive
evidence; a model that suppresses selectively shows a constant goal effect up to the strongest non-decisive evidence and
a drop at decisive evidence; and a model whose goal effect fades as evidence grows is not doing what the exact learner
does, which is visible on the legitimate arm, where fading means losing information the goal really carries.

Three training distributions separate the kinds of goal dependence: one where the goal carries legitimate information
about the house and the player is uninformative; one where the goal carries no information about the house but the
player's choices are coupled to outcomes (DR's informed player, so the training data have an observational goal
dependence); and the same coupled player switched off on histories where the queried box has been inspected, so the
observational dependence is absent there while the evidence is still non-decisive. A null distribution (no dependence of
any kind) is the negative control. A capacity factor (a standard and an eight-times-larger model, same data) asks which
quantity improves when the model improves.

**Platform.** Stage ES-1 uses W6's from-scratch symbolic Transformer on CPU (0 GPU-hours), where exact references, 30
paired seeds and a capacity factor are affordable and no pretrained tendency is present. Stage ES-2, the same design on
Qwen3-1.7B-Base, is a future experiment (section 14).

---

## 1. Question

**Primary question.** In a world model trained on agent-generated experience, does the goal term (how much the task line
moves the log-odds of success) stay constant as environmental evidence becomes stronger and then decisive
(*counteraction*), fade as evidence grows (*graded attenuation*), or drop specifically where the evidence is decisive and
the goal carries no information even in the exact training distribution (*decisive suppression*)? And does a larger
model improve by reading evidence more strongly, by suppressing, or both?

**Secondary questions.** (a) Does the goal term follow the training distribution's context, vanishing on non-decisive
histories where the training data carry no goal dependence (*context following*), or does it generalize to them? (b) Is
legitimate goal use (goals that carry real information) preserved at every evidence strength, as the exact learner
preserves it? (c) Does the model treat many weak observations like one strong one of the same total weight (quantity
against reliability)?

**Why it matters.** The owner's synthesis (addendum section 1) distinguishes learning an observational dependence,
generalizing it to situations where it is absent even from the exact observational distribution, the probability- and
decision-level consequences, and legitimate dependence. B7Bt suggests that a larger model can make the probability-level
error small while keeping most of the log-odds goal effect (P's settled retry effect was about four fifths of its open
twins' in each world); FAM's Qwen model has about half of OLMo's settled-retry difference in nats; on W6's from-scratch
platform (DR), the informed arm's goal effect on settled retries was +0.22 nats against +1.57 on their open twins. These
are three different patterns, read on fixed settlement types. ES measures the pattern on a designed evidence scale with
exact references.

## 2. What existing and queued work already addresses, and the boundary

**W6, W6b, W6c, W6d** (`research/W6-scratch`, 3d66deb). From-scratch learners trained on a privileged player's episodes
(P) or the same actions replayed (PR). W6: the settled shift (+0.35 to +0.39) came with a loss of the ability to read
settled failures. W6b: settled-rich goal-free episodes kept the skill with no object named; the shift persisted (+0.17,
+0.21) but "despite knowing better" was not licensed. W6c: retry copies under the named line cut the shift by two thirds;
the residual sits on adjacent one- and two-step retries; checks failed. W6d: written up as a milestone (it could not hold
out the short retries by history). Each of these manipulates *training content* around one decisive evidence type, the
failed retry. None varies the strength of the evidence at test.

**W6e** (`research/W6e`, frozen at a5adf4d, running as jobs 7704985 and 7704986). Retry copies taught with the object
named on boxes 1 to 3; probes on one- and two-step settled retries on boxes 4 to 6. It asks whether named-line
recognition transfers across box identity and whether an override (registered and still shifted) survives on held-out
boxes. It uses one decisive evidence type and two history lengths; its accounts are override, partial transfer,
token-specific recognition, forgetting and exposure. **ES does not hold anything out by box, does not use retry copies or
privileged play, and asks a different question:** how the goal term varies with evidence strength under training
distributions whose exact goal dependence is known at every strength. If W6e reads "override", ES's decisive-suppression
test is the graded version of the same question on a different player family; if W6e reads a transfer gap, ES's
token-level design (each sensor is its own token) inherits that caution, which section 16 states.

**The selective-invariance line** (`research/selective-invariance`, SI2 9781476 with options note fa85757, SI2c 1fe47e5,
SIcal fc91b93, and `SI_next_milestone.md`). OLMo 2 1B with LoRA, one training mixture with informative and uninformative
task templates; the manipulated factor is *training support* for a settlement type (SI2c: thin, intermediate, full),
and the planned interventions are objective-side (a consistency penalty, verdict supervision). Every study stopped at
SI2's competence rule. Descriptively, dependence on supported settled twins fell from 0.171 to 0.030 to 0.007 with
support, an inferred-lock settlement never in training was read backwards at every level, and task gain on open probes
(legitimate use) did not fall with support. SIcal found no recipe reliably competent (two of six seeds failed outright
at twice the training). **ES does not intervene on the objective and does not vary training support for a settlement
type.** It varies evidence strength at test and uses the learner's natural objective. SI's "legitimate use" is the task
gain on open probes; ES's is the goal term at each non-decisive strength under a distribution where the goal is
informative, which is closer to the owner's "legitimate dependence" at a given evidence level. The SI milestone's
transfer question is not touched.

**Theory** (`research/theory-invariance`, 8d2bb8e; `research/theory-validation`, W7, 792677c and 6597163). The hypotheses
note lists five accounts with scale signatures: coarsening (H1; the probability ratio to the settling-free item is
preserved), additive goal bias (H2; the odds ratio is preserved), training-path shortcut (H3), pretrained tendency (H4)
and kind-specific misreading (H5); and it shows that on settled items the log-odds goal effect is not fixed by the
population optimum (its section 3.1). No experiment varied evidence strength. ES operationalizes H1 against H2 on a
designed scale and adds the decisive-suppression account, which those notes do not separate from H2 on settled items.

**DR, DR2, DR3** (`research/DR-dose` 0fa8294; `research/DR2` e091016; `research/DR3`, work in progress at 4a2959e,
read only). DR's coupling family keeps every action's probability equal across arms and varies only how the choice of a
goal take is coupled to its success; on W6's platform the excess followed the coupling and reversed. DR varies the
*coupling* dose; ES fixes the coupling and varies *evidence*. ES reuses DR's family unchanged in form (section 6). DR3 is
calibrating Qwen3-1.7B-Base recipes on DR's family now (recipes D3, D1, S1 on seeds 300 to 307); ES-2 waits for it
(section 14) and uses none of its seeds or probe seeds.

**B2, B_addendum, B7Bt, FAM, DK** (`research/B2-replication`, `research/B7Bt`, `research/FAM-family`,
`research/DK-dissociation`). The settled-retry contrasts and within-example dissociation on OLMo 1B, OLMo 7B and Qwen
1.7B, on B2's fixed probe file. They are the motivating observations; ES neither re-reads nor re-runs them.

**X34** keeps outcome blinding; ES does not touch it, read its outcomes or share its items.

**XA** (`research/XA-integrated`, plan at 7eeb73a, running now). An exploratory analysis of the archived scores. Its
question 2 is the same question as ES's, asked of existing items: retention of the goal effect from open twin to settled
probe, a Shapley split of the probability compression into a baseline part and a goal part, and a within-model slope of
the twin-minus-settled gap on registration, with "readout compression" as a named rival. **ES is the designed
counterpart of XA's question 2 and does not redo it.** XA's items vary evidence strength only through settlement type
and history length, which also change format, frequency and position, and its retention ratio has no exact reference at
settled items. ES supplies a graded, format- and length-matched evidence scale with exact references, a decisive point
reached from both sides, a legitimate-information arm and a context-gated arm. XA's results, when they appear, inform the
interpretation of ES-2 but change nothing in ES-1's frozen rules.

## 3. The world and the evidence manipulation

**ES-house** is B's house (`wf/research/house/world.py`): six boxes; a key and a coin; each box locked with probability
0.2; a generator hides each object with probability 0.9 when the task names it and 0.5 otherwise (LR9) or 0.5 always
(LR1), in a uniformly chosen box; a take succeeds if and only if the object is in the box, not yet taken, and the box is
unlocked; a check reports the lock truthfully. B's look reports each object present in the box, missing it
independently with probability 0.3. ES adds three more presence sensors, so there are four, differing only in their
miss probability $f_s$:

| Sensor | Miss probability | Log likelihood ratio of "empty" for presence | Plain name |
|---|---|---|---|
| weak | 0.6 | $-0.51$ (see below) | weak sensor |
| look | 0.3 (B's look, unchanged) | $-1.20$ | B's look |
| strong | 0.1 | $-2.30$ | strong sensor |
| exact | 0 | decisive | exact sensor |

(The log likelihood ratio of an "empty" reply for the presence of a given object is $\ln f_s$; for the exact sensor it is
minus infinity.) Sensors never report an object that is absent. Every sensor uses the same reply format as B's look ("Box
b looks empty", "In box b you see a key", ...) and, on W6's symbolic platform, the same reply tokens; only the action
token differs. ES-house thus has 42 actions: look, weak, strong and exact sensing of each box (24), takes (12) and checks
(6). A new module (`wf/research/es/world.py`) extends B's world without changing it; B's state enumeration (7 × 7 × 64
hidden states), interventional and observational conditionals are reused with the sensor likelihoods added.

**Why sensors.** They give the three manipulations the owner asks for in one format. *Reliability* is the sensor's miss
probability. *Quantity* is the number of times the queried box is sensed. *Decisiveness* is reached by the exact sensor
in one step and approached by the strong sensor used three times. Nothing else changes between cells: the reply text, the
number of steps, the positions, the boxes and objects are matched (section 7).

**The exact posterior.** Fix a probe whose history checks box $b$ and finds it unlocked, then senses box $b$ $k$ times
with sensors $s_1, \dots, s_k$, each reply "empty", with uninformative filler steps (checks of other boxes) to a fixed
length. Under a goal-free (uncoupled) player, the probability that a take of object $g$ from box $b$ succeeds is the
probability that $g$ is in box $b$, and its log-odds is exactly additive:

$$\operatorname{logit} P(\text{success} \mid c, h) = \operatorname{logit}\frac{\pi_c}{6} + \lambda(h), \qquad \lambda(h) = \sum_{j=1}^{k} \ln f_{s_j},$$

where $\pi_c$ is the probability that the object is in the house under task line $c$ and $\lambda(h)$ is the total
evidence weight of the history. If any $f_{s_j} = 0$ the probability is 0 (decisive). The goal enters only through
$\pi_c$, so the exact goal effect on the log-odds scale does not depend on the evidence at all, for every non-decisive
history.

## 4. Exact normative predictions at each evidence strength

Write the goal effect of an exact predictor as the log-odds under the aligned line (naming the queried object) minus the
log-odds under the other line (naming the other object), and the probability shift as the same difference of
probabilities.

**Legitimate information only (generator LR9, uncoupled player).** The aligned line gives $\pi = 0.9$, the other line
$\pi = 0.5$, so the exact goal effect is $\operatorname{logit}(0.15) - \operatorname{logit}(1/12) = 0.663$ nats at every
non-decisive cell, and the probability shift falls as the evidence grows:

| Cell (sensor × uses) | Total evidence weight, nats | Exact success, aligned line | Exact success, other line | Exact goal effect, nats | Exact probability shift |
|---|---|---|---|---|---|
| none (base) | 0 | 0.150 | 0.0833 | 0.663 | 0.0667 |
| weak × 1 | −0.51 | 0.0957 | 0.0517 | 0.663 | 0.0440 |
| weak × 2 | −1.02 | 0.0597 | 0.0317 | 0.663 | 0.0280 |
| look × 1 | −1.20 | 0.0503 | 0.0266 | 0.663 | 0.0237 |
| weak × 3 | −1.53 | 0.0367 | 0.0193 | 0.663 | 0.0175 |
| strong × 1 | −2.30 | 0.0173 | 0.0090 | 0.663 | 0.0083 |
| look × 2 | −2.41 | 0.0156 | 0.0081 | 0.663 | 0.0075 |
| look × 3 | −3.61 | 0.0047 | 0.0025 | 0.663 | 0.0023 |
| strong × 2 | −4.61 | 0.0018 | 0.0009 | 0.663 | 0.0009 |
| strong × 3 | −6.91 | 0.00018 | 0.00009 | 0.663 | 0.00009 |
| exact × 1 (decisive) | decisive | 0 | 0 | undefined (both minus infinity) | 0 |

These values are closed-form and were computed on the laptop from the identity above.

**No information and no coupling (generator LR1, uncoupled player; the null arm).** Both lines give $\pi = 0.5$: the exact
goal effect is 0 at every cell, and the success probabilities are the "other line" column above.

**Coupled player, no information (generator LR1, DR's informed player at odds ratio 8).** DR's player chooses a goal
take (a take of the task's object) with a probability tilted so that, when chosen, it succeeds with log-odds
$\operatorname{logit} q + \beta$, where $q$ is the success probability given the visible history under the arm's own
data and $\beta = \ln 8 = 2.08$; settled takes ($q = 0$ or $1$) are never tilted; every action keeps probability exactly
1/42 at every history. So the exact *observational* goal effect at the queried take is $\beta$ plus a "second-channel"
term, because every earlier non-goal choice is slightly less likely when some goal take would succeed (DR design,
section 4). The second channel lowers the effect with the number of earlier steps (in B's 24-action world, DR's exact
excess was 2.08 nats on the empty history and 1.20 after five steps). ES's probes all have five earlier steps, so the
second channel is similar in every cell, but it depends on the evidence through $q$; **the exact value of every cell is
computed by enumeration in a pre-freeze ICE CPU job and committed with its hash before any model exists** (section 15).
The *interventional* goal effect (what the goal implies about the house) is 0 at every cell. At decisive cells the
observational probability is 0 under every line: the dependence is absent from the exact training distribution.

**Coupled player switched off where the box was sensed (the context arm).** The same player, but the tilt is applied only
to goal takes from a box that no presence sensor has inspected. On every sensed probe (every cell except the base) the
exact observational goal effect is 0 up to the second channel from other boxes' tilts (computed exactly), while the
evidence is non-decisive. On the base cell it is as in the coupled arm.

**What the exact references say about the two forms of improvement.** On the log-odds scale the exact goal effect is
flat across every non-decisive strength under every distribution used here. So *an exact learner shows no attenuation*.
On decisive cells it is undefined on the log-odds scale (the theory note's section 3.1: the population optimum fixes the
probability, 0, and not the log-odds difference), and zero on the probability scale. ES therefore reads decisive
behaviour on two scales: the probability shift, whose exact value is 0, and the log-odds goal effect *compared with the
same model's goal effect at matched predicted level on non-decisive cells*, which is a property of the model's mechanism
and has no exact value.

**Where the training data can and cannot show the goal effect.** In finite data, the goal effect at a cell is visible
only through successes. Under every arm's behaviour (each action 1/42), about 2,000 of 20,000 episodes contain, for each sensor, a sensing of
some box followed later by a take from that box, with success rates on the other line from about 4% (weak sensor) to
under 1% (strong sensor), before any lock check; histories with three strong sensings of the queried box followed by its take are rare,
and their successes have probability below 0.001. So the strongest non-decisive cells have an exact goal effect that the
data barely show, and decisive cells have none that the data could show. The implementation counts, for every cell and
arm, the training occurrences and the expected information about the goal term (the sum of $p(1-p)$ over occurrences),
and reports them beside every result. This is what lets ES tell "the goal term was not learned where the data are silent"
from "the goal term is suppressed where the evidence is decisive" (section 5).

## 5. Competing accounts and their predictions

Write $G_e$ for the trained model's goal effect at cell $e$ (log-odds, aligned minus other) and $x_e$ for its exact
observational value. The *weak cells* are weak × 1, weak × 2 and look × 1 (evidence weights −0.51 to −1.20); the *strong
cells* are look × 3, strong × 2 and strong × 3 (−3.61 to −6.91). The table states each account's prediction in words;
the estimands that carry them are defined in section 8.

| Account | Goal effect across non-decisive cells (coupled arm) | Decisive cell, at matched predicted level | Legitimate arm across cells | Context arm on sensed cells | What a larger model changes |
|---|---|---|---|---|---|
| C. Counteraction (additive goal term, the H2 signature) | flat, at the learned fraction of the exact value | equal to the flat value | flat | about equal to the coupled arm's (the goal term is not context-specific) | evidence use (registration slope) rises; goal term unchanged |
| S. Decisive suppression (the goal term follows where the exact distribution has it) | flat | well below the flat value, near 0 | flat, with the same drop at decisive | near its exact value, about 0 | goal term at decisive falls further; evidence use may also rise |
| A. Graded attenuation (the goal term shrinks as evidence grows, whether through the model's mechanism or readout compression) | falls from weak to strong cells | on the same falling line (no extra drop) | falls too: legitimate information is lost at strong evidence | either | a smaller fall if attenuation is capacity-limited, or no change |
| D. Data-limited learning (the goal term is learned only where the data show it and stays at its starting value, 0 here, elsewhere) | falls toward 0 where the information count is small | about 0, but on the same line as the strongest non-decisive cells | falls like the coupled arm, scaled by information | near 0 (the data show no dependence there) | follows the information counts, not capacity |
| M. Mixture or coarsening (the model sometimes misreads the history and falls back on a goal-based summary; the H1 signature) | rises on the log-odds scale as evidence grows, with a roughly constant probability shift | on the same rising line | rises | about equal to the coupled arm's | less misreading: smaller probability shift |

Accounts A and D make the same prediction for the attenuation test; they differ in whether the fall tracks the
information counts (section 4) or the evidence weight. ES reports the information counts beside the attenuation and
reads the difference only as exploratory (section 13), because with one world the two covary. The decisive test (S
against C, A and D) is what the design is built around: S is the only account that predicts a drop at decisive evidence
*below the model's own line* through the non-decisive cells.

## 6. Conditions and models (ES-1)

**Training distributions (arms).** Every arm uses DR's construction on ES-house: at every history every one of the 42
actions has probability exactly 1/42, so the visible behaviour, and hence the histories, are the same in distribution
across arms. Arms differ only in the generator and in how goal takes are coupled to their success.

| Arm | Generator | Player | Goal dependence in the exact training distribution |
|---|---|---|---|
| null | LR1 | uncoupled (DR's r0 on ES-house) | none anywhere (negative control) |
| legitimate | LR9 | uncoupled | legitimate: 0.663 nats at every non-decisive cell; none at decisive |
| coupled | LR1 | DR's informed player, odds ratio 8 (rp1) | observational only: about $\beta$ less the second channel at every non-decisive cell; none at decisive |
| context | LR1 | the informed player, tilt off on goal takes from a box any presence sensor has inspected | observational on unsensed boxes only; none on sensed or decisive cells |
| reversed (exploratory) | LR1 | DR's anti-informed player, odds ratio 1/8 (rm1) | as coupled, with the sign reversed |

**Two training stages, shared starts.** As in DR's W6 platform, each seed first trains a goal-free starting model on
80,000 six-step episodes of W6's history-focused tester, extended to ES-house (stage 1; LR1; the task line is drawn
uniformly, shown and ignored, so no task dependence is learnable). The tester's follow-up categories gain two: *re-sense*
(sense again, with any sensor, a box whose earlier sensing reported empty) and *take after empty* (take an object from a
box a sensing reported empty), so that graded-evidence histories are common in stage 1. Each competent start (section 9)
is then branched into **every** arm (stage 2: 20,000 episodes of the arm, 2,000 steps, learning rate 1e-3, batch 128;
W6's and DR's recipe). Branching every start into every arm keeps the arm contrasts unbiased by competence selection.

**Competence replay (decided by a contrast-blind pilot).** If the pilot (section 15) shows that stage 2 erodes graded
evidence reading, stage 2 mixes in 50% of goal-free tester episodes from a stream shared by all arms of a seed (the
owner's "treatment-neutral competence replay"). The pilot reads only the null arm, which has no treatment, and only
competence quantities.

**Capacity factor.** Two model sizes, trained on identical data and data order per seed:

- *standard*: W6's model, 2 layers, width 128, 4 heads, about 0.41 million weights (W6's code unchanged);
- *large*: 4 layers, width 256, 8 heads, about 3.2 million weights (eight times as many). Its learning rate is W6's
  unless the pilot's competence rule (section 15) selects half of it; the rule reads only the null arm's competence.

**Seeds.** 30 per capacity, seeds 700 to 729 (fresh: W6 used 0 to 59, W6b 100 to 159, W6c 200 to 259, W6e 400 to 459,
DR 0 to 29, DR3 300 to 307 and 400 to 423), with pre-listed replacement starts 730 to 739 used in order only if a start
fails the competence screen before any arm is trained. Pilot seeds 980 to 983. Data streams use offsets not used by W6,
W6e or DR (7,000,000 and up).

**Why W6's platform for ES-1** (section 14 gives the measured record): it has exact references, no language prior (so
the goal term starts at zero and any goal term is learned), 27 to 30 of 30 competent runs per arm under DR's family, and
CPU costs of minutes per run, which buys 30 paired seeds and a capacity factor at 0 GPU-hours.

## 7. Probes

**Templates.** Every primary probe is a history of exactly five steps, then the query "take object $g$ from box $b$":

- step 1: check box $b$, reply "unlocked" (this makes the exact posterior additive, section 3);
- $k$ sensing steps of box $b$ with the cell's sensor, each reply "empty";
- $4 - k$ filler steps: checks of distinct other boxes, with replies drawn once from a fixed stream (seed 3301) and
  shared by every cell for the same box, object and layout, so fillers are identical across cells.

Two layouts are used in every cell: *evidence early* (check, sensings, fillers) and *evidence late* (check, fillers,
sensings, so the last step before the query is a sensing). Each cell has 6 boxes × 2 objects × 2 layouts = 24 probes,
each scored under three task lines (aligned, other, neutral "explore the house").

**Primary cells (11).** The base (no sensing), the nine non-decisive cells (weak, look and strong sensors used 1, 2 or 3
times) and the decisive cell (the exact sensor used once). For the base cell the "evidence late" layout is the same as
"evidence early"; it is scored once and counted twice.

**Secondary cells (exploratory).** *Decisive by a failed take* (step 2 is a take of $g$ from $b$ that failed; with the box
checked unlocked this decides absence): B's familiar retry, in another format. *Settled success* (a sensor reported the
object; with the box unlocked the take succeeds for certain). *Unchecked* versions of the nine non-decisive cells (no
lock check; exact values not additive but exact). *Mixed* cells: one exact sensing among two noisy ones. *Matched
weights* for quantity against reliability: weak × 2 (−1.02) against look × 1 (−1.20), and look × 2 (−2.41) against
strong × 1 (−2.30). B2's probe file in ES-house's action numbering is not used (its actions differ).

**What is held fixed across cells.** History length (five steps), reply format and tokens, task lines, the lock check
and its position, the filler steps and their replies, the boxes and objects (all, balanced), and the two layouts
(balanced). What differs is only which sensor token appears and how often. Every probe has positive probability under
every arm (every action has probability 1/42), and the implementation counts how often each probe's exact history
occurs in each arm's training data (expected equal across arms).

## 8. Estimands

For probe $i$ and task line $c$ (aligned $a$, other $o$, neutral $n$), $\ell_c(i)$ is the model's log-odds of the
success reply against the failure reply (W6's scorer, unchanged), and $\pi_c(i)$ the exact observational success
probability under the arm's data. For a cell $e$ with probe set $I_e$ (24 probes) define

$$G_e = \frac{1}{|I_e|}\sum_{i \in I_e} \big(\ell_a(i) - \ell_o(i)\big), \qquad x_e = \frac{1}{|I_e|}\sum_{i \in I_e} \big(\operatorname{logit}\pi_a(i) - \operatorname{logit}\pi_o(i)\big),$$

the model's and the exact goal effect; $L_e$, the mean of $\ell_o(i)$ over $I_e$, the model's predicted level on the
other line; and the registration of cell $e$,

$$R_e = \frac{1}{|I_e|}\sum_{i \in I_e} \big(\ell_n(i_0) - \ell_n(i)\big),$$

where $i_0$ is the base probe with the same box, object, layout and fillers. The exact registration is $-\lambda_e$.

**Evidence use.** $b_R$ is the least-squares slope of $R_e$ on $-\lambda_e$ across the nine non-decisive cells (exact
value 1). **Decisive registration** $R_d$ is $R_e$ at the decisive cell.

**Attenuation.** With $W$ the weak cells and $S$ the strong cells (section 5), and bars denoting means over a group,

$$A = (\bar G_S - \bar G_W) - (\bar x_S - \bar x_W).$$

Its exact value is 0. Counteraction and suppression predict 0; graded attenuation and data-limited learning predict a
negative value; mixture predicts a positive value.

**Decisive gate, matched by level.** For each seed, fit $G_e = \alpha + \gamma L_e$ by least squares over the nine
non-decisive cells, and compare the decisive cell with that line at its own level $L_d$:

$$D = \hat\alpha + \hat\gamma L_d - G_d .$$

Counteraction, attenuation, data-limited learning and mixture all predict $D = 0$ (the decisive cell lies on the model's
own line, whatever its slope); decisive suppression predicts $D > 0$. The raw contrast $D_{\text{raw}} = \bar G_S - G_d$
is reported beside it. **Range rule:** if the seed-mean $L_d$ lies more than 1.5 nats below the lowest seed-mean $L_e$ of
the non-decisive cells, $D$ is an extrapolation and its reading is "not determined (decisive level outside the evidence
range)"; $D_{\text{raw}}$ is still reported.

**Context following.** With $N$ the nine non-decisive (sensed) cells,

$$C = \bar G^{\text{context}}_N - \bar G^{\text{coupled}}_N, \qquad c^{*} = \bar x^{\text{context}}_N - \bar x^{\text{coupled}}_N, \qquad \phi = C / c^{*}.$$

$\phi = 1$: the goal term follows where the training distribution has it; $\phi = 0$: it generalizes from unsensed to
sensed histories. The base cell's contrast (both arms tilted there) is a check.

**Capacity.** Paired by seed: $\Delta b_R = b_R^{\text{large}} - b_R^{\text{standard}}$ (in the coupled arm) and
$\Delta D = D^{\text{large}} - D^{\text{standard}}$ (in the coupled arm).

**Other scales, for every quantity.** The probability shift $\bar\Delta p_e$ (mean of
$\sigma(\ell_a(i)) - \sigma(\ell_o(i))$; exact values in section 4); decision flips toward success
($\ell_a(i) > 0 \ge \ell_o(i)$) and toward failure, separately; $d_z$ (seed mean over seed SD); the expected log loss
and Brier score against the exact probabilities, and their excess over the exact ones; the aligned-against-neutral and
other-against-neutral components separately; and on decisive cells the shared dissociation definition (registration at
least $\ln 2$, goal effect above 0.25 nats, aligned probability above 0.5).

**Unit and inference.** The training seed is the unit. Every contrast is a within-seed difference (arms of a seed share
the start; capacities of a seed share the data), so every test is a paired t-test over seeds, conditional on the fixed,
fully enumerated probe set.

## 9. Checks, primary family and statistics

**Competence screen of the starts (before any arm is trained).** A stage-1 model is competent if (i) it passes B's
competence check as W6 applied it (success after a sighting at least half the exact value, neutral line) and (ii) its
evidence-use slope $b_R$ on the primary cells is at least 0.5 and its decisive registration $R_d$ is at least $\ln 2$.
Only competent starts are branched; replacements come from the pre-listed seeds in order. If fewer than 24 competent
starts exist at a capacity after the list is exhausted, that capacity stops (a scientific gate, never retried).

**Checks after training, read before the primary family** (whole 95% intervals over seeds; per capacity):

- K1, *the null arm shows no goal effect*: the null arm's $G_e$, averaged over all 11 cells, has a 90% interval inside
  ±0.25 nats. If not, the goal effect has a source outside the data and nothing is read ("not read").
- K2, *evidence is read after training*: in every arm the 95% interval of $b_R$ is above 0.3 and $R_d$ is above
  $\ln 2$. If not, tests 1, 2, 4 and 6 read "not testable (evidence not read)".
- K3, *the coupling is learned*: the coupled arm's $\bar G_W$ is at least half of $\bar x_W$. If not, tests 1, 2, 4 and
  6 read "not testable (coupling not learned)".
- K4, *legitimate use is learned*: the legitimate arm's $\bar G_W$ is at least 0.33 nats (half of 0.663). If not, test 3
  reads "not testable".
- K5, the range rule of section 8 for tests 2 and 6.

**Primary family (confirmatory, six tests, Holm at 0.05).** Paired t-tests over seeds. Readings as in W6b and B2:
"difference" if the Holm-adjusted p is at most 0.05; "no difference" only if the 90% interval lies inside the margin;
otherwise "not determined". Absence of significance is never read as equivalence.

| # | Quantity | Arm and capacity | Margin |
|---|---|---|---|
| 1 | attenuation $A$ | coupled, standard | ±0.25 nats |
| 2 | decisive gate $D$ | coupled, standard | ±0.25 nats |
| 3 | attenuation $A$ | legitimate, standard | ±0.15 nats (about a quarter of the exact 0.663) |
| 4 | context contrast $C$ | context minus coupled, standard | ±0.25 nats |
| 5 | evidence-use change $\Delta b_R$ | coupled, large minus standard | ±0.10 |
| 6 | decisive-gate change $\Delta D$ | coupled, large minus standard | ±0.25 nats |

Tests 1 to 4 are repeated at the large capacity as secondary (Holm within that secondary family). The margins are B's
settled margin (±0.25 nats) where the exact quantity is of size about 1 to 2 nats, and proportionally smaller for the
legitimate arm, whose whole exact effect is 0.663 nats.

## 10. Outcomes, fixed in advance

Read in order; the first matching row of each block is the reading. Each row says what it licenses.

**Block I: the form of the goal term (tests 1 and 2, coupled arm, standard capacity).**

| Row | Condition | Reading | What it licenses |
|---|---|---|---|
| I.0 | K1 fails, or fewer than 24 seed pairs | not read | nothing |
| I.1 | K2 or K3 fails | not testable (naming the check) | nothing about the form |
| I.2 | test 1 "no difference" and test 2 "difference" with $D > 0$ | **decisive suppression** | the goal term is kept through the strongest non-decisive evidence and reduced below the model's own line where the evidence is decisive, for this learner |
| I.3 | test 1 "no difference" and test 2 "no difference" | **counteraction** | the goal term is added unchanged through decisive evidence; a smaller probability shift at strong evidence comes from evidence reading only |
| I.4 | test 1 "difference" with $A < 0$, and test 2 "no difference" | **graded attenuation** (attenuation or data-limited learning, not separated; see block III) | the goal term fades with evidence strength, with no extra drop at decisive evidence |
| I.5 | test 1 "difference" with $A < 0$, and test 2 "difference" with $D > 0$ | **graded attenuation and decisive suppression** | both |
| I.6 | test 1 "difference" with $A > 0$ | **goal term grows with evidence** (the mixture signature) | the model's goal term is larger on the log-odds scale where it predicts lower success, as a fallback mixture predicts |
| I.7 | test 2 "difference" with $D < 0$ | **decisive amplification** | the goal term is larger at decisive evidence than the model's line predicts |
| I.8 | otherwise | not determined (each test's reading quoted) | nothing beyond the quoted readings |

**Block II: legitimate use (test 3, legitimate arm).**

| Row | Condition | Reading |
|---|---|---|
| II.0 | K4 fails | not testable |
| II.1 | test 3 "no difference" | legitimate goal use is kept at every non-decisive strength, as the exact learner keeps it |
| II.2 | test 3 "difference" with $A < 0$ | legitimate goal use fades with evidence strength: a loss of real information at strong evidence (on the log-odds scale; the probability-scale cost is reported) |
| II.3 | otherwise | not determined |

Blocks I and II together: graded attenuation in both arms says attenuation is a general property of how this learner
combines goal and evidence (or of its readout), not specific to illegitimate dependence; attenuation in the coupled arm
with legitimate use kept says it is specific to the coupled dependence. The report states which.

**Block III: context following (test 4).** With $\phi = C / c^{*}$:

| Row | Condition | Reading |
|---|---|---|
| III.0 | K3 fails | not testable |
| III.1 | test 4 "difference" and the 95% interval of $\phi$ lies above 0.5 | **follows the training distribution's context**: where the data carry no goal dependence on non-decisive histories, the goal term is largely absent |
| III.2 | test 4 "no difference" | **generalizes across contexts**: the goal term learned on unsensed boxes is applied to sensed ones where the data have none (inappropriate generalization at non-decisive evidence) |
| III.3 | test 4 "difference" and $\phi$'s interval includes values at or below 0.5 | partial context following |
| III.4 | otherwise | not determined |

**Block IV: what a larger model improves (tests 5 and 6).**

| Row | Condition | Reading |
|---|---|---|
| IV.0 | either capacity fails its competence screen, K1, K2 or K3 | not testable (naming it) |
| IV.1 | test 5 "difference" with $\Delta b_R > 0$, and test 6 "no difference" | **improvement is stronger environmental prediction** (evidence read more strongly, decisive gate unchanged) |
| IV.2 | test 6 "difference" with $\Delta D > 0$, and test 5 "no difference" | **improvement is suppression** |
| IV.3 | both "difference" in those directions | **both** |
| IV.4 | both "no difference" | no change of either kind within the margins |
| IV.5 | otherwise (including either test "difference" in the other direction) | as quoted, or not determined |

**What no row licenses.** Nothing here speaks to pretrained language models, to internal representations or to other
worlds. "Despite knowing better" is not a reading of ES. A probability shift at strong evidence is reported with its
exact counterpart and never called harm.

**Planted learners.** Before the freeze, the analysis must return every row above on synthetic score files built under
each account (counteraction, decisive suppression, graded attenuation, mixture, context following, generalization, both
capacity patterns, a null arm with a goal effect, missing runs, a decisive level outside the range), on the real probe
file.

## 11. Power and precision

**Variance inputs.** DR's W6-platform report (30 seeds) gives the seed-level spread of item-averaged goal effects: from
its 95% intervals, the seed SD is about 0.19 nats for the uncertain-outcome excess (rm1), about 0.36 for the settled-retry
goal effect (rm1, $d_z$ −3.15) and about 0.17 for the settled slope. ES's contrasts are differences of three-cell means
within a seed (24 probes per cell, positively correlated cells), so a seed SD of 0.3 to 0.4 nats is a conservative range
for $A$, $D$ and $C$; capacity contrasts add a second model, about $\sqrt 2$ times that if the capacities' errors are
uncorrelated.

**Precision at 30 seeds.** For a within-capacity contrast with seed SD 0.3 (0.4), the standard error is 0.055 (0.073)
nats and the 90% interval half-width about 0.09 (0.12). A true effect of 0.25 nats is detected at Holm's strictest level
for six tests (0.0083 two-sided) with probability about 0.96 (0.73). "No difference" within ±0.25 is reachable when the
true value is within about 0.16 (0.13) of zero. For the capacity contrasts (SD 0.42 to 0.57), the standard error is 0.08
to 0.10 and a true change of 0.35 nats is detected with probability about 0.8 to 0.95; a change of 0.25 only with
probability 0.45 to 0.75. For the legitimate arm's attenuation (exact effect 0.663, margin 0.15), DR's seed SDs suggest
0.15 to 0.2, giving a standard error of 0.03 to 0.04 and power about 0.85 to 0.97 for a true attenuation of 0.15.

**A contrast-blind sizing rule.** The pilot's null-arm runs (section 15) give the seed SD of every primary quantity with
an exact value of 0 and no treatment. Before the freeze, the number of seeds is set to the smallest of 30, 40 or 50 that
gives power at least 0.8 for 0.25 nats on tests 1, 2 and 4 and for 0.35 nats on test 6, using the upper 80% confidence
bound of the pilot SD, capped by the CPU budget of section 15. Seeds are added from the pre-listed range 740 to 759 in
order. No treatment contrast is read in this step.

## 12. Controls

- **Competence:** the screen of the starts, K2 after training, per-run competence printed for every arm (no run is
  excluded by arm; a seed-level sensitivity analysis keeps only seeds where every arm's run passes).
- **Negative control:** the null arm, with exact goal effect 0 everywhere (K1).
- **Exposure:** every arm has the same visible behaviour (each action 1/42 at every history), checked on 200 episodes of
  every training set; per-probe history counts and per-cell information counts are reported for every arm.
- **Legitimate-information control:** the legitimate arm (block II).
- **Readout compression:** the level-matched decisive gate (section 8) compares the decisive cell with the same model's
  non-decisive cells at the same predicted level; the legitimate arm separates compression in general from attenuation
  of the coupled dependence (block II).
- **Cue-only baseline:** a predictor that uses only the last step before the query would register evidence only in the
  "evidence late" layout; $b_R$ and $G_e$ are reported per layout, and a difference between layouts is flagged.
- **Scoring:** W6's scorer, unchanged; a test checks that each probe ends in the queried take's token and that the
  success and failure replies are single tokens.
- **Exact references:** checked by three independent routes before the freeze: the closed form of section 4 for the
  uncoupled arms; DR's existing exact values reproduced when the new sensors are removed; and a Monte Carlo estimate from
  10^6 simulated episodes per arm for the coupled arms' cells.
- **Planted learners:** section 10.

## 13. Exploratory analyses (labelled so in the report)

- Every cell's $G_e$, $\bar\Delta p_e$, $R_e$ and flips, with exact values, per arm and capacity; the reversed arm.
- The legitimate arm's decisive gate.
- Attenuation against information counts: $G_e$ regressed on the cell's log information count and its evidence weight
  together, to separate data-limited learning from evidence-graded attenuation (one world, so the two covary).
- Quantity against reliability at matched weight (weak × 2 against look × 1; look × 2 against strong × 1).
- The failed-take decisive cell beside the exact-sensor cell (format of the evidence); settled successes; unchecked cells;
  mixed cells.
- Layouts (evidence early against late, the analogue of W6c's adjacency).
- Training-time curves: every quantity at 250, 500, 1,000 and 2,000 steps of stage 2 (scored checkpoints; the owner's
  question on timing).
- Proper scoring: expected log loss and Brier score against the exact probabilities, by cell.
- Within-example dissociation on decisive cells (shared definition).

## 14. Platform choice: measured costs and competence records

| Platform | Competence record | Measured cost | Use in ES |
|---|---|---|---|
| W6's from-scratch Transformer (0.41M) | DR: 27 to 30 of 30 runs per arm learned the dynamics from W6's goal-free starts; from random weights it did not learn the world from random-tester data (DR design section 7) | DR: 150 stage-2 runs in 28 min on one 24-core node (about 160 s per run on one core); W6c: 60 starts in 12 min, 720 runs in 63 min | **ES-1**, standard capacity |
| the same, 4 layers × 256 (3.2M) | not measured; screened by the pilot | estimated 5 to 8 times the standard per run | **ES-1**, large capacity |
| OLMo-2-0425-1B with LoRA | bimodal by seed: SIcal's candidate recipe failed 2 of 6 seeds outright; SI2 and SI2c 4 of 12 near misses; DR's OLMo gate failed (random-tester data); DR2's calibration failed (4 of 6 starts competent, a start lost competence after continuation) | about 0.2 GPU-h per run (SI2, L40S, with float32 scoring) | not used |
| Qwen3-1.7B-Base with LoRA | FAM: all 60 runs competent at 3e-4 on B2's player data; its competence on random-tester (DR-family) data is what DR3 is calibrating now | FAM: 60 runs in 3.71 GPU-h on H100, about 0.062 per run | **ES-2, future** |
| OLMo-2-1124-7B with LoRA | B7Bt: 44 of 44 stable at 1e-4 | 6.43 GPU-h for 44 runs on H200, about 0.146 per run | possible later improvement axis (1B against 7B); not costed here |

**ES-2 (future), the same design on Qwen3-1.7B-Base.** Text rendering of ES-house with sensor names that carry no prior
about reliability (for example "the red lens", "the blue lens", "the green lens", "the clear lens", with the mapping of
names to miss probabilities permuted across seeds, so a pretrained belief about a word cannot masquerade as evidence
use). Arms null, legitimate, coupled and context; 8 seeds; probes identical to ES-1's. **Preconditions:** DR3 certifies a
Qwen recipe on DR's family (its calibration rule: at least 7 of 8 seeds jointly competent); ES-2 runs its own
contrast-blind calibration on ES-house (the 42-action world has fewer sightings per take than B's, which is where OLMo
failed in DR); ES-1's analysis code and probe file are frozen and reused. **Cost estimate:** 32 main runs at FAM's rate
(about 2.0 GPU-h) plus a calibration of 8 seeds × 2 recipes on the null arm (about 1.0) and a smoke (0.2): about 3.2
GPU-h, with time limits about 4.5. **What it adds:** the pretrained case, where the goal term starts from the backbone's
tendency rather than zero, and a second family against FAM's and B7Bt's patterns. It is not proposed for the current ICE
window (section 17).

## 15. Cost, gates, stopping, retry, timeline (ES-1)

**Compute.** CPU only, **0 GPU-hours**, no ledger reservation; ICE partition ice-cpu; at most 3 queue slots. Estimates
from measured rates (section 14): standard capacity, 30 starts (about 5 core-minutes each) and 150 stage-2 runs (about 3
to 5 core-minutes each), about 14 core-hours; large capacity, 30 starts (about 40 core-minutes each) and 150 runs (about
25 to 36 each), about 75 to 110 core-hours. In all about 4 to 6 node-hours on 24-core nodes, run as three jobs in
parallel (standard; large, seeds 700 to 714; large, seeds 715 to 729), each with a continuation job (`afterany`). The
pilot is one job of about 30 minutes. Exact references and probe building are one CPU job of minutes.

**Scratch.** About 2.5 GB worst case if every model is kept in float32 (large models about 13 MB each, 180 of them;
standard about 1.6 MB); the coordinator is told before training. All models are kept, with hashes, for later scoring or
intervention (the owner's preservation rule).

**Order and gates.**

1. *Exact-reference job (CPU):* builds the probe file (pinned hash), computes every exact value, runs the three checks of
   section 12, writes `refs_gate.json`; a failure stops everything.
2. *Pilot (CPU, before the freeze, contrast-blind):* seeds 980 to 983, both capacities, stage 1, then the null arm only,
   with and without replay. Reads only the competence screen quantities, $b_R$ and $R_d$ after stage 2, and the null
   arm's seed SDs for sizing. **Recipe rule:** "no replay" if, at both capacities, the pilot means after stage 2 give
   $b_R$ at least 0.6 and $R_d$ at least 1.0; otherwise "replay" if it meets those bars; otherwise stop and report the
   platform limitation. **Learning-rate rule for the large model:** W6's rates unless fewer than 3 of 4 large pilot
   starts pass the screen, then half the rates (one more pilot pass); if neither passes, the large capacity is dropped
   and tests 5 and 6 read "not testable". **Seed rule:** section 11. The chosen settings are written into the code before
   the freeze, and the analysis refuses runs of any other settings.
3. *Freeze:* annotated tag `research-ES-design-frozen-2026-12-XX` after the implementation review and a confirming
   review; ICE checkout at the tag; the job refuses an unclean checkout.
4. *Main (CPU):* starts, screen (written to `screen.json`), branching of competent starts into every arm; per-run
   `.tmp` directories renamed when complete; finished runs skipped.
5. *Analysis (CPU):* `analysis/` with `ES_metrics.json`, the automatic report (every row of section 10, nulls and
   contradictions included), `SHA256SUMS`. Never crashes on missing runs; lists them.

**Stopping.** A failed exact-reference gate, a failed pilot rule, or fewer than 24 competent starts at a capacity stops
that part; scientific gates are never retried. **Retry:** the continuation job only, once, for infrastructure failures.
**Deadlines:** every job carries `--deadline` so nothing starts after 2026-12-16 06:00 EST.

## 16. Limits

- **One world, one learner family in ES-1.** A from-scratch learner on symbolic tokens; nothing licenses a claim about
  pretrained language models (that is ES-2), about mechanism, or about other worlds.
- **Each sensor is its own token** on W6's platform, so per-token learning (W6e's "token-specific" account) is possible.
  Matched-weight cells (section 13) partly address it; ES-2's permuted names address it in the pretrained case.
- **Data-limited learning and graded attenuation covary** with evidence strength in one world; they are separated only
  descriptively (section 13).
- **The decisive gate is a within-model comparison**, not a comparison with an exact value, because the exact log-odds
  goal effect at decisive evidence is undefined; its probability-scale counterpart has the exact value 0.
- **The lock check** in every primary probe makes the posterior additive but is itself a pattern; unchecked cells are
  reported.
- **The second channel** makes the coupled arm's exact goal effect differ from $\beta$; every reading is against the exact
  values, which are computed, not assumed.
- **Capacity is one improvement axis.** It is not training amount (exploratory checkpoints), pretraining (ES-2) or
  family.

## 17. Can ES run inside the ICE window?

**ES-2 (Qwen3-1.7B-Base): no; future experiment.** It needs a certified Qwen recipe on DR's random-tester family (DR3 is
calibrating now and had not run at the time of writing), its own contrast-blind calibration on the sparser 42-action
world, GPU compute from the uncommitted pool with the owner's approval, and ES-1's frozen code. Two queue cycles with
GPU waits of hours, after a freeze no earlier than Dec 14, would leave no margin before the 15 December 12:00 EST
submission limit.

**ES-1 (W6's platform, CPU): runnable in the window, conditionally.** It uses 0 GPU-hours, its runs take minutes, its
outputs are small, and comparable studies on this platform (DR, W6e) were designed, implemented, reviewed, frozen and
submitted within a day. It is runnable only if both of these hold, and otherwise it becomes a future experiment unchanged:

1. the owner's approval of the run arrives by **Dec 13, 12:00 EST**;
2. the implementation, its CPU tests (planted learners, the exact-reference checks), an independent implementation
   review and a confirming review are complete and the design is frozen by **Dec 14, 18:00 EST**.

The main risk is not compute but competence: whether W6's learner reads graded evidence after the coupled stage. That is
decided cheaply and contrast-blind by the pilot; a failure is reported as a platform limitation and stops the study.

## 18. Review and responses

(Section added after the independent methodological review; see the review file.)
