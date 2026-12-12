# ES: does a trained world model use evidence more strongly, or suppress goal dependence where evidence settles the outcome? (design, version 2, a future experiment)

**Status.** 2026-12-12. **Design only, written as a future experiment** (section 17): nothing is implemented, frozen or
submitted, and no GPU or CPU job is proposed for the current ICE window. The remit is section 4 of the owner's addendum
of 2026-12-12 (12:50 EST). **Post hoc:** ES was designed after the results of B2, B7Bt, FAM, DK, DR, DR2, W6 to W6c, SI2,
SI2c and SIcal had been read. Its primary family (section 9) would be confirmatory for a new question on new models, new
seeds and new probes; everything else is exploratory.

**History.** Version 1 (commit bfef244) was reviewed by one fresh independent methodological reviewer, saved verbatim in
[review_ES_method_2026-12-12.md](review_ES_method_2026-12-12.md) with the reviewer's check scripts in
`review_ES_method_2026-12-12_checks/`. The verdict was "not ready to implement": three blocking findings (the coupled and
context arms' exact references were not flat as claimed; the decisive gate relied on linear extrapolation; the replay
option would have changed the references) and several major ones. Version 2 answers every finding (section 18). **A
confirming methodological review of version 2 is a precondition of any implementation.**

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
- **Selective suppression.** The model reduces the goal term itself where the evidence settles the outcome (where even the
  exact training distribution has no goal dependence), while keeping it where the goal legitimately predicts.

The settling evidence in existing data comes in a few fixed types (a failed retry, a lock report, a carried object) that
differ in format, length, frequency and position as well as in strength. ES builds a version of B's house in which a box
can be inspected with one of six sensors whose miss probabilities are known (0.6, 0.3, 0.1, 0.03, 0.01, and 0 for the
exact sensor, which is decisive). Every primary probe has the same template: a lock check of the queried box, **one**
sensing of it, three filler checks of other boxes, then the take. Only the sensor changes. Because the world is a known
program, the exact prediction is known for every probe, task line and training distribution.

**The exact fact the design rests on** (section 4, verified by enumeration). Under every training distribution ES uses,
the exact log-odds goal effect is the same at every non-decisive evidence strength: 0.663 nats where the goal carries
legitimate information, $\ln 8 = 2.079$ nats where the player's choice is coupled to the outcome, and 0 where there is no
dependence or the coupling is switched off. At decisive evidence the exact probability of success is 0 under every line.
So an exact learner shows **no attenuation** with evidence strength, and the question becomes what a trained model does:
keep its goal term flat through decisive evidence (counteraction), let it fade with strength (attenuation, or
data-limited learning), or drop it at decisive evidence below its own non-decisive trend (decisive suppression).

Four training distributions separate kinds of goal dependence (null; legitimate; coupled; coupled but switched off where
the queried box was sensed), and two model sizes on identical data ask what a larger model improves. ES-1 uses W6's
from-scratch symbolic Transformer on CPU (0 GPU-hours). ES-2, the same design on Qwen3-1.7B-Base, follows ES-1.

## 1. Question

**Primary question.** In a world model trained on agent-generated experience, as environmental evidence against success
grows from weak to near-decisive to decisive, does the goal term (how much the task line moves the log-odds of success)
stay flat, fade, or drop specifically at decisive evidence? And does a larger model improve by reading evidence more
strongly, by suppressing the goal term at decisive evidence, or both?

**Secondary questions.** (a) Where the training distribution's goal dependence is switched off on non-decisive histories,
does the goal term follow (context following) or generalize there (inappropriate generalization at non-decisive
evidence)? (b) Is legitimate goal use kept at every non-decisive strength, as the exact learner keeps it? (c) Are many
weak observations treated like one strong one of the same total weight?

**Why it matters.** The owner's synthesis (addendum section 1) separates learning an observational dependence,
generalizing it to situations where it is absent even from the exact observational distribution, the probability- and
decision-level consequences, and legitimate dependence. B7Bt's 7B models kept about four fifths of their open-twin goal
effect on settled retries while registering the failure at about 4 nats; FAM's Qwen models had about half of OLMo 1B's
settled-retry difference in nats; on W6's from-scratch platform (DR), the informed arm's goal effect was +0.22 nats on
settled retries against +1.57 on their open twins, +1.12 on lock reports it barely registered, and −1.84 on carried
objects. Three platforms, three patterns, each read on fixed settlement types. ES measures the pattern on a designed,
matched evidence scale with exact references.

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
SIcal fc91b93; `SI_next_milestone.md`). OLMo 2 1B with LoRA; the manipulated factor is *training support* for a settlement
type, and the planned interventions are objective-side (a consistency penalty, verdict supervision). Every study stopped
at SI2's competence rule; descriptively, dependence on supported settled twins fell with support (0.171, 0.030, 0.007), a
settlement type absent from training was read backwards, and task gain on open probes did not fall with support. SIcal
found no reliably competent recipe. **ES does not intervene on the objective and does not vary training support.**
ES's Block III (context following) is, however, the selectivity question of that line (dependence present in one context
and absent in another; is the model selective?) asked on a different platform and with a different notion of context;
the two must not be reported as independent evidence for one claim.

**Theory** (`research/theory-invariance` 8d2bb8e; `research/theory-validation`, W7, 792677c and 6597163). Five accounts with
scale signatures (coarsening H1: probability ratio preserved; additive bias H2: odds ratio preserved; training-path H3;
pretrained H4; kind-specific misreading H5), and the result that on settled items the population optimum fixes the
probability (0) and not the log-odds difference (theory note section 3.1). No experiment varied evidence strength. ES
operationalizes H2 against attenuation and decisive suppression on a designed scale.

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
it.** XA's evidence strength varies only through settlement type and history length (which also change format,
frequency and position), and its retention ratio has no exact reference at settled items. XA's results, when they
appear, inform ES-2's interpretation but change no frozen rule of ES-1.

## 3. The world and the evidence manipulation

**ES-house** is B's house (`wf/research/house/world.py`): six boxes; a key and a coin, placed independently; each box locked
with probability 0.2; under generator LR9 an object is hidden with probability 0.9 when the task names it and 0.5
otherwise, under LR1 with 0.5 always, in a uniformly chosen box; a take succeeds if and only if the object is in the box,
not yet taken, and the box is unlocked; a check reports the lock truthfully. ES has six presence sensors, B's look among
them. A sensor reports each object present in the box, missing it independently with its miss probability $f_s$, and
never reports an absent object. All sensors use B's look reply format and, on W6's symbolic platform, the same reply
tokens; only the action token differs.

| Sensor | Miss probability | Evidence weight of an "empty" reply, nats |
|---|---|---|
| s60 | 0.6 | −0.51 |
| look (B's) | 0.3 | −1.20 |
| s10 | 0.1 | −2.30 |
| s03 | 0.03 | −3.51 |
| s01 | 0.01 | −4.61 |
| exact | 0 | decisive |

(The evidence weight of an "empty" reply for the presence of a given object is $\ln f_s$.) ES-house has 54 actions: six
sensors × six boxes, twelve takes and six checks. A new module (`wf/research/es/world.py`) extends B's world without
changing it; B's enumeration of the 7 × 7 × 64 hidden states is reused with the sensor likelihoods added.

**The exact posterior.** For a history that checks box $b$ (unlocked), senses it once with sensor $s$ (reply "empty") and
checks three other boxes, under a player whose choices do not depend on the hidden state, the log-odds that a take of
object $g$ from box $b$ succeeds is exactly

$$\operatorname{logit} P(\text{success} \mid c, h) = \operatorname{logit}\frac{\pi_c}{6} + \ln f_s ,$$

where $\pi_c$ is the probability that $g$ is in the house under task line $c$. The other object's term cancels (objects
are placed independently and the reply likelihood factorizes over them), the lock check makes success equivalent to
presence, and the filler checks carry no information about presence. If $f_s = 0$ the probability is 0. The reviewer's
enumeration confirmed the identity in every cell, both layouts, and with a locked filler.

## 4. Exact normative predictions at each evidence strength

The goal effect is the log-odds under the aligned line (naming the queried object) minus that under the other line
(naming the other object); the probability shift is the same difference of probabilities.

**Legitimate information (LR9, uncoupled player).** The aligned line has $\pi = 0.9$, the other $\pi = 0.5$, so the exact
goal effect is $\operatorname{logit}(0.15) - \operatorname{logit}(1/12) = 0.663$ nats in every non-decisive cell.

**Coupled player (LR1, DR's tilt at odds ratio 8, applied at the last step only).** At the sixth step of an episode, DR's
construction tilts the probability of choosing a goal take (a take of the task's object) so that, when chosen, it
succeeds with log-odds $\operatorname{logit} q + \beta$, where $q$ is its success probability given the visible history
and $\beta = \ln 8$; settled takes ($q$ = 0 or 1) are never tilted; the probability of every action given the history is
the same as the uncoupled player's. At steps 1 to 5 the player is the uncoupled player, so earlier choices carry no
information about the hidden state (version 1 tilted every step, which created a "second channel" that made the exact
effect fall from 1.66 to 1.42 nats across cells; review finding 1). The queried take is always at step 6, so the exact
observational goal effect is exactly $\beta = 2.079$ nats in every non-decisive cell, and the other line's exact value is
the uncoupled posterior (the other line's choice factors depend only on the other object and the locks). The reviewer
verified 2.0794 in every cell by enumeration (`es_last.py`, 42-action version); the argument does not depend on the
number of actions, and the 54-action values are recomputed before any freeze.

**Context arm (LR1, the same player, tilt off when the queried box was sensed).** Exact goal effect 0 on every sensed
cell (verified, as above) and $\beta$ on the unsensed base cell.

**Null arm (LR1, uncoupled).** 0 everywhere.

| Cell | Evidence weight | Legitimate arm: aligned / other success | Legitimate: probability shift | Coupled arm: probability shift | Exact goal effect, nats (null / legitimate / coupled / context) |
|---|---|---|---|---|---|
| s60 | −0.51 | 0.0957 / 0.0517 | 0.0440 | 0.252 | 0 / 0.663 / 2.079 / 0 |
| look | −1.20 | 0.0503 / 0.0266 | 0.0237 | 0.153 | 0 / 0.663 / 2.079 / 0 |
| s10 | −2.30 | 0.0173 / 0.0090 | 0.0083 | 0.0588 | 0 / 0.663 / 2.079 / 0 |
| s03 | −3.51 | 0.0053 / 0.0027 | 0.0026 | 0.0186 | 0 / 0.663 / 2.079 / 0 |
| s01 | −4.61 | 0.0018 / 0.0009 | 0.0009 | 0.0063 | 0 / 0.663 / 2.079 / 0 |
| exact (decisive) | decisive | 0 / 0 | 0 | 0 | undefined on the log-odds scale; 0 in probability |

These values are closed form (laptop arithmetic; the coupled arm's probability shift is the difference between the other
line's success probability with $\beta$ added to its log-odds and without).

**What the references imply.** An exact learner's goal effect is flat across all five non-decisive cells in every arm, so
*any* attenuation is a departure from the exact learner. On the decisive cell the log-odds goal effect has no exact
value (both lines are minus infinity) and the probability shift has the exact value 0, so ES reads decisive behaviour on
the probability scale against 0 and on the log-odds scale against *the same model's* trend through the non-decisive
cells (section 8).

**Where the data can show the goal effect.** In finite data the goal effect at a cell is visible only through successes.
The implementation counts, per arm and cell, the training takes of $g$ from $b$ at step 6 whose history sensed $b$
exactly once with that sensor (empty) and checked $b$ unlocked (the pre-specified matching rule; positions free), their
successes per task line, and the information sum $\sum p(1-p)$. Exposure is equal across sensors by construction (every
sensor token is equally likely); successes fall with sensor strength (about 4% after s60 to well under 0.5% after s01 on
the other line, before tilting), so data-limited learning covaries with strength; it is separated from attenuation only
descriptively (section 13).

## 5. Competing accounts and their predictions

$G_e$ is the trained model's goal effect at cell $e$ (aligned minus other, log-odds). The weak pair is s60 and look; the
strong pair is s03 and s01. Predictions are in words; the estimands are in section 8.

| Account | Goal effect across the five non-decisive cells | Exact-sensor cell, against the model's own trend | Probability shift at strong and decisive cells | Larger model |
|---|---|---|---|---|
| C. Counteraction (additive goal term; H2) | flat | on the trend (equal to the flat value) | small only because the level is low | registration rises; goal term unchanged |
| S. Decisive suppression | flat | below the trend, toward 0 | near 0 at decisive | the decisive drop grows |
| A. Graded attenuation (mechanism or readout compression) | falls from the weak to the strong pair | on the falling trend | falls faster than counteraction predicts | smaller or unchanged fall |
| D. Data-limited learning (goal term learned where successes show it, near its starting value, 0, elsewhere) | falls as successes become rare | on the trend | falls | follows the data, not capacity |
| M. Mixture or coarsening (H1: sometimes misread, fall back on a goal-based summary) | flat or rising, depending on the fallback | on the trend | a floor: does not fall with strength; registration plateaus | less misreading |

The context arm is a separate dimension, not a column of this table: any of these accounts can either follow the context
switch-off or generalize across it (Block III). In the legitimate arm, counteraction and suppression predict a flat goal
term; attenuation and data-limited learning predict a fall, which there is a loss of real information. Accounts A and D
make the same primary prediction and are separated only descriptively. Account M is identified mainly by a floor in the
probability shift and a plateau in registration (section 13), not by the attenuation test.

## 6. Conditions and models (ES-1)

**Arms (training distributions).** All arms share the same base player: at steps 1 to 5 every one of the 54 actions has
probability 1/54; at step 6 the player chooses one of the twelve takes with probability 1/2 (each 1/24) and one of the 42
other actions with probability 1/2 (each 1/84). The step-6 emphasis on takes is the same in every arm; it multiplies the
coupling data (and all evidence-then-take data) by about six, and keeps every goal-take base probability at 1/24, below
the tilt's feasibility bound of $1/\theta = 1/8$. Arms differ only in the generator and in the step-6 tilt.

| Arm | Generator | Step-6 tilt | Exact goal dependence |
|---|---|---|---|
| null | LR1 | none | none (negative control) |
| legitimate | LR9 | none | 0.663 nats at every non-decisive cell |
| coupled | LR1 | DR's, odds ratio 8 | 2.079 nats at every non-decisive cell |
| context | LR1 | DR's, off when the queried box was sensed | 0 on sensed cells; 2.079 on the base cell |
| reversed (exploratory) | LR1 | DR's, odds ratio 1/8 | −2.079 at every non-decisive cell |

The *actions given the history* have the same distribution in every arm; the *observations* do not quite (LR9 gives more
sightings; the coupled arms give more step-6 goal-take successes), which is the treatment.

**Two stages, shared starts.** Stage 1, per seed: a goal-free starting model on 80,000 six-step episodes of W6's
history-focused tester extended to ES-house (LR1; task line drawn uniformly, shown, ignored), with two added follow-up
categories, *re-sense* (sense again a box whose sensing reported empty) and *take after empty*. 4,000 steps at 3e-4
(W6's recipe). Each start that passes the competence screen (section 9) is branched into **every** arm (stage 2: 60,000
episodes, 3,000 steps, learning rate 1e-3, batch 128, about 6.4 passes).

**Competence replay, if the pilot selects it.** Stage 2 mixes in 50% goal-free tester episodes from a stream shared by all
arms of a seed, **all rendered under the neutral line** ("explore the house"). This leaves the aligned and other
conditionals of every arm, and hence every exact reference above, unchanged (review finding 4); the neutral line's
exact value is the interventional posterior in every arm either way.

**Capacity.** *Standard*: W6's model (2 layers, width 128, 4 heads, about 0.41 million weights; code unchanged). *Large*: 4
layers, width 256, 8 heads (about 3.2 million weights), same data and data order per seed. The large model's recipe is
chosen by the pilot from three pre-listed options (W6's rates and steps; half the rates; W6's rates with 1.5 times the
steps), on null-arm competence and validation loss only.

**Seeds.** 50 per capacity, seeds 700 to 749, the same seeds at both capacities; pre-listed replacement starts 750 to 769;
pilot seeds 980 to 983. Unused elsewhere (W6 0 to 59, W6b 100 to 159, W6c 200 to 259, W6e 400 to 459, DR 0 to 29, DR3 300
to 307 and 400 to 423, pilots 900 to 913). Data streams use offsets from 7,000,000.

## 7. Probes

**Template (every primary probe).** A five-step history, then the query "take object $g$ from box $b$" at step 6:

- check box $b$, reply "unlocked";
- one sensing of box $b$ with the cell's sensor, reply "empty";
- three filler checks of three distinct other boxes, with replies drawn once from a fixed stream (seed 3301) and shared
  exactly by every cell for the same box, object and layout.

Two layouts in every cell: *evidence early* (check, sensing, fillers) and *evidence late* (check, fillers, sensing, so the
sensing is the step before the query). Each cell: 6 boxes × 2 objects × 2 layouts = 24 probes, scored under the aligned,
other and neutral lines. The **base** probes (check and four fillers, no sensing; 12 probes) serve only for registration.

**Primary cells (6):** s60, look, s10, s03, s01 (non-decisive) and exact (decisive). Held fixed across them: history length,
number of sensing steps (one), filler count (three) and filler identity, reply tokens, task lines, the lock check and its
position, boxes, objects and layouts. Only the sensor token differs.

**Secondary cells (exploratory):** *failed take* (the sensing step replaced by a take of $g$ from $b$ that failed; with the
box unlocked this decides absence: B's retry format); *settled success* (a sensing that reported the object); *quantity*
cells (s60, look and s10 used two or three times, with correspondingly fewer fillers; rare in training, reported with
their counts); *matched weights* (s60 × 2, −1.02, against look × 1, −1.20; look × 2, −2.41, against s10 × 1, −2.30);
*unchecked* versions of the five non-decisive cells (exact values computed, not additive). Every probe has positive
probability under every arm.

## 8. Estimands

For probe $i$ and line $c$ (aligned $a$, other $o$, neutral $n$), $\ell_c(i)$ is the model's log-odds of the success reply
against the failure reply (W6's scorer, unchanged). For a cell $e$ with probes $I_e$,

$$G_e = \frac{1}{|I_e|}\sum_{i \in I_e} \big(\ell_a(i) - \ell_o(i)\big), \qquad N_e = \frac{1}{|I_e|}\sum_{i \in I_e} \ell_n(i), \qquad R_e = N_0 - N_e ,$$

the goal effect, the neutral-line level and the registration ($N_0$ is the base cells' neutral level for the same boxes,
objects and fillers; the exact registration is $-\ln f_s$).

**Evidence use.** $b_R$ is the least-squares slope of $R_e$ on $-\ln f_s$ across the five non-decisive cells (exact value 1).

**Attenuation.** With $W$ = {s60, look} and $S$ = {s03, s01},

$$A = \bar G_S - \bar G_W .$$

Its exact value is 0 in every arm (the references are flat). Counteraction and suppression predict 0; attenuation and
data-limited learning predict a negative value.

**Decisive gate, by interpolation on the neutral level.** For each seed, order the five non-decisive cells by $N_e$. If the
exact cell's level $N_d$ lies within their range, $\hat G(N_d)$ is the linear interpolation between the two cells whose
levels bracket it; if $N_d$ lies below the range (the model registers the exact sensor more strongly than s01), $\hat
G(N_d)$ is the value of the lowest-level cell and the seed is *clamped*. Then

$$D = \hat G(N_d) - G_d .$$

No extrapolation is used (review finding 2). Matching on the neutral line keeps the level out of $G$'s own terms. Every
account but decisive suppression predicts $D = 0$ when the decisive cell is within range. When seeds are clamped and the
goal term varies with level, a positive $D$ could be the trend continuing; the reading rule (section 10, row I.1b)
handles this. $D_{\text{raw}} = \bar G_S - G_d$ is reported beside $D$.

**Context following.** With $E$ the five non-decisive (sensed) cells and $x^{\text{cpl}} = \beta$, $x^{\text{ctx}} = 0$ their
exact values,

$$C = \bar G^{\text{ctx}}_E - \bar G^{\text{cpl}}_E, \qquad \hat f = \bar G^{\text{cpl}}_E / \beta, \qquad \phi' = \frac{C}{-\hat f \beta} = -\frac{C}{\bar G^{\text{cpl}}_E} .$$

$\phi'$ is the share of the coupled arm's own learned goal term that the context arm drops on sensed cells: 1 means it
follows the context, 0 that it generalizes (review finding 7: dividing by the exact contrast would have measured the
learned fraction). The base cell, where both arms are tilted, is a check: its contrast must lie within ±0.25 nats (90%
interval) or Block III is "not read" (the arms then differ in overall coupling, not context).

**Capacity**, on seeds competent at both sizes, in the coupled arm: $\Delta b_R$; $\Delta D$, decomposed as
$\Delta \hat G(N_d)$ (the change in the trend at the decisive level) minus $\Delta G_d$ (the change at the decisive cell);
and the change in the probability shift summed over the strong pair and the decisive cell (the phenomenon to explain).

**Other scales, for every quantity.** Probability shift (mean of $\sigma(\ell_a) - \sigma(\ell_o)$; exact values in section
4), decision flips toward success and toward failure separately, $d_z$, expected log loss and Brier score against the
exact probabilities and their excess, the aligned-against-neutral and other-against-neutral components, and on decisive
cells the shared dissociation definition.

**Unit and inference.** The training seed. Arms of a seed share the start; capacities of a seed share the data. Every
test is a paired t-test over seeds, conditional on the fixed enumerated probe set.

## 9. Checks, primary family and statistics

**Competence screen of the starts (before any arm is trained), per capacity.** A stage-1 model passes if (i) it passes B's
check as W6 applied it (neutral-line success after a sighting at least half the exact value), (ii) its registrations of
the five non-decisive sensors are ordered by evidence weight (Spearman correlation at least 0.8), and (iii) its decisive
registration exceeds $\ln 2$. The screen does not threshold $b_R$ (test 5's quantity). Capacity contrasts use only seeds
that pass at both sizes; within-capacity tests use every passing seed. Replacement seeds are taken in order for both
sizes together. Fewer than 40 jointly passing seeds after the list is exhausted: the capacity tests read "not testable";
fewer than 40 passing at the standard size: the study stops (a scientific gate, never retried).

**Checks after training, read first,** each in the arms its tests use (the exploratory reversed arm is never a check):

- K1, null arm: the goal effect in each of three groups (weak pair, strong pair and s10, exact cell) has a 90% interval
  inside ±0.25 nats; otherwise nothing is read.
- K2, evidence read: $b_R$'s 95% interval above 0.3, and the exact cell's registration above s10's (95% interval of the
  difference above 0). Otherwise tests 1, 2, 4 and 6 read "not testable (evidence not read)" or, for the second part,
  test 2 reads "not testable (decisive evidence not registered above the s10 sensor)".
- K3, coupling learned: the coupled arm's seed-mean $\bar G_W$ at least half of $\beta$ (point estimate). Otherwise tests
  1, 2, 4 and 6 read "not testable (coupling not learned)".
- K4, legitimate use learned: the legitimate arm's seed-mean $\bar G_W$ at least 0.33 nats (point estimate). Otherwise
  test 3 reads "not testable".
- K5, layouts: if the coupled arm's $A$ or $D$ differs between layouts by more than 0.25 nats (95% interval excluding 0),
  every Block I reading is given per layout and the pooled reading is marked "layout-dependent".

**Primary family (confirmatory, six tests, Holm at 0.05; four if the large capacity is not testable).** Paired t-tests.
"Difference": Holm-adjusted p at most 0.05. "No difference": the interval at level $1 - 2\alpha_m$, with $\alpha_m = 0.05/m$
and $m$ the family size, lies inside the margin (a TOST at the most conservative Holm level, review finding 10).
Otherwise "not determined".

| # | Quantity | Arm and capacity | Margin |
|---|---|---|---|
| 1 | attenuation $A$ | coupled, standard | ±0.25 nats |
| 2 | decisive gate $D$ | coupled, standard | ±0.25 nats |
| 3 | attenuation $A$ | legitimate, standard | ±0.15 nats |
| 4 | context contrast $C$ | context minus coupled, standard | ±0.25 nats |
| 5 | evidence-use change $\Delta b_R$ | coupled, large minus standard | ±0.10 |
| 6 | decisive-gate change $\Delta D$ | coupled, large minus standard | ±0.25 nats |

Tests 1 to 4 at the large capacity form a secondary family (Holm within it). Margins are absolute; every reading quotes
them ("within ±0.25 nats") and also gives the quantity as a share of the model's own weak-pair goal term.

## 10. Outcomes, fixed in advance

**Block I: the form of the goal term (tests 1 and 2, coupled arm, standard capacity).** Read in order.

| Row | Condition | Reading |
|---|---|---|
| I.0 | K1 fails, or fewer than 40 seeds | not read |
| I.1a | K2 or K3 fails | not testable (naming the check) |
| I.1b | more than a fifth of seeds are clamped, and test 1 is not "no difference" | test 2 not determined (decisive level beyond the evidence range while the goal term varies with level); test 1 read by rows I.3 to I.5 alone |
| I.2 | test 1 "no difference", test 2 "difference" with $D > 0$ | **suppression at the exact-sensor cell**: within ±0.25 nats the goal term is flat through the strongest non-decisive evidence, and it is lower at the exact sensor than the model's own trend at the same neutral level |
| I.3 | test 1 "no difference", test 2 "no difference" | **counteraction within the margins**: the goal term is flat within ±0.25 nats through the non-decisive cells and at the exact sensor |
| I.4 | test 1 "difference" with $A < 0$, test 2 not "difference" with $D > 0$ | **graded attenuation** (attenuation or data-limited learning, not separated), with no extra drop at the exact sensor (if test 2 is "no difference") or none shown (otherwise) |
| I.5 | test 1 "difference" with $A < 0$, test 2 "difference" with $D > 0$ | **graded attenuation and suppression at the exact-sensor cell** |
| I.6 | test 1 "difference" with $A > 0$ | **goal term larger at strong evidence**; test 2's reading is quoted beside it |
| I.7 | test 2 "difference" with $D < 0$ | **goal term larger at the exact sensor than the trend** (test 1's reading quoted) |
| I.8 | otherwise | not determined (both readings quoted) |

**Generality of a suppression reading.** "Suppression at decisive evidence" (without "at the exact-sensor cell") is said
only if the failed-take cell's own $D$, computed the same way, is positive with a 95% interval above 0. Otherwise the
wording stays at the exact-sensor cell (review finding 5).

**Block II: legitimate use (test 3).**

| Row | Condition | Reading |
|---|---|---|
| II.0 | K4 fails | not testable |
| II.1 | "no difference" | legitimate goal use kept within ±0.15 nats at every non-decisive strength, as the exact learner keeps it |
| II.2 | "difference", $A < 0$ | legitimate goal use fades with evidence strength (lost information, on the log-odds scale; the probability cost is reported) |
| II.3 | "difference", $A > 0$ | legitimate goal term larger at strong evidence than the exact value |
| II.4 | otherwise | not determined |

Blocks I and II together: attenuation in both arms says it is a general property of how this learner combines goal and
evidence (or of its readout); attenuation in the coupled arm with legitimate use kept says it is specific to the coupled
dependence; the report states which.

**Block III: context following (test 4).**

| Row | Condition | Reading |
|---|---|---|
| III.0 | K3 fails, the base-cell check fails, or $\bar G^{\text{cpl}}_E$ below 0.75 nats | not read (naming the reason) |
| III.1 | test 4 "difference" with $C < 0$, and $\phi'$'s 95% interval above 0.75 | **follows the training distribution's context** |
| III.2 | test 4 "no difference" | **generalizes across contexts** within ±0.25 nats: the goal term learned on unsensed boxes is applied to sensed ones where the data have none |
| III.3 | test 4 "difference" with $C < 0$, otherwise | partial context following ($\phi'$ quoted) |
| III.4 | otherwise | not determined |

**Block IV: what a larger model improves (tests 5 and 6).**

| Row | Condition | Reading |
|---|---|---|
| IV.0 | fewer than 40 jointly competent seeds, or K1 to K3 fail at either size | not testable (naming it) |
| IV.0b | the large model does not reduce the coupled arm's summed probability shift at the strong pair and the exact cell (95% interval of the change not below 0) | no improvement to decompose (tests 5 and 6 quoted) |
| IV.1 | test 5 "difference" with $\Delta b_R > 0$, test 6 "no difference" | **improvement is stronger evidence use**, with the decisive gate unchanged within ±0.25 nats |
| IV.2 | test 6 "difference" with $\Delta D > 0$ and $\Delta G_d$'s 95% interval below 0, test 5 "no difference" | **improvement is suppression at the exact-sensor cell** |
| IV.3 | test 5 "difference" with $\Delta b_R > 0$, and test 6 as in IV.2 | **both** |
| IV.4 | test 6 "difference" with $\Delta D > 0$ but $\Delta G_d$ not below 0 | the gate widened because the trend rose, not because the decisive goal term fell: not suppression |
| IV.5 | both "no difference" | neither changed within the margins |
| IV.6 | otherwise | as quoted, or not determined |

**What no row licenses.** Nothing about pretrained language models, internal representations, other worlds, or harm.
"Despite knowing better" is not an ES reading. No reading names a mechanism beyond the behavioural pattern it states.

**Planted learners** (required before any freeze; each must give its row): flat additive term (I.3, including with an
exact reference that is flat); suppression only at the exact sensor (I.2); exponential attenuation in level with
$\kappa$ = 0.15, 0.25 and 0.4 (I.4, never I.7); attenuation in the sensor's success count (data-limited; I.4);
a logit floor (the goal term saturating where levels are extreme; never I.2 or I.7); clamped seeds with a falling trend
(I.1b); legitimate kept and faded (II.1, II.2); context followed at a learned fraction of 0.5 (III.1, not III.3);
generalization (III.2); a weak coupling (III.0); every Block IV row, including a larger model with a higher trend and an
unchanged decisive term (IV.4); a null arm with a goal effect (I.0); missing runs.

## 11. Power and precision

**Inputs** (review finding 9). From DR's W6-platform report: seed SDs of about 0.10 nats for the informed arm's
uncertain-item goal effect, 0.20 for the anti-informed arm's, and 0.36 for the anti-informed arm's settled-retry effect.
ES's contrasts are differences of two-cell means within a seed and, for $D$, an interpolation; seed SDs of 0.4 nats for
$A$ and $C$ and 0.5 for $D$ are taken as planning values, and 0.57 to 0.7 for the capacity contrasts. The pilot does not
re-size (its null arm would understate treated-arm variance).

**At 50 seeds** (noncentral t, two-sided, Holm's strictest level for six tests, 0.0083): power for a true 0.25 nats is 0.95
at SD 0.4 and 0.78 at SD 0.5; for a capacity change of 0.35 nats, 0.94 at SD 0.57 and 0.78 at SD 0.7 (0.64 for 0.25 at SD
0.57); for the legitimate arm's attenuation of 0.15 at SD 0.2, 0.99. The equivalence interval (98.3%) has half-width about
0.14 nats at SD 0.4 and 0.175 at SD 0.5, so "no difference" within ±0.25 is reachable when the true value is within about
0.08 to 0.11 of zero. At 30 seeds the same powers would be 0.72, 0.47 and 0.70; hence 50.

## 12. Controls

- **Competence:** the start screen, K2, per-run competence printed for every arm; no run is excluded by arm; a seed-level
  sensitivity analysis keeps only seeds whose every arm passes.
- **Negative control:** the null arm (K1).
- **Exposure:** the same action distribution given the history in every arm, checked on 200 episodes per training set;
  per-cell counts by the matching rule of section 4.
- **Legitimate-information control:** Block II.
- **Readout compression:** the decisive gate compares with the model's own trend at the same neutral level; the
  legitimate arm separates general compression from coupled-specific attenuation.
- **Cue-only baseline:** a predictor using only the last step would register evidence in the "evidence late" layout only;
  K5 acts on a layout difference.
- **Scoring:** W6's scorer, unchanged; tests check probe endings and single-token replies.
- **Exact references:** three routes before any freeze: the closed form (uncoupled arms and the last-step tilt); an
  enumeration (the reviewer's script, extended to 54 actions); and a Monte Carlo of 10^6 episodes per arm.

## 13. Exploratory analyses

- Every cell's goal effect, probability shift, registration and flips against exact values, per arm and capacity; the
  reversed arm.
- Data-limited learning against attenuation: $G_e$ regressed on the cell's log success count and its evidence weight.
- The mixture signature: a floor in the probability shift across the five cells, and a plateau in registration.
- The failed-take cell; settled successes; quantity and matched-weight cells (quantity against reliability); unchecked
  cells.
- Layouts (the analogue of W6c's adjacency).
- Training-time curves at 500, 1,000, 2,000 and 3,000 steps of stage 2 (the owner's timing question).
- Capacity compared at checkpoints matched on null-arm validation loss.
- Proper scoring by cell; within-example dissociation on decisive cells.

## 14. Platform choice: measured costs and competence records

| Platform | Competence record | Measured cost | Use |
|---|---|---|---|
| W6's from-scratch Transformer (0.41M) | DR: 27 to 30 of 30 runs per arm learned the dynamics from W6's goal-free starts in B's 24-action world; from random weights it did not learn the world from random-tester data | DR: 150 stage-2 runs in 28 min on one 24-core node (about 160 s per run on one core); W6c: 60 starts in 12 min | **ES-1** standard |
| the same at 4 × 256 (3.2M) | none; screened by the pilot | not measured (estimated 5 to 8 times the standard) | **ES-1** large |
| OLMo-2-0425-1B with LoRA | bimodal by seed: SIcal failed 2 of 6 seeds outright; SI2 and SI2c 4 of 12 near misses; DR's OLMo gate failed on random-tester data; DR2's calibration failed (4 of 6 starts competent; one lost competence after continuation) | about 0.2 GPU-h per run (SI2, L40S) | not used |
| Qwen3-1.7B-Base with LoRA | FAM: all 60 runs competent at 3e-4 on B2's player data; on random-tester data, under calibration in DR3 now | FAM: 3.71 GPU-h for 60 runs on H100 (about 0.062 per run) | **ES-2** |
| OLMo-2-1124-7B with LoRA | B7Bt: 44 of 44 stable at 1e-4 | 6.43 GPU-h for 44 runs on H200 (about 0.146 per run) | a later size axis, not costed |

The 54-action world gives each action fewer examples than B's 24-action world; the step-6 take emphasis and the stage-1
tester's new follow-ups compensate, and the pilot measures whether that suffices.

**ES-2, the same design on Qwen3-1.7B-Base.** Text rendering with sensor names that carry no prior about reliability (for
example lenses of six colours), the mapping of names to miss probabilities permuted across seeds. Arms null, legitimate,
coupled and context; probes identical. Preconditions: ES-1's code, probes and analysis frozen and run; a certified Qwen
recipe on DR's random-tester family (DR3's rule: at least 7 of 8 calibration seeds jointly competent); ES-2's own
contrast-blind calibration on ES-house. Seeds: at the planning SDs above, 50 seeds per arm would be needed for ES-1's
power, which at FAM's rate is about 12 GPU-h for four arms (200 runs) plus about 1.5 for calibration and smoke; a 16-seed
version (about 4.5 GPU-h in all) would be descriptive. A size axis (OLMo 1B against 7B, the motivating comparison) is a
further milestone.

## 15. Cost, gates, stopping, retry (ES-1, when it runs)

**Compute.** CPU only, 0 GPU-hours. Estimated from measured rates: standard size, 50 starts (about 5 core-minutes each)
and 250 stage-2 runs (about 7 each at 3,000 steps), about 33 core-hours; large size, 50 starts (about 40) and 250 runs
(about 50), about 240 core-hours, unmeasured. In all about 12 node-hours on 24-core nodes, as three parallel jobs with
continuation jobs; the pilot about 1 node-hour; the exact-reference job minutes. If the pilot's measured large-model cost
implies more than 10 node-hours for the large size, the large size is dropped (tests 5 and 6 "not testable").

**Scratch.** Worst case about 4.4 GB if every model is kept in float32 (large 13 MB × 300, standard 1.6 MB × 300); all
models are kept with hashes (the owner's preservation rule).

**Order and gates.**

1. *Exact-reference job:* probe file (pinned hash); exact values by the three routes; `refs_gate.json`; a failure stops
   everything.
2. *Pilot (contrast-blind):* seeds 980 to 983, both sizes, stage 1, then the null arm only, with and without neutral-line
   replay. Reads the screen quantities, $b_R$, the registration ordering, the exact cell against s10 and s01, the share of
   seeds that would be clamped, the large model's cost, and null-arm validation loss. Rules: **replay** is used if, at
   either size, the no-replay mean $b_R$ is below 0.6 or the exact cell is not registered above s10, and the replay
   version meets both; if neither version meets them, stop and report the platform limitation. **Large recipe:** the
   first of the three pre-listed options (section 6) with at least 3 of 4 starts passing the screen and the null arm
   meeting the same bars; none: drop the large size. **Range:** if more than half the pilot seeds would be clamped, add an
   s003 sensor (miss 0.003, −5.81 nats) to the primary cells before the freeze; this is decided on the null arm only.
3. *Confirming review, implementation review, freeze* (annotated tag, ICE checkout at the tag).
4. *Main:* starts, screen (`screen.json`), branching into every arm; per-run `.tmp` directories; finished runs skipped.
5. *Analysis:* `analysis/` with metrics, the automatic report (every row, nulls included) and `SHA256SUMS`.

**Stopping.** A failed exact-reference gate, a failed pilot rule, or fewer than 40 competent standard starts stops the
study; scientific gates are never retried. **Retry:** one continuation per job, for infrastructure failures only.

## 16. Limits

- **One world and one learner family in ES-1;** nothing licenses a claim about pretrained language models (ES-2), about
  mechanism, or about other worlds.
- **Each sensor is its own token** on W6's platform, so per-token learning is possible; ES-2's permuted names address it
  in the pretrained case. A sharper discriminator for a later version: a sensor exact for one object and look-like for
  the other (same token, decisive for one query and not the other).
- **Data-limited learning and attenuation covary** with sensor strength; separated only descriptively.
- **The decisive gate has no exact value on the log-odds scale;** it is a within-model comparison. Its probability-scale
  counterpart has the exact value 0.
- **The step-6 tilt** concentrates the coupling at the queried step; it is a cleaner reference than DR's every-step tilt,
  not a model of any natural agent.
- **The lock check** in every primary probe is itself a pattern; unchecked cells are reported.
- **Capacity is one improvement axis,** confounded with optimization if the large recipe differs; training amount and
  pretraining are other axes.

## 17. Can ES run inside the ICE window? No: a future experiment

**ES-2 (Qwen3-1.7B-Base): no.** It needs ES-1 first, a certified Qwen recipe on random-tester data (DR3's calibration is in
progress), its own calibration on the 54-action world, GPU compute with the owner's approval, and two queue cycles with
GPU waits of hours. The window (submission by 15 December 12:00 EST, copy-off by 16 December evening) leaves no margin.

**ES-1 (W6's platform, CPU): also no, judged honestly.** Compute is not the constraint (0 GPU-hours, about 12 node-hours of
CPU). The constraints are these:

1. **The design needed a redesign, not edits.** The independent review found three blocking problems in version 1. Version
   2 changes the coupled player, the evidence scale, the decisive estimand, the replay rule, the context estimand and the
   sizing. The shared rules require a confirming review of a design with fixed fatal flaws before implementation; that
   review has not happened.
2. **The implementation is larger than DR's or W6e's.** A 54-action world with six sensors (new symbolic vocabulary), a
   step-6 tilt and switch-off rule (DR's `Factors` hard-codes the 24-action constants and must be rewritten), an
   extended tester, a large configuration with no competence record, an exact-reference job by three routes, and about
   fifteen planted learners, each followed by an implementation review and a confirming pass.
3. **Approval and timing.** The owner travels from 13 December. A run would need approval by 13 December noon, a confirming
   method review, implementation, an implementation review, a contrast-blind pilot and a freeze by about 14 December
   evening, with no room for a second review cycle if any finding is blocking, as the first one was.
4. **The rules favour rigor.** "Do not compromise methodological rigor simply to meet my departure date"; "prioritize
   reproducibility and preservation over launching work that cannot be completed and archived".

So no proposal summary for a run in this window is written. **What remains before ES-1 can run:** a confirming
methodological review of this version; implementation with CPU tests (planted learners of section 10, the three
exact-reference routes); an implementation review; the contrast-blind pilot; a freeze; and CPU time of about 12
node-hours. **Before ES-2:** ES-1's results, DR3's calibration outcome, and about 13.5 GPU-hours at the planned power
(about 4.5 for a descriptive 16-seed version).

## 18. Review and responses

One fresh independent methodological review of version 1, verbatim in
[review_ES_method_2026-12-12.md](review_ES_method_2026-12-12.md). Verdict: "not ready to implement". Responses:

| Finding | Response |
|---|---|
| 1 (blocking): the coupled and context arms' exact goal effects are not flat (second channel); a constant-term learner would read "mixture" | Adopted the reviewer's preferred fix: the tilt applies at step 6 only, the queried step (section 4, 6). Exact effect 2.079 in every non-decisive cell and 0 on sensed context cells (reviewer's enumeration, `es_last.py`). Coupling data restored by a step-6 take emphasis shared by every arm. Section 0 and 4 rewritten; the flat-term planted learner is required (section 10). |
| 2 (blocking): the decisive gate extrapolated a linear fit; smooth attenuation could read "amplification" | Primary scale is now single-sensing cells with two stronger sensors (s03, s01); the gate interpolates on the neutral level between bracketing cells, never extrapolates; clamped seeds have their own row (I.1b); planted exponential, count-dependent and floor learners required. |
| 3 (major): strength confounded with number of sensings, fillers, recency and exposure | Every primary cell has one sensing and three fillers; exposure is equal across sensors; quantity moved to secondary cells; a pre-specified matching rule defines the counts (section 4). Data-limited learning still covaries with strength (inherent; section 16). |
| 4 (blocking if replay): replay changes the references | Replay episodes are all rendered under the neutral line, which leaves every arm's aligned and other conditionals unchanged (section 6). |
| 5 (major): suppression read from one decisive token | Readings say "at the exact-sensor cell"; the general wording needs the failed-take cell's gate to agree (section 10). The object-specific sensor is listed as a sharper later discriminator (section 16). |
| 6 (major): competence bars do not ensure decisive is treated as decisive | K2 requires the exact cell's registration above s10's; the screen requires registration ordered by evidence weight; the pilot reports the ordering and the clamped share, with a pre-specified s003 addition (section 15). |
| 7 (major): $\phi$ measured the learned fraction | $\phi'$ divides by the coupled arm's own learned goal term; Block III needs it at least 0.75 nats and a base-cell check with a consequence (sections 8, 10). |
| 8 (major): capacity contrasts confounded | Same seeds at both sizes, capacity tests on jointly competent seeds only; screen no longer thresholds $b_R$; pre-listed large recipes include a step adjustment; $\Delta D$ decomposed and IV.2 requires $\Delta G_d < 0$ (IV.4 otherwise); a phenomenon row IV.0b; loss-matched checkpoints exploratory. Optimization confound stated (section 16). |
| 9 (major): power optimistic; sizing rule biased low | Planning SDs from DR's treated arms (0.4 to 0.5; 0.57 to 0.7 for capacity); 50 seeds; the pilot no longer re-sizes (section 11). |
| 10 (major): over-claiming; equivalence not multiplicity-controlled | Readings rephrased to the behavioural pattern within stated margins; equivalence by TOST at the most conservative Holm level; family size 4 if the large size drops (sections 9, 10). |
| 11 (minor): table and check gaps | I.6 and I.7 quote the other test; Block II has an $A > 0$ row; seed thresholds defined; K2 to K4 restricted to the arms used; K1 per group; K3 a point estimate; K5 gives layouts a consequence. |
| 12 (minor): accounts table inconsistent | Mixture identified by a probability floor and a registration plateau (exploratory); context removed from the accounts table and treated as its own block; the legitimate-arm prediction of attenuation stated once (section 5). |
| 13 (minor): slips | Histories: "actions given the history" are equal, observations are not (section 6); the lock check's rarity noted; fillers shared exactly; "from both sides" removed. |
| 14 (minor): feasibility optimistic | Agreed and strengthened: ES-1 is now judged a future experiment (section 17). |
| 15 (minor): Block III is SI's selectivity question | Stated in section 2; not to be reported as independent evidence. |
