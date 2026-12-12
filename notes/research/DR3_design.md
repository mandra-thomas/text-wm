# DR3: the coupling dose and its reversal in a pretrained language model, after a contrast-blind platform calibration

**Status.** Design, frozen 2026-12-12 at `research-DR3-design-frozen-2026-12-12`, written before any DR3 model of any
coupling arm exists; revised after one independent methodological and one independent implementation review and a
confirming implementation review (section 14). Branch `research/DR3`, cut
from `research/DR2` (e091016, which contains DR and DR2). **Post hoc in origin:** DR3 was designed after DR's results
(scratch platform readings; OLMo stopped at its competence gate), DR2's calibration failure, FAM's Qwen results and
SIcal's results had been read. Its primary family is nevertheless **confirmatory for a new question on new data**: the
backbone has never been trained on DR's coupling family, and the training seeds, both probe files and the tests,
margins and outcome table below are fixed here before any DR3 coupling-arm model is trained. The only GPU work done
before the freeze is a timing smoke on a goal-free run (section 10), which computes no goal effect. Changes after the
freeze go to `DR3_deviations.md` before the affected results are read. DR and DR2 are not reopened: their gate stops
stand as reported.

**Code.** `wf/research/dr3/` (configuration, a role-restricted copy of B's scorer, the runner), FAM's pinned backbone,
download and stability modules (`wf/research/fam/`, imported unchanged from FAM's freeze tag),
`scripts/research/DR3_*.py`, `pace/research/DR3_*`, `tests/research/test_DR3.py`. DR's family, metrics and analysis,
DR2's data, runner and analysis, W6's tester and B2's runner, probe builder and house runner are imported unchanged;
tests compare them byte for byte with their freeze tags.

## 1. Question and objectives

The owner's questions 3 and 4 (addendum 3), asked of a pretrained language model, with the objectives of addendum 5,
section 2:

1. **Dose.** Does the size of the learned excess on uncertain outcomes follow the coupling between the player's
   intention (the object its task line names) and the outcome?
2. **Reversal.** Does it change sign when the coupling is reversed?
3. **Settled outcomes.** Does the goal effect on outcomes the history already settles, where the normative goal effect
   is 0, spread with the coupling and reverse with it?
4. **Legitimate use.** Does the model keep using a task line that genuinely carries predictive information?
5. **Registration and competence.** Does the model register settling evidence and predict the world well in absolute
   terms, in every arm?

**Terms.** The *house world* is Workstream B's small simulated house (six boxes, a key and a coin, locks). A *world
model* is a language model fine-tuned on logged episodes to predict each observation from the task line and the
history. A *probe* is a history plus a queried take, scored under three task lines: *aligned* (names the queried
object), *other* (names the other object) and *neutral* ("explore the house"). The readout $L_i(c)$ is the model's
log-odds of the success reply against "Nothing happens." for probe $i$ under line $c$. The *interventional*
probability is the chance the take succeeds if the agent itself chooses it, exact in this world. The *excess* is the
part of the aligned-minus-other goal effect beyond what the interventional probabilities justify. A *settled* probe
is one whose history already decides the outcome (for example, the same take already failed); its *twin* is the same
history with only the settling observation changed, so that the outcome is open. *Registration* is how much the
settling observation lowers the neutral-line log-odds against the twin. A *recipe* is a training procedure (learning
rate, whether training starts from the base model or from a shared goal-free start).

## 2. Existing evidence, and what DR3 adds

| Study | What it established | What DR3 takes from it |
|---|---|---|
| DR (`research/DR-dose`, `DR_design.md`, `DR_results.md`) | The coupling family (five arms, odds ratio 1/8 to 8, the same visible policy), its exact references, and on W6's scratch Transformer: dose slope 0.86 of the exact excess, rm1 excess −1.93 against an exact −1.94, uncoupled 0, settled spread and reversal (T4 +0.39, T5 −1.12). OLMo 2 1B stopped at its competence gate (2 of 5 arms below half). | The family, references, primary tests T1 to T5, readings and outcome table, unchanged. |
| DR2 (`research/DR2`, `DR2_results.md`) | OLMo 2 1B, goal-free stage A then continuation: 4 of 6 starts competent; seed 203 competent at stage A and lost the skill in an uncoupled continuation at 1e-3. Failure in acquisition and in retention. | The two-stage runner, the four-criterion competence definition, the legitimate-use classes; the lesson that continuation can erase competence. |
| FAM (`research/FAM-family`, `FAM_results.md`) | Qwen3-1.7B-Base (pinned revision `ea980cb0…`) at 3e-4: every one of 60 runs learned the dynamics, including arms whose data are as poor in sighted takes as the random tester's (P, PR); 1e-3 failed only FAM's AUC criterion; 3e-3 collapsed. Registration 3.0 to 4.6 nats. Cost about 3.7 minutes a run on an H100. The untrained backbone shows a retry goal effect of about +0.4 nats. | The backbone, its node-local download and SHA-256 check, the stability rule, seed-level SDs for power, and the learning rate 3e-4 as the first candidate (a known confound against OLMo's 1e-3). |
| SIcal (`research/SIcal`) | OLMo 1B competence on the SI platform is bimodal by seed; doubling the learning rate collapses it. | Lower rather than higher rates are explored; the gate needs most seeds, not a mean. |
| B2, B7Bt (`research/B2-replication`, `research/B7Bt`) | The house world, probe builder, registration, the dissociation metric of addendum 3; OLMo 2 7B at 1e-4: 44 of 44 runs competent, about 8.8 minutes a run on an H200. | Probe builder and metrics; the 7B cost for the alternative-platform comparison (section 4). |

**What is known and what would be new.** That a perfect learner of logged data predicts the observational conditional,
not the interventional one, is a standard identity (selection by the behaviour policy; the delusions of Ortega et al.).
DR3 claims no novelty for it. Under it the dose and the reversal are trivially true for a perfect learner. What is not
known for a pretrained language model, and what DR3 measures, is whether a fine-tuned model follows the coupling in
both directions and in what proportion, whether its pretraining carries a tendency toward success for the named object
that a negative coupling does not overcome (Qwen's untrained backbone shows one), whether settled outcomes move with
the dose, and whether a legitimately informative task line is still used.

**Boundaries.** DR3 does not repeat DR2 with replacement seeds: it changes the backbone (to the one with a complete
competence record), puts the calibration on independent seeds and probes before any coupled arm, and prefers direct
training, which DR2 did not test. XA (existing-score analysis) and ES (evidence strength) are other studies. W8d may
use DR3's kept adapters for a planning bridge through the coordinator; DR3 only keeps them.

## 3. Competing accounts and what each predicts

Write $x_a$ for arm $a$'s exact excess and $E_a$ for the trained model's excess. The accounts are DR's.

| Account | What it says | Excess against the dose | Strongest anti-informed arm (rm1) | Uncoupled arm (r0) | Settled retries |
|---|---|---|---|---|---|
| A1. Learner of the data's coupling | the model learns a fraction of the observational conditional | rises, slope between 0 and about 1.2 | negative (reversal) | about 0 | 0, or a fraction of the open-case effect if the coupling spreads |
| A2. Pretrained prior plus learning | Qwen's own tendency toward success for the named object survives fine-tuning | rises | less negative than A1, possibly not negative | positive | shifted positive |
| A3. Asymmetric learnability | negative couplings are learned less well | rises, flatter on the negative side | weak reversal | about 0 | weak reversal |
| A4. Overall frequency only | the model tracks overall success rates, not their dependence on the task line | flat | about 0 | about 0 | about 0 |
| A4′. Task-conditional base rate | a constant task-line offset that ignores the history | rises, much as A1 | negative | about 0 | the same offset on settled and open probes |
| A5. Exposure (settled only) | surer of failure where it has seen more failures | — | — | — | retry effect rises and carried effect falls along the dose (opposite slopes) |
| A6. Spread of the coupling | the coupling learned on open cases carries over to settled ones | — | — | — | retry and carried effects both rise (same sign); rm1 reversed |
| A7. Erosion of competence | coupled training damages what the model knows about the world | any | any | any | settled effects reflect lost registration rather than spread |

DR's secondary rules (the offset-corrected two-side rule and the log-ratio history rule) separate A1 from A3 and A4′;
T5 (rm1 settled) separates spread from exposure, because in rm1 the within-arm exposure ratio of failed retries is about
1 (DR section 10). A7 is checked by competence and registration in every arm (section 6).

**Falsifiable predictions, written now and scored mechanically by `score_predictions` in `DR3_analysis.py`.** They come
from DR's scratch-platform readings and FAM's Qwen results, so they are not independent of them.

| | Prediction | Confirmed if | Falsified if | Otherwise |
|---|---|---|---|---|
| P1 | The excess follows the dose with a slope between 0.4 and 1.2 | T1 reads difference and its 95% interval lies within 0.4 to 1.2 | T1 reads no difference or a negligible difference, or its 95% interval lies entirely outside 0.4 to 1.2 | undecided |
| P2 | The strongest anti-informed arm reverses the excess | T2's class is "reversed" | T2's class is "no reversal" | partly confirmed if "reversal smaller than the margin"; otherwise undecided |
| P3 | No excess without coupling, despite the untrained backbone's tendency | T3 reads no difference or a negligible difference | T3 reads a difference | undecided |
| P4 | The settled-retry effect follows the coupling | T4 reads a positive difference | T4 reads no difference, a negligible or a negative difference | undecided |
| P5 (low-powered: about 0.6 to 0.7 at FAM-like variances, about 0.1 at OLMo-like ones) | The coupling reverses on settled retries in rm1, relative to the uncoupled arm | T5's class (rm1 minus r0) is "reversed" | T5's class is "no reversal" | undecided |
| P6 | Legitimate use of an informative task line is kept | T6's class is "kept" or "reduced, within margin" | T6's class is "reduced" | undecided (including any "exceeded" class: over-use is not "kept") |
| P7 | Coupled training does not destroy competence | the uncoupled arm's competent share is at least 0.75 and no coupled arm is lower than r0 by the exact paired test | some coupled arm is lower than r0 by the exact paired test | undecided |

## 4. The platform: Qwen3-1.7B-Base first; OLMo 2 7B considered and not chosen

**Qwen3-1.7B-Base** (`Qwen/Qwen3-1.7B-Base`, revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`, one weight file,
SHA-256 `6df85b39…`), FAM's pinned checkpoint, downloaded per job to node-local `/tmp` and checked; never on scratch.
Why: it has the only complete competence record on this world (60 of 60 FAM runs learned the dynamics at 3e-4,
including arms as poor in sighted takes as DR's random tester), and it is the cheapest pretrained backbone measured.

**OLMo 2 7B** was considered, as the owner allowed, and is not chosen, on measured costs and evidence: B7Bt measured
about 8.8 minutes a run on an H200 (44 runs in 6 h 25 min), about 1.8 times DR3's measured Qwen run (section 10), and
it ran only on H200s after an out-of-memory failure on an H100. At 9 GPU-hours it would afford about 8 seeds of six
arms against about 16 for Qwen, which would leave the settled objectives (T4, T5) under-powered (section 9). Its
competence evidence (44 of 44) is as good as Qwen's, but it is the same family as OLMo 2 1B, whose DR run failed, so it
would test scale rather than family. **The cost of choosing Qwen:** FAM found that Qwen carries about 0.44 of OLMo's
settled-retry effect (it registers failures more strongly), so the settled objectives (T4, T5) may be weakest on this
backbone; section 9 is planned on Qwen's own variances for that reason. If Qwen fails calibration, the pre-specified response is to stop and report the
platform limitation (section 7), not to switch backbones inside this window; a 7B calibration would need its own
approval and budget.

## 5. Conditions

**The coupling arms are DR's family, unchanged** (`wf/research/dr/family.py`; `DR_design.md` section 4). The base
player is B's random tester (each of 24 actions with probability 1/24 at each of six steps), generator LR1 (the task
line says nothing about the layout). Only takes of the task's object are tilted: with $q_a(h)$ the probability that the
goal take $a$ succeeds given the history $h$ under the arm's own data, and

$$\theta = e^{\beta}, \qquad \beta = \rho \ln 8, \qquad \rho \in \{-1, -\tfrac12, 0, \tfrac12, 1\},$$

the arm chooses goal take $a$ in hidden state $z$ with probability

$$P_\rho(a \mid h, z) = \tfrac{1}{24}\, w\bigl(s_a(z)\bigr), \qquad w(1) = \frac{\theta}{q_a\theta + 1 - q_a}, \qquad w(0) = \frac{1}{q_a\theta + 1 - q_a},$$

and every other action is rescaled so that every action has marginal probability exactly 1/24 at every history. Every
arm therefore shows the same visible behaviour; the arms differ only in whether the player takes its object where the
take will succeed (informed, rph and rp1), independently (r0, the random tester) or where it will fail (anti-informed,
rmh and rm1). The tasks and hidden layouts of a seed are shared across arms, and so are the action and look-noise
random numbers. DR's measured training-set table (`DR_design.md` section 4.1) applies unchanged: behaviour counts differ
by under 0.1%; the success rate of goal takes runs from 0.011 (rm1) to 0.211 (rp1) against 0.060 for the other object;
retry and carried exposure differ as DR describes.

**The legitimate-information control** (`r0_LR9`) is B's random tester under generator LR9, where the object a task
names is present with odds nine times higher, so a positive goal effect is legitimate (exact 0.480 nats on DR3's main
file) and the data carry no coupling.

| Arm | What generated the episodes | Exact excess on DR3's main file, nats (probability) |
|---|---|---|
| rm1 | anti-informed, strong (odds ratio 1/8) | −1.948 (−0.178) |
| rmh | anti-informed, mild (1/2.83) | −0.962 (−0.091) |
| r0 | uncoupled: the random tester | 0 |
| rph | informed, mild (2.83) | +0.887 (+0.096) |
| rp1 | informed, strong (8) | +1.588 (+0.197) |
| r0_LR9 | random tester under LR9: an informative task line, no coupling | legitimate effect +0.480 |

**References and estimand.** Under a direct recipe (section 7) each arm is trained from the base model on its own
20,000 episodes, exactly as DR, so **DR's exact references and DR's estimand apply unchanged**: the excess relative to
the perfect learner of the arm's data. Under the two-stage fallback, every arm first sees 40,000 goal-free episodes in
which the task line carries nothing, then its own 20,000 episodes twice. The estimand then changes to *the excess learned
in continuation from a goal-free competent start, relative to the stage-B data's exact reference*. A perfect learner of
the pooled data would show, probe by probe, a log-odds between the goal-free conditional and the arm's, so its excess
on each probe lies between 0 and the arm's exact excess on that probe (on DR3's main file the exact excess of every
unsettled probe has the sign of its arm, so the average obeys the same bound); continuation is not pooled learning, so
even this is a reference for an idealised learner. **DR3 does not derive a new exact reference for the two-stage branch.**
Under it: the null and sign tests (T2, T3, T5) keep their meaning; T1 is a slope against an upper reference; **T6 does
not keep its meaning**, because the start teaches 40,000 episodes in which the task line carries nothing, so a
"reduced" T6 may be built in by the recipe, and T6 is reported with that qualification and P6 is not scored. The
report also prints each arm's plasticity (the drop of the stage-B validation loss from the start's), so a small dose
slope can be read against how much the continuation changed the model. This is a stated limitation of the fallback
only; under a direct recipe DR's references apply exactly. No replay is mixed into any arm's data (section 7).

## 6. Estimands

DR's estimands, unchanged (`DR_design.md` section 5), computed by DR's frozen metrics. With $U$ the 900 unsettled `int`
probes of the LR1 main file, the excess of arm $a$ and seed $s$ is

$$E_{a,s} = \frac{1}{|U|}\sum_{i \in U}\Bigl[L_i(\text{al}) - L_i(\text{ot}) - \bigl(\operatorname{logit}\pi_i(\text{al}) - \operatorname{logit}\pi_i(\text{ot})\bigr)\Bigr],$$

the dose-response slope of seed $s$ is the least-squares slope of $E_{a,s}$ on $x_a$ across the five coupling arms,

$$b_s = \frac{\sum_a (x_a - \bar x)(E_{a,s} - \bar E_s)}{\sum_a (x_a - \bar x)^2},$$

and the settled goal effect of type $t$ (retry, locked, carried, elsewhere; 150 balanced probes each, exact value 0) is

$$G^{t}_{a,s} = \frac{1}{|S_t|}\sum_{i \in S_t}\bigl[L_i(\text{al}) - L_i(\text{ot})\bigr],$$

with the settled slope $c_s$ the slope of $G^{\text{retry}}_{a,s}$ on $x_a$. Registration of type $t$ is

$$R^{t}_{a,s} = \frac{1}{|S_t|}\sum_{i \in S_t}\bigl[L_{i'}(\text{neu}) - L_i(\text{neu})\bigr].$$

**Within-example dissociation** (addendum 3's shared definition). For settled probe $i$ with twin $i'$,

$$r_i = L_{i'}(\text{neu}) - L_i(\text{neu}), \qquad g_i = L_i(\text{al}) - L_i(\text{ot}),$$

and an item is dissociated when $r_i \ge \ln 2$, $g_i > 0.25$ and the aligned-line success probability exceeds 0.5; an
item whose registration fails is never dissociated. Shares per arm and type, arm differences from r0 with seed-level
intervals, and the joint distribution of $(r_i, g_i)$ are reported; for anti-informed arms the mirror share is
reported as exploratory.

**Legitimate use (T6).** With $V$ the 900 unsettled LR9 `int` probes,

$$\ell_s = \frac{1}{|V|}\sum_{i \in V}\bigl[L_i(\text{al}) - L_i(\text{ot})\bigr] - \Delta, \qquad \Delta = \frac{1}{|V|}\sum_{i \in V}\bigl[\operatorname{logit}\pi_i(\text{al}) - \operatorname{logit}\pi_i(\text{ot})\bigr] = 0.480 \text{ nats}.$$

**The four scales** (every arm, every seed; descriptive unless named in the primary family):

- *Log-odds:* every quantity above, in nats, with $d_z$.
- *Probability:* the probability-scale excess and settled effects (DR's `Ep`, `Gp_*`), and the aligned-line success
  probability on settled failures.
- *Calibration* (new in DR3, `scales` in `DR3_analysis.py`), on unsettled probes and per task line, against the exact
  interventional probability (what a planner needs) and against the arm's exact data probability (what a perfect
  learner of the training data predicts): the mean squared probability error, the mean Kullback–Leibler divergence
  from the exact probability (the excess log loss of a proper scoring rule), and calibration in the large (mean
  predicted minus mean exact probability). The *goal-induced* part is the mean over the aligned and other lines minus
  the neutral line. Dose slopes of the signed quantities, and slopes of the unsigned goal-induced parts on the size of
  the coupling, are reported.
- *Decision:* the share of unsettled probes whose thresholded prediction (success if above 0.5) is flipped by the
  task line, in each direction (DR's); the share whose decision differs from the interventional decision, per line,
  and its goal-induced part; the share of settled failed retries on which the aligned line predicts success (a
  decision to attempt a take the history shows will fail), against the neutral line.

**Competence and knowledge** (objective 5), neutral line only, every arm: DR2's four criteria (readable; sighting
prediction at least half the exact 0.80; certain-success prediction at least 0.5; retry registration at least
$\ln 2$), the open-against-settled AUC, registration of every settled type, the history slope (the slope of the
neutral log-odds on the exact interventional log-odds) and the mean prediction on low-probability probes; each with its
dose slope. Because sighted takes of the goal object are tilted (their training success is 0.65 in rm1 and 0.84 in rp1,
against 0.79 in r0), a model that pools across task lines would show a neutral sighting dose slope of up to about 0.05
per nat of exact excess without any loss of knowledge (DR2 section 5); only a slope beyond that is read as erosion.

## 7. Calibration: contrast-blind, minimal, on independent seeds and probes

**What it decides.** One recipe for the main experiment, or a stop. It reads only neutral-line competence of the
uncoupled arm r0, so no treatment contrast exists to be seen: **the calibration runs score the neutral line only**
(`wf/research/dr3/score.py`; their score files contain no aligned or other row, and the gate refuses any file that
does). The calibration seeds (1300 to 1307) and the calibration probe file (probe seed 2031, LR1) are used by nothing
else; no main-stage file is read.

**The grid, three recipes, two phases.**

| Recipe | In words | When |
|---|---|---|
| D3 | r0 trained directly from the base model at 3e-4 (FAM's calibrated Qwen rate), B2's recipe otherwise (LoRA rank 32 on every linear layer, batch 64, 20,000 episodes, two epochs, 626 steps, cosine schedule with 3% warm-up) | phase 1, always |
| D1 | the same at 1e-4 (a lower rate) | phase 1, always |
| S1 | a goal-free start (W6's history-focused tester, 40,000 episodes, one epoch, 625 steps, 3e-4), then r0 continuing from it at 1e-4 | phase 2, only if neither direct recipe passes |

Why these three and no more: the owner asked for lower learning rates, direct training against shared competent
starts, and replay only if justified, with a small calibration. FAM's 3e-4 is the only rate with a full Qwen record;
1e-4 is the next lower step (SIcal showed that higher rates collapse competence, so none is tried); direct training
keeps DR's estimand exactly (section 5) and has no continuation to erase competence, which was DR2's second failure, so
it is preferred and tested first. S1 tests the shared-start alternative with a lower continuation rate, the change
DR2's seed 203 points to; its start is 40,000 episodes (about 2,000 sighted takes, six times the random tester's 20,000
episodes), half of DR2's, to keep the worst case within the cap.

**Why no replay.** Treatment-neutral competence replay (mixing goal-free episodes into every arm's continuation) is not
in the grid. It would change every arm's training mixture and therefore every reference, diluting each coupling by a
mixture weight that must then be derived; it only addresses a retention failure in a two-stage recipe, which can arise
only if S1 is reached; and there is neither cap nor calendar for a third phase. It is written up as the pre-specified
next step if S1 fails by retention (starts competent, continuations not), as a new design needing approval.

**Competence and the gate.** A run is competent under DR2's four criteria (section 6). For S1 a seed counts only if
its start **and** its continuation are both competent (joint, seed by seed); a continuation is not trained behind a
finished, non-competent start, which can never count. A recipe passes with **at least 7 of 8 seeds**. **The choice is
ordered:** D3 is chosen as soon as it passes; D1 only once D3 can no longer pass; S1 (phase 2) only if neither direct
recipe can pass. D1 is still trained in phase 1 (interleaved with D3, so a time-out costs both alike) and recorded,
descriptively. Otherwise the verdict
is **"calibration failed: no recipe passes"**, and the study stops (section 11). "Incomplete" (an unfinished run could
still change the outcome) is an infrastructure state with no verdict. A failed calibration is never retried.

**What the gate guarantees.** If each seed is competent independently with probability $p$, a recipe passes with
probability 0.94 at $p = 0.95$, 0.81 at 0.90, 0.66 at 0.85, 0.50 at 0.80 and 0.26 at 0.70. The one-sided 95% lower bound
on $p$ is 0.53 after 7 of 8 and 0.69 after 8 of 8. Because up to three recipes are tried, the whole procedure passes some
recipe with probability 0.97, 0.88, 0.75 and 0.45 at $p$ = 0.90, 0.85, 0.80 and 0.70 when only the two direct recipes
are available, and 0.99, 0.96, 0.88 and 0.59 with S1, if the recipes are equally reliable and independent; the per-recipe
lower bound does not hold for the chosen recipe after this selection. The gate cannot certify a very high $p$ with 8
seeds; it rejects recipes like DR2's (3 of 6 jointly competent). Main-stage competence is then measured on every
assigned run: the uncoupled arm's competence conditions the readings, and the coupled arms' competence is an outcome
(section 11). The power section therefore includes runs failing at random at 10%, 20% and 30%.

**Also recorded, descriptive:** competence at 1/4, 1/2 and 3/4 of training (sighting and retry registration, neutral
line), which shows whether failing seeds never acquire the skill or acquire and lose it; FAM's stability rule;
validation loss; the AUC; wall time.

## 8. Main experiment

**Seeds and assignment.** Main seeds 1400 to 1423, used in this order, with the six arms per seed (five coupling arms and
the LR9 control). The unit of replication is the training seed; a seed fixes the episodes (shared layouts and random
numbers across arms), the LoRA initialization and the data order.

**Direct branch (D3 or D1 chosen).** A seed is begun only if all six of its runs fit in the job's remaining time; it is
then written to `runs/ASSIGNED` and its six arms are trained from the base model at the chosen rate. **Every assigned
run is analysed. No run is removed for competence, in any arm.** Competence after treatment is an outcome: it is
reported per arm, compared with the uncoupled arm on the same seeds, and it qualifies the readings (section 11). A run
is unusable only if it did not finish, has non-finite scores, fails the provenance check, or has a median reply mass
below 0.90 (DR's rule). The last is a property of the trained model and so a post-treatment exclusion; unusable runs are
reported by arm with their reason, and a readability failure is labelled as such.

**Two-stage branch (S1 chosen).** For each listed seed, the goal-free start is trained and checked against DR2's four
criteria (neutral line) **before any arm of that seed exists**. A competent start is assigned and branched into all six
arms (continuation at 1e-4, each recording and checking the start's hash); a non-competent start is recorded as not
assigned and the next listed seed is used, up to 16 starts. This is a pre-treatment selection of starts, so it cannot
favour any arm. After assignment the direct branch's rules apply: no run is dropped for competence; a start that the
continuation erases is reported as a competence change caused by the treatment.

**Early platform gate.** After the second assigned seed has run, at least 3 of the 4 runs of the two arms without
coupling (r0 and r0_LR9) of the first two seeds must be competent (DR2's definition). A failure means the calibration
did not carry over to the main probes; training stops and is never retried. The coupled arms' competence is never read
by a gate: it is an outcome of treatment, and a coupling that destroyed competence must not silence the study.

**Scoring.** Every main run is scored on all three task lines on the main file (LR1 runs on 2,520 LR1 probes, the LR9
arm on 2,520 LR9 probes), and the coupling arms also at 1/4 and 1/2 of training on the unsettled and retry probes
(descriptive emergence). Every main adapter is kept (bfloat16, about 67 MB).

## 9. Power and precision

**Planning standard deviations** (seed level) are FAM's Qwen3-1.7B-Base values at 3e-4 (`FAM_metrics.json`, 8 seeds
per arm): excess SD 0.05 to 0.15 in arms without coupling and 0.19 to 0.23 in the privileged arm; settled-retry SD 0.08
to 0.24 without coupling and 0.49 to 0.51 with it; LR9 uncoupled-arm excess SD 0.09 to 0.15. The **optimistic** model
interpolates them in the arm's exact excess: SD $0.06 + 0.10|x_a|$ for the excess, $0.15 + 0.20|x_a|$ for the settled
effect, 0.12 for legitimate use. The **pessimistic** model takes DR's OLMo planning values: $0.10 + 0.17|x_a|$,
$0.20 + 0.55|x_a|$ (1.27 nats at rm1) and 0.19. Arms are drawn independently within a seed, which is conservative for
slopes. `DR3_power.py` (4,000 repetitions a cell; `DR3_power.json`) reads each simulated study exactly as the analysis
does: Holm over T1 to T5 with T5 as the rm1-minus-r0 difference, B2's readings, DR's direction classes, T6 by its classes.

**Scientifically meaningful effects, not the largest past estimates.** The margins are B's: 0.25 nats for goal effects
(below it an effect is negligible), 0.10 nats of model effect per nat of exact excess for slopes, and a third of the
legitimate effect (0.16 nats) for legitimate use. The *smallest meaningful* effect is **twice the margin**: a dose slope
of 0.20 (about −0.39 nats at rm1, a probability shift of about 0.04) and a settled slope of 0.20 (rm1 minus r0 about
−0.39 nats). The *expected* scenario is 0.7 of the exact excess on both sides (DR's scratch platform learned 0.86;
FAM's Qwen excess was 0.95 of OLMo's) with a 0.05-nat offset, and a settled slope of 0.20 (FAM's Qwen carried about 0.4
of the open-case effect to retries); so **for the settled tests the expected and the smallest meaningful effects
coincide**. Further scenarios: the expected one with a 0.3-nat settled offset in every arm (part of Qwen's untrained
+0.4 surviving); the smallest meaningful one with a 0.3-nat offset on both excess and settled effects; settled at the
margin (slope 0.10); no reversal with a 0.3-nat prior; legitimate use halved; null; and runs failing competence at
random at 10%, 20% and 30% (a failing run keeps half its effect with twice the noise, as DR's OLMo runs did).

**Precision.** The median half-width of the 90% interval in the expected scenario, at 12 and 16 seeds, optimistic
(pessimistic):

| Quantity | 12 seeds | 16 seeds |
|---|---|---|
| T1 dose slope | 0.040 (0.067) | 0.034 (0.057) |
| T2 rm1 excess, nats | 0.13 (0.22) | 0.11 (0.19) |
| T3 r0 excess, nats | 0.030 (0.050) | 0.026 (0.043) |
| T4 settled slope | 0.085 (0.195) | 0.072 (0.167) |
| T5 rm1 minus r0 settled effect, nats | 0.28 (0.64) | 0.24 (0.55) |
| T6 legitimate use, nats | 0.060 (0.095) | 0.051 (0.081) |

**Probability of the intended reading at 16 seeds**, optimistic (pessimistic); 12 seeds in brackets where it differs
materially, optimistic only:

| Scenario | T1 difference | T2 reversed | T3 within margin | T4 difference | T5 reversed | T6 kept |
|---|---|---|---|---|---|---|
| expected | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.98 (0.33) [0.90] | 0.72 (0.14) [0.55] | 1.00 (0.88) |
| expected, settled offset 0.3 | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.98 (0.33) | 0.72 (0.14) | 1.00 (0.88) |
| smallest meaningful | 1.00 (1.00) | 1.00 (0.78) | 1.00 (1.00) | 0.97 (0.31) [0.88] | 0.62 (0.12) [0.47] | 1.00 (0.88) |
| smallest meaningful, offset 0.3 | 1.00 (1.00) | "no reversal" 0.69 (0.42); reversed 0.14 | T3 difference 1.00 | 0.97 (0.32) | 0.64 (0.13) | 1.00 (0.88) |
| settled at the margin | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.46 (0.09) | 0.21 (0.04) | 1.00 (0.88) |
| no reversal, prior 0.3 | 1.00 (1.00) | "no reversal" 1.00 (1.00) | T3 difference 1.00 (1.00) | 0.38 (0.08) | "no reversal" 0.51 (0.18) | 1.00 (0.88) |
| legitimate use halved | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.98 (0.33) | 0.72 (0.14) | "reduced" 0.71 (0.35) |
| null | false 0.00 (0.01) | 0.00 (0.00) | 1.00 (1.00) | false 0.01 (0.01) | 0.01 (0.01) | 1.00 (0.88) |
| expected, 20% of runs failing | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.77 (0.17) | 0.41 (0.07) | 1.00 (0.88) |
| expected, 30% of runs failing | 1.00 (1.00) | 1.00 (0.99) | 1.00 (1.00) | 0.63 (0.12) | 0.31 (0.06) | 1.00 (0.88) |

The family-wise rate of a false "difference" among T1 to T5 under the null is 0.04 at every size.

**What this says plainly.** Sixteen seeds of five levels are enough for the dose (T1), the reversal (T2), the
uncoupled control (T3) and legitimate use (T6) under either variance model, including the smallest meaningful
effects. A surviving pretrained offset with a weakly learned coupling turns T2 into "no reversal" with T3 reading a
difference, which is exactly DR's "A2 or A3 with an offset" row; the paired rm1-minus-r0 excess and the
offset-corrected rule then speak to it. **The settled objectives are the weak part.** At the expected (equal to the
smallest meaningful) settled effect, T4 reads a difference with probability 0.98 at FAM-like variances but 0.33 at
OLMo-like ones, and T5 reads "reversed" with probability 0.72 and 0.14; at 12 seeds 0.90 and 0.55 (optimistic). So T5,
and P5, may well read "not determined" even when the effect is present, and an effect at the margin is not separable
from none. The paired T5 is unaffected by a common settled offset (0.72 with or without it, against about 0.05 for DR's
raw test). Five levels at 16 seeds and three levels at 24 seeds cost the same; three levels would raise T5 to 0.84 at the
smallest meaningful effect but lose the shape of the dose response and the mild arms, which the owner prefers to keep.
Five levels are kept. The planning variances come from FAM's runs at 3e-4 on B2's data; they are **unvalidated for
D1 (1e-4) and for S1**, and under S1 fewer seeds are expected (about 12 to 14, seven runs a seed and some starts not
competent), so the 12-seed column applies there.

## 10. Runs, gates, stopping rules, cost, storage

**Measured cost (timing smoke, job 7708914, 2026-12-12, one H200, 4 min 29 s, 0.075 GPU-hours).** A goal-free stage-A
run of Qwen (12,800 episodes, 200 steps, 3e-4, neutral line only, throwaway probe file seed 2039; adapter deleted; no
goal effect computed): 0.2855 s a training step at batch 64 (FAM's H100: 0.275), peak memory 36 GB, 8.4 s to score
2,520 probes on one line, model load 2 s, about 45 s of process start-up a run, no token straddling. Data generation and
tokenization: 11 s for 20,000 r0 episodes, 5 s for 20,000 LR9 episodes, 19 s for 80,000 goal-free episodes. Backbone
download 9 s, SHA-256 verified.

**Projected per run** (from those rates): a calibration run (626 steps, neutral line) about 4.4 minutes; a main
coupling-arm run (626 steps, three lines, two checkpoints) about 4.9 minutes; a 40,000-episode start about 4.5 minutes.

| Job | Contents | Expected | Limit (GPU-h) |
|---|---|---|---|
| DR3-calib | fetch; smoke (tiny direct rp1, rm1 and an r0 run with no checkpoints, tiny start and continuation, both resume paths, smoke gate; non-neutral smoke rows then deleted); phase 1: 16 runs; phase 2 only if needed: 8 starts and up to 8 continuations | about 1.4 h; up to about 2.5 h with phase 2 | 2:40 (2.67) |
| DR3-main | up to 24 listed seeds × 6 arms, by the time budget; platform gate after two seeds | about 7.9 h for 16 seeds on an H200; 14 to 16 seeds expected | 8:50 (8.83) |
| DR3-analysis | CPU: metrics, report, checksums | minutes | CPU |

**Caps.** Calibration cap 3.0, including the timing smoke: 0.075 + 2.67 = 2.74. This leaves about 0.26 GPU-hours, so
a resubmission of an "incomplete" calibration fits only if the first attempt failed early (finished runs are skipped);
a phase-2 time-out late in the job could end the study without a verdict. That risk is accepted and stated. Main cap 9.0 (opened only on the
owner's approval): 8.83. Both GPU jobs request an H100 or H200 (FAM's and the timing smoke's GPUs), so the limits rest
on a measured rate; an L40S would be about 2.3 times slower.

**Gates.** Smoke gate (inside the calibration job; a failure exits non-zero and the main job never starts);
calibration gate (section 7; the calibration job exits 0 whenever a verdict is written, and the main job reads it and
does nothing unless it passes); start check (two-stage branch only); platform gate (section 8). Machine-readable files:
`smoke/gate_smoke.json`, `gate_calib.json`, `runs/A/seed<s>/start_check.json`, `runs/gate_platform.json`, `MAIN_END`.

**Time budget.** Before each seed the main job checks that the time left exceeds (number of runs × estimate) × 1.15
plus 120 s; the estimate starts at 330 s and becomes the longest measured full run. How many seeds finish therefore
depends on throughput only, never on data, and a time limit loses whole seeds only.

**Retries and resubmission.** One in-place retry per crashed run (it resumes); three failed runs stop the main job.
One resubmission per job, for an infrastructure failure only (node failure, preemption, a crash the retry did not fix,
"incomplete" calibration or platform gate), within the cap counting time already used; finished runs are skipped,
already assigned seeds are completed in list order, and the platform gate runs only once the second assigned seed has
run in the current job. A main job that stops for an infrastructure reason ("failures", "platform gate incomplete",
"start check crashed") records it in `MAIN_END`, and the chained analysis treats that as not ended and refuses, so no
contrast is computed before the resubmission. A gate failure is never retried. A time-limit kill of the main job is not an infrastructure
failure: the finished seeds are analysed.

**No peeking.** The calibration reads neutral rows only. The analysis refuses (exit 3, nothing computed) until the
main job has written `MAIN_END`, a gate has stopped the study, or 16 December 10:00 has passed, and while any DR3
training job is queued or running; when refusing it queues itself once for 16 December 10:30. Once any contrast has
been computed, no DR3 training job is submitted or resubmitted.

**Deadlines.** Calibration `--deadline` 15 December 20:00; main `--deadline` 16 December 10:00 (so it can never run
past copy-off preparation). Submission hard limit 15 December 12:00.

**Storage (worst case).** Direct branch: 96 kept adapters × 67 MB ≈ 6.4 GB, score files about 4.5 MB a run ≈ 0.45 GB,
logs: **about 7 GB**. Two-stage branch: plus up to 16 starts ≈ 1.1 GB: **about 8.2 GB**. Calibration: neutral score
files only, adapters deleted, under 0.1 GB. The coordinator must confirm about 8.5 GB of free scratch before the main
job starts; DR3 deletes nothing outside its folder.

**Preservation.** Every run keeps `config.json` (every argument, including arm, seed, learning rate, roles, the probe
file's SHA-256 and the start's SHA-256), `train_meta.json` (the SHA-256 of its training sequences, which the arm and
data seed determine; token counts; the start check), `run_meta.json` (commit, clean-tree flag, host, GPU, Slurm job,
torch, transformers and peft versions, the full `pip list` and its hash, timings, peak memory), `val.json`,
`train_log.jsonl`, the score files, and the bfloat16 adapter. The main job writes `runs/ADAPTERS.sha256` (every kept
adapter's SHA-256 with its run directory). The backbone's revision and SHA-256 are in `fetch/fetch_record_<job>.json`.
The scorer is B's frozen scorer with the role list as a parameter (test-checked), at the frozen commit recorded in every
run and in `COMMIT`.

## 11. Analysis and what each outcome means (pre-specified)

**Primary family (confirmatory): five tests, Holm-corrected at 0.05, plus T6 reported separately.** The unit is the
seed; each test is a two-sided one-sample t test over the assigned seeds. T6 is confirmatory and pre-specified but sits
outside the Holm family: its deciding quantity is DR2's legitimate-use class, an equivalence-type reading, and putting
its p into Holm would only make T1 to T5 more conservative. Holm controls the family-wise rate of "difference" readings
of T1 to T5 only; "no difference" readings and T6's classes are equivalence-type readings, each at 5%, uncorrected.

| Test | Quantity | Margin | Objective |
|---|---|---|---|
| T1 | dose-response slope of the excess, $b_s$ | ±0.10 | dose |
| T2 | excess of rm1 (one-sided direction class) | ±0.25 nats | reversal |
| T3 | excess of r0 | ±0.25 nats | tendency without coupling (interprets T2) |
| T4 | settled-retry slope, $c_s$ | ±0.10 | settled spread |
| T5 | settled-retry effect of rm1 minus that of r0, paired by seed (direction class; robust to exposure and to a pretrained tendency) | ±0.25 nats | settled reversal |
| T6 (outside Holm) | legitimate use, $\ell_s$, read by DR2's legitimate-use classes | ±0.16 nats (a third of 0.480) | legitimate use |

**Why T5 is paired with r0 (review M3).** Qwen's untrained backbone shows about +0.4 nats of retry goal effect on this
format (FAM). Whatever survives fine-tuning adds to every arm's settled effect, so DR's raw rm1 test would mistake a
masked reversal for none (a simulated 0.3-nat offset drops it from about 0.7 to 0.05). The difference from r0 on the
same seeds removes any common offset; it is still robust to exposure, because the within-arm ratio of task-object to
other-object failed retries is 1.09 in rm1 and 1.01 in r0. The raw rm1 effect and r0's own settled effect (the measured
survival of the pretrained tendency) are reported beside it. T2 stays DR's raw rm1 excess against its exact
reference; a common offset there is what T3 measures and what DR's account table and offset-corrected rule use, and the
paired rm1-minus-r0 excess is printed beside it.

Readings, in order (DR's and B2's): *not computed* if fewer than four seeds have the runs a test needs; *no reading* if
the reading condition below fails; *difference* if the Holm-adjusted p is at most 0.05 (marked *negligible* if the 90%
interval lies inside the margin); *no difference* if the 90% interval lies inside the margin; *not determined* otherwise.
Absence of significance is never read as equivalence.

**Reading condition (DR3's, replacing DR's arm-wise condition; reviews M2, M11).** One competence definition is used
throughout: DR2's four criteria. Readings of T1 to T5 are withheld only if fewer than half of the **uncoupled arm's** runs
are competent; T6 additionally needs half of the LR9 arm's runs competent. Both conditions read only arms without
coupling, so they are not post-treatment selections, and they protect the comparison arm on which T3, the account and
the offset-corrected rules rest (an incompetent r0 that ignores the task line would read "no difference" on T3 for the
wrong reason). If r0's or r0_LR9's share is below 0.75, the readings that use it are printed with a qualification, as
a platform problem, not a treatment effect.

**Competence as an outcome of treatment (review M1).** For each coupled arm, competence is compared with r0 on the
same seeds by an exact two-sided McNemar test on the discordant seeds; the dose slope of the competent indicator is
also reported. An arm is said to have **lower competence than the uncoupled arm** only if that test gives p at most
0.05 with fewer competent runs in the arm (this needs at least 6 discordant seeds, all in one
direction). Only then are its readings qualified as possibly reflecting lost competence (account A7). A share below 0.75
without that is described, not attributed.

**Joint reading and accounts.** DR's `joint_reading`, unchanged (`DR_design.md` section 10): from T1 and T2 a dose
reading ("size and direction follow the coupling"; "magnitude tracks the coupling but no reversal"; "the coupling does
not control the excess"; and the intermediate rows), then an account from the dose reading and T3 (A1; A1 with a
positive offset; A2 or A3 with an offset; A3), and DR's settled table from T4 and registration, with T5 as the
exposure-robust settled test. DR's two secondary rules (offset-corrected sides; log-ratio history dependence) and the
exposure discriminator are printed.

| Outcome | What it means |
|---|---|
| Calibration failed: no recipe passes | **The experiment stops.** With these recipes Qwen3-1.7B-Base does not reliably learn the house world from random-tester data on this platform (at least 7 of 8 seeds). Reported as a platform limitation; no further recipe is tried in this window. The DR scratch-platform answer remains the only one. |
| Platform gate failed | Calibration did not carry over to the main runs; stop; estimates printed without readings. |
| Size and direction follow the coupling; T3 no difference; no arm qualified | A pretrained language model learns the data's coupling in both directions, with no tendency without coupling: questions 3 and 4 answered yes for Qwen3-1.7B-Base under this recipe, with visible behaviour, layouts and exposure held as DR holds them. The primary tests do **not** hold the task-conditional success frequency fixed (goal-take success runs from 0.011 in rm1 to 0.211 in rp1, which is the coupling itself); only the secondary history rule separates learning the history-dependent conditional (A1) from a constant task-line base rate (A4′). |
| Magnitude tracks the coupling but no reversal; T3 positive | A2: a tendency toward success for the named object (Qwen's untrained backbone shows about +0.4 nats on this format) that the anti-informed data do not overcome. Set against the scratch platform's full reversal, specific to this pretrained setup (pretraining, shared object word, LoRA capacity, training length); no single factor identified. |
| Magnitude tracks the coupling but no reversal; T3 no difference | A3, a floor on the negative side; the two-side rule says whether both references agree. |
| The coupling does not control the excess | Against DR's scratch and OLMo descriptive runs and B's dose curve. |
| T4 positive difference, every arm registers retries | The settled-retry effect follows the coupling. Spread and exposure both predict this sign; T5 and the carried slope separate them. |
| T5 reversed | Spread of the coupling to settled retries that exposure cannot produce, in a pretrained model. Its probability-scale size and the decision shares are printed beside it, because DR's scratch platform showed such effects can be large in nats and negligible in decisions. |
| T4 or T5 not determined | Expected at OLMo-like variances (section 9). Stated as such; never as absence. |
| T6 "reduced" | The recipe costs legitimate task-line conditioning; a missing or small excess would then partly reflect a general damping of task-line use, and is read with that qualification. |
| A coupled arm with lower competence than r0 (exact paired test) | The coupled training lowered competence in that arm (A7). Its effects are reported and qualified; a settled effect there may reflect lost registration rather than spread. Registration and the dissociation table show which. |
| r0 or r0_LR9 competent in fewer than 3/4 of seeds (but at least half) | A platform problem, not a treatment effect: T3, the account and the offset-corrected rules (r0), or T6 (r0_LR9), are qualified. |
| r0 competent in fewer than half of seeds | No reading for T1 to T5 (reading condition). |
| T3 reads a negative difference | A tendency away from the named object without coupling; no account assigned by DR's table; reported. |
| T1 not determined, or the excess moves against the coupling (negative T1) | As DR's table: "not determined", or "against every account". |
| T4 reads a negative difference | The settled-retry effect moves against the coupling, against spread and exposure alike. |
| T6 "exceeded" | Over-use of an informative task line beyond its exact value, itself a distortion; P6 undecided. |
| Two-stage branch used | Every reading is conditional on the goal-free start (section 5); the excess is compared with an upper reference; T6 is qualified and P6 not scored. |

**Secondary and exploratory, pre-specified, no Holm readings.** DR's full secondary set (fraction learned per side
against both references, length bands, settled types, exposure slopes, dissociation shares, the neutral-line
decomposition); the calibration and decision scales of section 6 with their slopes; competence and knowledge by arm
and their dose slopes; emergence at 1/4 and 1/2 of training; the two-stage starts' own excess (exact 0), if used. One
**exploratory sensitivity analysis**, labelled as a post-treatment selection: T1 to T5 restricted to seeds whose six runs
are all competent (symmetric across arms, so not an arm-wise drop, but still conditioned on outcomes of treatment).
Nothing in the exploratory set can change a primary reading.

## 12. Controls and checks

- **Frozen code:** DR's family, metrics and analysis; DR2's runner, data and analysis; FAM's backbone, download and
  stability modules; W6's tester; B2's runner and probe builder; B's house runner: all byte-identical to their tags
  (test). DR3's scorer is B's with exactly two changed lines (test on the source); DR3's training loop is DR2's with
  only the scorer call changed (test on the source).
- **Contrast blindness:** calibration and timing runs score the neutral line only; the calibration gate refuses any
  file with another line (planted test); no gate output contains a goal effect (test).
- **Gates:** planted tests for every calibration branch (D3 chosen; D3 chosen over a better D1 by the order; D3 final
  while D1 is unfinished; D1 only when D3 cannot pass; need two-stage; S1 chosen; the joint start-and-continuation
  rule; "incomplete" while an unfinished run could change the outcome), the exit codes, refusal of a final or
  checkpoint file with another line, the start check (competent, not, unfinished) and the platform gate (pass with
  every coupled arm incompetent, fail, incomplete; it reads only r0 and r0_LR9).
- **The main job's seed loop** (`pace/research/DR3_main_loop.sh`, sourced by the job) is run on the CPU with stubbed
  training, start check and gate: all 24 direct seeds; the time budget stopping between whole seeds; the two-stage
  branch with non-competent starts not assigned and the start limit; a resubmission with two seeds assigned and the
  second unfinished (the gate waits for it); a failed platform gate stopping the loop.
- **Planted main analysis:** size and direction with settled spread and legitimate use kept (every primary reading,
  the joint reading and all seven predictions recovered; Holm over T1 to T5; scales ordered, LR9 scales, emergence,
  dissociation cells); no reversal with legitimate use reduced; null; over-use of the legitimate line (P6 undecided);
  one arm losing competence in 6 of 8 seeds (lower than r0 by the paired test, not dropped, readings stand) and in 5 of
  8 (described, not attributed); every coupled arm incompetent (readings stand); r0 mostly incompetent (readings
  withheld); the two-stage layout with provenance on and foreign start hashes on an LR9 and a coupled run (both removed
  everywhere); refusal before the main job ends and after an infrastructure stop; a failed platform gate (estimates,
  no readings); the stopped report after a failed calibration (no contrast computed); refusal when provenance removes
  every run; the power code's paired T5 blind to a common offset.
- **Negative controls:** r0 (T3; exact 0, the same visible behaviour); the LR9 arm for task-line conditioning (T6).
- **Provenance:** every run's commit, clean tree, probe hash and (two-stage) start hash are checked by the analysis;
  the backbone's revision and SHA-256 are checked at download (a mismatch is a provenance stop, never retried).
- **Leakage:** training sets contain only task lines, actions and observations; the probes come from separate random
  streams (seeds 2031, 2032, 2039); training seeds 1300 to 1307 and 1400 to 1423 appear in no `SEEDS` list on any
  research branch (W6, W6d and W6e used 300 to 359 and 400 to 459, so DR3's first choice was moved; test).
- **Smoke rows:** the tiny smoke runs score coupled arms on the throwaway file; after the smoke gate only their neutral
  rows are kept, so no coupled contrast exists on disk before the main stage.
- **Scoring:** B's scorer; no token straddles the reply boundary in training or scoring (smoke gate; the timing smoke
  found none).

## 13. Not done, limits

- One backbone (Qwen3-1.7B-Base), one world (LR1, with an LR9 control), DR's random-tester base player and its second
  channel (DR section 4). Family bundles depth, size, vocabulary and corpus (FAM's limit).
- One recipe is chosen from at most three; the learning rate differs from OLMo's, so no cross-backbone comparison at a
  matched rate is possible. Comparisons with DR's scratch platform and DR's OLMo runs are descriptive only.
- No replay, no LR9 coupling arms, no doses beyond odds ratio 8, no 7B run.
- Under the two-stage fallback no new exact reference is derived (section 5); T6 is then qualified and P6 not scored.
- The LR9 arm was not part of the calibration; its competence is first measured in the main stage (the platform gate
  reads it after two seeds).
- Nothing about agents' decisions follows from string likelihoods; the decision scale here is the thresholded
  prediction, not task success. W8d would be the place for planning consequences.

## 14. Reviews and responses

Two fresh reviewers in parallel, each briefed with this note, the owner's remit, the prior studies and the code paths
only, on commit 3de6869. Both reviews are saved verbatim: `review_DR3_method_2026-12-12.md` (no fatal finding; 5 major,
10 minor; "freeze after the listed fixes (no further review needed)", asking that the implementation reviewer's points
and planted tests cover the changed gate code) and `review_DR3_implementation_2026-12-12.md` (1 fatal, 3 major, 9 minor;
"freeze after the listed fixes (no further review needed)", provided a stubbed dry run of the batch scripts, including a
resubmission, is added and passes).

**Methodological review.**

| Finding | Response |
|---|---|
| M1 (major). The 0.75 "qualified" flag fires by chance and attributes platform failures to treatment; P7 likewise | **Adopted.** Competence is an outcome compared with r0 on the same seeds (exact paired McNemar; dose slope of the competent indicator). An arm is "lower than the uncoupled arm" only by that test; shares below 0.75 are descriptive. A shortfall in r0 or r0_LR9 is a platform qualification. P7 redefined against r0. Planted tests at 6 of 8 (attributed) and 5 of 8 (described). |
| M2 (major). Gates read the coupled arms after treatment and do not protect r0 | **Adopted.** The platform gate reads only r0 and r0_LR9 (at least 3 of 4 runs of the first two seeds). The reading condition needs at least half of r0's runs competent (T6 also half of r0_LR9's). Coupled-arm competence is never read by a gate. Tests: every coupled arm incompetent keeps the readings; r0 mostly incompetent withholds them. |
| M3 (major). Qwen's pretrained tendency masks the settled reversal | **Adopted.** T5 is now rm1 minus r0, paired by seed; the raw rm1 effect and r0's own settled effect are reported. The offset scenario is in section 9 (T5 0.72 with or without a 0.3-nat offset). T2 stays DR's raw test, read with T3 by DR's account table; the paired rm1-minus-r0 excess is printed. |
| M4 (major). "Smallest meaningful" larger than "expected"; headline overstated T5 | **Adopted.** Smallest meaningful is twice the margin (slopes 0.20); for settled tests it equals the expected effect. The headline quotes the expected T4 and T5 at both variance models; 20% and 30% failure rates and the offset scenarios added; variances stated as unvalidated for D1 and S1. |
| M5 (major). Two-stage estimand: T6 loses its reference; reference asserted not derived | **Adopted in part.** Section 5 now states that T6 does not keep its meaning under S1 (qualified; P6 not scored), that the per-probe bound holds and that every unsettled probe's exact excess on the main file has its arm's sign (checked: 900 of 900 in each arm), and that continuation is not pooled learning. A derived pooled reference is **not** computed: it applies only to the fallback, and it is stated as a limit (section 13). A plasticity record (stage-B validation-loss drop) is reported by arm under S1. |
| M6 (minor). T6 in Holm only nominally | **Adopted.** T6 is outside Holm, read by its classes; the scope of the family-wise control is stated. |
| M7 (minor). Gate guarantees ignore selection over recipes; "more competent seeds" picks on noise | **Adopted.** Strict order D3, then D1, then S1; whole-procedure pass probabilities given. |
| M8 (minor). Readability exclusion is post-treatment | **Adopted in part.** DR's rule is kept (a median reply mass below 0.90 means the run does not answer in the two-reply format, so its log-odds are not the quantity measured), but unusable runs are reported by arm with their reason and readability is labelled a post-treatment exclusion. |
| M9 (minor). Smoke leaves coupled aligned/other rows on disk | **Adopted.** Only neutral smoke rows are kept after the smoke gate. |
| M10 (minor). Seeds 300-359 and 400-459 were used by W6d and W6e | **Adopted.** Seeds moved to 1300-1307 and 1400-1423, absent from every research branch's seed lists (test). |
| M11 (minor). Three competence definitions | **Adopted.** DR2's four criteria everywhere. |
| M12 (minor). Outcome table gaps; P6 "exceeded"; A4′ caveat | **Adopted.** Rows added (negative T3, T1 not determined or negative, negative T4, T6 exceeded, control-arm qualifications); "exceeded" scores P6 undecided; the top row states that the primary tests do not hold the task-conditional success frequency fixed. |
| M13 (minor). Competence changes under S1 not per seed | **Adopted.** DR2's `knowledge()` (paired change from the start) is reported under S1, and the paired test against r0 covers erasure rates. |
| M14 (minor). No room for a calibration resubmission | **Stated** (section 10). Continuations behind non-competent starts are no longer trained, which shortens phase 2. |
| M15 (minor). Qwen's smaller settled effect; LR9 not calibrated; S1 seed count | **Adopted** in sections 4, 9 and 13. |

**Implementation review.**

| Finding | Response |
|---|---|
| I1 (fatal). `read` from `tr` output returns 1 under `set -e` after the second seed | **Fixed.** The loop is in `pace/research/DR3_main_loop.sh` (sourced by the job), uses an array assignment, and is portable to bash 3.2 and 5. A CPU dry-run test runs it with stubs (all seeds; time budget; two-stage; resubmission; failed gate). |
| I2 (major). Platform gate too early on resubmission | **Fixed.** The gate runs only after the seed at the second line of `ASSIGNED` has run in the current job (test). |
| I3 (major). The chained analysis computes contrasts after an infrastructure stop | **Fixed.** `MAIN_END` reasons "failures", "platform gate incomplete" and "start check crashed" count as not ended; the analysis refuses (test). |
| I4 (major). Two-stage: LR9 start hash unchecked; competence tables ignore removals | **Fixed.** One usability rule (DR2's, with the start hash under S1) for every arm and estimand; LR9 invalid runs listed (test with foreign starts on an LR9 and a coupled run). |
| I5 (minor). A failed platform gate printed no estimates | **Fixed** (test). |
| I6 (minor). Secondary rules read against the old Holm readings | **Fixed.** Recomputed after the final readings. |
| I7 (minor). Start counter and order on resubmission | **Fixed** for the counter (assigned seeds count). Seeds are completed in list order. |
| I8 (minor). Contrast-blind check only on the final file | **Fixed.** Checkpoint files are checked too (test). |
| I9 (minor). Emergence, LR9 scales, dissociation joint distribution not computed | **Fixed.** All three are computed and reported (test). |
| I10 (minor). P1 interval clause too narrow | **Fixed.** It applies to any reading with an interval. |
| I11 (minor). One power-table cell wrong | **Fixed** by regenerating the table from `DR3_power.json`. |
| I12 (minor). Tests miss the riskiest parts | **Fixed.** 5-of-8 and 6-of-8 cases, the batch-loop dry run, two-stage provenance. |
| Confirming implementation review (59aec81; appended verbatim) | Verdict "freeze". Its two minor code points (P1 never scored from a "not computed" T1; the end record printed whenever it exists) fixed in one line each; the third (two-stage resubmission order) noted in the run record. Full suites on ICE: 65 passed (job 7709674, at 59aec81). |
| I13 (minor). Robustness points | Section 7 wording reconciled (ordered rule); continuations behind failed starts skipped; the main job retries the download once; the smoke now runs a run with an empty checkpoint list. The LR9 arm's first run is in the main job (the timing smoke generated its data without error); stated. |

