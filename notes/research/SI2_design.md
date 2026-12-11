# SI2: can changes to the training objective remove inappropriate task dependence selectively? (design)

**Status.** Draft for independent review (2026-12-11). Not frozen; no score exists. Branch `research/SI2`, from
`research/selective-invariance` at 31901a9. SI2 is the successor of the selective-invariance (SI) pilot
(`SI_pilot_runs.md`). ICE directory `/storage/ice1/2/1/gmat3/research/SI2`; job prefix `SI2-`; nice 300; hard cap 10
GPU-hours (coordinator's addendum 2); scratch cap 3 GB.

---

## 0. Summary in plain words

A language model fine-tuned as a world model reads a history and a task line ("Task [A]: find the key.") and predicts
whether an action will work. Where the history has already settled the outcome, the task line carries no information
about it, so any change in the prediction when the task line changes is *inappropriate dependence*. Where the history
leaves the outcome open, the task line can carry real information, and a good model uses it; that is *legitimate
use*. The question is whether a change to the **training objective** can remove the first while keeping the second,
and whether what it removes generalizes to ways of settling an outcome it never saw in training.

Two objective-side interventions are tested, neither of which has been implemented in this project before:

- a **conditional consistency penalty**: on every logged step whose outcome the history settles, and only there, the
  model's prediction under the episode's task line and its prediction under a different task line are pulled together;
- **verdict supervision**: the model is also trained to say, at logged steps, whether the history settles the
  outcome and, if so, which way.

They are compared with a non-selective version of the penalty, an exposure-matched version of the verdict task, the
pilot's selective copies with their duplication and non-selective controls, and indiscriminate randomization of the
task line. Every arm is placed on one trade-off curve: dependence removed against legitimate use kept, with
intervals. The comparison rule is fixed here: does an arm keep more legitimate use than a *uniform scaling* of the
natural model's task effect that removes the same dependence?

The pilot had two faults that this design fixes. Its settlement family that showed dependence had almost no training
support; here the logging policy gives it support in every relevant cell. And its copy arms saw fewer natural
trajectories, which confounded their legitimate use; here every arm sees exactly the same natural batches, and the
intervention is an added loss on top.

A second settlement mechanism, inferring a box's lock state from a take of the *other* object, is removed from every
arm's training data by construction and used only for testing.

---

## 1. Question, terms, estimands

**Terms.** A *probe* is a history plus a queried take ("take the key from box 3"). It is *settled* if every hidden
state consistent with the history gives the same outcome; then the exact success probability is 0 or 1 under every
task line, and the *twin* pairs used here differ in one sentence that flips it. The *aligned* line names the queried
object as the goal; the *other* line names the other object. Under template I the task line is informative (the goal
object is present with probability 0.90, others 0.50, and the goal's box is locked with probability 0.05 instead of
0.30); under template U it is not. The two templates use the same words and are marked by a one-character code.

**Dependence** on a settled set $\mathcal D$, with $p_i(\tau)$ the model's success probability under line $\tau$
(the first reply token, "You" against "Nothing", renormalized), is

$$\mathrm{ID}(\mathcal D) = \frac{1}{2|\mathcal D|}\sum_{i\in\mathcal D}\sum_{t\in\{I,U\}}\left|p_i(\text{aligned}_t) - p_i(\text{other}_t)\right| .$$

It is the pilot's measure, in probability units, zero for the exact conditional. Removal by arm $X$ relative to the
natural arm $N$ of the same seed is $R_X = \mathrm{ID}_N - \mathrm{ID}_X$.

**Legitimate use** is the task gain of the SI design (its section 6.3): on the unsettled probes where the informative
line changes the exact answer, the log loss the model saves by using the line, relative to its own task-ignoring
average. For the exact conditional it equals $V$ (0.0233 nats on this probe set); ignoring the task gives 0; over-use lowers
it. Write $G_X$ for arm $X$'s gain, and $\delta = 0.1V$ for the margin.

**The comparison on the trade-off curve.** For each seed, scale the natural model's task effect by a factor
$\alpha \ge 0$ in logit space, uniformly on every goal-bearing line of both templates; $\alpha = 1$ leaves it
unchanged, $\alpha = 0$ ignores the task. This traces the curve of an ideal *indiscriminate* intervention: everything
the task does, it does less. For arm $X$, choose $\alpha_X$ so that the scaled natural model has exactly $X$'s
dependence on $\mathcal D$, and define the *selectivity advantage*

$$A_X = G_X - G_N^{(\alpha_X)} .$$

$A_X > 0$ means $X$ keeps more legitimate use than an indiscriminate change that removes the same dependence. It is
computed per seed, exactly, with no interpolation between arms (the SI review's objection to its first design, C2)
and with the factor allowed above 1 (a factor capped at 1, as in the SI code, biases $A$ upward when the true removal
is small; `scripts/research/SI2_type1.py` measures the residual error rate).

---

## 2. Relation to existing evidence

| Source | What it showed | What SI2 takes from it |
|---|---|---|
| SI pilot (`research/selective-invariance`, `SI_pilot_runs.md`) | No dependence on well-supported settled histories (0.007); 0.19 on thinly supported lock-check twins; selective copies no better than non-selective ones; copy arms lost legitimate use because they saw fewer natural trajectories | Support for the lock-check family; identical natural batches in every arm; seed-level variances for power |
| B (`research/B-house`, `B_results.md`) | Soft interventional targets (arm Q) removed the privileged-data excess (from +1.4 to −0.2 nats at LR9) and kept most legitimate use (0.34 of 0.48); selective copies (arm C) did not remove the settled effect | Q is the measured reference for the soft-target intervention. It is **not** re-run here: SI2's logging policy cannot see the hidden state, so the exact conditional equals the logged one, soft and hard targets have the same expectation, and the mechanism by which Q worked (removing selection) has nothing to act on. A 3-run test of that prediction is a costed milestone (section 12) |
| Theory (`research/theory-invariance`, sections 2 and 3) | On settled outcomes the exact logged conditional already equals the target under any policy; a learner that cannot read what settles the outcome inherits task dependence from the unsettled cases it confuses with it; a coarse learner cannot be invariant on settled cases and correct on unsettled ones at once (Proposition 6) | The competing hypotheses of section 3 |
| A, A2 (randomized-goal arms) | Randomizing the task line kept the standardized effect and removed most of the probability shift | Randomization is the indiscriminate reference; nats, the standardized effect and the flip share are reported beside probability |
| E, F3 (beliefs, self-stated facts) | Whether a model acts on facts it states is measured elsewhere | Boundary: SI2 changes training, not prompts |

---

## 3. Competing hypotheses and what each predicts

"Supported twins" are lock-check twins, which training supports; "held-out twins" are settled by an inference no arm
ever sees.

| Hypothesis | Supported twins | Held-out twins | Trade-off |
|---|---|---|---|
| **Selective learning** (the penalty or the verdict teaches "when settled, the task does not matter") | large removal | removal too | advantage above zero on both sets |
| **Mechanism-specific rule** (the intervention teaches only the settled cases it touched) | removal | little or none | advantage on supported twins only |
| **Indiscriminate weakening** (the intervention just teaches the model to use the task line less) | removal | removal | advantage at or below zero; like the non-selective penalty and randomization |
| **Extra exposure** (any extra practice on settled steps sharpens reading) | removal by the duplication and exposure controls as well | possibly | the controls match the intervention |
| **Support suffices** (with training support the natural model already ignores the task line when the outcome is settled) | natural arm shows no dependence; nothing to remove | natural arm may still show it | supported set "not testable here"; held-out set carries the question |
| **Coarse learner** (Proposition 6: capacity limits reading of the settling evidence) | removal only at a matching cost to legitimate use | same | advantage at or below zero on both |

---

## 4. Environment, logging policy, support, and the held-out mechanism

The world, the exact oracle, the task lines, the templates and the settle types are SI's (frozen code imported
unchanged). New, in `wf/research/si2/logging_policy.py`:

**Logging.** Each training episode is logged by one of two policies, drawn per episode:

- the *careful goal-directed* policy (70%): SI's same-information policy, except that before taking its goal from a
  box where it saw it, it checks that box's lock half the time; after "unlocked" it takes, after "locked" it still
  tries half the time and otherwise searches on;
- the *careful tester* (30%), which ignores the task line: it looks around, checks a box where it saw an object, and
  then tries to take that object whatever the reply.

Both choose 20% of actions uniformly at random and see only the history and the task line, never the hidden state,
so the probability of each logged outcome given the history and the line is exactly the interventional one. A test
checks this empirically (takes calibrated to the oracle overall, by policy and by line relation; a privileged policy
fails the same test by more than 10 standard errors).

**Support.** Measured on 20,000 episodes of seed 0: 17,000 take steps, 5,171 settled (30%); the explicit-check lock
family has about 3,400, against 221 in the pilot. Its smallest cell among the aligned and other line relations is
about 80 (aligned informative line, locked: the informative line makes the goal's box rarely locked), and most are
100 to 1,500, where the pilot had 0 to 99.

**Held-out mechanism.** *Inferred lock state*: a look showed both objects in box b, and the other object was then
taken from it (so b is unlocked and the queried take succeeds) or the take failed (so b is locked and it fails). Every
episode of every arm is generated so that no take step is settled this way, under the exact labeller
(`world.settle_flags`); an episode that would contain one is re-run on the same line and layout (19 re-runs in 20,000
episodes, no replacements, so the distribution is essentially unchanged). Everything else an arm adds (copies, pairs,
verdict prompts) reuses these episodes' own steps. Two independent checks guard it: the exact labeller at generation,
and a reader that parses every rendered training sequence back from its text and re-labels every take and verdict
prompt (`data2.leak_check`; positive controls in the tests). Any run that finds one refuses to train.

---

## 5. Probes

Built once on CPU, 3,400 probes, SHA-256 `4cf7d796…` (pinned in `pace/research/probes_si2.expected.json`):

- **supported set**: the pilot's main strata: 800 lock-check twins (400 pairs), 600 repeated-location failures, 1,200
  unsettled probes (the legitimate-use set is the 1,184 whose exact answer the informative line changes);
- **held-out set**: 400 inferred-lock twins (200 pairs);
- **on-policy set**: 400 held-out logged episodes at one of their takes.

Histories come from an explorer that reads neither the state nor the task line; strata are filled by the oracle,
never by outcomes. Each settled and unsettled probe is scored under the aligned, other and neutral lines of both
templates (on-policy: five lines), about 20,000 rows per model.

---

## 6. Conditions (arms)

Every arm trains on the **same** 20,000 natural episodes in the **same** batches and order (the natural stream),
with B's recipe: OLMo-2-0425-1B base, LoRA rank 32 (alpha 64, all linear layers), AdamW, no weight decay, 3% warm-up then
cosine, batch 64, two epochs (626 steps), learning rate 1e-3 (the pilot's arm-blind choice on the same recipe; it was
the largest value of its grid). Each arm's extra loss is *added* to the natural loss, normalized by the natural
batch's supervised tokens, so no arm gives up natural data to see its extra items.

| Arm | What is added | Role |
|---|---|---|
| N | nothing | reference |
| **CON** (primary) | **conditional consistency penalty**: for every settled take step, the step's history under its own task line and under a different task line; the added loss is half the sum of the two KL divergences between the model's next-word distributions on the reply, in both directions (weight 1; a different line each epoch) | objective-side intervention |
| **AUX** (primary) | **verdict supervision**: for every settled take step and as many unsettled ones (matched on position in the episode), a prompt "> assess take the key from box 3" answered "Certain: it fails.", "Certain: it succeeds." or "Uncertain." | objective-side intervention |
| NCON | CON's penalty on the same number of take steps drawn at random at the same positions (40% of them settled, the base rate) | non-selective control for CON |
| AUXDUP | AUX's prompts on the same steps, answered with what happened ("It fails." / "It succeeds."): same prompts, steps and exposure, no settledness information | exposure control for AUX |
| SEL | two copies of every settled take step under different task lines, supervised on the reply | the pilot's selective augmentation, with support |
| DUP | SEL's copies under their own task line | duplication control for SEL |
| NSEL | copies of randomly drawn take steps (matched positions) under different lines | matched non-selective augmentation |
| RND | each episode's task line replaced, with probability one half, by one drawn at random | indiscriminate goal randomization |

No arm is trained at more than one strength, except through the uniform-scaling curve, which is free. A second
strength of CON (weight 4) is a milestone.

---

## 7. Statistics

One training seed is one unit of replication. All arms of a seed share the natural stream, the LoRA initialization,
the probes and the template-code assignment, so every contrast is paired by seed; intervals are paired t, one-sided
tests at 0.05.

**Primary family (confirmatory, pre-specified).** For each objective-side arm (CON, AUX) and each settled set on
which the natural arm shows dependence (section 8, gate 1): an intersection-union test that the arm removes
dependence ($R_X > 0$) **and** keeps more legitimate use than the uniform scaling that removes as much ($A_X > 0$).
Its p-value is the larger of the two one-sided p-values. Holm correction over the (at most four) tests. Seeds: 0 to 7
(0 to 2 from the screen, 3 to 7 from the extension; section 8).

**Everything else is exploratory**: each arm against N, and CON against NCON, AUX against AUXDUP, SEL against DUP
and NSEL, on seeds 0 to 2, without correction. Reported for every contrast, on every scale: probability
(primary), nats, the standardized effect, the signed change, and the share of decisions that flip toward success and
toward failure. Both readouts (first token; full reply) are reported; a primary contrast whose two readouts disagree
in sign is "readout-dependent".

**Readings** (applied in order; the first that holds is the reading). Intervals are 90%.

| Result | Reading |
|---|---|
| Gate 1 fails | "Not testable here", with the failing check; no intervention arm is run |
| The natural arm shows no dependence on a set | That set is "not testable here". If its upper 90% bound is below 0.03: "with training support, no inappropriate dependence of useful size" (the support hypothesis) |
| Fewer than two seeds | Not determined |
| Removal interval entirely below zero | The intervention increases dependence |
| Primary test rejected, mean removal at least 0.02 | **Selective removal** (in this setting) |
| Primary test rejected, mean removal below 0.02 | Selective removal, too small to be useful |
| Removal above zero, advantage interval below zero | Removal at a greater cost than indiscriminate scaling |
| Removal above zero, advantage interval inside ±δ | Removal, no more selective than indiscriminate scaling |
| Removal above zero, cost interval above δ | Removal with a loss of legitimate use beyond the margin |
| Removal interval inside ±0.02 | No removal of useful size |
| Readouts disagree in sign | Readout-dependent; no reading |
| Anything else | Not determined |

A failure to reject is never read as "no difference"; every "no difference" above requires an interval inside a
margin fixed here.

**Sensitivity** (`scripts/research/SI2_power.py`, from the pilot's 21 arm-by-seed values, 14 degrees of freedom). The
pilot's pooled spread across seeds was 0.083 for removal and 0.0076 nats (3.3 margins) for the advantage. With 8 seeds
and 80% power, the smallest detectable true removal is 0.08 to 0.11 and the smallest detectable advantage 3.2 to 4.4
margins, depending on the Holm step; at half that spread (plausible, since all arms now share their natural stream,
but unproven) 0.04 to 0.06 and 1.6 to 2.2 margins. So this study can detect the large removals the pilot saw (0.12 for
selective copies) and a large advantage, and cannot rule out a one-margin advantage; a null on the advantage will
usually read "not determined".

**Error rate of the advantage under an indiscriminate null** (`scripts/research/SI2_type1.py`,
`si2_type1.json`): see section 7.1.

### 7.1 Error rate of the primary test under an indiscriminate null

Simulated with the pilot's real natural-arm predictions: the tested arm is the natural model uniformly scaled to
0.9, 0.6 or 0.3 of its task effect, plus independent seed-level noise whose spread is set near the pilot's or half of
it; 300 simulated studies per cell. (Filled in before the freeze.)

---

## 8. Stages, gates, stopping, retries

| Stage | Job | Runs | Gate (machine-checked; the next stage checks the gate file and does no work unless it passed) |
|---|---|---|---|
| smoke | GPU, 25 min | CON, AUX, SEL on 500 episodes | tokenization checks; every pair aligned; no held-out settlement in training text; every expected score row written |
| stage 1 | GPU, 45 min | N, seeds 0 to 2 | **gate 1**: N is competent (KL to the exact conditional at most half the history-blind baseline's; AUC at least 0.90 separating unsettled probes from repeated-location failures under the uninformative neutral line), median readout mass at least 0.90, template code read (slope at least 0.5, lower bound above 0), and dependence on the supported or the held-out twins (mean at least 0.03, one-sided 90% lower bound at least 0.015, signed mean above 0) |
| stage 2 (screen) | GPU, 3 h 20 and 1 h 45 | CON, AUX, NCON, AUXDUP, SEL, DUP, NSEL, RND, seeds 0 to 2 (primary arms first) | none (its results decide nothing) |
| stage 3 (extension) | GPU, 3 h 05 | N, CON, AUX, seeds 3 to 7 | **release gate, outcome-free**: stage 1 passed and, for each primary arm, its three screen runs finished; no score is read |
| analysis | CPU | report, metrics, trade-off figure, checksums | none |

The extension adds seeds to both primary arms whatever the screen shows, so the screen cannot bias the primary
comparison; its purpose is to compare the primary arms with all the controls.

Stopping: a failed gate stops everything downstream (its job exits with an error, and dependent jobs are cancelled by
Slurm). Inside a job, a run starts only if 15 minutes of job time remain and the SI2 GPU-hours used plus the next run
stay within 10 (`SI2_budget.py`). Nothing is started after 16 December, 20:00 (the job deadline). Every run resumes
from its adapter and its written score rows. Retries: none automatic; after an infrastructure failure the coordinator
may resubmit the same script once (it skips finished work). A scientific gate failure is never retried.

---

## 9. Controls

| Control | Where |
|---|---|
| Competence | gate 1; twin discrimination and on-policy legitimate use reported |
| Leakage | held-out mechanism excluded at generation, re-checked on every rendered training sequence; the run refuses to train if any is found |
| Scoring | both readouts, readout mass, straddling tokens, resume, an exact oracle for every probe |
| Negative controls | N itself against its own uniform scaling (advantage zero by construction); the repeated-location set, where the pilot's natural arm had no dependence; AUXDUP and DUP |
| Support | per-cell training counts of the lock-check family in every run's metadata |

## 10. Exploratory analyses

The trade-off figure (every arm on both settled sets, with the uniform-scaling curve and intervals); dependence by
template and settlement type; legitimate use on the on-policy set; twin discrimination; length of histories.

## 11. Cost

Measured: the pilot took about 10 minutes per run on an L40S with 35,500 score rows (334 s of training). SI2 runs
score about 20,000 rows; the extra stream adds up to about 45% more training text. Expected 8 to 10 minutes per run:

| Stage | Runs | Expected GPU-h | Time limits (GPU-h) |
|---|---|---|---|
| smoke | 3 tiny | 0.15 | 0.42 |
| stage 1 | 3 | 0.45 | 0.75 |
| stage 2 | 24 | 3.5 | 5.08 |
| stage 3 | 15 | 2.2 | 3.08 |
| **Total** | **45** | **about 6.3** | **9.33** (cap 10) |

Scratch: adapters saved in bfloat16 (about 47 MB each, final only) plus about 8 MB of scores per run, about 2.5 GB.
The adapters are kept for the archive. GPUs: L40S, A100, H100 or H200 only (A40 excluded, since its slower
half-precision arithmetic would not fit the time limits).

## 12. What this cannot show; milestones

It cannot show generality beyond one backbone, one size, one text format and one small house; anything about the
pretrained task-line effect (these dependences are trained in); or anything about representations. The learning rate
was not re-tuned for this data.

Milestones (not in this run): a second backbone (Llama-3.2-1B; about 6 GPU-h); CON at weight 4 and a verdict-only
variant without unsettled examples (about 1.2 GPU-h); soft interventional targets in this world to test the
prediction that they do nothing (about 0.5 GPU-h); an iterated-learning test of whether a selectively trained model
used as a logging policy preserves the property (W9).

**Immediate priority:** all of sections 4 to 11, for the ICE window.

## 13. Reviews and responses

(To be filled in.)
