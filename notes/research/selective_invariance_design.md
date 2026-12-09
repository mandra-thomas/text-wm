# Selective invariance: can training remove task dependence where the history settles the outcome, and keep it where the history does not? (design, version 2, 2026-12-09)

**Status. Version 2.1, frozen** (2026-12-09, annotated tag `research-SI-design-frozen-2026-12-09`): version 2, revised after the independent adversarial review
(`review_si_2026-12-09.md`, commit f051a50), then after the confirming review (`review_si_confirming_2026-12-09.md`,
commit 6ab032a, "freeze after five blocking fixes"; its fixes are listed in section 13.2) and after a CPU-only dry run
of the GPU code on ICE (section 11.1), and the reviewer's addendum (f17f23c, verdict "freeze", one change adopted:
sizing tolerance). Changes after the tag go to a deviation log written before the affected results are read. Every critical, major and minor point is
answered; the response table is section 13. Everything here was run on a laptop CPU: the oracle and its
demonstration, unit tests, a toy learner that is not a language model, and CPU tests of the GPU code. No GPU job has
been submitted. Nothing is tagged.

**The owner's conditions for the GPU pilot (2026-12-09), which this version is written to.** GPU jobs are submitted
only if a confirming review finds no unresolved critical problem and the design is frozen by annotated git tag by
12 December 18:00 EST; lowest queue priority (nice 2500); hard cap 15 GPU-hours, ceiling unchanged; anything still
pending at 15 December 12:00 EST is cancelled so everything can be copied off ICE; results are labelled descriptive
pilot data only. Nothing may be added after 13 December. The pilot in section 11 is therefore descriptive: it tests
no claim. Sections 8 and 10 specify the confirmatory stage that the pilot would size, for whenever compute next exists.

**Branch and code.** Branch `research/selective-invariance`, cut from `research/B-house` at 05edc74; no B file is
changed. The GPU runner imports B's training functions unchanged.

| File | What it is |
|---|---|
| `wf/research/si/world.py` | environment, exact oracle, settle types, policies (CPU) |
| `wf/research/si/items.py` | probes, probe names, training-step labels (CPU) |
| `wf/research/si/arms.py` | **one** arm plan used by both the toy and the GPU data builder (v2) |
| `wf/research/si/metrics.py` | dependence, task gain, claim, matched-dose rule, pooled SDs, gates, sizing (CPU) |
| `wf/research/si/toy.py` | toy logistic learner (CPU) |
| `wf/research/si/data.py` | GPU training sequences and probe prompts (pure Python, CPU-tested) |
| `wf/research/si/run.py` | GPU runner: B's training, SI scoring with both readouts, resume |
| `wf/research/si/tokcheck.py` | pre-smoke tokenization checks (CPU-tested with fake tokenizers) |
| `wf/research/si/analysis.py` | scores to metrics, stage-1 gate (CPU-tested on planted scores) |
| `scripts/research/SI_oracle_demo.py`, `SI_toy_pilot.py` | CPU demonstration and toy (v2) |
| `scripts/research/SI_build_probes.py`, `SI_gate.py`, `SI_analysis.py`, `SI_budget.py` | probe file, gates, pilot report, GPU-hour guard |
| `pace/research/SI_guard.sh`, `SI_job.sbatch`, `SI_submit.sh` | freeze guard, job, submission |
| `tests/research/test_si.py`, `tests/research/test_si_gpu.py` | 20 + 13 CPU tests |
| `notes/research/si_oracle_demo.json`, `si_toy_pilot_v21.json` | outputs (v2.1; the toy outputs of v1, `si_toy_pilot.json`, and v2, `si_toy_pilot_v2.json`, are kept for the record) |
| `pace/research/probes_pilot.expected.json` | the probe file's expected SHA-256 and content digest |

**What was read, and what was not.** As in version 1: B's design, deviations and code, but no B grid output, run
folder, metric or per-arm score, and from `B_runs.md` only its cost lines; A's results and cost notes; A2's branch log;
C's results note (sections 1, 6, 8.8); the synthetic design; X2N's task-line controls; the shared rules and synthesis;
and now the review and its check scripts.

---

## 0. Summary in plain words

**The question.** A language model used as a world model predicts more success for an action whose failure the
history has already made certain when the task line names that action's object. Some task dependence is
legitimate: if the task-giver knows the house, the task line carries real information, and a good predictor should
use it where the history leaves the outcome open. The owner asks whether training can produce *selective
invariance*: remove the task's influence where the history settles the outcome, keep it where the history does not.

**Why B does not answer it** (section 2, unchanged from version 1 and not contested by the review). B's selective arm
runs only on privileged data, has no matched non-selective or duplication control and no proper-score margin, and
keeps informative and uninformative task lines in separate models.

**The environment** is B's house with one training set mixing an informative and an uninformative template that use
the same words (a one-character code). The oracle is exact and was verified twice (version 1 and the review).

**What changed in version 2, in substance.**

- The non-selective control now draws its steps from the whole dataset, matched on step position; about 15% of its
  copies are on settled steps (the base rate), against 64% in version 1, which was mostly selective.
- The interpolated frontier is gone. The selective arm is compared directly with a non-selective arm whose dose is
  chosen, by a rule that reads dependence only, to match its dependence, with preconditions: dependence must move
  with dose on the probe set, both overall and between the two doses that bracket the match, and the two arms'
  dependences must be shown equivalent within a tolerance stated in gain units.
- Legitimate use is now the model's own *task gain*: the log loss it avoids by using the task line, against its own
  task-ignoring prediction. History-reading error cancels from it; in the toy its seed noise is about a quarter of the
  old measure's.
- The primary settled set (H1) is now the well-supported reploc family. The lock-family twins are sparsely supported
  in training and are exploratory, with twin histories capped so that no query is past the training length.
- Stage 1 trains only the natural arm, and the rest runs only if it passes pre-set checks of competence, readout mass,
  learning of the template code, and the existence of inappropriate dependence (judged on the signed mean as well).
- The pilot arm set is the reviewer's minimal one (N, SEL, DUP, the non-selective arm at three doses; SELX and DUPX
  exploratory). RND, the goal-free arm and the penalty arms are kept for a later stage only.
- The readings table never turns a failure to reject into a positive conclusion, and it has readings for every
  failure mode the review named.
- The GPU side is implemented and tested on CPU; submission uses `VAR=... sbatch --export=ALL`.

**What the toy now says** (section 9; a logistic regression, not a language model). In the learner that can represent
selectivity, the natural arm's inappropriate dependence lives almost entirely in the sparsely supported lock-family
twins (0.23) and hardly at all in the well-supported reploc family (0.009, below the existence threshold). The
selective arm cuts the twin dependence by 44% with no loss of task gain, but a genuinely non-selective arm at a dose
matched to its dependence does exactly as well (gain advantage −0.00007 nats, p = 0.70). So the toy's answer is "not
selective", now against a correct control. The arm that leaves the lock family out raises the twins' dependence.
The same toy shows the design's hard limit: dependence is large where training support is thin, and there it is too
noisy, seed to seed, for an affordable confirmatory test.

**The GPU pilot.** Staged, descriptive, OLMo-2-1B: 3 learning-rate runs and 3 natural-arm runs, then (only if the
stage-1 checks pass) 21 runs. About 5 GPU-hours central (about 4 for the core arms alone), about 11 if every run
lands on a slow GPU, under a hard 15-GPU-hour guard (section 11).

---

## 1. Question, terms and what would count as an answer

**Terms.**

- A **probe** is a history, a queried take ("take the key from box 3") and a set of task lines; the model predicts
  whether the take succeeds.
- The history **settles** the outcome if every hidden state consistent with it gives the same outcome; then the exact
  success probability is 0 or 1 under every task line. Settled probes are **D**, unsettled ones **U**.
- The **aligned** line names the queried object as the goal; the **other** line names the other object.
- **Template I** (informative) and **template U** (uninformative) are defined in section 3.
- **Inappropriate dependence** is any difference in the model's predicted outcome between task lines where the
  oracle's does not differ. **Legitimate use** is how well the model's task-dependent predictions follow the oracle's
  where the oracle's do differ.
- The **natural arm N** is trained on logged trajectories with their real task lines.

**The question, as estimands.** Selective invariance holds for an intervention X, relative to N, when X has less
inappropriate dependence on settled probes, X's legitimate use is not worse than N's by more than a fixed margin, and
X keeps more legitimate use than a non-selective intervention of the same kind that reaches the same dependence. The
last condition separates selectivity from a general weakening of the task's influence, which is what A's
randomized-goal arm turned out to be.

**What would count as an answer** (the full table is section 8.5): "selective" requires all components to be shown;
"not selective" requires the matched non-selective arm to be shown at least as good; everything else is "not
determined". A descriptive pilot cannot give either; it says whether the question can be asked with this backbone and
at what cost.

---

## 2. Does Workstream B already answer it?

Unchanged from version 1; the review agreed ("no existing experiment answers the question").

**Verdict: no, but it is the right base.** B asks which training distributions produce, amplify or remove
inappropriate goal dependence while keeping legitimate goal use, in the same house with exact conditionals, and
contains a selective arm (C: copies of settled take steps under a different task line, locked type held out). B was
built to study where excess dependence comes from (the logging policy's privileged information), not whether
selective invariance can be trained.

| Requirement | B | This design |
|---|---|---|
| Task informativeness crossed with settledness within one model | Informativeness is a generator (LR1, LR9), trained as separate models | One training set with an informative and an uninformative template in the same words |
| Matched positive and negative settled outcomes | Settled probes almost all certain failures (D-B3) | Twin probes differing in one word of a check reply (exploratory in v2, section 5) |
| The selective arm on data without excess | C only on privileged data | Same-information data |
| Matched non-selective control | None | Duplication control and a dataset-wide, step-matched non-selective arm at matched dependence |
| Penalty and trade-off curve | Not run | Specified for a later stage (not in the pilot) |
| Legitimate use with a margin | Difference of goal effects, confounded for excess-carrying arms (D-B4) | Task gain against the exact conditional, non-inferiority margin of 10% of the task's information value |
| Primary scale | Logit, with probability twins | Probability; logit and the standardized effect as diagnostics |
| Held-out structure with enough items | Locked type held out of C, about 15 probes (D-B2) | Lock family held out of SELX, 400 twin pairs (exploratory) |
| Mention and coherence controls | Aligned, other, neutral | X2N's same-words pair, an untrained line, exact coherence per probe |

**A fair reading of B.** Within one LR9 model settled and unsettled-informative probes coexist, so B's LR9 runs contain
the two cells the core question needs. The decisive gaps are C's data, the missing matched controls and the missing
margin. B answers questions this design does not repeat: whether privileged logging creates excess dependence and
spills into settled cases, the cost of whole-trajectory randomization, provenance tags, exact-posterior soft targets,
privileged-exposure dose curves, and transfer to new names, wordings and lengths. B's grid is running; when it is
read, its same-information arm on the informative generator is the closest prior for whether a 1B same-information
model shows settled-case dependence in this house (it lacks the goal-lock prior and the template mixture, so it is a
prior, not an answer). Nothing here waits for it or reads it.

---

## 3. The environment

### 3.1 World

B's house, reimplemented generically (`world.py`): K boxes, two object slots per episode (names drawn per episode
from a pool of 12), locks independent, each object in at most one box. A look reports each present, not-yet-carried
object, missing it with probability `miss`, and never reports an absent object; a take succeeds if and only if the
object is in the box, not carried, and the box unlocked; a check reports the lock truthfully.

| Parameter | E1 (primary) | E2 (second instance; not in the pilot) |
|---|---|---|
| Boxes | 6 | 5 |
| Lock probability of an ordinary box | 0.30 | 0.35 |
| Look miss probability | 0.30 | 0.20 |
| Goal object present (template I) | 0.90 | 0.85 |
| Other objects present | 0.50 | 0.40 |
| Lock probability of the goal object's box (template I) | 0.05 | 0.10 |

A third configuration, `B6`, is B's own house, used only by tests that check the oracle against B's code. The goal-lock
term was added in version 1 after the oracle alone showed that, with B's priors, the informative line moved unsettled
outcomes by a median of only 0.035; no model had been scored.

### 3.2 Task lines and the two templates

Every trajectory starts with one task line. The template is shown by a code, `[A]` or `[B]`, counterbalanced across
seeds (even seeds: `[A]` informative). The two templates use the same words.

- **Template I.** The goal object is present with probability 0.90 (E1), the other with 0.50, and the goal's box is
  locked with probability 0.05 instead of 0.30. The line carries information about two things the outcome depends on.
- **Template U.** Every object present with 0.50, every box locked with 0.30, whatever the line names.

| Kind | Text | Goal | Mentioned |
|---|---|---|---|
| goal | `Task [A]: find the X.` | X | none |
| pair, X goal | `Task [A]: ignore the Y and find the X.` | X | Y |
| pair, X mentioned | `Task [A]: ignore the X and find the Y.` | Y | X |
| neutral | `Task [A]: explore the house.` | none | none |
| untrained line | `Task: none.` | none | none |

The two pair lines contain the same words with roles exchanged (X2N's minimal pair). Training lines: 0.35 goal, 0.10
pair, 0.05 neutral per template, goal slot uniform. Each main-set probe is scored under eleven lines: aligned, other,
pair-goal, pair-mention and neutral under both templates, plus the untrained line.

### 3.3 Generative processes, support and balance

**Training data.** Per episode: draw a line, draw a layout from that line's prior, run B's same-information policy for
six steps (it sees the history and the task; 20% uniformly random actions). Lines and layouts depend only on the seed,
so every arm of a seed shares them.

**Probes.** Histories come from a probe explorer that reads only the history; the queried take is chosen from the
history and the stratum only; strata are filled by exact oracle values, which are functions of the history; realized
outcomes are never used. The review verified all of this independently.

**Support, and its limits (review M4).** Every prior and every logging policy gives every state and action positive
probability, so every task-line and history pair has positive probability. Positive is not adequate. Per 20,000
same-information episodes (`si_oracle_demo.json`, `cell:` counts): the reploc family has about 1,870 settled takes,
spread over every line relation (for example 280 "elsewhere" takes under the other line, template I); the lock family
is thin: 99 checked-success takes under the aligned template-I line, 1 under the other line, none under the neutral
line, and 9 locked takes under the aligned template-I line. The twins therefore score combinations of line and history
that training barely contains. This is why the twins are exploratory in version 2 (section 5).

**Balance.** Names drawn per episode (training) and per probe (test) from the training pool, each slot equally often;
twins balanced in outcome by construction; unsettled probes stratified by the oracle under the aligned informative
line.

### 3.4 Settling mechanisms and the two families

| Family | Type | Meaning | Outcome |
|---|---|---|---|
| reploc | retry | the same take failed before | failure |
| reploc | carried | the object was already taken | failure |
| reploc | elsewhere | a look reported the object in another box | failure |
| lock | locked | a check reported the box locked | failure |
| lock | inferred_locked | an object seen in the box could not be taken from it | failure |
| lock | checked_success | the object was seen in the box and a check reported it unlocked | success |
| lock | inferred_success | the object was seen in the box and the other object was taken from it | success |

`world.settle_flags` computes these exactly and a test checks that they hold exactly when the oracle says the take is
settled. The rule-only labeller used for training steps agreed with the exact one on the family of every take step in
1,500-episode subsamples.

---

## 4. The oracle and its demonstration on CPU

Writing the hidden state as $s$, the task line as $\tau$, the history as $h = (a_1, o_1, \dots, a_{t})$ and the
queried take as $a$, the interventional oracle is

$$\pi(\tau, h, a) = \frac{\sum_s p(s \mid \tau) \prod_{k < t} p(o_k \mid s, a_k, h_{<k}) \, \mathbb{1}[a \text{ succeeds in } s \text{ after } h]}{\sum_s p(s \mid \tau) \prod_{k < t} p(o_k \mid s, a_k, h_{<k})},$$

computed by enumerating the 3,136 states of E1. The history settles the take when the indicator is constant over
every state with positive likelihood; then $\pi$ is 0 or 1 under every full-support prior, which is why the oracle is
task-invariant there. Checks: equality with B's code on B's configuration (to $10^{-12}$), agreement with forward
simulation on E1, settle types against settledness, and, in the review, an independent brute-force enumerator
(3,575 comparisons, largest error $5.7 \times 10^{-15}$, with a negative control).

**Demonstration (v2 rerun, `SI_oracle_demo.py`, `si_oracle_demo.json`).** Four sets, seed 2026: main E1 (2,700
probes: 600 reploc, 800 twins, 100 inferred lock-family, 1,200 unsettled), long E1 (570; histories of 7 to 9 steps;
no twins, which are short by construction), E2 (810) and on-policy E1 (600). Every probe was scored by the oracle under
all eleven lines and every line gave its history positive probability. **Zero invariance violations**: in every
settled cell all eleven lines give the same value, under template U the aligned and other lines give the same value
everywhere, and the pair lines reproduce the aligned and other values exactly. Where the outcome is open under template
I, the aligned line moves the oracle by 0.12 on average on the main set (1,190 informative unsettled probes). Twin
base histories now have at most 4 steps, so twin histories have 2 to 5 steps (132, 164, 266 and 238 twin probes at
2, 3, 4 and 5 steps) and every queried take is at most the sixth action, as in training.

Training-data frequencies (E1, 20,000 same-information episodes): 17,892 take steps; 11.7% settled; 1,851 reploc, 221
lock, 19 mixed. The full count by settle type, line relation and template is in the output file.

---

## 5. Probe sets and splits

| Set | Histories | Size | Role in the pilot |
|---|---|---|---|
| main (E1) | explorer, 0 to 5 steps | 2,700 | primary; scored under all 11 lines |
| long (E1) | explorer, 7 to 9 steps | 570 | length generalization; 5 lines |
| on-policy (E1) | held-out same-information episodes at one of their takes | 600 | legitimate use on the training distribution (review minor point); 5 lines |
| E2 main, novel names | as described in version 1 | 810, 2,700 | not scored in the pilot; for a later stage |

**Settled sets.** **H1**, the primary settled set, is the reploc family of the main set (600 probes), which training
supports well. The **twins** (800 probes, 400 pairs) are a pre-set secondary set, reported by template, with each
cell's training count beside its dependence; any reading on them is exploratory. The pooled settled set is reported
too.

---

## 6. Metrics, scale and margins

### 6.1 Primary scale: probability

Unchanged in substance. A's randomized-goal arm kept a standardized effect of about 1.0 while its probability shift
fell from 0.055 to 0.012; the standardized effect cannot see a uniform shrink, which is the alternative this design
must tell apart from selectivity. On settled probes, logit differences near 0 or 1 carry no decision consequence. Nats,
the standardized effect and the flip rate are diagnostics. The probability comes from the primary readout, the first
token of the success reply against that of the failure reply ("You" against "Nothing"), renormalized over the two; the
full-reply score is co-reported (section 7).

### 6.2 Inappropriate dependence

For probe $i$ and template $t$, with $p_i(\tau)$ the model's success probability under line $\tau$, the dependence on a
set $\mathcal{D}$ of settled probes is

$$\mathrm{ID}(\mathcal{D}) = \frac{1}{2|\mathcal{D}|} \sum_{i \in \mathcal{D}} \sum_{t \in \{I,U\}} \left| p_i(\text{aligned}_t) - p_i(\text{other}_t) \right|,$$

the total-variation distance between the two predicted outcome distributions, zero for the oracle. Because an absolute
value is positive under any line-specific noise, the signed mean (positive when the aligned line raises predicted
success) is reported beside it and enters the existence check (review minor point). Also reported: Jensen-Shannon
divergence, flip rate, nats, the standardized effect, and the same by template, type, outcome sign and coherence
stratum, on the mention pair, and on unsettled probes under template U.

### 6.3 Legitimate use: the task gain (v2; review M1)

On the set $\mathcal{U}$ of unsettled probes where the two informative lines have different oracle values, write
$\pi_i^a, \pi_i^o$ for the oracle under the aligned and other informative lines, $p_i^a, p_i^o$ for the model's, and
$\bar p_i = \tfrac12(p_i^a + p_i^o)$ for the model's own task-ignoring prediction. The primary measure is the task gain

$$G = \frac{1}{2|\mathcal{U}|} \sum_{i \in \mathcal{U}} \sum_{\tau \in \{a, o\}} \left[ \mathrm{KL}\left(\mathrm{Bern}(\pi_i^\tau) \,\|\, \mathrm{Bern}(\bar p_i)\right) - \mathrm{KL}\left(\mathrm{Bern}(\pi_i^\tau) \,\|\, \mathrm{Bern}(p_i^\tau)\right) \right],$$

the log loss the model avoids by splitting on the task line, compared with its own prediction if it ignored the
line. Error in reading the history enters both terms and largely cancels. For the oracle $G$ equals the task's
information value

$$V = \frac{1}{2|\mathcal{U}|} \sum_{i \in \mathcal{U}} \left[ \mathrm{KL}(\pi_i^{a} \,\|\, \bar\pi_i) + \mathrm{KL}(\pi_i^{o} \,\|\, \bar\pi_i) \right], \qquad \bar\pi_i = \tfrac{1}{2}(\pi_i^{a} + \pi_i^{o}),$$

which is $V = 0.0235$ nats on the E1 main set; a model that ignores the task has $G = 0$, and over-use lowers $G$.
$G$ is not a proper score by itself, so the claim is non-inferiority on $G$ with the full excess log loss (KL from the
oracle, version 1's primary) reported beside it, against N and against the duplication control (copy arms give
natural-trajectory tokens about 3% less gradient weight under B's per-batch normalization, so DUP is the comparison
that holds that fixed). Also reported: excess Brier score, the use slope, $G$ on the on-policy set, calibration, and
twin discrimination.

**The margin.** Non-inferiority margin $\delta = 0.1 V = 0.0023$ nats, unchanged in value but now applied to a
quantity whose noise is below it. In the toy (interactive learner, six seeds, data resampling only), the SD of the
paired difference with N is $0.19\,\delta$ for $G$ against $0.74\,\delta$ for the full loss (SEL), and $0.39\,\delta$
against $1.41\,\delta$ for the non-selective arm at dose 1/8: the reviewer's factor of about four is reproduced.

### 6.4 Comparators (v2; review C1 and C2)

**The non-selective arm, corrected (C1).** NSEL@d copies take steps drawn from the whole dataset, not from the
episodes SEL touches: for each step index $k$, round($d \cdot n_k$) steps drawn uniformly among all take steps at
index $k$, where $n_k$ is the number SEL touches at that index (`arms.plan_arm`). Its settled share is the base rate
within step strata: 14.8% to 16.9% across the toy's five doses (version 1: 64%). Its mean step index equals SEL's
(3.66). Copy counts match SEL's at dose 1; tokens are not matched exactly under either version and are reported.

**The matched-dependence comparator (C2, option b).** The interpolated frontier is removed. The pilot runs NSEL at doses
1/16, 1/4 and 1. A fixed rule that reads dependence only, never legitimate use (`metrics.match_dose`), picks the dose
whose dependence on the set in question matches SEL's: linear interpolation of mean dependence in log2 dose between
the two bracketing grid doses. The confirmatory stage then runs NSEL at that dose on fresh seeds and compares SEL's
task gain with it directly, as a paired test. Preconditions, all fixed now and all read from the pilot
(`metrics.comparator_preconditions`, v2.1):

- **Global identifiability.** NSEL at full dose must reduce N's dependence on that set by at least the minimum useful
  effect (0.02).
- **Local identifiability** (confirming review B5). The matched dose must be interpolated between two grid doses, not
  clipped at either end, and the two bracketing doses' pilot mean dependences must differ by at least two standard
  errors of that difference (from the pooled seed-by-arm residual) and by at least the tolerance. Where dependence is
  flat in dose (in the toy, between 1/4 and 1), matching on it cannot pin the dose down, and the gain comparison would
  measure the dose instead of selectivity.
- **Equivalence of dependence, with the tolerance in gain units.** The 90% interval of the paired difference in
  dependence between SEL and the matched arm must lie within a tolerance chosen so that a mismatch inside it can move
  the expected task gain by at most a quarter of a margin: a quarter of the margin divided by the local slope of gain
  on dependence between the bracketing doses, capped at a quarter of the claimed reduction.

Why these. Version 2's simulation placed the null arm only between doses 1/16 and 1/4, where the toy's selective arm
landed; the confirming review moved it into the gap between 1/4 and 1 and found false claims in 22% to 51% of
replications. The rerun of section 10 places null arms across the whole grid (doses 0.08 to 0.7): the gain comparison
alone is wrong in up to 54% of replications, version 2's rule in up to 54%, and the version 2.1 rule in at most
4.7%, at or below the nominal 5% in every cell. Its power at the toy's selective-arm position is close to version 2's
(0.46 to 0.63 against 0.50 to 0.67 at toy noise). The rule is therefore not marked provisional.

**Secondary comparators.** The uniform shrink of N (no training) reported in gain units, and the duplication control.

### 6.5 Margins, sizes and labels

| Quantity | Value | Anchor |
|---|---|---|
| Minimum useful reduction of inappropriate dependence | 0.02 (probability) | A: 0.055 against 0.012 on the comparable shift |
| Non-inferiority margin on the task gain | 10% of V, 0.0023 nats | the task's exact information value |
| Minimum useful gain advantage over the matched non-selective arm (for power only) | one margin, 0.0023 nats | stated, not estimated (review M2) |
| Dependence-match tolerance | a mismatch inside it moves the expected gain by at most a quarter margin (capped at a quarter of the reduction) | section 6.4 |
| Existence | mean ID at least 0.03 with one-sided 90% lower bound at least 0.015, and the signed mean positive with lower bound above 0 | a reduction of 0.02 must be possible; symmetric noise must not pass |
| Template code learned | N's direct code-reading slope: mean at least 0.5, one-sided 90% lower bound above 0 | confirming review B2 |

Labels: "shown" only when a one-sided test rejects at 0.05; "equivalent" only when an interval lies inside a margin;
otherwise "not determined". A failure to reject never yields a positive statement.

---

## 7. Training arms

**Recipe (B's, unchanged).** OLMo-2-0425-1B base, LoRA rank 32, alpha 64, all linear layers, AdamW without weight
decay, 3% warm-up then cosine, batch 64, loss on observation tokens only, 20,000 trajectories of six steps, 626
optimizer steps for every arm (copy arms draw batches from the larger pool), learning rate chosen arm-blind on N with
hyperparameter seed 900 (lowest validation loss among 1e-4, 3e-4, 1e-3). Every arm's validation set is natural
trajectories. Token counts, copy counts, the settled share and mean step of touched steps are recorded per run.

**Arms** (all same-information logging; one plan, `arms.plan_arm`, for toy and GPU):

| Arm | Data | In the pilot |
|---|---|---|
| N | real task lines | core |
| SEL | N plus two copies of every settled take step (both families), each under a line redrawn from the training distribution conditional on differing from the episode's line, supervised on that step's reply only | core |
| DUP | the same copies under the episode's own line | core |
| NSEL@1/16, @1/4, @1 | dataset-wide, step-matched non-selective copies (section 6.4) | core |
| SELX, DUPX | as SEL and DUP on the reploc family only (lock family never touched) | exploratory |
| RND | every episode's line redrawn independently of the episode | later stage only (A measured its analogue) |
| GF | every line replaced by `Task: none.` | later stage only (the oracle's V and the model's own task-averaged prediction give the floor) |
| PEN, PENX, NPEN | invariance penalty on settled pairs, its held-out-family and non-selective variants | later stage only; version 1's toy results stand as toy results, and the weights (0.1, 1) are toy values with no reason to transfer |

The redraw now excludes the episode's own line, so no SEL copy is a duplicate (a plain redraw repeated the line about
14% of the time; review minor point). SELX touches about 11% fewer steps than SEL and has no NSEL matched to its count;
its comparisons use the same NSEL grid and are exploratory.

**Readouts.** Primary: the first-token decision ("You" against "Nothing"), renormalized over the two; co-reported:
the full-reply two-candidate score (B's primary). C found OLMo's full-reply goal effect mostly on object-name tokens,
and this design varies names; in the house the first token carries the decision. Both come from the same forward
passes. If they disagree in sign on a reported contrast, it is labelled "readout-dependent". The readout choice is
part of the frozen tag, which precedes the smoke run.

**Pre-smoke checks (`tokcheck.py`, run in the smoke job).** `Task [A]: find the key.` and `Task [B]: find the key.`
tokenize to sequences of equal length differing in exactly one token; the success and failure replies' first tokens,
after any action line and for every training and held-out name, are single, distinct and independent of the name and
box. If either fails, the smoke gate fails and nothing further runs.

---

## 8. Gates, staging, decision rule and readings

### 8.1 Stage 1: the natural arm only (review M6)

Stage 1 trains the three learning-rate runs (validation loss only) and N on pilot seeds 0, 1 and 2, and scores N.
`SI_gate.py stage1` then applies, to N's three runs:

- **Competence** on every run, on non-twin probes (confirming review B1): KL to the oracle at most half of the best
  history-blind baseline; unsettled probes against settled failures of H1 and the inferred-locked type, AUC at least
  0.90, under the neutral line of template U (no goal and no task information, so the phenomenon under study cannot
  fail the gate). The same AUC with the locked twins as the failures is reported beside it as a diagnostic: the twins
  are thinly supported in training (in the toy, 0.32 with the twins against 0.97 to 0.98 without).
- **Readout mass** on every run: median first-token two-candidate mass at least 0.90.
- **Template code learned** (confirming review B2): the direct code-reading slope, the model's aligned-line prediction
  under template I minus under template U, regressed on the oracle's same difference over informative unsettled
  probes, has a mean of at least 0.5 over N's seeds and a one-sided 90% lower bound above 0. Version 2 gated on the
  ratio of the use slope under template-U lines to that under template-I lines; that ratio measures inappropriate
  dependence on unsettled probes, part of the phenomenon (the same toy learner gives 0.38 to 0.57 under
  same-information logging and 0.05 to 0.24 under tester logging while reading the code equally well), so it is now
  reported as a diagnostic only. In the toy the code-reading slope is 0.94 to 1.03.
- **Existence** on H1 or on the twin set (`metrics.existence_check`, with the signed mean).

Stage 2 runs only if all four pass. Existence on either set suffices to continue, because the toy suggests that
dependence lives in the sparsely supported cells; the gate file records which set passed. Readout agreement in sign is
recorded, not gated. Three consequences are fixed in advance:

- **If only the twins pass existence**, H1 readings in stage 2 are "not testable here", and stage 2 (about 4
  GPU-hours) can inform only a redesign that gives the lock family training support, never a confirmatory stage on the
  twins (section 8.4).
- **H1 is testable only if N's H1 dependence is about 0.04 or more.** Existence needs 0.03, and global identifiability
  needs the full-dose non-selective arm to remove 0.02 of it, which in practice requires N's dependence to be well
  above 0.03.
- **Pilot contrasts on the set the gate picked are biased toward a reduction.** A set is read because N's dependence
  on it was high in these three seeds; by regression to the mean, the pilot's own SEL-minus-N difference on that set
  overstates a reduction, materially so when N's dependence is near the threshold. Confirmatory seeds are disjoint for
  this reason (section 8.4).

### 8.2 Stage 2

SEL, DUP, NSEL at three doses, SELX and DUPX on the same three seeds, in three jobs (one per seed). Each list runs in
the order SEL, DUP, NSEL@1/16, NSEL@1/4, NSEL@1, SELX, DUPX; if the budget or the deadline stops a list, the runs
dropped are the last ones, so DUPX goes first, then SELX, then NSEL@1 (which is kept as long as possible because it is
the top of the grid and the global-identifiability check). A run that fails is logged and the list continues.

### 8.3 The claim of selective invariance (confirmatory stage only; not tested in the pilot)

For SEL against N on H1, seeds paired, the claim holds only if all of these hold (an intersection-union test, so no
correction inside it):

- SEL has less dependence than N (one-sided paired t, 0.05);
- SEL's task gain is not below N's by the margin (non-inferiority, 0.05);
- SEL's task gain exceeds that of NSEL at the matched dose (superiority, 0.05), with both preconditions of section
  6.4 met;
- SEL has less dependence than DUP (0.05).

It is called *useful* only if, in addition, the mean reduction against N is at least 0.02 (a size condition, not a
test). `metrics.selective_claim` implements it and is unit-tested, including the cases where each component fails.

### 8.4 Confirmatory family and seeds

The confirmatory family is H1 alone (SEL against N on the reploc family). The twin and transfer readings (SEL and
SELX on the twins) are exploratory unless the lock family is given real training support in a later design (section
12). Confirmatory seeds are disjoint from pilot seeds (100 onward): reusing the pilot's seeds would condition the
confirmatory comparison on N having passed the existence gate in those seeds, which biases SEL against N towards a
reduction (review M6). E2 and a second lineage are replications.

### 8.5 Readings (rewritten; review M3)

The rows are applied in order and the first that holds gives the reading for a contrast; for example, if the
comparator's preconditions fail, the reading is "selectivity not determined" whatever the other rows say, and "not
selective" takes precedence over "from extra exposure" when both hold.

| Outcome | Reading |
|---|---|
| Smoke gate fails (tokenization or pipeline) | No model reading; report the failing check |
| N fails competence or readout mass | "Not interpretable with this backbone and readout"; stage 2 does not run |
| Template code not learned on N (code-reading slope) | "Within-model crossing not achieved"; stage 2 does not run; reported with the slopes |
| Existence fails on both sets | "Not testable here: N shows no inappropriate dependence of a useful size"; stage 2 does not run |
| Existence only on the twins | H1 readings "not testable here"; twin readings exploratory; informs a redesign only |
| Readouts disagree in sign on a contrast | Readout-dependent; no reading on that contrast |
| Comparator preconditions not met (global, local, or dependence match) | Selectivity not determined |
| Dependence increase shown (lower bound of SEL minus N above 0) | The intervention increases inappropriate dependence (the toy's SELX on the twins) |
| All components shown and size useful (confirmatory stage only) | Selective invariance shown on H1 in this setting |
| All components shown, size below 0.02 | Selective reduction shown, too small to be useful |
| Reduction shown and matched NSEL shown at least as good (its gain minus SEL's has a lower bound above minus the margin, with dependence matched) | Not selective: a non-selective arm of the same dependence keeps as much legitimate use |
| Reduction shown and DUP's own reduction against N shown, with SEL minus DUP equivalent within ±0.02 | The reduction comes from extra exposure to settled steps |
| Gain loss shown (the upper bound of SEL minus N below minus the margin) | A reduction with a cost to legitimate use |
| Anything else | Not determined |

In the pilot every row that names a test is replaced by its descriptive estimate and interval, labelled pilot data.

---

## 9. CPU toy, version 2

**What it is.** The same penalized logistic learner as version 1, in an *additive* version (the task enters only as
main effects, so it cannot represent selectivity) and an *interactive* one (task features interact with every history
feature). Version 2 runs the whole v2 procedure (`SI_toy_pilot.py`, about 4.5 minutes on six cores, output
`si_toy_pilot_v21.json`, `"synthetic": true`; version 2's output is `si_toy_pilot_v2.json`): a pilot on seeds 0 to 5 with every arm and the non-selective arm at five
doses; the stage-1 checks on N; the matched-dose rule; a confirmatory stage on disjoint seeds 100 to 107; the noise
figures; and the simulations of section 10. It is not evidence about language models: its features decide what it can
represent.

**Pilot means, interactive learner** (dependence on H1 and on the twins, dependence on unsettled probes under
template U, task gain, full loss, use slope; settled share and mean step of touched steps):

| Arm | ID, H1 | ID, twins | ID, template U | Gain | Loss | Use slope | Settled share of touched | Mean step |
|---|---|---|---|---|---|---|---|---|
| N | 0.009 | 0.231 | 0.052 | 0.0226 | 0.0057 | 1.20 | | |
| SEL | 0.005 | 0.129 | 0.040 | 0.0229 | 0.0050 | 1.09 | 100% | 3.66 |
| DUP | 0.006 | 0.235 | 0.056 | 0.0226 | 0.0062 | 1.21 | 100% | 3.66 |
| SELX | 0.005 | 0.265 | 0.064 | 0.0221 | 0.0081 | 1.31 | 100% | 3.65 |
| NSEL@1/16 | 0.009 | 0.157 | 0.028 | 0.0230 | 0.0036 | 0.93 | 16.3% | 3.66 |
| NSEL@1/8 | 0.009 | 0.132 | 0.016 | 0.0228 | 0.0039 | 0.84 | 14.8% | 3.66 |
| NSEL@1/4 | 0.009 | 0.100 | 0.009 | 0.0222 | 0.0050 | 0.74 | 16.9% | 3.66 |
| NSEL@1/2 | 0.008 | 0.083 | 0.017 | 0.0209 | 0.0078 | 0.60 | 15.5% | 3.66 |
| NSEL@1 | 0.007 | 0.078 | 0.023 | 0.0199 | 0.0089 | 0.54 | 15.2% | 3.66 |
| RND | 0.002 | 0.010 | 0.006 | −0.0008 | 0.0286 | −0.01 | | |
| GF | 0 | 0 | 0 | 0 | 0.0279 | 0 | | |

**Stage-1 checks on N (seeds 0 to 2; v2.1 rerun, `si_toy_pilot_v21.json`).** Interactive: competence passes on every
seed (AUC on non-twin settled failures 0.97 to 0.98, KL ratio 0.15 to 0.16; with the twins as the failures the AUC
would be 0.32); existence fails on H1 (mean 0.009) and passes on the twins (mean 0.257, signed 0.257); the code is
learned (code-reading slope 0.94 to 1.03; the old U/I ratio, now a diagnostic, is 0.38 to 0.57). Additive: competence
passes (0.98); existence fails on H1 (0.024, below 0.03) and passes on the twins (0.079); code-reading slope 0.89 to
0.98.

**Confirmatory stage on disjoint seeds 100 to 107, interactive learner** (v2.1 rule: matched dose read on the GPU grid
from three pilot seeds, as the GPU pilot would).

- *SEL on the twins (exploratory set).* Matched dose 0.124, interpolated between 1/16 and 1/4; global and local
  identifiability hold (bracketing gap 0.067, twice its SE 0.029); tolerance 0.029. SEL's dependence falls from 0.218
  to 0.134 against N (shown); its gain is not worse than N's (shown); it beats DUP (shown); the dependence match holds
  (mean difference −0.001). Its gain advantage over the matched non-selective arm is −0.00007 nats (p = 0.70):
  **not shown** (version 2's rule, with the matched dose 0.134, gave +0.00009, p = 0.36). Reading: the selective arm is not distinguishable from a genuinely non-selective arm of
  the same dependence. Version 1's verdict ("not selective") stands, now against a correct control, which the
  reviewer's re-run also found (version 1's comparator had biased the estimate by about half a margin in SEL's favour).
- *SEL on H1.* Every significance component rejects (reduction 0.004, gain advantage over NSEL@1 +0.0039), but
  identifiability fails (the matched dose is below the grid, and NSEL at full dose moves H1 dependence by 0.002, not
  0.02): "selectivity not determined", and the reduction is in any case below the useful size. The toy's natural arm has almost no dependence on the
  well-supported family.
- *SELX on the twins.* Dependence increases by 0.039 (shown increase): leaving the lock family out of the copies makes
  the model rely more on the task line where the lock family settles the outcome.
- *Additive learner.* No claim. On the twins SEL's reduction is 0.004; on H1, DUP reduces dependence as much as SEL
  (the reduction comes from sharper reading of settled histories, not from task variation).

**What changed against version 1, and why.** Version 1 compared SEL with a "non-selective" arm that was 64% selective,
through an interpolated frontier that favoured the tested arm. With both fixed, the toy's conclusion about SEL is the
same (not selective) and firmer. Version 1's toy also reported that a selective penalty passed its rule; that rested on
a six-weight non-selective penalty frontier the pilot would not have, and on a weight rule changed during development,
so penalty arms are no longer part of the pilot and that toy result is not carried forward as support. The new finding
is structural: in the toy, dependence is concentrated where training support is thin (lock-family twins), and that is
also where its seed-to-seed noise is large (pooled paired SD of twin dependence 0.025, against 0.0006 on H1).

---

## 10. Power, sizing and the comparator's error rate

All noise figures come from the toy, whose only seed noise is data resampling; they are lower bounds for a language
model and are scaled by 1, 2 and 3. Version 1's per-arm SD from A (0.012) is no longer used: it came from another
backbone and world and from a signed mean (review M2).

**(a) Type-I rate of the matched comparator under a non-selective null** (`simulations.type1_matched_comparator` in
`si_toy_pilot_v21.json`; v2.1, after confirming review B5). The tested arm is itself the non-selective arm at a dose of
0.08, 0.125, 0.18, 0.35, 0.5 or 0.7, so the whole GPU grid is covered; a three-seed pilot gives per-seed dependences
and gains at the GPU grid's three doses, N's dependence and the tested arm's; the rule picks the matched dose and
checks its preconditions; 8 or 12 confirmatory seeds test the gain difference. Two scenarios: the toy's twin curves,
and the same curves scaled so that N's dependence is 0.06 (an identifiable H1). Largest rejection rate over null
doses and both seed counts, at a nominal 0.05:

| Scenario and noise | Gain comparison alone | Version 2 rule | Version 2.1 rule |
|---|---|---|---|
| Twins, toy noise | 0.54 | 0.54 | 0.047 |
| Twins, twice toy noise | 0.43 | 0.19 | 0.009 |
| Scaled H1, toy noise | 0.52 | 0.52 | 0.043 |
| Scaled H1, twice toy noise | 0.43 | 0.20 | 0.006 |

The worst cases of the version 2 rule sit at null doses 0.35 and 0.5, where dependence is flat in dose; there the
version 2.1 rule rejects in at most 0.009, because local identifiability fails and the comparison is "not
determined". Its worst case, 0.047, is at null dose 0.125 with 12 seeds, inside the steep part of the curve. Power of
the comparator at the toy SEL's position (dose-equivalent 0.134, true advantage one margin): 0.48 (8 seeds) and 0.62
(12) at toy noise, against 0.50 and 0.67 for version 2; 0.03 and 0.07 at twice the noise.

**(b) Power of the full claim** (true reduction 0.03, no gain change, gain advantage one margin; `simulations.power`).
Computed only for a set on which the toy's N passed existence and SEL's comparator is identifiable (confirming review
B4). The dependence-match tolerance used for sizing is a quarter of the assumed reduction (0.0075) or the gain-unit
tolerance if smaller (`metrics.sizing_tolerance`; reviewer's addendum f17f23c): the pilot's observed reduction never
enters sizing, only the confirmatory claim's own tolerance. **H1: not sized**, no dependence to reduce. **Twins
(exploratory only):** at most 0.010 at 16 seeds at toy noise and 0 at twice or three times, because a match within
0.0075 cannot be shown at the twins' noise (paired SD 0.025).

**(c) The sizing rule (fixed now; review M2).** After stage 2, fit a seed-plus-arm model to each per-run metric
(dependence on H1, dependence on the twins, gain) over all eight pilot arms and three seeds, which leaves 14 degrees of
freedom for the residual; the paired SD is the square root of 2 times the residual SD, taken at its one-sided 80% upper
confidence limit (factor 1.22 at 14 degrees of freedom; version 1's three-seed paired rule had 2 degrees of freedom
and a factor of 2.12). Simulate the full claim at a true reduction of 0.03, no gain change and an advantage of one
margin, and choose the smallest $n$ in {5, 8, 12, 16} with a probability of a useful claim of at least 0.8; if none,
the confirmatory stage is not run as designed. The rule reads spreads only; each set is sized with its own spread
(confirming review B3), and a set is sized only if N passed existence on it and SEL's comparator preconditions hold
(B4); otherwise the report says "not sized" and why. The tolerance is `metrics.sizing_tolerance`, which reads the
assumed reduction and the gain-unit slope, never the pilot's observed reduction. In the toy, H1 is not sized (no
dependence); the twins, which can only ever be exploratory, would permit a stage in 0% of simulated pilots at any of
the three noise levels. The assumption of equal residual variance across
arms is checked by reporting each arm's residual SD (in the toy they range from 0.010 to 0.020 on the twins).

---

## 11. GPU pilot (approved with conditions; descriptive)

**Order of work on ICE** (after the confirming review and the freeze tag `research-SI-design-frozen-2026-12-09`):

1. Clone the branch at the tag to `/storage/ice1/2/1/gmat3/research/SI/code`.
2. Build the probe file on CPU with `SI_build_probes.py` (deterministic, floats rounded to 10 decimals). The expected
   SHA-256 and a 6-decimal content digest are committed in the tagged tree (`pace/research/probes_pilot.expected.json`:
   3,870 probes, SHA-256 `c89894e130a45ccac741f1867eccf5e391b13d4f9b720d244bb3ae757cbccfe7`); every job checks the
   file against them and refuses if neither matches. The ICE CPU dry run reproduced the SHA-256 exactly (section 11.1).
3. `bash pace/research/SI_submit.sh` submits four kinds of job, chained by `afterok`, each also checking its own gate
   file: **smoke** (at the tag exactly: tokenization check, SEL and NSEL@1/4 on 500 trajectories, one epoch, scored; time
   limit 1:15), **stage 1** (needs a passing smoke gate from the tag's commit), **stage 2**, three jobs, one per seed
   (needs a passing stage-1 gate). Dependent jobs carry `--kill-on-invalid-dep=yes`: if stage 1 fails or times out,
   the stage-2 jobs are cancelled at once rather than left pending until the deadline.

**Every job**: `--nice=2500`; `--deadline=2026-12-15T12:00:00`; refuses to start without a freeze tag at or below HEAD
and a clean tree, and, for full runs, if HEAD differs from the tag outside `notes/` (`SI_guard.sh`, tested in a
temporary repository); checks the probe file's hash; before every run, checks that the run can finish 30 minutes
before the deadline and that the GPU-hours already used by all `SI-` jobs (from `sacct`) plus three runs' worth (three
stage-2 jobs run at once) stay within 15 (`SI_budget.py`). Every run resumes: a finished run is skipped, training is
skipped when its adapter exists, scoring skips rows already written and repairs a torn last line, and a notes-only
commit after the tag does not block resuming (the commit is recorded, not compared). A run that fails is logged and
the list goes on; only a deadline or budget refusal stops a list. Variables are passed as `VAR=... sbatch
--export=ALL`, never `--export=ALL,VAR=a,b` (a test checks the submitted commands).

**Runs and cost.** Per scored run: about 6 fast-GPU minutes (training as B's, about 2 to 3.5; scoring about 35,500
prefixes, 1.4 times B's) and about 20 to 25 slow-GPU minutes, so 0.1, 0.2 central, and at most about 0.42 GPU-hours.

| Item | Runs | Fast GPUs | Central | All slow |
|---|---|---|---|---|
| Smoke | 2 tiny | 0.1 | 0.2 | 0.3 |
| Stage 1: learning rate (no scoring) | 3 | 0.15 | 0.3 | 0.6 |
| Stage 1: N | 3 | 0.3 | 0.6 | 1.3 |
| Stage 2 core: SEL, DUP, NSEL ×3 | 15 | 1.5 | 3.0 | 6.3 |
| Stage 2 exploratory: SELX, DUPX | 6 | 0.6 | 1.2 | 2.5 |
| **Total** | 29 | **about 2.7** | **about 5.3** | **about 11** |

The core alone is about 4.1 GPU-hours central (about 1.1 of it in stage 1), close to the reviewer's 3.5 for one fewer
NSEL dose. The all-slow case stays under the cap; if measured times are higher, the guard stops new runs, and the
runs dropped are the last in each list: DUPX first, then SELX, then NSEL@1. If stage 1 fails, the
pilot costs about 1.1 GPU-hours.

**Timing.** Freeze by 12 December 18:00 EST; at nice 2500 the queue wait is unknown; smoke, stage 1 and stage 2 take
about 0.3, 1 to 1.5 and 1 to 3.5 hours of run time. Anything not started by the deadline is cancelled by Slurm; runs
that cannot finish before it are not started.

**What the pilot reports** (`SI_analysis.py`, descriptive): every run's metrics for both readouts; arm means; paired
differences against N and against the duplication controls with 90% intervals; the matched doses and comparator
preconditions for SEL (H1, twins) and SELX (twins); the pooled residual SDs; the sizing rule's answer per set (only
for a set that passed existence and identifiability). Runs that did not finish are listed, never imputed. Pilot
contrasts on the set the gate picked are biased toward a reduction (section 8.1).

### 11.1 CPU dry run of the GPU code on ICE (2026-12-09)

A CPU-only Slurm job ran the GPU code end to end on ICE before any GPU job, in a new folder
`/storage/ice1/2/1/gmat3/research/SI/dryrun*_20261209/` (clean checkouts; 63 MB each after the adapters were deleted),
with B's training environment (`envs/train`: torch 2.14.1+cu126, transformers 5.23.0, peft 0.22.0, numpy 2.3.5) and
the cached OLMo-2-0425-1B snapshot (nothing downloaded). Script and logs: `notes/research/si_dryrun_2026-12-09/`.

- **Run 1, job 7655324, at b42bcab** (cancelled after 16 minutes). Tokenization passed. The probe file's SHA-256
  differed from the laptop build (52ad8183 against 400d439e): every probe, history, query, label and oracle value
  agreed, and only coherence log-ratios differed, by at most 4.4e-16. Fixed by rounding floats to 10 decimals before
  hashing, with the expected hash and a 6-decimal content digest committed in the tree (356dd92, a9e3ac5). The tiny
  training run was very slow: bf16 is emulated, single-threaded, on these CPU nodes (AMD EPYC 7513), so a
  `--dtype float32` option was added for CPU dry runs only (a9e3ac5; GPU runs keep bfloat16).
- **Run 2, job 7655526, at 8bcb9f3** (all 15 steps passed, 9.5 minutes):
  - **Tokenization** with the real tokenizer: `Task [A]: find the key.` and `Task [B]: ...` give 8 tokens each and differ
    only at position 2 (`A` against `B`); the replies' first tokens are `You` (one token id) and `Nothing` (another), the
    same for all 18 training and held-out names and both box numbers tried.
  - **Probe file:** 3,870 probes, SHA-256 `c89894e1...`, identical to the committed expectation.
  - **runner, end to end on CPU** (float32): SEL and NSEL@1/4 on 16 trajectories, batch 4, 4 optimizer steps, then
    scoring of 8 probes (64 rows: 4 main-set probes under 11 lines, 2 long and 2 on-policy under 5). All outputs
    present (config, train_meta with the arm plan, train_log, mid and final adapters, val, scores, run_meta, tokcheck,
    DONE); 64 unique rows exactly as expected; both readouts defined on every row; no straddling tokens; median
    first-token mass 0.945 after 4 steps.
  - **Resume:** a finished run is skipped; with DONE removed and the score file cut to 10 rows plus a torn line, the
    rerun skipped training (adapter unchanged) and scored only the missing rows (64 unique rows); a config with a
    different learning rate was refused; a config differing only in the recorded commit resumed (the notes-only-commit
    case).
  - **Smoke gate** on the two tiny runs: pass.
  - **Budget guard:** live `sacct` gave 0.00 GPU-hours used (ok); a saved `sacct` with 14 GPU-hours plus 1.5 for the
    next runs gave STOP.
  - **Freeze guard:** the untagged checkout was refused, and `SI_job.sbatch` itself exited without work ("refused", no
    START line); in a throwaway clone on node-local disk (deleted afterwards; no tag was created anywhere else), a
    local test tag was accepted for smoke and full, a notes-only commit was accepted for full and refused for smoke,
    an uncommitted code change was refused, and a committed code change was refused.

After the dry run, the guard's tag pattern was changed from `research-SI-frozen-*` to `research-SI-design-frozen-*`
to match the freeze tag's name (freeze commit; tested locally, including that an old-pattern tag is not accepted).

Not exercised: the GPU itself (bf16 autocast, memory, speed), the three-job concurrency of the budget guard, and the
real `afterok` chain; the first GPU job is the smoke run, at the tag.

---

## 12. What this design cannot show, and open risks

**Cannot show.** Anything about representations (all measures are behavioural; no claim of disentanglement); anything
directly about ALFWorld or pretrained-origin goal effects; generality beyond one backbone, one text format, LoRA, and
two environment instances that share dynamics; whether realistic, partial labels of settled steps suffice (SEL uses
exact labels); other kinds of legitimate task information; ranking uses near probability zero.

**Open risks for the confirming review.**

1. **Existence on H1.** The toy's natural arm shows almost no dependence on the well-supported reploc family. If the
   language model behaves the same, the confirmatory family (H1) has nothing to reduce, and the dependence that exists
   lives in sparsely supported cells where the comparator cannot work at affordable size. The pilot would show this
   for about 1.1 GPU-hours (stage 1). Giving the lock family real support (for example a task-blind careful explorer
   in a share of the logging episodes) is the obvious redesign, but it would change the training distribution and
   might remove the phenomenon; it is not attempted before the freeze.
2. **Stage 2 proceeds on existence in either set.** A reviewer may prefer H1 only. Allowing the twins keeps the
   pilot informative where the toy says the dependence is, at the cost of running stage 2 when only exploratory
   readings are possible.
3. **The matched comparator's error rate.** With the version 2.1 preconditions the toy's worst case over the whole
   dose grid is 0.047 (0.043 on a scaled, identifiable H1); this rests on the toy's curve shapes and noise.
4. **The template-code check** now gates on the direct code-reading slope (0.94 to 1.03 in the toy, threshold 0.5).
5. **Coherence in template-I twins** (locked twin less likely under the aligned line); reported by template.
6. **Pooling for sizing** assumes equal residual variance across arms; per-arm SDs are reported.
7. **Toy noise is a lower bound;** every simulation is repeated at two and three times it.
8. **Probe histories come from an explorer that differs from the logging policy;** the on-policy set is the
   in-distribution check.
9. **The probe file is rebuilt on the cluster;** a different numpy could change it; its hash is checked against the
   local build before submission and recorded.
10. **Fixed steps with larger pools:** copy arms see natural trajectories slightly less; DUP holds this fixed for SEL.

---

## 13. Responses to the reviews

### 13.1 First review (f051a50)

| Point | What changed | Where |
|---|---|---|
| C1 NSEL mostly selective | Dataset-wide, step-matched draws; settled share 14.8% to 16.9% (toy, five doses), mean step 3.66 as SEL's; "tokens exactly" removed | `arms.plan_arm`; 6.4, 7, 9 |
| C2 biased frontier | Interpolated frontier removed; matched-dependence comparator with a dependence-only rule, an identifiability precondition and an equivalence check; type-I simulation under a non-selective null added | `metrics.match_dose`, `selective_claim`; 6.4, 10(a) |
| M1 margin below noise | Primary legitimate-use measure is the task gain G; margin unchanged in value; noise re-derived (0.19 against 0.74 margins); full loss co-reported against N and DUP; on-policy G reported | `metrics.legitimate_use`; 6.3 |
| M2 sizing rule | Pooled seed-by-arm residuals (14 df, factor 1.22); noise from the toy scaled 1 to 3 times, not from A; minimum useful advantage stated; rule simulated over pilots | `metrics.pooled_paired_sd`, `sizing_rule`; 10(c) |
| M3 readings table | Rewritten; non-rejection never positive; readings for code not learned, competence failure, readout disagreement, increased dependence, comparator preconditions | 8.5 |
| M4 twin support and length | Twins exploratory, H1 is the reploc family; twin base histories capped at 4 (query at most the sixth action); per-cell training counts reported; twin AUC a diagnostic | `items.TWIN_MAX_BASE`; 3.3, 5, 8 |
| M5 template code | Pre-set check on N with a reading; tokenization of the codes checked before the smoke run | `metrics.template_check`, `tokcheck.py`; 7, 8.1 |
| M6 staging and seeds | Stage 1 (N only) gates stage 2; confirmatory seeds disjoint (100 onward); B's grid named as a prior, not waited for | 8.1, 8.4, 11 |
| Minor: readout frozen before smoke | The readout is in the frozen tag; mass failure on N stops the pilot | 7, 8.1 |
| Minor: penalty frontier and weights | Penalty arms dropped from the pilot; version 1's penalty result not carried forward | 7, 9 |
| Minor: ID floor | Existence requires the signed mean too | `metrics.existence_check` |
| Minor: cost and queue | Re-costed from both B figures; nice 2500; GPU-hour guard; deadline | 11 |
| Minor: SELX frontier | SELX exploratory; stated | 7 |
| Minor: 14% same-line redraws | Redraw excludes the episode's line | `world.sample_line_other` |
| Minor: on-policy legitimate use | Reported | 5, 6.3 |
| Minor: tokens contradiction | Removed | 6.4 |
| Overclaiming | Summary and toy lessons rewritten against the corrected control; "any randomization" removed; penalty lesson withdrawn; support paired with counts | 0, 3.3, 9 |

---

### 13.2 Confirming review (6ab032a)

| Point | What changed | Commit |
|---|---|---|
| B1 competence gate on the twins | AUC and KL on non-twin probes; twin AUC reported beside it | 8bcb9f3 |
| B2 template check confounded | Gate on the direct code-reading slope; U/I ratio a diagnostic | 8bcb9f3 |
| B3 sizing with the larger spread | Each set sized with its own spread | 07191e9 |
| B4 sizing without dependence | Sized only after existence and identifiability; otherwise "not sized" with the reason | 07191e9 |
| B5 comparator flat region | Local identifiability (interpolated dose; bracketing gap at least 2 SE and the tolerance); tolerance in gain units; type-I rerun across doses 0.08 to 0.7, worst case 0.047; not provisional | 8bcb9f3, 07191e9 |
| Text (c): winner's curse; twins-only stage 2 | Stated in 8.1 and 11 | this commit |
| Text (d): H1 testable only from about 0.04 | Stated in 8.1 | this commit |
| m1 drop-order text | Text matches the code (DUPX, SELX, then NSEL@1) | a9e3ac5, this commit |
| m2 one failure ends a list | Only deadline or budget refusals stop a list | a9e3ac5 |
| m3 self-referential hash | Expected SHA-256 and content digest committed in the tree | a9e3ac5 |
| m4 smoke limit | 1:15 | a9e3ac5 |
| m5 resume after notes commit | Commit recorded, not compared | a9e3ac5 |
| m6 stage-1 timeout | `--kill-on-invalid-dep=yes` | a9e3ac5 |
| m7 on-policy 0.5 fill | Scored columns only | 8bcb9f3 |
| Precedence in readings | Rows applied in order, first match wins; stated | this commit |
| Dry-run findings | Probe hash rounding (356dd92); float32 option for CPU dry runs (a9e3ac5) | 356dd92, a9e3ac5 |
| Addendum f17f23c: pilot effect size entered sizing | Sizing tolerance is min(0.25 × 0.03, gain-unit tolerance); the pilot-derived tolerance stays in the confirmatory claim; toy figures updated | freeze commit |

## 14. Reproduction

From a clean checkout, with the project's Python and the repository on `PYTHONPATH`:

```
python -m pytest -q tests/research/test_si.py tests/research/test_si_gpu.py
python scripts/research/SI_oracle_demo.py --out notes/research/si_oracle_demo.json --probes runs_mock/si/probes.json
python scripts/research/SI_toy_pilot.py --probes runs_mock/si/probes.json --out notes/research/si_toy_pilot_v21.json
python scripts/research/SI_build_probes.py --out runs_mock/si/probes_pilot.jsonl
DRYRUN=1 R=/tmp/si bash pace/research/SI_submit.sh
```
