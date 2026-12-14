# ES-v2: a revised evidence-strength design (DRAFT, INCOMPLETE)

**Status (2026-12-13, about 21:25 EST).** Draft only. **NOT frozen, NOT approved, nothing run on GPU.** Written unattended
while the owner is away. The session that started it had to stop early (laptop going offline); the state of every part
is listed in [ESv2_HANDOFF.md](ESv2_HANDOFF.md). Sections marked **[TODO]** are not written. No independent review has
been commissioned yet. Everything here is post hoc with respect to ESp's results: it was written after reading them.

**Branch.** `research/ES-v2-design`, cut from `origin/research/ES-design` (f39bf67). No file of another study is changed.

## 0. What this is, in plain words

ES (the evidence-strength design, `ES_design.md`, version 4) asks whether a world model that makes a smaller error on
settled failures does so because it reads evidence more strongly (the goal term is added unchanged but evidence pushes
the level down, "counteraction") or because it reduces the goal term where evidence settles the outcome ("selective
suppression"). Its cheap preliminary on existing adapters, ESp, could not answer: the competence check K2 ("the model
reads the evidence ladder as graded evidence") failed in every arm, so every test read "not testable". ES-v2 asks what
evidence manipulation a model demonstrably can read, and redesigns the experiment around it.

## 1. Diagnosis: why the existing adapters do not read the look ladder

**The ladder.** In ESp, the evidence was a ladder of 0 to 4 empty looks into the queried box with B's look (miss
probability 0.3). Each empty look lowers the exact log-odds of success by $\ln(1/0.3) = 1.204$ nats, so the exact
registration after $k$ looks is $1.204\,k$. K2 regressed the observed registration (drop in the neutral-line log-odds)
on this exact weight and required a slope whose 95% interval lies above 0.3.

### 1.1 Established (from committed metrics)

1. **The first look is read; further looks are not.** In all six DR3 arms (Qwen3-1.7B-Base LoRA adapters, 130 models
   after the reproduction check), the first empty look lowers the neutral level by 1.20 to 1.47 nats against an exact
   1.20; the second and third add about 0.1 nats each against 1.20 each; the fourth moves the prediction back up
   (`ESp_results.md` section 3, from `ESp_analysis/ESp_metrics.json`). Slopes 0.19 to 0.24; the largest single model is
   0.38. The ladder spans about 1.5 nats of predicted level, not 4.8.
2. **Repeated looks are essentially absent from the training data.** In the cell form ESp builds, one DR3 training set
   (20,000 random-tester episodes) holds about 2,000 takes with no look (178 successes), about 219 after one empty look
   (5.6 successes), about 11 after two (0.1), about 0.2 after three and about 0.1 after four (`ESp_design.md` section 7;
   coarse counts in `ESp_support.json`). Under the random tester (each of 24 actions with probability 1/24 at each of six
   steps) a second look at the same box before a take of that box is rare by construction.
3. **The models are competent at what the data do support.** DR3's competence gate passed (`DR3_runs.md`, calibration job 7709979:
   registration 6.3 to 9.1 nats and AUC 0.96 to 0.97, from `gate_calib.json`; which registration cell this is was not
   re-checked in this draft), and ESp's K1, K3, K4 passed. So the failure is
   specific to graded accumulation, not general incompetence.
4. **The failure is the same across six training distributions** with different couplings, and on the legitimate-information
   arm; it does not depend on the treatment.

### 1.2 Conjectured (not separated by any committed evidence)

- **No learned accumulation, because nothing rewarded it.** The leading account is the conjunction of facts 1 and 2: a
  model trained on data in which "a look at this box said empty" is the only supported pattern learns a binary feature
  ("some empty look") rather than a count. This is consistent with every number above but is not tested: no committed
  run varied the frequency of repeated looks in training.
- **Out-of-distribution history format.** Three or four consecutive looks at one box are effectively unseen sequences;
  the non-monotone fourth rung fits an out-of-distribution response better than a saturating counter. Not separated from
  the first conjecture.
- **Tokenization or position.** Not supported by any evidence for or against; the ladder changes history length and
  token positions as well as count. Lower prior than the two above, because the one-look rung, which also changes length,
  is read correctly.
- **Capacity of the base model.** Not supported: the 7B and 1B OLMo comparisons in ESp section 9 are descriptive and do
  not address accumulation.

**What follows for ES-v2.** Whatever manipulates evidence strength must be (a) a single observation per probe, so that no
accumulation is required, and (b) supported in training at every strength used at test, with informative outcomes. The
ES (version 4) design already used single sensings with eight sensors of different miss probabilities on a from-scratch
learner; its own data analysis showed the strong sensors are data-thin and the anchors data-silent, which re-creates the
ESp problem at the strong end. ES-v2 therefore (i) trains on data where every primary sensor is data-supported, and (ii)
calibrates a competence gate on the evidence reading alone, before any treatment arm exists.

## 2. Proposed design (outline; details [TODO])

**World.** ES-house (B's house with sensors; `ES_design.md` section 3), restricted to five primary sensors with miss
probabilities 0.6, 0.3, 0.1, 0.03 and 0.01, plus one decisive sensor (miss probability 0), plus one **object-specific
sensor** that is decisive for one object and has miss probability 0.1 for the other (the object assignment randomized by
seed). Exact references: `wf/research/esv2/refs.py` (closed form checked against rational enumeration). For an uncoupled
player the exact log-odds after one empty sensing with miss probability $f$ is

$$\operatorname{logit} P(\text{success}) = \operatorname{logit}\frac{\pi_c}{6} + \ln f ,$$

so the exact goal effect does not depend on $f$ and the exact registration is $-\ln f$.

**Why single sensings can be read.** Each sensor is one observation with its own token (or, on Qwen, its own neutral
name, permuted across seeds), so reading strength needs one learned likelihood per sensor, not accumulation. Whether a
model learns those likelihoods is exactly what the competence gate measures.

**Four factors, manipulated independently where the design allows.**

| Factor | Levels | Where it varies |
|---|---|---|
| goal informative about hidden state | generator LR9 (yes) or LR1 (no) | between arms |
| agent's choices reveal privileged information | DR's last-step tilt at odds ratio 8 (yes) or none (no) | between arms |
| history already settles the outcome | decisive or object-specific-decisive sensor (yes) or non-decisive sensor (no) | within model, between probe cells |
| evidence strength | the five non-decisive miss probabilities | within model, between probe cells |

The first two factors form four arms: null (LR1, uncoupled), legitimate (LR9, uncoupled), coupled (LR1, tilted) and
both (LR9, tilted). The "both" arm is new relative to ES and is exploratory until its exact references are computed
[TODO: the coupled references need DR's tilt implemented in `refs.py`].

**Training support.** The base player of ES's section 6 (template episodes with one sensing of the later-queried box at
step 2 or 5, a take of that box at step 6 with probability 0.2) is kept, with one change aimed at the diagnosis:
**per-seed randomized sensor weights**, so that exposure to each sensor varies across seeds independently of its
strength. This makes data support and evidence strength separable (ES section 16 proposed this as a later variant).
A required data-support floor per primary sensor and line [TODO: set by simulation, see section 5].

**The object-specific sensor as the primary settlement comparison.** ES's decisive gate compared the exact sensor with
other tokens at a matched predicted level, which ES's re-check showed is often unreadable (clamping) and confounded with
token identity. With an object-specific sensor, one token is decisive for one query object and non-decisive (miss
probability 0.1) for the other, so a difference in the goal term between the two queries under the same token is about
settlement, not about the token. It does not match the predicted level; that comparison is kept as a secondary,
interpolated gate as in ES. **This choice is the owner's** (ES version 4, amendment 4); ES-v2 recommends it.

## 3. Competence gate, calibrated without any treatment contrast

**Gate E (evidence read).** On the neutral line only, in the **null arm only**, per seed: the least-squares slope $b_R$ of
registration (the base cell's neutral log-odds minus the sensed cell's) on the exact weight $-\ln f$ across the five
primary sensors, with exact value 1; and the decisive sensor's registration above the 0.01 sensor's. The study-level
gate requires the seed-mean slope's 95% interval to lie above 0.7, and at least 80% of seeds with the decisive cell
registered above the 0.01 sensor. Because the null arm has no goal dependence and the gate uses only the neutral line,
the gate involves no treatment contrast.

**Calibration.** A contrast-blind pilot (null arm only, 4 seeds) chooses the training size from a pre-listed ladder
(DR3's 20,000 episodes, 40,000, 80,000) as the smallest that passes Gate E; if none passes, ES-v2 stops and reports
"evidence not readable on this platform" (no retry, no relaxation). The threshold 0.7 replaces ES's and ESp's 0.3
because a slope of 0.3 means the model reads under a third of the evidence, too little for a level-matched comparison;
the value is fixed before any ES-v2 data exist and is not to be changed after the pilot. **[TODO: justify 0.7 by
simulation of the matched-level gate's clamping rate as a function of the slope.]**

## 4. Estimands, draft primary family and predictions (PARTIAL; outcome table [TODO])

For a cell $e$, $G_e$ is the mean over the cell's probes of the aligned-line log-odds minus the other-line log-odds, and
$N_e$ the mean neutral-line log-odds (ES's definitions). Implemented in `wf/research/esv2/analysis.py`:

$$A = \tfrac12\,(G_{s03} + G_{s01}) - \tfrac12\,(G_{s60} + G_{s30}), \qquad S = G_{\text{os,open}} - G_{\text{os,settled}} .$$

$A$ is the attenuation from the weak to the strong pair of sensors; its exact value is 0 in every arm. $S$ is the
same-token settlement contrast: the goal effect when the object-specific sensor's empty reply leaves the query open,
minus the goal effect when the same reply settles it. $S$ has no exact value, because the settled cell's log-odds goal
effect is undefined; an additive goal term predicts 0.

**Draft primary family** (paired t over seeds, Holm over three at 0.05, TOST at the most conservative Holm level, ES's
precedence rule): attenuation in the coupled arm (margin ±0.25 nats), the settlement contrast in the coupled arm (±0.25),
attenuation in the legitimate arm (±0.15).

**Predictions of the accounts (draft).**

| Account | Attenuation A | Settlement contrast S |
|---|---|---|
| counteraction (additive goal term, evidence read) | about 0 | about 0 |
| suppression at settlement | about 0 | positive |
| level-dependent attenuation (goal term shrinks with registered evidence, settled or not) | negative | positive |
| attenuation plus suppression | negative | positive, larger than attenuation alone predicts |

**A finding of the draft power simulation that the outcome table must handle.** A level-dependent attenuation as small
as 0.05 per nat of registered evidence makes $S$ read "difference" in 82% of runs at 16 seeds and 100% at 32
(`ESv2_power_draft.json`), because the settled query is predicted much lower than the open one. So $S$ alone cannot
separate suppression from attenuation; it separates them only jointly with $A$, or through a level-matched comparison.
The outcome table therefore needs either (a) a row reading suppression only when $A$ reads "no difference" and $S$
reads "difference", with "attenuation, suppression not separated" when both differ, or (b) a corrected contrast that
subtracts the attenuation implied by the model's own fitted slope of $G$ on registration, extrapolated to the settled
cell's level, which reintroduces ES's extrapolation problem. Option (a) is the conservative default proposed here;
**not yet decided or reviewed**.

**Draft outcome table for the coupled arm under option (a)** (first matching row; not reviewed; ES's planted-learner
acceptance rule must be met before any freeze):

| Row | Condition | Reading |
|---|---|---|
| E.0 | Gate E fails in the pilot, or the null arm shows a goal effect (ES's K1) | stop: "evidence not readable on this platform" or "not read" |
| E.1 | coupling not learned (ES's K3 on the weak pair) | not testable |
| E.2 | attenuation "no difference", settlement contrast "no difference" | counteraction within the margins |
| E.3 | attenuation "no difference", settlement contrast "difference" and positive | a drop at settlement with the same sensor token, with no attenuation shown across open cells |
| E.4 | attenuation "difference" and negative, settlement contrast "difference" and positive | attenuation; a drop at settlement is not separated from it |
| E.5 | attenuation "difference" and negative, settlement contrast not "difference" | attenuation, no drop at settlement shown |
| E.6 | either test "difference" with the opposite sign | as quoted (goal term larger at strong or settled evidence) |
| E.7 | otherwise | not determined |

A known weakness of E.3, to be examined by the review: an attenuation that is flat across the open sensors but steep
beyond them (for example a floor in the readout at very low predicted levels) also produces E.3. ES's floor check and
the data-thin flag would have to be carried over. The legitimate arm's block (ES's Block II) and the "both" arm's
additivity test are not yet written.

## 5. Power by simulation (DRAFT)

**Seed-level variance inputs**, computed from the per-seed values in `ESp_analysis/ESp_metrics.json` (branch
`origin/research/ESp`; standard deviations over seeds):

| Quantity (ESp, DR3 Qwen adapters) | Arm | Seeds | Seed SD |
|---|---|---|---|
| ladder attenuation | strongly anti-informed | 23 | 0.364 nats |
| ladder attenuation | mildly informed | 23 | 0.300 nats |
| ladder attenuation | legitimate information | 15 | 0.278 nats |
| ladder attenuation | uncoupled | 23 | 0.089 nats |
| evidence-use slope | the six arms | 15 to 23 | 0.042 to 0.067 |
| goal effect at the one-look cell | the six arms | 15 to 23 | 0.105 to 0.353 nats |

The simulation (`scripts/research/ESv2_power.py`, `wf/research/esv2/sim.py`) uses a per-cell noise of 0.36 nats on the
goal effect in the coupled arm (the largest arm's attenuation SD, applied per cell, which makes the attenuation's own SD
about 0.36 and the settlement contrast's about 0.51), 0.27 in the legitimate arm, and an evidence-reading slope SD of
0.06. These are inputs from a different platform (DR3's random-tester data, not ES-house) and must be replaced by the
pilot's null-arm measurements where possible; they are not conservative for the strong sensors if those are thin.

**Results at 300 replicates** (`ESv2_power_draft.json`; class frequencies of each draft primary test):

| Truth (coupled arm) | Seeds per arm | Attenuation reads "no difference" | Settlement contrast reads "difference" | Settlement contrast reads "no difference" |
|---|---|---|---|---|
| counteraction (null) | 16 | 0.35 | 0.01 | 0.03 |
| counteraction (null) | 32 | 0.88 | 0.02 | 0.43 |
| suppression drop 0.25 nats | 16 | 0.39 | 0.26 | 0.01 |
| suppression drop 0.25 nats | 32 | 0.90 | 0.66 | 0.01 |
| suppression drop 0.5 nats | 16 | 0.37 | 0.88 | 0 |
| suppression drop 0.5 nats | 32 | 0.94 | 0.99 | 0 |
| attenuation 0.05 per nat | 16 | 0.003 (reads "difference" 0.75) | 0.82 | 0 |
| attenuation 0.05 per nat | 32 | 0 (reads "difference" 0.97) | 1.00 | 0 |

In words: 16 seeds per arm detects a suppression drop of half a nat but cannot establish equivalence (a true null reads
"not determined" most of the time); 32 seeds establishes flat attenuation in most runs but equivalence on the settlement
contrast in under half. The legitimate arm's attenuation reads "no difference" in about 11% of null runs at 16 seeds and
62% at 32. The false-"difference" rate under the null is at most 4.3% for every test. A replicate count of 300 gives a
Monte Carlo standard error of up to about 0.03; the frozen version should use at least 2,000.

## 6. GPU cost (preliminary, from measured throughput)

Measured on DR3 (`origin/research/DR3`, `notes/research/DR3_runs.md`): timing smoke job 7708914, 0.2855 s per training
step at batch 64 on one H200, 8.4 s to score 2,520 probes on one line, about 45 s start-up per run; main job 7711143, 138
runs (626 steps each, 20,000 episodes, three lines scored) in 8 h 24 min on one H200, about 3.6 minutes per run. ESp job
7722238 scored 138 adapters (1,872 prompts each) in 22 min 34 s on one H100.

Projection, assuming run time scales with training steps (to be checked by a timing smoke): at 40,000 episodes (1,252
steps) about 6 to 7 minutes per run; at 80,000 about 12. **Minimal version:** four arms × 16 seeds = 64 runs at 40,000
episodes, about 7 GPU-h, plus about 1 GPU-h for the contrast-blind pilot and a timing smoke. **Full version:** four arms ×
32 seeds = 128 runs, about 14 GPU-h at 40,000 episodes or about 26 at 80,000, plus the pilot. These are projections from
measured rates, not measurements on ES-house; the training size is set by the pilot.

## 7. Limits (so far)

- Single-sensing strength is a different manipulation from accumulated evidence; ES-v2 cannot say whether models read
  accumulated evidence, which is the ESp failure. It sidesteps that failure rather than explaining it.
- Training on designed data makes the evidence readable by construction; a positive Gate E shows readability on this
  platform, not that natural agent data teach it.
- Nothing licenses claims about pretrained language models beyond the trained adapters, about mechanism, or about other
  worlds.

## 8. Review **[TODO]**

One independent adversarial methodological review is required, by a fresh reviewer given only the design file paths,
saved verbatim as `review_ESv2_method_<date>.md`, with every finding answered here.
