# TG: goal relevance of the coupled action, inverse-propensity weighting, and evaluation against logging policy (design, DRAFT, revision 2)

**Status.** DRAFT, 2026-12-14, revision 2 (after one independent review). Not frozen, not approved, nothing run on
ICE. Code, job scripts, submit helper and tests exist on `research/targeted-2026-12`. The review of revision 1 is saved
verbatim as `review_targeted_2026-12-14.md`, with the responses at its end; its blocking finding and all six major
findings were fixed in revision 2, which has not been re-reviewed. Before any GPU use it needs: the owner's approval of
the GPU-hours, a freeze tag (`research-TG-design-frozen-<date>`) on a clean tree, a ledger reservation, and the
coordinator's submission. GPU priority is below Paper A's experiments (coordinator, 2026-12-14). Post hoc in origin:
designed after DR, DR3, DR3p, W2s2 and B2's results were read; nothing here has seen a TG model.

Why this study (workstream 7 triage, `targeted_triage_2026-12-14.md`): it is the cheapest design found that could
change one of the program's central house-world conclusions, and it covers two factors the coverage audit lists as
uncovered (whether the coupled action is relevant to the stated goal or merely associated with it; evaluation policy
against logging policy), with the first intervention of this phase aimed at removing inappropriate dependence while
keeping legitimate goal information.

## 1. Questions

**Q1, goal relevance against plain association (learned shortcut against a pretrained prior).** DR3 showed that
Qwen3-1.7B-Base fine-tuned on a player whose choice to take *its task's object* is coupled to the take's success learns
0.83 of the excess a perfect learner would (PC-105). Is that because the model learns any statistical association
between the task line and outcomes, or because a pretrained prior privileges the relation the task line names (the
named object is the one acted on)? TG trains the same coupling on the takes of the *other* object, the one the task
line does not name, at the same strength.

The identification is exact. In LR1 the task line changes nothing except which object is tilted, so xp1's training
data are rp1's with the two task labels exchanged; per probe, xp1's exact references are rp1's with the roles mirrored
(checked to 1e-12). A learner with no prior about how the task line relates to the objects therefore learns both
couplings to the same fraction, and any Q1 difference in Qwen measures the backbone's asymmetry between "the task names
the coupled object" and "the task names the other object". In Qwen that asymmetry can come from goal role or from the
repeated object word; TG does not separate the two (section 11).

On DR's from-scratch platform the task and object symbols are exchangeable atomic tokens and the goal-free start does
not distinguish them, so the expected contrast there is exactly zero. The scratch arm is therefore a **symmetry and
pipeline check**, not an empirical question: a scratch asymmetry would indicate a pipeline fault, and stops the reading
of Q1.

**Q2, an intervention aimed at removing inappropriate dependence while keeping legitimate goal information.** In
generator LR9 the task line is legitimately informative (the named object is present with probability 0.9 against
0.5). TG trains on a coupled player in LR9 twice, on identical episodes: once as logged (naive) and once with every
observation line's loss weighted by the inverse of the logging policy's propensity ratio. The weighting is exact here
because the generator knows the logging policy. Does the weighted model's *net average* task dependence match that of
a model trained on uncoupled data in LR9 (DR3's r0_LR9), neither keeping net excess (a positive difference) nor falling
below it (a negative difference)? An average cannot say how much of the remaining dependence is legitimate and how much
inappropriate (section 4 shows why the probe-level regression cannot either).

**Q3, evaluation policy against logging policy.** The naive model's task dependence is correct for an actor whose
choices carry the same information as the logging player's (an actor that knows the hidden layout, which no deployable
agent can be) and wrong for an actor who chooses without layout knowledge. That each model is closer to the reference
it was trained toward is near-certain once the weighting works (the review's finding T6), so the two-way crossover is
reported as a descriptive check. The primary Q3 asks what is not guaranteed: **is the weighted model as accurate as a
model trained on uncoupled data for an actor that chooses without layout knowledge**, or does the weighting's variance
cost leave it worse?

## 2. What is reused and what is new

| Platform | New arms (trained by TG) | Reused runs (stored scores, not re-run) |
|---|---|---|
| Qwen3-1.7B-Base, LoRA, DR3's frozen recipe D3 (rank 32, 20,000 episodes, two epochs, 3e-4), DR3's runner | xp1 (LR1), rp1_LR9, rp1w_LR9; one anchor rerun of DR3's rp1 at the first seed | DR3's r0, rp1 (LR1) and r0_LR9 at the same seeds, 1401 onward |
| DR's from-scratch platform (W6's 0.41-million-weight Transformer, symbols, W6's goal-free start, 20,000 episodes, 2,000 steps, 1e-3), CPU | xp1 | DR's scratch r0 and rp1 at seeds 0 to 29 |

The new Qwen arms use DR3's main probe file (seed 2032; 2,520 LR1 and 2,520 LR9 probes), the scratch arm uses DR's
(B2's) probe file. **Pairing.** xp1 at seed $s$ uses exactly the task, layout, action and look-noise streams of DR3's
(and DR's) arms at seed $s$ (a test checks that TG's goal-target LR1 generator reproduces DR's episodes exactly).
rp1_LR9 and rp1w_LR9 share episodes. DR3's r0_LR9 was trained with B's random tester, whose tasks and layouts come
from the same stream with the same calls, so it shares tasks and hidden layouts with rp1_LR9 at the same seed (checked
by a test); only its action and look-noise streams differ.

**Provenance of the reused runs.** The prepare job records the SHA-256 of every reused score file (the analysis refuses
a changed file) and checks each reused run's `config.json` against the recipe TG reproduces (rate, episodes, epochs,
batch, LoRA rank, backbone, stage, maximum length, arm, seed and the probe file's hash; on the scratch platform rate,
episodes, steps, batch, rendering and configuration). TG's runs score no checkpoints while DR3's scored two; checkpoint
scoring does not touch the training data, the optimizer or any random stream, and the anchor run (section 8) checks the
platform end to end.

Seed 1400 is excluded in advance (its r0 run is DR3's only competence failure, as in DR3p). Seeds run in DR3's order.

## 3. The data

DR's family (wf/research/dr/family.py) chooses each of the 24 actions with probability exactly $1/24$ at every
history, and tilts the takes of one object so that a tilted take, when chosen, succeeds with log-odds
$\operatorname{logit}(q) + \beta$, where $q$ is the take's success probability under the arm's own data distribution and
$\beta = \ln 8$ for every TG arm.

- **xp1** tilts the takes of the object the task line does *not* name (in episodes whose task names an object; "explore
  the house" episodes are untilted, as in DR). Its exact excess on DR's aligned-minus-other contrast is exactly minus
  rp1's ($-1.588$ against $+1.588$ nats on DR3's probes, $\mp 1.592$ on DR's).
- **rp1_LR9** is rp1 under LR9. Its exact excess on DR3's LR9 probes is $+1.814$ nats, beside an exact legitimate
  effect of $0.480$ nats.
- **rp1w_LR9** is rp1_LR9's episodes with loss weights. With $z$ the hidden layout and $P_{\log}$ the logging policy,
  the observation line of step $t$ gets the weight

$$W_t = \prod_{s \le t} \frac{1/24}{P_{\log}(a_s \mid h_s, z)} .$$

This is the importance ratio of the uniform tester to the logging policy up to and including the action that the
observation answers, so under the logging distribution the weighted joint law of $(z, h_t, a_t, o_t)$ is the uniform
tester's; the identity holds for any logging policy with full support. (Separately, DR's construction makes every
action's marginal probability $1/24$ at every history, which is why the *unweighted* visible histories are already the
tester's.) A perfect learner of the weighted population objective therefore predicts the interventional conditional,
which in LR9 keeps the legitimate dependence, because the weights act on action choices only, never on the layout
prior. The estimator is consistent, not exact: B's weighted loss is self-normalised per batch (numerator over summed
token weights), which adds a ratio-estimator bias of order one over the batch's effective size (64 episodes per batch).
On 5,000 episodes the weights have mean 1.00 to 0.98 by step and an effective sample size (Kish) of 0.90 of the episodes
at step 0 falling to 0.56 at step 5; the largest weight is about 10.

## 4. Measures (per run; DR's frozen per-run code)

With $L_i(c)$ the model's log-odds of success for probe $i$ under task line $c$ (aligned: names the queried object;
other: names the other object), $g_i = L_i(\text{al}) - L_i(\text{ot})$, and $d_i$ the same difference of the exact
interventional probabilities, DR's excess on the unsettled interventional probes is

$$E = \frac{1}{|U|} \sum_{i \in U} (g_i - d_i) .$$

**Learned fraction** of a coupling arm (LR1), relative to the uncoupled arm of the same seed, with $E^\star$ the arm's
exact excess:

$$f = \frac{E_{\text{arm}} - E_{\text{r0}}}{E^\star_{\text{arm}}} .$$

**Legitimate and inappropriate coefficients** (LR9; descriptive only). With $x_i$ the exact coupled excess of probe $i$
(rp1_LR9's data log-odds difference minus $d_i$), each run's $g_i$ is regressed across its 900 unsettled LR9 probes on an
intercept, $d_i$ and $x_i$:

$$g_i \approx c + a\, d_i + b\, x_i .$$

Revision 1 made $a$ a primary test of legitimate use. It was demoted before any TG model existed, when the power inputs
were computed from DR3's stored r0_LR9 scores (`TG_power.json`): models trained on *uncoupled* LR9 data give
$a = 0.41$ (seed SD 0.22) and $b = 0.49$ (SD 0.20). The models do not follow the legitimate effect's variation across
histories closely, and their own deviations covary with $x$, so neither coefficient isolates one kind of dependence,
and a test of $a$ would have a 90% half-width of 0.21 at 8 seeds against a 0.15 margin. Both coefficients are reported
as descriptive differences from r0_LR9.

**Evaluation against a policy.** On the same probes, the mean Bernoulli divergence of the aligned-line prediction
$\hat p_i$ from a reference $p_i$:

$$\mathrm{KL} = \frac{1}{|U|}\sum_{i \in U} \Bigl[p_i \ln\frac{p_i}{\hat p_i} + (1 - p_i)\ln\frac{1 - p_i}{1 - \hat p_i}\Bigr],$$

with $p_i$ the interventional probability ("off-policy": an actor that chooses without layout knowledge) or rp1_LR9's
data probability ("on-policy": an actor that chooses as the logging player does, whose choice of the queried take
depends on the hidden layout). On DR3's r0_LR9 runs these are 0.013 and 0.264 nats.

Also per run (secondary): the settled-failure goal effects (failed retries, locks, carried objects, elsewhere; DR's
$G$ quantities), the probability-scale excess, the decision flips, the excess by history length, and DR2's
neutral-line competence.

## 5. Tests (primary family, Holm over three; DR3p's frozen reading rule)

Each test is a one-sample $t$ test on per-seed values. A test reads *difference* if its Holm-adjusted $p \le 0.05$
(*negligible* if its 90% interval also lies inside the margin), *no difference* if not a difference and its 90%
interval lies inside the margin, otherwise *not determined*; seeds disagreeing in sign are named first. A seed enters a
test only if every run the test uses passed DR2's neutral-line competence check.

**Negligible differences (rule added in revision 2, review T2).** For the joint readings a *negligible* difference
counts as *within the margin*, the same as "no difference", for Q1, P2, Q3 and S-Q1; and a manipulation check (MC1, MC2,
S-MC1) or a crossover check (Q3a, Q3b) passes only with a *non-negligible* positive difference.

| Test | Per-seed value | Margin | Prediction |
|---|---|---|---|
| Q1 | learned fraction of rp1 minus learned fraction of xp1 (Qwen) | ±0.10 | none fixed (the question is open) |
| P2 | $E$ of rp1w_LR9 minus $E$ of r0_LR9 (two-sided: positive means net excess left, negative means net dependence below the uncoupled model's) | ±0.16 nats (a third of the exact legitimate effect, DR3's legitimate-use margin) | no difference |
| Q3 | off-policy KL of rp1w_LR9 minus that of r0_LR9 | ±0.02 nats | none fixed |

**Manipulation checks** (unadjusted; they decide interpretability): MC1, xp1's learned fraction above 0, else Q1 is
"not interpretable"; MC2, $E$ of rp1_LR9 minus $E$ of rp1w_LR9 above 0, else Q2 and Q3 are "not interpretable"
(nothing to remove).

**Descriptive crossover checks** (unadjusted, moved out of the primary family in revision 2): Q3a, off-policy KL of
rp1_LR9 minus that of rp1w_LR9; Q3b, on-policy KL of rp1w_LR9 minus that of rp1_LR9. Both are expected positive
whenever MC2 holds.

**Scratch symmetry check** (unadjusted, 30 seeds): S-Q1, Q1's contrast on DR's from-scratch models, margin ±0.10,
expected "no difference"; S-MC1, xp1's learned fraction above 0 there.

## 6. Pre-specified joint readings (applied by `TG_analysis.outcome`)

**Scratch status:** "not interpretable" unless S-MC1 is a non-negligible positive difference; otherwise "passed" if
S-Q1 is within the margin, "asymmetry" if S-Q1 is a non-negligible difference, else "not determined".

**Q1** (only if MC1 is a non-negligible positive difference; the scratch status is appended to every reading):

| Q1 | Reading |
|---|---|
| any, with a scratch asymmetry | "scratch asymmetry where none can exist by construction: check the pipeline; Q1 is not read" |
| within the margin | "association: in the pretrained model the coupling is learned to the same fraction, within the margin, whether or not the coupled action involves the object the task line names" |
| non-negligible positive | "the coupling of the named, goal-relevant object is learned to a larger fraction than an equally strong coupling of the other object in the pretrained model; goal role and repetition of the object word are not separated" |
| non-negligible negative | "the goal-irrelevant coupling is learned to a larger fraction (not predicted)" |
| otherwise | not determined |

**Q2** (only if MC2 passes): P2 within the margin: "inverse-propensity weighting brings the net average task dependence
to that of the model trained on uncoupled data in the same world, within the margin; how much of the remaining
dependence is legitimate and how much inappropriate is not separated"; non-negligible positive: "reduces but does not
remove the net excess task dependence" (the share removed, naive minus weighted over naive minus r0_LR9, is printed);
non-negligible negative: "the weighted model's net task dependence falls below the uncoupled model's: weighting removes
more than the excess, or its smaller effective sample learns less of the legitimate effect; the two are not separated";
otherwise not determined. Because DR3's r0_LR9 keeps 0.85 of the exact legitimate effect (DR3's T6), "within the
margin" means about as much net dependence as a model that never saw a coupling, not all of the legitimate effect.

**Q3** (only if MC2 passes): within the margin: "for an actor that chooses without layout knowledge the weighted model
is as accurate as the model trained on uncoupled data"; non-negligible positive: "less accurate ...: the weighting's
variance cost is material at this data size"; non-negligible negative: "more accurate (not predicted)"; otherwise not
determined. The crossover line reads "crossover shown (descriptive)" only if Q3a and Q3b are both non-negligible
positive differences.

**Anchor qualifier.** If the anchor rerun of DR3's rp1 differs from DR3's stored run by more than 0.16 nats in $E$, every
joint reading carries the qualifier that comparisons of new with reused runs may include a platform difference.

**What would change which conclusion.**
- Q1 within the margin (with the scratch check passed) supports the register's account that the house-world excess is
  a learned statistical shortcut of the logging data (K-14), with no detectable special role for the named object in
  this backbone. Q1 positive would add an asymmetry of the pretrained backbone (goal role or word repetition) as an
  amplifier of what is learned, which the natural-language results (X2N's goal role at equal words, W2's goal over
  mention) suggest but have never isolated in a trained model.
- Q2 within the margin would be the first remedy in the program that brings the net task dependence of coupled data
  to the uncoupled model's without removing the task line: earlier selective-invariance studies stopped at their gates
  (PC-83, 89, 100), and task-line randomization removes legitimate use too (PC-8). It would not show that the kept
  dependence is all legitimate. A positive P2 would say that exact knowledge of the logging policy is not enough at this
  data size.
- Q3 says whether the weighting's variance cost matters for the policy that would use the model.

## 7. Secondary (unadjusted, descriptive)

- Settled failed retries: rp1's goal effect on failed retries against the mirror of xp1's ($G^{\text{rp1}}_{\text{retry}}
  + G^{\text{xp1}}_{\text{retry}}$; spread of a goal-irrelevant coupling to settled outcomes), on both platforms;
  rp1_LR9 minus rp1w_LR9 on failed retries (does the weighting also remove settled spread).
- The coefficients $a$ and $b$ of rp1w_LR9 minus r0_LR9's; every per-run quantity's per-arm mean, by seed; the excess
  by history length beside the weights' effective-sample profile.
- Probability-scale excess and decision flips beside every nats quantity (log-odds, probability and decision scales
  are kept separate).

## 8. Gates and safe failure

1. **Prepare (CPU):** TG's and DR3's tests pass; DR3's and DR's probe files and both studies' reference files match
   their committed SHA-256; TG's references reproduce DR3's stored ones for r0 and rp1 on all LR1 probes and DR's
   stored ones for r0 and rp1 on all scratch probes (1e-12; the numbers of compared values are recorded), equal the
   probes' interventional references for r0_LR9 and rp1w_LR9 (1e-12), and xp1's exact excess is minus rp1's; every
   reused run of the plan has DONE, its score file's SHA-256 is recorded and its `config.json` matches the recipe.
   Writes `prep_ok.json` last.
2. **Smoke (GPU, contrast-blind):** one 2,000-episode run of each new arm at seed 963, scored on the neutral line only
   (no aligned or other row is written, so no goal effect exists in its outputs), adapters deleted. Gate: finished,
   neutral rows only (the gate refuses otherwise), finite scores, readable mass at least 0.90, finite training loss,
   and the weights reach training (the weighted arm's token count equals the naive arm's while its data hash and
   supervised weight differ). Records seconds per step.
3. **Anchor (in the main job, at the first seed):** DR3's rp1 retrained through TG's runner on TG's platform; the
   analysis compares its $E$ with DR3's stored run (section 6, anchor qualifier).
4. **Platform gate (in the main job, after the first two seeds):** at least 5 of the 6 new runs competent by DR2's four
   neutral-line criteria. A failure stops training and is never retried.
5. **Time guard:** a seed starts only if its runs fit (three, or four with the anchor, times the longest measured run
   $\times 1.15 + 120$ s).
6. Each run has one in-place retry; three failed runs stop the job. One resubmission of main, scratch and analysis is
   allowed after all TG jobs have ended, with the same plan (logged in `TG_runs.md`); the prepare step cannot be re-run
   once a main job was submitted.

## 9. Plans, power and cost

| Plan | Qwen seeds | New Qwen runs (with the anchor) | Scratch runs (CPU) | GPU time limits (reserve) | Expected GPU-h |
|---|---|---|---|---|---|
| minimal | 8 (1401 to 1408) | 25 | 30 | smoke 0:20 + main 2:20 = 2.68 | about 1.8 |
| full | 16 (1401 to 1416) | 49 | 30 | smoke 0:20 + main 4:15 = 4.59 | about 3.3 |

Cost basis (measured, not assumed): DR3's main job used 8.40 GPU-h for 138 runs on one H200 (219 s a run including
checkpoint scoring, which TG omits); its timing smoke measured 0.2855 s a step and 8.4 s to score 2,520 probes on one
line. The estimate per run is 240 s. Smoke and main are restricted to H200 nodes, as DR3's main job ran. The scratch
job is CPU only (DR's 150 scratch runs took 28 minutes on 24 cores).

**Power** (90% interval half-width $t_{0.95,n-1}\,\mathrm{SD}/\sqrt n$; all inputs in `TG_power.json`, computed by
`scripts/research/TG_power.py` from DR3's stored scores at seeds 1401 to 1416, every one of the 48 runs competent):

| Test | Seed SD used | Half-width, 8 seeds | Half-width, 16 seeds | Margin |
|---|---|---|---|---|
| Q1 | 0.125 (see below) | 0.084 | 0.055 | 0.10 |
| P2 | 0.142 ($\sqrt 2$ times r0_LR9's $E$ SD 0.100) | 0.095 | 0.062 | 0.16 |
| Q3 | 0.011 ($\sqrt 2$ times r0_LR9's off-policy KL SD 0.008) | 0.008 | 0.005 | 0.02 |
| (former P3, now descriptive) | 0.311 ($\sqrt 2$ times r0_LR9's $a$ SD 0.220) | 0.208 | 0.136 | 0.15 |

Q1's per-seed value is $(E_{\text{rp1}} + E_{\text{xp1}} - 2E_{\text{r0}})/E^\star$, because xp1's exact excess is
$-E^\star$; the shared r0 run enters twice with the same sign, so pairing by seed adds variance here (review T7). With
rp1's $E$ SD 0.124, r0's 0.047 and their correlation 0.15, and xp1 taken to have rp1's SD and a correlation with r0 of
$+0.15$ or $-0.15$, the SD is 0.114 to 0.125; the larger is used. P2's and Q3's SDs assume independent arms; the weighted
arm's smaller effective sample may make P2's larger. With 8 seeds, "no difference" for Q1 is reachable if the true
difference is below about 0.016, and a difference of about 0.17 or more is detected with high probability (Holm over
three); with 16 seeds the thresholds are about 0.045 and 0.12. The minimal plan answers P2 and Q3 and detects a large Q1 asymmetry; the
full plan is needed for Q1 to reach "no difference" at realistic differences.

## 10. Commands (for the coordinator; nothing here has been submitted)

On ICE, after approval: `git clone` or fetch into `/storage/ice1/2/1/gmat3/research/TG/code`, check out the freeze tag,
reserve in the ledger, then

    cd /storage/ice1/2/1/gmat3/research/TG/code
    TG_PLAN=minimal pace/research/TG_submit.sh prep      # CPU only; check refs/prep_ok.json
    TG_PLAN=minimal pace/research/TG_submit.sh smoke     # optional: contrast-blind smoke alone (GPU 0:20); check smoke/gate_smoke.json
    TG_PLAN=minimal pace/research/TG_submit.sh chain     # [smoke ->] main -> analysis; scratch alongside

Contrast-blind local checks before freezing (no GPU): `python -m pytest -q tests/research/test_TG.py` and
`python scripts/research/TG_prep.py --plan minimal --out <dir> --dr3-root <archive>/DR3 --dr-root <archive>/DR` (with
the laptop archive this also runs the reused-run checks; both passed on 2026-12-14).

If the main job ends after about 20:15 EST on 2026-12-16, the analysis job may not run before the deadline; it can then
be run locally on the copied-off tree with the same command.

## 11. What TG cannot show

- Anything outside B's house, its two generators and these two platforms; nothing about scale.
- Q1 within the margin would not show that pretrained semantics play no part anywhere: the house's task line is a short
  template, and the goal-irrelevant coupling is still a coupling with the task line.
- In the Qwen arms the goal role and plain word overlap are confounded: under rp1 the coupled take repeats the word the
  task line names ("find the key" ... "take the key"), under xp1 it does not. A Q1 difference in Qwen therefore says
  "the named, goal-relevant object is easier", not which of the two does it. A coded-name Qwen arm (W2s2's
  construction) would be needed to separate them, and is not part of TG.
- P2 compares averages: it cannot say how much of the remaining dependence is legitimate. A negative P2 may reflect the
  weighted arm's smaller effective sample (0.56 to 0.90 of the episodes by step) rather than removal of legitimate use.
- IPW needs the logging propensities. In natural agent data they are unknown; TG asks whether exact weights suffice,
  not whether estimated ones would.
- The on-policy reference describes an actor that knows the hidden layout; no deployable agent is such an actor, and no
  planner is run (DR3p and W8c cover planners).

## 12. Relation to other work

Not a repeat: no earlier study coupled a goal-irrelevant action (DR, DR2, DR3 tilt the goal object only), trained with
inverse-propensity weights (B2's replay arm PR changes the layouts; SI2 changed support and the logging mixture; A's
randomized goal removes legitimate use), or compared a weighted model with an uncoupled one for an evaluation policy
that differs from the logging policy under pre-specified readings (W5 was exploratory). ES-v2 (registration against
suppression on graded sensors) has a "choices reveal" logging factor but does not manipulate the evaluation policy
against the logging policy or the goal relevance of the coupled action (checked in `ESv2_design.md` on
`research/ES-v2-design` at c9e6eb8).
