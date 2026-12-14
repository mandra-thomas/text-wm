# TG: goal relevance of the coupled action, inverse-propensity weighting, and evaluation against logging policy (design, DRAFT)

**Status.** DRAFT, 2026-12-14. Not frozen, not approved, nothing run on ICE. Code, job scripts, submit helper and
tests exist on `research/targeted-2026-12`; one independent review of this branch's additions is saved as
`review_targeted_2026-12-14.md`. Before any GPU use it needs: the owner's approval of the GPU-hours, a freeze tag
(`research-TG-design-frozen-<date>`) on a clean tree, a ledger reservation, and the coordinator's submission. GPU
priority is below Paper A's experiments (coordinator, 2026-12-14). Post hoc in origin: designed after DR, DR3, DR3p,
W2s2 and B2's results were read; nothing here has seen a TG model.

Why this study (workstream 7 triage, `targeted_triage_2026-12-14.md`): it is the cheapest design found that could
change one of the program's central house-world conclusions, and it covers two factors the coverage audit lists as
uncovered (causal relevance against association; evaluation policy against logging policy) and the first
intervention of this phase that should keep legitimate goal information while removing inappropriate dependence.

## 1. Questions

**Q1, goal relevance against plain association (learned shortcut against pretrained goal semantics).** DR3 showed that
Qwen3-1.7B-Base fine-tuned on a player whose choice to take *its task's object* is coupled to the take's success learns
0.83 of the excess a perfect learner would (PC-105). Is that because the model learns any statistical association
between the task line and outcomes, or because a pretrained prior privileges the relation the task line names (the
goal object is the one acted on)? TG trains the same coupling on the takes of the *other* object, the one the task line
does not name, at the same strength. A pure association learner learns both to the same fraction; a goal-role prior
makes the goal-relevant coupling the easier one. The same contrast on DR's from-scratch platform, where no pretrained
prior exists, separates a pretrained prior from anything in the rendering or the learner.

**Q2, an intervention that keeps legitimate goal information and removes inappropriate dependence.** In generator LR9
the task line is legitimately informative (the named object is present with probability 0.9 against 0.5). TG trains on
a coupled player in LR9 twice, on identical episodes: once as logged (naive) and once with every observation line's
loss weighted by the inverse of the logging policy's propensity ratio. The weighting is exact here because the
generator knows the logging policy. Does the weighted model's task dependence match a model trained on uncoupled data in
LR9 (DR3's r0_LR9) on average, neither keeping excess (a positive difference) nor losing legitimate use (a negative
difference)?

**Q3, evaluation policy against logging policy.** The naive model's task dependence is correct for an actor whose
choices carry the same information as the logging player's, and wrong for an actor who chooses without knowing the
layout. TG scores both trained models against both references. The predicted crossover makes "inappropriate"
explicitly relative to the policy that will use the model.


## 2. What is reused and what is new

| Platform | New arms (trained by TG) | Reused runs (stored scores, not re-run) |
|---|---|---|
| Qwen3-1.7B-Base, LoRA, DR3's frozen recipe D3 (rank 32, 20,000 episodes, two epochs, 3e-4), DR3's runner | xp1 (LR1), rp1_LR9, rp1w_LR9 | DR3's r0, rp1 (LR1) and r0_LR9 at the same seeds, 1401 onward |
| DR's from-scratch platform (W6's 0.41-million-weight Transformer, symbols, W6's goal-free start, 20,000 episodes, 2,000 steps, 1e-3), CPU | xp1 | DR's scratch r0 and rp1 at seeds 0 to 29 |

The new Qwen arms use DR3's main probe file (seed 2032; 2,520 LR1 and 2,520 LR9 probes), the scratch arm uses DR's
(B2's) probe file. Pairing: xp1 at seed $s$ uses exactly the task, layout, action and look-noise streams of DR3's (and
DR's) arms at seed $s$ (common random numbers; a test checks that TG's goal-target LR1 generator reproduces DR's
episodes exactly). rp1_LR9 and rp1w_LR9 share episodes with each other. DR3's r0_LR9 was trained with B's random tester
under LR9, the same policy with B's own random streams, so it is paired with them by seed index only.

Seed 1400 is excluded in advance (its r0 run is DR3's only competence failure, as in DR3p). Seeds run in DR3's order.

## 3. The data

DR's family (wf/research/dr/family.py) chooses each of the 24 actions with probability exactly $1/24$ at every
history, and tilts the takes of one object so that a tilted take, when chosen, succeeds with log-odds
$\operatorname{logit}(q) + \beta$, where $q$ is the take's success probability under the arm's own data distribution and
$\beta = \ln 8$ for every TG arm.

- **xp1** tilts the takes of the object the task line does *not* name (in episodes whose task names an object; "explore
  the house" episodes are untilted, as in DR). By the key/coin symmetry of LR1 its exact excess on DR's
  aligned-minus-other contrast is exactly minus rp1's ($-1.588$ against $+1.588$ nats on DR3's probes; computed, and
  checked per probe: correlation $-1$).
- **rp1_LR9** is rp1 under LR9. Its exact excess on DR3's LR9 probes is $+1.814$ nats, beside an exact legitimate
  effect of $0.480$ nats.
- **rp1w_LR9** is rp1_LR9's episodes with loss weights. With $z$ the hidden layout and $P_{\log}$ the logging policy,
  the observation line of step $t$ gets the weight

$$W_t = \prod_{s \le t} \frac{1/24}{P_{\log}(a_s \mid h_s, z)} .$$

Because $P_{\log}$ averages to $1/24$ over the posterior at every history, the weighted joint distribution of
$(z, h_t, a_t, o_t)$ is the uniform tester's, so a perfect weighted learner predicts the interventional conditional,
which in LR9 keeps the legitimate dependence (the weights act on action choices only, never on the layout prior). The
loss is self-normalised per batch (B's weighted loss divides by the summed weights). On 5,000 episodes the weights
have mean 1.00 to 0.98 by step and an effective sample size (Kish) of 0.90 of the episodes at step 0 falling to 0.56
at step 5; the largest weight is about 10.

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

The draft made $a$ a primary test of legitimate use. It was demoted before any TG model existed, when the power inputs
were computed from DR3's stored r0_LR9 scores (`TG_power.json`): models trained on *uncoupled* LR9 data give
$a = 0.41$ (seed SD 0.22) and $b = 0.49$ (SD 0.20). The models do not follow the legitimate effect's variation across
histories closely, and their own deviations covary with $x$, so neither coefficient isolates one kind of dependence,
and a test of $a$ would have a 90% half-width of 0.21 at 8 seeds against a 0.15 margin. Both coefficients are reported
as descriptive differences from r0_LR9.

**Evaluation against a policy.** On the same probes, the mean Bernoulli divergence of the aligned-line prediction
$\hat p_i$ from a reference $p_i$:

$$\mathrm{KL} = \frac{1}{|U|}\sum_{i \in U} \Bigl[p_i \ln\frac{p_i}{\hat p_i} + (1 - p_i)\ln\frac{1 - p_i}{1 - \hat p_i}\Bigr],$$

with $p_i$ the interventional probability ("off-policy": an actor that chooses without layout knowledge) or rp1_LR9's
data probability ("on-policy": an actor that chooses as the logging player does, so that its own choice of the queried
take is part of the evidence).

Also per run (secondary): the settled-failure goal effects (failed retries, locks, carried objects, elsewhere; DR's
$G$ quantities), the probability-scale excess, the decision flips, and DR2's neutral-line competence.

## 5. Tests (primary family, Holm over four; DR3p's frozen reading rule)

Each test is a one-sample $t$ test on per-seed values. A test reads *difference* if its Holm-adjusted $p \le 0.05$
(*negligible* if its 90% interval also lies inside the margin), *no difference* if not a difference and its 90%
interval lies inside the margin, otherwise *not determined*; seeds disagreeing in sign are named first. A seed enters a
test only if every run the test uses passed DR2's neutral-line competence check.

| Test | Per-seed value | Margin | Prediction |
|---|---|---|---|
| Q1 | learned fraction of rp1 minus learned fraction of xp1 (Qwen) | ±0.10 | none fixed (the question is open) |
| P2 | $E$ of rp1w_LR9 minus $E$ of r0_LR9 (two-sided: positive means excess left, negative means legitimate use lost) | ±0.16 nats (a third of the exact legitimate effect, DR3's legitimate-use margin) | no difference |
| Q3a | off-policy KL of rp1_LR9 minus that of rp1w_LR9 | ±0.02 nats | positive |
| Q3b | on-policy KL of rp1w_LR9 minus that of rp1_LR9 | ±0.02 nats | positive |

**Manipulation checks** (unadjusted; they decide interpretability): MC1, xp1's learned fraction above 0 ("difference
(positive)"), else Q1 is "not interpretable"; MC2, $E$ of rp1_LR9 minus $E$ of rp1w_LR9 ("difference (positive)"),
else Q2 is "not interpretable" (nothing to remove).

**Scratch platform** (its own family of one, unadjusted, 30 seeds): S-Q1, Q1's contrast on DR's from-scratch models,
margin ±0.10; S-MC1, xp1's learned fraction above 0 there.

## 6. Pre-specified joint readings (applied by `TG_analysis.outcome`)

**Q1 with S-Q1** (only if MC1 is a positive difference):

| Q1 | S-Q1 | Reading |
|---|---|---|
| no difference | no difference | "association: the coupling is learned to the same fraction whether or not the coupled action serves the stated goal, in the pretrained model and from scratch" |
| no difference | other | association in the pretrained model; the scratch reading is quoted |
| positive | no difference (S-MC1 positive) | "goal relevance amplifies learning in the pretrained model only" |
| positive | positive | "goal relevance amplifies learning on both platforms: not specific to pretraining" |
| negative | any | "the goal-irrelevant coupling is learned to a larger fraction (not predicted)" |
| otherwise | | not determined |

**Q2** (only if MC2 is a positive difference): P2 "no difference": "inverse-propensity weighting brings the average task
dependence to that of the model trained on uncoupled data in the same world, within the margin: the inappropriate part is
removed and no more than the margin of the legitimate part is lost on average (the two are not separated probe by
probe)"; P2 positive: "reduces but does not remove the inappropriate dependence" (the share removed, naive minus
weighted over naive minus r0_LR9, is printed); P2 negative: "removes more than the inappropriate dependence ... so
legitimate use is lost"; otherwise not determined. Because DR3's r0_LR9 keeps 0.85 of the exact legitimate effect
(DR3's T6), "no difference" means the weighted model keeps about as much legitimate use as a model that never saw a
coupling, not that it keeps all of it.

**Q3:** both positive: "crossover"; only Q3b: "the naive model is better on-policy; the weighted model is not shown
better off-policy" (this would mean the weighting's variance cost offsets its bias reduction at this data size); only
Q3a: the mirror; otherwise not determined.

**What would change which central conclusion.**
- Q1 "association" on both platforms supports the register's account that the house-world excess is a learned
  statistical shortcut of the logging data (K-14), with no special role for the goal. Q1 positive in Qwen only would add
  a pretrained goal-role prior as an amplifier, which is what the natural-language results (X2N's goal role at equal
  words, W2's goal-over-mention) suggest but have never isolated in a trained model.
- Q2 "no difference" (average task dependence brought to the uncoupled model's) would be the first positive remedy result in the program: earlier selective-invariance studies
  stopped at their gates (PC-83, 89, 100), and task-line randomization removes legitimate use too (PC-8). A failure
  would say that exact knowledge of the logging policy is not enough at this data size.
- Q3 "crossover" makes the register's word "inappropriate" operational: the same learned dependence is correct for an
  on-policy evaluator. W5 showed the reference reversal for B's privileged models at the probability level
  (exploratory, PC-79); TG tests it with an intervention arm and pre-specified readings.

## 7. Secondary (unadjusted, descriptive)

- Settled failed retries: rp1's goal effect on failed retries against the mirror of xp1's ($G^{\text{rp1}}_{\text{retry}}
  + G^{\text{xp1}}_{\text{retry}}$; spread of a goal-irrelevant coupling to settled outcomes), on both platforms;
  rp1_LR9 minus rp1w_LR9 on failed retries (does the weighting also remove settled spread).
- The inappropriate coefficient $b$ of rp1w_LR9 minus r0_LR9's; every per-run quantity's per-arm mean.
- Probability-scale excess and decision flips beside every nats quantity (log-odds, probability and decision scales
  are kept separate).

## 8. Gates and safe failure

1. **Prepare (CPU):** TG's and DR3's tests pass; DR3's and DR's probe files and DR3's reference file match their
   committed SHA-256; TG's references reproduce DR3's for r0 and rp1 (1e-12), equal the probes' interventional
   references for r0_LR9 and rp1w_LR9 (1e-12), and xp1's exact excess is minus rp1's; every reused run of the plan has
   DONE and its score file's SHA-256 is recorded (the analysis refuses a file that changed). Writes `prep_ok.json` last.
2. **Smoke (GPU, contrast-blind):** one 2,000-episode run of each new arm at seed 963, scored on the neutral line only
   (no aligned or other row is written, so no goal effect exists in its outputs), adapters deleted. Gate: finished,
   neutral rows only (the gate refuses otherwise), finite scores, readable mass at least 0.90, finite training loss.
   Records seconds per step.
3. **Platform gate (in the main job, after the first two seeds):** at least 5 of the 6 new runs competent by DR2's four
   neutral-line criteria. A failure stops training and is never retried.
4. **Time guard:** a seed starts only if its three runs fit ($3 \times$ the longest measured run $\times 1.15 + 120$ s).
5. Each run has one in-place retry; three failed runs stop the job. One resubmission of main and analysis is allowed
   after all TG jobs have ended (logged in `TG_runs.md`).

## 9. Plans, power and cost

| Plan | Qwen seeds | New Qwen runs | Scratch runs (CPU) | GPU time limits (reserve) | Expected GPU-h |
|---|---|---|---|---|---|
| minimal | 8 (1401 to 1408) | 24 | 30 | smoke 0:20 + main 2:10 = 2.51 | about 1.7 |
| full | 16 (1401 to 1416) | 48 | 30 | smoke 0:20 + main 4:05 = 4.42 | about 3.2 |

Cost basis (measured, not assumed): DR3's main job used 8.40 GPU-h for 138 runs on one H200 (219 s a run including
checkpoint scoring, which TG omits); its timing smoke measured 0.2855 s a step and 8.4 s to score 2,520 probes on one
line. The estimate per run is 240 s. The scratch job is CPU only (DR's 150 scratch runs took 28 minutes on 24 cores).

**Power** (90% interval half-width $t_{0.95,n-1}\,\mathrm{SD}/\sqrt n$, SDs from DR3's stored per-run metrics):

| Test | Seed SD used | Half-width, 8 seeds | Half-width, 16 seeds | Margin |
|---|---|---|---|---|
| Q1 | 0.112 ($\sqrt 2$ times rp1's learned-fraction SD 0.079 over seeds 1401 to 1416) | 0.075 | 0.049 | 0.10 |
| P2 | 0.142 ($\sqrt 2$ times r0_LR9's $E$ SD 0.100) | 0.095 | 0.062 | 0.16 |
| (former P3, now descriptive) | 0.311 ($\sqrt 2$ times r0_LR9's $a$ SD 0.220) | 0.208 | 0.136 | 0.15 |
| Q3a, Q3b | expected effects several times the margin (a perfect naive learner's off-policy KL is the KL of a 1.8-nat log-odds shift) | | | 0.02 |

All inputs are in `TG_power.json` (computed by `scripts/research/TG_power.py` from DR3's stored scores; every one of the
48 DR3 runs used is competent by DR2's rule). The SDs assume the two arms are independent; pairing by seed can only help.
With 8 seeds, "no difference" for Q1 is reachable if the true difference is below about 0.025, and a difference of about
0.15 or more is detected with high probability; with 16 seeds the thresholds are about 0.05 and 0.10. The minimal plan is recommended; the full plan only if
the owner wants Q1 resolved at differences near 0.05.

## 10. Commands (for the coordinator; nothing here has been submitted)

On ICE, after approval: `git clone` or fetch into `/storage/ice1/2/1/gmat3/research/TG/code`, check out the freeze tag,
reserve in the ledger, then

    cd /storage/ice1/2/1/gmat3/research/TG/code
    TG_PLAN=minimal pace/research/TG_submit.sh prep      # CPU only; check refs/prep_ok.json
    TG_PLAN=minimal pace/research/TG_submit.sh chain     # smoke -> main -> analysis; scratch alongside

Contrast-blind local checks before freezing (no GPU): `python -m pytest -q tests/research/test_TG.py` and
`python scripts/research/TG_prep.py --plan minimal --out /tmp/tg_refs --dr3-root <archive>/DR3 --dr-root <archive>/DR
--skip-reused`.

## 11. What TG cannot show

- Anything outside B's house, its two generators and these two platforms; nothing about scale.
- Q1 equal fractions would not show that pretrained semantics play no part anywhere: the house's task line is a short
  template, and the goal-irrelevant coupling is still a coupling with the task line.
- In the Qwen arms the goal role and plain word overlap are confounded: under rp1 the coupled take repeats the word the
  task line names ("find the key" ... "take the key"), under xp1 it does not. A Q1 difference in Qwen therefore says
  "the named, goal-relevant object is easier", not which of the two does it. On the scratch platform task and actions
  are atomic symbols with no shared token, so neither route exists there; a coded-name Qwen arm (W2s2's construction)
  would be needed to separate word overlap from goal role, and is not part of TG.
- IPW needs the logging propensities. In natural agent data they are unknown; TG asks whether exact weights suffice,
  not whether estimated ones would.
- The on-policy reference is the outcome distribution for an actor who chooses as the logging player; no planner is run
  (DR3p and W8c cover planners).

## 12. Relation to other work

Not a repeat: no earlier study coupled a goal-irrelevant action (DR, DR2, DR3 tilt the goal object only), trained with
inverse-propensity weights (B2's replay arm PR changes the layouts; SI2 changed support and the logging mixture; A's
randomized goal removes legitimate use), or crossed training with the evaluation reference under pre-specified
readings (W5 was exploratory). ES-v2 (registration against suppression on graded sensors) does not manipulate the
logging policy against the evaluation policy or the goal relevance of the coupled action (checked in
`ESv2_design.md` on `research/ES-v2-design`, 57ba3db).
