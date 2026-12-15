# LM: do the controlled training results hold in 7-14B world models?

**Status, 2026-12-15.** Stage A (calibration, sections 1 to 4) is fixed by this commit, before any calibration run of a
larger model exists. Stage B (main runs, tests, readings) is written and reviewed separately and frozen before any
coupled, privileged or weighted larger model is trained. Owner's brief: 2026-12-15 ("substantial expansion of Paper B's
causal training experiments beyond the small-model regime").

## 1. Question

The house-world studies trained mostly 1 to 2B models: B2 and FAM (a player that sees the hidden layout against the same
actions replayed on fresh layouts), DR3 (the strength and direction of the association between a player's choice to take
its task's object and that take's success) and TG (correcting the association by weighting the loss by the inverse of the
player's choice probabilities). LM trains 7 to 14B models on the same episodes and scores them on the same probes.

## 2. Platform

| Short name | Base model | Why |
|---|---|---|
| qwen3-1.7b | Qwen/Qwen3-1.7B-Base | existing runs of DR3, FAM and TG; not retrained except for an anchor |
| qwen3-8b | Qwen/Qwen3-8B-Base | same family, 4.8 times the size: the main scale comparison |
| qwen3-14b | Qwen/Qwen3-14B-Base | same family, third point |
| olmo2-7b | allenai/OLMo-2-1124-7B | second family; its privileged arms were trained in B7Bt |

Revisions and the SHA-256 of every weight shard are in `wf/research/lm/models.json`; weights go to node-local disk only.

**Recipe.** DR3's and B2's: LoRA rank 32 on every linear layer, AdamW, batch 64, 20,000 episodes, 626 steps (two epochs),
cosine schedule with 3% warm-up, loss on observation lines only, the same episodes and batch order per arm and seed. Only
the base model and the learning rate change. `wf/research/lm/train.py` lists five engineering changes (one process for
many runs, logits only where needed, micro-batches, length-ordered scoring, background data preparation);
`tests/research/test_LM.py` checks loss, training updates, scores and planner predictions against the frozen code.
Scoring projects to the vocabulary in float32, which removes rounding noise of up to 0.125 nats per token.

## 3. Calibration runs

Uncoupled arm r0 only (the player's choices carry no information about the hidden layout), calibration seeds 1300 and 1301
(never used in a main run), learning rates 1e-4 and 3e-4, scored on DR3's calibration probes **on the neutral task line
only**, so no goal effect can be computed from any file. The two rates are the ones that passed at 1.7B (3e-4 chosen) and
at OLMo-2-7B (1e-4 chosen, 3e-4 also passed, 3e-5 undertrained); 1e-3 failed at both.

## 4. Calibration gate (`scripts/research/LM_gate.py`)

A rate passes if both seeds meet DR2's four neutral-line competence criteria and FAM's stability rule. The passing rate with
the lowest mean divergence from the exact conditional on unsettled probes is chosen; a lower rate within 10% of it is
preferred. If no rate passes, the model's main runs are not submitted and that is the result.

**The criteria can be met by an ideal learner.** `scripts/research/LM_ideal.py` puts each arm's exact data conditional in
place of a model's scores. A perfect learner of every arm, the privileged and coupled ones included, passes all four
criteria (`LM_ideal_learner.json`): on the neutral line the coupling leaves the conditional unchanged. No gate reads an
aligned or other task line, so a model cannot be rejected for learning the association under study.

**Training quality across sizes.** The gate also reports the chosen rate's divergence as a ratio to the 1.7B runs of DR3's
calibration on the same episodes and probes (flag above 1.5). With two seeds this ratio is noisy; the main runs' uncoupled
arm decides it.

# Stage B: main runs

Written on 2026-12-15 while the calibration runs were training and before any gate was read. TG's 1.7B results existed by
then (its analysis finished earlier the same night) but had not been read by the author of this design; DR3, DR3p, FAM,
B2, B7Bt and W8d had been.

## 5. Questions and what each would show

1. **Dose and reversal.** Does an 8B model learn the association between a player's choices and hidden outcomes in both
   directions, and to the same fraction of the exact value as the 1.7B model of the same family?
2. **Settled outcomes.** After a take has already failed, does training on a privileged player's episodes still push the
   8B model toward success when the task line names the object, against replayed, exposure-matched and same-information
   data?
3. **Legitimate against inappropriate dependence.** In a world where the task line is really informative, what does a larger
   model do with the part that is justified and the part that only the player's private knowledge creates? Does
   weighting the loss by the inverse of the player's choice probabilities remove the second and keep the first?
4. **Nats against consequences.** Do similar log-odds effects at different sizes go with different prediction error,
   calibration, decisions and planning regret?
5. **Emergence** (descriptive): at which training step do world knowledge, evidence registration and the inappropriate
   dependence appear, at 1.7B and 8B?
6. **Data against optimisation** (descriptive, 8B): is the learned association set by the number of distinct episodes or by
   the number of updates?

**Two accounts of size.** (a) *Better learner of the logged data*: a larger model predicts the logged distribution more
accurately, association included. Error against the data's conditional falls or stays; error against the interventional
probability, which a planner needs, does not fall. (b) *Better separation*: a larger model tracks the evidence and gives the
association less weight; the learned fraction and the interventional error both fall. In the confounded data alone nothing
distinguishes the two kinds of task dependence, so account (b) could only come from pretraining or inductive bias.

## 6. Runs

Each run is the run of the same arm and seed in the earlier 1.7B study (same episodes, same batch order, same probes), with a
larger base model and its calibrated learning rate.

| Block | Base model | Arms (in words) | Seeds | Runs |
|---|---|---|---|---|
| A | 8B | coupling, uninformative task line: anti-informed player (rm1), uncoupled (r0), informed player (rp1) | 1401 to 1404, then 1405, 1406 | 18 |
| B | 8B | privileged player (P), its actions replayed on fresh layouts (PR), the same with failed retries matched to P's count (PRm), a player that sees only what the model sees (S); uninformative task line | 3 to 8 | 24 |
| C | 8B | informative task line: uncoupled (r0_LR9), informed player (rp1_LR9), the same episodes with inverse-propensity loss weights (rp1w_LR9) | 1401 to 1404 | 12 |
| D | 14B | coupling arms, as A | 1401 to 1404 | 12 |
| E | OLMo-2-7B | coupling arms, as A (its privileged arms exist from B7Bt) | 1401 to 1404 | 12 |
| F | 1.7B | coupling arms, seeds 1401 to 1403: checks LM's trainer against DR3's stored runs and adds the early checkpoints DR3 lacks | 3 | 9 |
| G | 8B | uncoupled and informed: 5,000 episodes with 626 or 157 steps, 20,000 episodes with 157 steps | 1401 to 1403 | 18 |

**Order.** Each base model has its own ordered list (`scripts/research/LM_runlists.py`). The 8B list holds, round by round, the
k-th seed of blocks A, B and C (rounds 1 to 4), then seeds 5 and 6 of A and B, then G, so a list cut short stays balanced. D, E
and F run beside it on separate workers. How much runs depends only on throughput. Nothing is stopped, added or reordered
because of a result.

| Tier | Content | Runs | Cost at the measured 2.1 s a step (8B, 48 GB half-card) |
|---|---|---|---|
| Minimal | rounds 1 to 4 of A, B, C | 40 | about 18 half-card hours |
| Preferred | + seeds 5, 6 of A and B; D; E; F | 87 | about 40 |
| Expanded | + G; a 32B throughput test on an H200 | 105 | about 45 |

**Checkpoints.** Blocks A, D, E, F, seeds 1401 to 1403, and block B, seeds 3 to 5, are scored on all three task lines
after 20, 40, 80, 160 and 313 steps on a fixed subset: 240 unsettled probes (40 per history length), 45 settled failures of each kind
(retry, locked, carried) with their open twins, 40 certain successes.

**No run is dropped for competence, in any arm.** Unreadable runs (median mass on the two replies under 0.90, or a
non-finite score) are removed and listed by arm. A pair is used only if both its runs exist.

**Training quality.** The scale contrasts carry the label "confounded by poorer training" if the 8B uncoupled runs' mean
divergence from the exact conditional on the neutral line exceeds 1.5 times the 1.7B runs' on the same seeds.

**Failures.** A crashed run is retried by the next worker; three failures stop a job. A job that ends leaves unfinished runs
for the next worker. Both are infrastructure rules and read no score.

## 7. Measures (per run)

Let $L_i(c)$ be the log-odds of the success reply for probe $i$ under task line $c$ (aligned: names the queried object; other;
neutral), $\pi_i(c)$ the exact interventional probability and $q_i(c)$ the exact conditional of the arm's training data.

The excess over the justified goal effect, on the unsettled probes $U$:

$$E = \frac{1}{|U|}\sum_{i \in U}\bigl[L_i(\mathrm{al}) - L_i(\mathrm{ot}) - \operatorname{logit}\pi_i(\mathrm{al}) + \operatorname{logit}\pi_i(\mathrm{ot})\bigr].$$

The learned fraction of the coupling, with $E^\star$ a perfect learner's excess ($-1.948$ for rm1, $+1.588$ for rp1):

$$b = \frac{E_{\mathrm{rp1}} - E_{\mathrm{rm1}}}{E^\star_{\mathrm{rp1}} - E^\star_{\mathrm{rm1}}}.$$

Prediction error against a reference $r \in \{\pi, q\}$, the mean excess log loss over the aligned and other lines:

$$\mathrm{KL}_r = \frac{1}{2|U|}\sum_{i \in U}\sum_{c}\Bigl[r_i(c)\ln\frac{r_i(c)}{\hat p_i(c)} + (1 - r_i(c))\ln\frac{1 - r_i(c)}{1 - \hat p_i(c)}\Bigr].$$

With $r = q$ this is the observational error, with $r = \pi$ the interventional error. Brier scores are reported beside them.

**Separating the two kinds of dependence (block C).** TG found that a regression across probes could not separate them. The
probes themselves do. On the 300 unsettled probes whose history already shows the object in the queried box, the exact
justified effect of the task line is 0 (mean 0.003 nats) while a perfect learner of the confounded data shows 1.69 nats: the
goal effect there is entirely inappropriate. On the other 600 the justified effect is 0.72 nats, and retention is read by
comparing the weighted model with the model trained on uncoupled data.

**Settled failures:** goal effect, registration (open twin minus settled, neutral line), probability shift, decision change,
the goal effect on items registered by at least 2 nats, and the share of items registered yet predicted to succeed.

**Planning.** The 8B, 14B and 7B coupling models answer every query of DR3p's two-step value-of-information planner on DR3p's
100 frozen episodes per seed; the planner then runs on the CPU. `wf/research/lm/plan.py` reproduces DR3p's published per-model
values for the 1.7B runs exactly. Read: regret against the exact oracle, the *line cost* (regret with the task line minus without),
premature commitment (taking first where the oracle looks first), deferral, wrong box, wrong information action and settled
takes. Larger models use a shared-prefix scorer with a float32 vocabulary projection, the stored 1.7B predictions DR3p's
bfloat16 one; DR3p measured the two to differ by a median of 0.02 nats.

## 8. Tests

The unit is the training seed; each test is a two-sided one-sample t test on per-seed values, Holm-corrected within its family.
Readings: *difference* (adjusted p at most 0.05; "negligible" if the 90% interval is inside the margin), *no difference* (90%
interval inside the margin), otherwise *not determined*. Fewer than four seeds: *not computed*.

**Family 1: does it hold at 8B?**

| Test | Per-seed value | Margin | Prediction |
|---|---|---|---|
| H1 | learned fraction of the coupling | 0.10 | positive |
| H2 | excess of the anti-informed arm minus the uncoupled arm | 0.25 nats | negative |
| H3 | goal effect on failed retries, privileged minus replayed | 0.25 nats | positive |
| H4 | inappropriate dependence removed by weighting: goal effect on already-sighted probes, naive minus weighted | 0.25 nats | positive |
| H5 | line cost, informed minus uncoupled arm | 0.8 points of success | positive |

**Family 2: 8B minus 1.7B of the same family, paired by seed.**

| Test | Quantity | Margin | Account (a) | Account (b) |
|---|---|---|---|---|
| C1 | learned fraction | 0.10 | no difference or positive | negative |
| C2 | observational error in the coupled arms | 0.02 nats | no difference or negative | positive |
| C3 | interventional error in the coupled arms | 0.02 nats | no difference or positive | negative |
| C4 | failed retries, privileged minus replayed | 0.25 nats | none fixed | none fixed |
| C5 | the same in probability | 0.05 | none fixed | none fixed |
| C6 | line cost, informed minus uncoupled | 0.8 points | none fixed | none fixed |

Beside H4, descriptively: what weighting leaves (weighted minus uncoupled on sighted probes) and what legitimate use it
keeps (weighted minus uncoupled on the rest, margin 0.24 nats, a third of the exact 0.72). 14B, OLMo-2-7B, checkpoint and
data-volume results are descriptive: seed-level intervals, no tests.

**Power**, from the stored 1.7B seeds (SDs: learned fraction 0.057; rm1 minus r0 0.17 nats; failed retries, privileged minus
replayed, 0.47; its probability shift 0.024; interventional error 0.011 to 0.018; goal effect on sighted probes in the uncoupled arm 0.10):

- H1, H2 and H4 are detected with near certainty at four seeds if 8B shows even half the 1.7B effect.
- H3 at six seeds: power 0.98 unadjusted and 0.81 at the strictest Holm step for FAM's 1.0 nats; 0.56 and 0.22 for
  half of it. It can miss a halved effect.
- H5 at six seeds: 1.00 for DR3p's 2.50 points (SD 0.54 over 16 seeds); 0.79 at the strictest step for half of it.
- C1 at six seeds: 90% half-width about 0.07 if the two sizes vary independently, so "no difference" is reachable.
- C4 at six seeds: 90% half-width about 0.55 nats against a margin of 0.25. **It cannot read "no difference"**, only a large
  change. This is stated in the results whatever it reads.

## 9. Limits fixed in advance

- Two sizes tested and a third described, in one family, are not a scaling law. No law, exponent or trend is fitted.
- Size comes with a different learning rate, layer count, width and possibly pretraining data volume. "8B minus 1.7B" names two
  checkpoints.
- OLMo-2-7B against Qwen3-8B is a family comparison at similar size and is never pooled with the size comparison.
- One synthetic world, one prompt format, LoRA rank 32.
- Evaluating an untrained larger model is not a replication; none is reported as one.
- Different GPU types serve different runs. The type is recorded per run; seeds are not split across types on purpose.
- The planner is DR3p's and shares its limits: two steps, one take, 100 episodes per seed.
