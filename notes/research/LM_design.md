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

**Qwen3-14B (added 2026-12-22, after the review, before any 14B run).** Qwen3-14B gets the same calibration: rates 1e-4
and 3e-4, seeds 1300 and 1301, neutral line only, the same gate (section 4) and the same reference (DR3's 1.7B calibration
runs). Its rate is the gate's choice; no rate is transferred from 8B. If neither rate passes, block D is not run and that is
the result. Its main runs start only after its gate job passes (`pace/research/LM_gate.sbatch`; the 14B workers depend on
it with `afterok`). The 8B and OLMo-2-7B gates both chose 3e-4 (unsettled-divergence ratios to 1.7B 0.68 and 0.53).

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

**Disclosure (2026-12-22, before the freeze).** On 2026-12-22, before this freeze, a message from the Paper B sprint session
told the design author that TG found weighting at 1.7B "no better than a global-shrink baseline at matched average
dependence". No TG number or file was read. C7 and C8 (section 8) were added after that message, at the owner's priority
for matched 1.7B-to-8B correction comparisons. Their 1.7B side is therefore not blind; their 8B side is.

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
| C | 8B | informative task line: uncoupled (r0_LR9), informed player (rp1_LR9), the same episodes with inverse-propensity loss weights (rp1w_LR9) | 1401 to 1406 | 18 |
| D | 14B | coupling arms, as A | 1401 to 1404 | 12 |
| E | OLMo-2-7B | coupling arms, as A (its privileged arms exist from B7Bt) | 1401 to 1404 | 12 |
| F | 1.7B | coupling arms, seeds 1401 to 1403: checks LM's trainer against DR3's stored runs and adds the early checkpoints DR3 lacks; also DR3's stored adapters of the same seeds re-scored by LM's scorer (no training) | 1401 to 1403 | 9 + 9 re-scorings |
| G | 8B | uncoupled and informed: 5,000 episodes with 626 or 157 steps, 20,000 episodes with 157 steps (expanded tier only; not authorised) | 1401 to 1403 | 18 |

**Order.** Each base model has its own ordered list (`scripts/research/LM_runlists.py`). The 8B list holds, round by round, the
k-th seed of blocks A, B and C (rounds 1 to 4), then seeds 5 and 6 of A, B and C (rounds 5 and 6), so a list cut short stays
balanced. G is appended only when the list is built with `--tier expanded`; the expanded tier is not authorised, so the
submitted lists hold no G run. D, E and F run beside it on separate workers. How much runs depends only on throughput.
Nothing is stopped, added or reordered because of a result.

| Tier | Content | Runs | Cost at the measured 2.1 s a step (8B, 48 GB half-card) |
|---|---|---|---|
| Minimal | rounds 1 to 4 of A, B, C | 40 | about 18 half-card hours |
| Preferred (submitted) | + seeds 5, 6 of A, B, C; D; E; F and its 9 re-scorings; the 14B calibration | 93 + 9 re-scorings + 4 calibration runs | about 50 (8B 28, 14B 9.5, 14B calibration 2.7, OLMo 5.5, 1.7B 2, model downloads 1.7) |
| Expanded (not authorised) | + G; a 32B throughput test on an H200 | 111 | about 58 |

**Checkpoints.** Blocks A, D, E, F, seeds 1401 to 1403, and block B, seeds 3 to 5, are scored on all three task lines
after 20, 40, 80, 160 and 313 steps on a fixed subset: 240 unsettled probes (40 per history length), 45 settled failures of each kind
(retry, locked, carried) with their open twins, 40 certain successes.

**No run is dropped for competence, in any arm.** Unreadable runs (median mass on the two replies under 0.90, or a
non-finite score) are removed and listed by arm. A pair is used only if both its runs exist.

**Training quality.** The scale contrasts carry the label "confounded by poorer training" if the 8B uncoupled runs' mean
divergence from the exact conditional on the neutral line exceeds 1.5 times the 1.7B runs' on the same seeds.

**Failures.** A crashed run is retried by the next worker; a run that has failed in two jobs is not tried again and is
listed as missing. Three failures, or one out-of-memory error, stop a job. After a failure the base model is reloaded
outside the exception handler, so the failed run's memory is released first. A job that ends leaves unfinished runs for
the next worker. Before a job loads a model, a pre-flight check (`wf/research/lm/preflight.py`, in the worker and in the
trainer) confirms that every probe file has the SHA-256 the run list states (DR3 `373d0fcd…`, B2 `39bb76e7…`, calibration
`1483fa03…`), that every planner episode file exists and that every adapter to be re-scored exists. At 14B the scoring
batch is halved (64) and the planner's token budget is 16,384. These are infrastructure rules and read no score.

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
the goal effect on items registered by at least 2 nats (computed only with at least 20 such items), and the share of items
registered yet predicted to succeed. That share uses FAM's dissociation rule: registration of at least $\ln 2$, a goal
effect above 0.25 nats and an aligned-line log-odds above 0.

**Block F readouts (descriptive, never a gate).** For each seed and coupling arm, LM's 1.7B run minus DR3's stored run, on
the final excess and on the learned fraction, set against half of DR3's between-seed SD (0.063 for the learned fraction).
The 1.7B checkpoint curves of question 5 use only LM's 1.7B runs (same steps and checkpoint subset as 8B) plus the final
model on that subset. Scorer precision: DR3's stored adapters (`adapter_final_bf16`, seeds 1401 to 1403) re-scored by LM's
float32-head scorer minus DR3's stored bfloat16-head scores, row by row and on each measure.

**Block G readout (expanded tier only).** G has no anti-informed arm, so the learned fraction cannot be formed; it reads
$(E_{\mathrm{rp1}} - E_{\mathrm{r0}})/1.588$, the informed arm's excess over the uncoupled arm's as a fraction of a perfect
learner's.

**Planning.** The 8B, 14B and 7B coupling models answer every query of DR3p's two-step value-of-information planner on DR3p's
100 frozen episodes per seed; the planner then runs on the CPU. `wf/research/lm/plan.py` reproduces DR3p's published per-model
values for the 1.7B runs exactly. Read: regret against the exact oracle, the *line cost* (regret with the task line minus without),
premature commitment (taking first where the oracle looks first), deferral, wrong box, wrong information action and settled
takes. Larger models use a shared-prefix scorer with a float32 vocabulary projection, the stored 1.7B predictions DR3p's
bfloat16 one; DR3p measured the two to differ by a median of 0.02 nats.

## 8. Tests

The unit is the training seed; each test is a two-sided one-sample t test on per-seed values, Holm-corrected within its family.
Readings: *difference* (adjusted p at most 0.05; "negligible" if the 90% interval is inside the margin), *no difference* (90%
interval inside the margin), otherwise *not determined*. Fewer than four seeds: *not computed*. If the per-seed values have
SD 0, p is 1 and the interval is the value itself (so identical values read "no difference" if inside the margin). A
non-finite per-seed value stops the analysis rather than entering a test. Holm counts tests that were not computed.
Runs removed as unreadable and runs missing from the lists are listed by arm.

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
| C2 | observational error in the coupled arms (descriptive, not in the Holm family) | 0.02 nats | none fixed | none fixed |
| C3 | interventional error in the coupled arms | 0.02 nats | no difference or positive | negative |
| C4 | failed retries, privileged minus replayed | 0.25 nats | none fixed | none fixed |
| C5 | the same in probability | 0.05 | none fixed | none fixed |
| C6 | line cost, informed minus uncoupled | 0.8 points | none fixed | none fixed |
| C7 | inappropriate dependence removed by weighting (H4's quantity) | 0.25 nats | none fixed | none fixed |
| C8 | weighting's selectivity $\sigma$ (below) | 0.10 | none fixed | none fixed |

Family 2's Holm family is C1 and C3 to C8 (seven tests; C7 and C8 were added on 2026-12-22, see the disclosure above,
and their addition makes the correction of C1 and C3 to C6 stricter than when only five tests were planned).

**Selectivity of weighting (C8).** For a seed, let $g_s$ and $g_u$ be the mean goal effects (aligned minus other line,
nats) on the sighted and the unsighted unsettled probes of the informative world. With the naive arm (rp1_LR9) and the
weighted arm (rp1w_LR9),

$$r_s = \frac{g_s(\mathrm{weighted})}{g_s(\mathrm{naive})}, \qquad r_u = \frac{g_u(\mathrm{weighted})}{g_u(\mathrm{naive})}, \qquad \sigma = r_u - r_s.$$

A global shrink of all task dependence by one factor gives $\sigma = 0$. A perfect correction gives $r_s = 0$ and
$r_u = \ell / (\ell + x)$, where $\ell$ is the exact legitimate effect and $\ell + x$ a perfect learner's effect of
the naive data on the unsighted probes. From the exact references, $\ell = 0.718$ and $\ell + x = 2.593$ nats on the 600
unsighted probes, so the ideal is $\sigma = 0.277$. If a seed's naive arm has $g_s$ below 0.25 nats, $\sigma$ is not
computed for that seed (the ratio would be unstable); such seeds are listed. $\sigma$ is also reported at each size with
seed-level intervals, descriptively. **C2 is descriptive** (review M2): at the 1.7B learned fraction of 0.90 the
coupled arms' observational error (0.016 to 0.019) equals the uncoupled arm's (0.019), so it measures general training
quality, and account (b)'s positive C2 would need the learned fraction to fall below about 0.5. Beside C3, descriptively:
the coupling-attributable interventional error, the coupled arms' interventional error minus the same seed's uncoupled-arm
error on the aligned and other lines.

**Verdict on the two accounts (fixed before any 8B result).** In this rule a reading of "difference (negligible)" counts as
"no difference", since its 90% interval lies inside the margin. Account (b) is supported only if C1 reads "difference"
(negative) and C3 reads "difference" (negative). Account (a) is supported if C1 reads "no difference" or "difference"
(positive) and C3 does not read "difference" (negative). Any other pattern is "neither". C1 has a ceiling: with 1.7B at
0.90, a positive difference can be at most about 0.10, the margin, so in practice C1 separates "negative" from "not
negative". If the 8B uncoupled runs' training-quality ratio exceeds 1.5, every family-2 reading and the verdict carry the
label "confounded by poorer training"; the same ratio is reported for 14B and OLMo-2-7B, descriptively.

**Question 3's answer (fixed before any 8B result).** "Weighting removes the inappropriate dependence and keeps the
legitimate one" only if H4 reads "difference" (positive) and the legitimate-use comparison below reads "no difference"
(within 0.24 nats). If H4 is positive but that comparison is not determined or negative, the answer is "removes,
retention not shown". Otherwise weighting is not shown to remove it.

**Question 2.** Only privileged minus replayed (H3, C4, C5) is tested. Privileged minus exposure-matched replay (PRm) and
privileged minus same-information (S) are computed and reported descriptively.

**OLMo-2-7B's privileged arms** come from B7Bt, trained at lr 1e-4, while its coupling arms are trained here at 3e-4. They are
labelled "B7Bt, lr 1e-4, descriptive" and never set beside OLMo's coupling quantities without that label. Question 6
(block G) is answered only if the expanded tier is authorised.

Beside H4, descriptively: what weighting leaves (weighted minus uncoupled on sighted probes) and what legitimate use it
keeps (weighted minus uncoupled on the rest, margin 0.24 nats, a third of the exact 0.72). 14B, OLMo-2-7B, checkpoint and
data-volume results are descriptive: seed-level intervals, no tests.

**Power**, from the stored 1.7B seeds (SDs: learned fraction 0.063 over 16 seeds; rm1 minus r0 0.17 nats; failed retries, privileged minus
replayed, 0.47; its probability shift 0.024; interventional error 0.011 to 0.018; goal effect on sighted probes in the uncoupled arm 0.10):

- H1 and H2 are detected with near certainty at four seeds if 8B shows even half the 1.7B effect.
- H4 (block C, six seeds), against an assumed effect of 0.4 nats (not the 1.7B effect, which the author has not read): with
  a naive-minus-weighted SD of 0.14, power 1.00 unadjusted and 0.97 at the strictest Holm step; with SD 0.25 (the weights'
  per-line effective sample size is 0.69, so the weighted arm may be noisier), 0.88 and 0.53. At four seeds these were 0.95
  and 0.58, and 0.58 and 0.20; block C therefore runs at six seeds.
- H3 at six seeds: power 0.98 unadjusted and 0.81 at the strictest Holm step for FAM's 1.0 nats; 0.56 and 0.22 for
  half of it. It can miss a halved effect. In the minimal tier (four seeds): 0.80 and 0.35 for 1.0 nats, 0.32 and 0.09 for
  half.
- H5 at six seeds: 1.00 for DR3p's 2.50 points (SD 0.54 over 16 seeds); 0.88 at the strictest step for half of it.
- C1 at six seeds: 90% half-width 0.073 if the two sizes vary independently, so "no difference" is reachable. At four seeds
  it is 0.105, above the margin, so "no difference" is unreachable in the minimal tier.
- C4 at six seeds: 90% half-width about 0.55 nats against a margin of 0.25. **It cannot read "no difference"**, only a large
  change. This is stated in the results whatever it reads.

## 9. Limits fixed in advance

- Two sizes tested and a third described, in one family, are not a scaling law. No law, exponent or trend is fitted.
- Size comes with a different layer count, width and possibly pretraining data volume. "8B minus 1.7B" names two
  checkpoints. The learning rate is the same, 3e-4, at 1.7B, 8B and in OLMo-2-7B's coupling arms (each chosen by its own
  calibration); 14B's rate is its own calibration's choice. OLMo-2-7B's privileged arms (B7Bt) used 1e-4 and are descriptive.
- Family 2 compares 8B scores from a float32 vocabulary head with 1.7B scores stored from a bfloat16 head; block F's
  re-scoring measures the difference.
- OLMo-2-7B against Qwen3-8B is a family comparison at similar size and is never pooled with the size comparison.
- One synthetic world, one prompt format, LoRA rank 32.
- Evaluating an untrained larger model is not a replication; none is reported as one.
- Different GPU types serve different runs. The type is recorded per run; seeds are not split across types on purpose.
- The planner is DR3p's and shares its limits: two steps, one take, 100 episodes per seed.

## Review and responses (2026-12-22)

Independent review saved verbatim in `notes/research/review_LM_2026-12-22.md`; verdict "freeze after the listed fixes".

- B1 (expired `--deadline` in the worker and smoke jobs): deleted.
- M1 (blocks F and G never analysed): LM's 1.7B runs read as `qwen3-1.7b-LM`; F check, checkpoint source and G readout in
  section 7; G is expanded tier only and not authorised.
- M2 (C2 cannot discriminate; no verdict rule): C2 descriptive; coupling-attributable interventional error beside C3; the
  reviewer's verdict rule adopted, with "difference (negligible)" counted as "no difference"; C1 ceiling stated.
- M3 (unreadable and non-finite runs): removed and listed by arm; non-finite values refused; missing neutral rows tolerated.
- M4 (14B learning rate): own calibration added (section 3), 14B main runs gated on it.
- M5 (failure handling): reload outside the handler with memory released; runs failed in two jobs skipped and listed as
  missing; pre-flight check of probe SHA-256, plan and adapter files; 14B scoring batch 64 and planner budget 16,384.
- M6 (question 3 rests on thin evidence): answer rule fixed in section 8; H4 power against a stated 0.4 nats; block C at
  six seeds.
- Minor 1 (SD 0 read as a difference): fixed (p = 1, interval = value).
- Minor 2 (OLMo privileged arms unlabelled): labelled; per-run lr, commit, probe SHA, GPU recorded; limits text updated.
- Minor 3 (no config checks): `--commit` and `--gates`; arm, seed, lr, probe SHA, model, commit and size checked, refusal
  on mismatch.
- Minor 4 (training-quality label not applied): applied to family 2 and the verdict; 14B and OLMo ratios descriptive.
- Minor 5 (power figures): corrected in section 8, minimal-tier figures added.
- Minor 6 (G continues after the preferred tier): G only with `--tier expanded`.
- Minor 7 (PRm and S): stated as descriptive.
- Minor 8 (settled-failure definitions): written in section 7.
- Minor 9 (scorer precision): DR3's adapters re-scored in block F.
- Minor 10 (planner inputs not cross-checked): episode-set hash checked against `plan_meta.json`; docstring corrected.
- Minor 11 (missing runs not listed): listed by arm.
- Minor 12 (GPU mix not reported): counted by size and arm.

After the review, before the freeze (2026-12-22): C7 and C8 added to family 2 at the owner's priority (see the disclosure
in the stage-B status paragraph); no further review.
