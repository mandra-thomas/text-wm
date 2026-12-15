# Confirming review of the IV2 revision (Qwen3-8B, branch research/interp-v2, commit a73b954)

*Second, independent review, 2026-12-15. It checks whether the 4 blocking and 7 major findings of the first review
(`review_interp_v2_2026-12-15.md`) are fixed in the code and the design, and looks for new problems that the fixes
introduced. Nothing was run on ICE and no ICE result was read. Everything below comes from reading the code and the
design note at a73b954, from the CPU tests, and from two small local checks described in the text.*

## Verdict

**Not ready.** Most of the first review is genuinely fixed, and the bookkeeping is solid. Three new blocking problems
remain, all introduced or left open by the fixes:

- The sign-flip placebo that now gates every removal test is not a null.
- Three of the rewritten primary tests (F2, F10 and F11) have no gate requiring that there be an effect to explain.
- Several readings fire on differences that are statistically significant but negligible in size.

A direct check shows the consequence. I ran the full analysis on the test suite's tiny model, which has random weights,
so there is no goal effect for it to find. The fixed mapping still returned four verdicts:

- "semantic priming supported";
- "failed inference disfavoured";
- "belief distortion supported";
- "residual distortion disfavoured".

Each fix is small, but the gates and readings change, so the predictions must be re-hashed again.

**Remaining blocking and major items**

1. (Blocking) The sign-flip placebo is not centred, so it carries the true direction. G4 then fails most often for
   exactly the directions that pass the reliability gate.
2. (Blocking) F2, F10 and the F5 steering have no gate requiring an effect or a working intervention. A model without
   any goal effect reads "equal words reproduce the goal effect" and "the outcome follows the state as much as the state
   question does".
3. (Blocking) Readings fire on significance without a minimum size. This matters most for F11: an estimate inside F11's
   own ±0.15 equivalence margin reads "the goal moves the pre-action state toward success". F11 also has no null
   calibration for a probe scored outside its training distribution. F5, F6 and F2 have the same structure.
4. (Major) F10 compares how much each question depends on the action positions, which is not the same as testing
   inference. It is also computed on a different population from F8, which it is paired with in the failed-inference
   verdict, and it maps the reading most hostile to failed inference ("more") to "open".
5. (Major) F3's null controls (placebo and random directions) and its site gate G3 are computed on the total level-2
   effect, not on the legitimate-excess estimand that F3 actually tests.
6. (Major) No planted-effect test covers the SB tests (F7 to F11) or the explanation mapping. The end-to-end test only
   checks that the analysis runs, which is why items 2 and 3 went unnoticed.

## What I ran

**Hash check.** `python -m wf.research.iv2.frozen --check` passes at a73b954. The predictions hash, the hashes of
`plan.py`, `stages.py` and `analysis.py`, and the three stimulus hashes all match `frozen.json`.

**Tests.** `tests/research/test_iv2.py` ran in one process: 13 passed, 1 skipped (the real-tokenizer test, which needs
`IV2_QWEN_TOKDIR`), in 42 seconds. No repository file changed. One practical note about the local environment: the
local `torch311` environment has torch 2.2.2 with transformers 5.7.0, and that transformers version refuses torch below
2.4. Five tests therefore error there with an ImportError that says nothing about IV2. I ran the suite against
transformers 4.51.3 (the version the tokenizer check used), installed in a scratch directory. The file holds 14 test
functions; the commit message says 15.

**Tiny-model readings.** I reused the suite's end-to-end fixture (a random 4-layer Qwen3, fake SB items) and printed
every reading and the explanation table. The goal can have no systematic effect in that model, and F1 and F7 correctly
read "not assessable (no clean effect to remove)". Even so, the run gave:

- F2: estimate 0.000 nats, reading "equal words reproduce the goal effect", mapped to semantic priming "supported";
- F10: estimate 0.05, reading "as much", mapped to failed inference "disfavoured";
- F11: estimate 0.072 separations, 95% interval 0.061 to 0.082, p = 0.001, reading "the goal moves the pre-action state
  toward success", mapped to belief distortion "supported" and residual distortion "disfavoured";
- F6: was gated out, but its estimate of 0.000 nats had p = 0.001.

The fixture has only 2 held-out LS items and 2 held-out worlds, so its intervals mean nothing. The reading logic is the
same code that will run on Qwen3-8B, though, and these paths are reachable there.

**Placebo simulation.** I simulated cluster differences of the form true direction plus isotropic noise, in 4,096
dimensions with 64 clusters, and fed them to `stages.placebo` and `stages.reliability` (item 1).

## Status of the first review's findings

**Finding 1 (blocking), state route.** Fixed in design, with new problems. F1 and F7 are now reported as code sharing
and mapped to no explanation (`explanation_table`; design 7.4). The new F11 reads the goal's shift of the hist_end state
probe. I confirmed that hist_end sits after the task line in SB, so the shift is a real pre-action measure. F10 is the
same-push comparison. I confirmed on a rendered item that the outcome (O) and action-shown state question (FCA) prompts
share every token through "Action: ...\n\nQuestion: ", and that the push uses only the action roles in both
(`state_push`, `roles=ACTION_ROLES`). The action-free forced choice under both goal lines is now captured and scored.
The remaining problems with F10 and F11 are items 2, 3 and 4 below.

**Finding 2 (blocking), F2.** Fixed in design. F2 is the size comparison on the same held-out items, the identity is
stated in 7.3, and `role_perp_mention` and the gain factor are reported as geometry. The new F2 lost the effect-presence
gate the old one had, though (item 2).

**Finding 3 (blocking), F5 and F6.** Fixed. I rendered the unrelated questions for item 70. They are the neutral H0
prompt (task "explore the house") with the question replaced by "is box 1 in the library?" and "is box 1 in the
porch?". Neither the goal nor the action bears on them, and the true answers are balanced. The F5 polarity gate is
implemented as written, H0 is included, and F6 is gated on the yes push moving the unrelated questions by at least 1 nat
(lower bound). One caveat remains (item 3, and the minor notes).

**Finding 4 (blocking), evidence direction.** Fixed. The label-slope gate and the label positive control are
implemented. F3 is the difference-in-differences ratio of sums, gated on the legitimate excess. Its null controls are on
the wrong estimand (item 5).

**Finding 5 (major), mapping.** Fixed:

- F8 is now read on behaviourally unregistered k8 pairs, with at least 15 pairs.
- The SB residual-distortion verdict needs F11 to read "unmoved" and a positive goal effect on internally registered
  failures.
- LS residual distortion is not mapped.
- Table 1 and 7.4 now agree.
- F4 carries the joint cosine rule.

The F1/F4 incoherence is gone, because F1 is no longer mapped.

**Finding 6 (major), nulls and reliability.** Reliability is fixed. The placebo is implemented but is not a null
(item 1).

**Finding 7 (major), LS rule-sentence contrast.** Partly fixed, and the response says so. `state_h0` is added and F1 is
reported under it. The LS belief probe is now H0 against Hn, which swaps one confound for another (minor notes). The LS
measures are descriptive or unmapped, so this is acceptable.

**Finding 8 (major), G1, G6 and smoke gating.** Fixed. G1 and G6 are reported. The smoke writes `"pass"` under the
stated tolerances, and `main` refuses unless every model in the plan has a passing smoke report.

**Finding 9 (major), resume.** Fixed. `resume MODEL`:

- refuses while `IV2-<model>` is queued or running;
- refuses when both s2 DONE markers exist;
- cancels the pending `IV2-an-<model>`;
- logs a RESUBMIT line;
- resubmits the GPU job and a new afterok analysis.

The `already` pattern does not match RESUBMIT lines, as intended.

**Finding 10 (major), cost.** Fixed. Section 9 and `project_cost` use about 11,000 tokens per second and include load and
the dirs stage. The default limit is 7 hours. The row counts (27 and 12 for LS, 15 and 8 for SB) match `run_s2_job`.

**Finding 11 (major), precision and family.** Mostly fixed. All eleven tests always enter Holm (missing ones with p = 1),
and equivalence readings use 90% intervals. Precision is a back-of-envelope estimate, not the requested simulation; for
an exploratory study I accept it. F9's eligibility rule is unchanged and acknowledged.

**Minor findings 12 to 14.** Addressed as the response table says. I checked the q_rec de-duplication, F10 being
restricted to k1 to k8, stage-0 prompts in the stated condition being limited to what PA-SB defines, the leakage test
covering both stimulus sets and every saved array, the per-pair shift counts and the corrected environment record. The
tokenizer check covers 33,751 prompts: 127 × 73 LS and 240 × 2 × (4 × 11 + 7) SB, which matches the code.

## Held-out integrity and leakage: no problem found

I looked specifically for any way a treatment contrast or a held-out unit could enter a choice:

- **Layer choice.** Localization uses only the first 32 training LS items and 32 training worlds. It does choose ℓ\* on
  the goal contrast itself, but on training items only. The held-out G3 gate then checks the site on held-out items.
- **Directions, midpoints, placebos and steering.** These come from `load_vectors(... u in train ...)`. The yes-push
  scale uses training goal pairs.
- **Probes.** Probe rows are training records, and the probe layer is chosen by grouped cross-validation on training
  clusters. No probe is fitted on a goal contrast: the SB state probes use the neutral line only, and the LS probes use
  neutral or level-0 rows.
- **Held-out records.** These are only scored, at the layer chosen on training data.
- **Stage 2.** It touches held-out units only.
- **Splits.** The LS splits share no object. SB members of a pair share a world seed and therefore a split.
- **Leakage test.** It scrambles every held-out capture of both stimulus sets and checks every saved array. It passes.
- **Behaviour-defined subsets.** F8 and F9 condition on behaviour or probe scores of held-out pairs. That is the
  definition of those tests, not leakage.

## Blocking findings

### 1. The sign-flip placebo carries the true direction, so G4 fights the reliability gate

`stages.placebo` multiplies each cluster's mean difference by a random sign and averages:

$$
p = \frac{1}{n}\sum_{i=1}^{n} s_i\,\delta_i, \qquad \delta_i = \mu + \varepsilon_i .
$$

Here $\mu$ is the true mean difference and $\varepsilon_i$ is cluster $i$'s deviation from it. Expanding,

$$
p = \frac{1}{n}\Bigl(\sum_i s_i\Bigr)\mu + \frac{1}{n}\sum_i s_i\,\varepsilon_i .
$$

The first coefficient is of order $1/\sqrt{n}$, the same order as the noise term. So the placebo's cosine with $\mu$ is
not small. It grows with the per-cluster signal-to-noise ratio, which is the very quantity the reliability gate rewards.
The first review's description ("same covariance as the estimate but no mean signal") is true only in expectation over
signs. Any one realised placebo contains $\mu$ with a random weight.

The simulation used 64 clusters in 4,096 dimensions, with noise norm per cluster set by the signal-to-noise ratio
(SNR, the norm of $\mu$ over the per-cluster noise norm). It gave:

| SNR | Split-half reliability | Median cosine of placebo with true direction | 90th percentile | Median squared cosine |
|---|---|---|---|---|
| 0.25 | 0.67 | 0.17 | 0.40 | 0.03 |
| 0.5 | 0.89 | 0.35 | 0.66 | 0.12 |
| 1 | 0.97 | 0.59 | 0.87 | 0.35 |
| 2 | 0.99 | 0.83 | 0.96 | 0.69 |

The projection patch removes the component along $\hat p\hat p^{\top}$, so the placebo removes roughly the squared
cosine times what the real direction removes. Take a reliable direction (reliability 0.9 or more) that removes 0.6 of
the effect. Its placebo will often remove 0.1 to 0.4. G4 requires the placebo's whole 95% interval to lie inside ±0.15.
F1, F3, F4 and F7 will therefore often read "not assessable (a placebo ... removes part of the effect)", and whether
they do depends on one fixed random sign vector.

The risk is greatest for the most systematic contrasts. The LS state direction is the same rule sentence changed in
every item, and the label-evidence direction is the same label wording. This failure does not create false verdicts,
but it voids the primary removal tests by lottery, and prediction 1 (G4 passes) would be scored on that lottery. The
centred version (below) gives a median cosine of about 0.01 at every SNR.

**Fix.** Sign-flip the centred cluster differences, so that

$$
p = \frac{1}{n}\sum_{i=1}^{n} s_i\,(\delta_i - \bar\delta),
$$

or equivalently project $\bar\delta$ out of the placebo. Add a test that the placebo's cosine with the direction is
near zero on a planted high-SNR family.

### 2. The rewritten mapped tests have no gate requiring an effect or a working intervention

The first version gated F2 by G2, the clean-effect gate. The size comparison that replaced it has no gate at all. When
both the goal level-0 effect and the card effect are near zero, their difference sits inside ±0.25 nats, F2 reads
"equal words reproduce the goal effect", and semantic priming is "supported". The tiny-model run shows exactly this.
Even when an effect exists, an absolute ±0.25-nat margin on a small goal effect cannot show reproduction.

F10 has no gate either. If the push at the action roles moves neither readout, which happens whenever the action
positions at ℓ\* do not carry the outcome difference, both ratios are near 0. F10 then reads "as much" and failed
inference is "disfavoured". The tiny-model run shows this too. F10 has two further unguarded weaknesses:

- **Denominators.** F10 divides by the two clean gaps (success minus failure). Under failed inference the outcome gap is
  small by hypothesis, so the ratio is unstable exactly where the test matters.
- **Direction quality.** The state direction behind the push has no reliability or placebo gate in F10.

F5 likewise has no gate that the action-roles goal steering does anything. The stage-2 steering sufficiency ("steer_goal"
in each cell) is measured at all site roles, including q_obj and q_rec. The F5 and F6 steering is at the action roles
only, and nothing measures whether it reproduces any of the goal effect. If the push is weak, Y and L are both tiny.
Then a significant tiny Y with $Y \ge L$ reads "generic yes push".

**Fix.**

- Gate F2 on the goal level-0 effect in its cells (G2: 95% lower bound above 0.25 nats). Read "reproduce" from the
  card-over-goal ratio, for example with a 90% interval inside 0.8 to 1.25, as well as from the nats difference.
- Gate F10 on two conditions: both clean gaps need 95% lower bounds above 0.25 nats, and at least one of the two
  gap-ratios needs a 95% lower bound of at least 0.3 (the push works). Add the state direction's reliability gate.
- Gate F5 and F6 on the action-roles steering reproducing a stated share of the goal effect. This needs one more
  stage-2 row: the action-roles steering on the swapped prompt of the pair cells.

### 3. Readings fire on significance without a minimum size, worst for F11

F11's reading checks Holm rejection before equivalence. A shift of 0.07 separations, with an interval entirely inside
its own ±0.15 "unmoved" margin, therefore reads "the goal moves the pre-action state toward success". That gives belief
distortion "supported" and residual distortion "disfavoured" (tiny-model run: 0.072, interval 0.061 to 0.082, p =
0.001).

On Qwen3-8B this is likely, not a corner case. The aligned and swapped prompts differ by one systematic task-line
change, so their hist_end difference is consistent across worlds. Any fixed probe direction with even a small overlap
will produce a tight, significant shift with 120 held-out worlds. Residual distortion can then almost never be
supported, because any detectable shift preempts the "unmoved" reading. That is a verdict decided by the test's
structure rather than by the data.

F11 also has no null calibration. The hist_end probe is fitted on neutral-line prompts only and then scored on
aligned and swapped prompts, which lie outside its training distribution. A shrinkage discriminant upweights directions
with low within-class variance, and the task-line identity is constant in the training rows. So the standardized shift
along it can be inflated by components unrelated to the state.

The same order of checks appears elsewhere:

- F6 reads "move" on any significant shift (the tiny run had p = 0.001 at 0.000 nats).
- F5 reads "generic" on any significant positive Y with $Y \ge L$.
- F2 reads "goal role adds" on any significant difference, so a 0.1-nat difference on a 3-nat goal effect would make
  semantic priming "insufficient alone".

**Fix.**

- F11: read "moves toward success" only when the 95% lower bound exceeds the 0.15-separation margin. Read "unmoved" when
  the 90% interval lies inside it. Read anything else as "small or not determined".
- Calibrate F11 against label-permuted probes. Within each training world, swap the success and failure labels at
  random, refit, and score the same aligned-minus-swapped shift. Require the observed shift to exceed, say, the 95th
  percentile of those placebo-probe shifts.
- Give F6 "move" and F5 "generic" a minimum of 0.25 nats (lower bound).
- State in the F2 verdict what fraction of the goal effect the card reproduces.

## Major findings

### 4. F10 tests action-position routing, and it is paired with F8 on a different population

The push changes only the residuals at the action's object and receptacle. The FCA question names the receptacle again
("is the case open or closed?") and can read the state straight from the history. So the state question may depend
little on the action positions, whatever the model does with the state. F10 therefore measures which readout depends
more on the state code at the action positions. "Less" does not uniquely mean failed inference. It also arises if the
outcome reads the state from the history while the state question reads it from the action line.

Three smaller problems:

- **Population.** The failed-inference verdict combines F8, read on behaviourally unregistered k8 pairs, with F10,
  pooled over all k1 to k8 pairs, most of which the model gets right. Failed inference is a claim about the failing
  pairs.
- **Mapping.** "More" (the outcome follows the state code more than the state question does) contradicts failed
  inference more strongly than "as much", yet it maps to "open".
- **Unused data.** The design already captures the pre-action state where F8's probe reads it. A push at hist_end, or at
  the deciding event, along the hist_end state direction would test "represented but not used" directly. Both prompts
  share that prefix too.

**Fix.**

- Compute F10 for the verdict on k8, or on the behaviourally unregistered pairs, and keep the pooled k1 to k8 value as a
  secondary.
- Map "more" to "disfavoured".
- Add the pre-action push (hist_end, along the probe's state direction) as the primary E2 comparison, or state the
  routing limitation in section 12 and Table 1.

### 5. F3's null controls and site gate are on the wrong estimand

F3 is the share of the legitimate excess (level-2 effect minus level-0 effect) removed by the evidence direction. But
`f3["nulls"]` and the G3 site share are computed on the total level-2 cell. A difference-in-differences ratio has a
smaller denominator than the total. So a placebo that removes 0.05 of the total can remove a much larger share of the
excess, and the gate does not see it.

**Fix.** Compute the placebo and random removals, and the full-site share, with the same difference-in-differences
ratio as F3's estimate.

### 6. No planted-effect test covers the SB family or the explanation mapping

The planted tests construct LS records only and assert that F7 to F11 read "not assessable". `test_analysis_runs_end_to_end`
checks only that the analysis runs. Nothing tests F8 to F11's readings or `explanation_table`. These are the code paths
rewritten in response to blocking findings 1 and 5, and the ones that produced verdicts from a random model above.

**Fix.** Add planted SB records with known values:

- registered and unregistered k8 pairs with known probe separations;
- an F11 shift inside the margin, giving "unmoved" or "small";
- an F10 with a dead push, giving "not assessable";
- an F10 with an outcome that ignores the push while the state question follows it, giving "less".

Assert each verdict row.

## Minor notes (not blocking)

- **LS belief probe.** It is now H0 against Hn. These differ by the extra line "look in box 3 ... nothing in it", so the
  probe detects that line as much as the posterior. It is labelled "rule-matched", but it is mention-unmatched. It is
  descriptive only; say so in the probe table.
- **F6 positive control.** The yes push is applied at the answer position at layer 28. The tested steering is at the
  action roles at ℓ\*. The control shows that the unrelated questions can be moved, not that a yes code placed at the
  action site could reach them. "Unmoved" is therefore weaker evidence against a generic yes push than the text
  suggests. F5 carries most of the weight, which is fine.
- **F3 joint rule.** F3 has no cosine joint rule like F4's. If the evidence and state directions are nearly parallel,
  "the legitimate part uses the label's evidence route" also means "shares the outcome code".
- **Queue priority.** The default `--nice=0` is the agent-harm tier in the program's ICE queue tiers. The coordinator
  must set `IV2_NICE`. Making the default the study's tier would be safer.
- **Hash coverage.** `frozen.json` does not hash `directions.py`, `engine.py`, `stimuli.py` or `tokpos.py`. The tag
  covers them; hashing them as well costs nothing.
- **Test count.** The commit message says 15 CPU tests; the file has 14 (13 pass and 1 is skipped without the real
  tokenizer).

## What I checked and found correct

- **Bootstrap and Holm.** The cluster bootstrap, ratios of sums within each draw, Holm over all eleven tests with gated
  or missing tests at p = 1, and 90% intervals for the equivalence readings.
- **F5's content and yes parts.** The split of the steering shifts, the polarity gate (the failure-question gap negative,
  upper bound below 0, at least half the success-question gap) and the inclusion of H0.
- **F3.** The difference-in-differences estimate, the label slope from held-out stage-0 readouts, and the label positive
  control.
- **F10's arithmetic.** The signs (failure member pushed toward open, success member toward closed) and the readouts:
  A-minus-B with the open option first is the log-odds of "open".
- **F8 and F9.** F8's selection of unregistered k8 pairs with PA-SB's pair rule on IV2's own readouts, and F9's strata
  with the number of dropped draws reported.
- **Mapping and gates.** The rewritten mapping agrees with Table 1. G1 and G6 are reported.
- **Smoke.** The pass rule and the refusal by `main`; the smoke stays contrast-blind.
- **Resume.** The `resume` command and its refusals.
- **Cost.** The cost model and the stage-2 row counts.
- **Hashes and leakage test.** `frozen --check` passes, and the leakage test covers both stimulus sets and every saved
  array.
