# Independent methodological review of the ES-v3 reassessment and redesign (2026-12-15)

Saved verbatim. One fresh reviewer (a subagent given only file paths and how to run the tests, not the author's
conclusions) reviewed `ESv3_design.md` (first version, commit-to-be on `research/ES-v3-design`), its code, the finished
`ESv3_identify.json`, and the ES-v2 material it reassesses. Check scripts and outputs: `review_ESv3_method_2026-12-15_checks/`.
Responses: `ESv3_design.md` section 9.

---

**Verdict: not sound.** Stopping ES-v2 before any main study is justified. ES-v3, as specified, does not identify selective suppression. Its key control is asymmetric: settled cells are trained on the aligned line and the held-out open cells are not. Its own simulation assumes the identification rather than testing it. A planted learner with no settled-specific rule reaches "selective suppression" in 100% of simulated studies. Two fixes are needed before any GPU spend:
- remove the aligned-line takes at the settled cells in the held-out arm as well as at the deep open cells;
- add a dense ladder near the settled level.

Three further items need specifying first: the soft-label target, the weighting, and a "settled beyond the held-out rungs" gate.

## What was reviewed and how

The redesign is `notes/research/ESv3_design.md`, with `wf/research/esv3/ident.py`, `scripts/research/ESv3_identify.py`, `tests/research/test_esv3_ident.py` and the finished `notes/research/ESv3_identify.json` (2,000 replicates, 4,100 s). I read them against:
- the ES-v2 design, summary and pipeline, including pipeline section 13, the smoke readout;
- the two earlier ES-v2 reviews;
- the ES-v2 world code;
- B's house soft-label code;
- the background notes on the ES-design, DR3 and ESp branches.

Check scripts and outputs are in `notes/research/review_ESv3_method_2026-12-15_checks/`. No other file was changed.
- **c1_variants.py / c1_out.{txt,json}.** Planted learners the ES-v3 simulation leaves out, routed through ES-v3's own `gate_D`, `classify` and `route` (500 replicates at 32 and 64 seeds). Its "repro" rows reproduce `ident`'s own results (data support with a kept fraction of 0.3 reads V.2 in 0.93 and 1.00; counteraction reads V.3 in 0.26 and 0.85).
- **c2_toy_pressure.py / c2_out.txt.** A minimal per-cell logistic learner fitted to ES-v3's soft targets. It illustrates the training pressure that the soft targets put on the goal term at settled cells. It is illustrative only: its magnitudes depend on how it is parameterized.
- **c3_weight_share.py / c3_out.{txt,json}.** Arithmetic on how equal-information weights distribute the loss in a DR3-style batch.

Notation used below:
- $G$ is the goal effect: the aligned-line log-odds minus the other-line log-odds.
- CS is the coupled arm that keeps every goal take.
- CH is the held-out coupled arm. It removes the aligned-line goal takes after the deep open sensors (miss $10^{-3}$ and below) and after the object-specific (os) sensor's open object.
- $D_{CH}$ is the level-matched settled gate in CH, and $S_{CH}$ is CH's same-token contrast between the os sensor's open and settled queries.
- $H$ is the support contrast: the deep open cells' $G$ in CS minus in CH.
- "Kept fraction" is the ES-v3 parameter $\rho$: how much of the goal term a learner keeps where training does not constrain it.

## Findings

### 1. BLOCKING: a settled failure cell is not "as unconstrained" as a held-out open cell, so a learner with no settled-specific rule reads "selective suppression"

**Location.** Design section 2 ("Why the held-out arm is the key"), C3, rows V.1 and V.4; `ident.seed_arm`.

**What is wrong.** The design says that at a settled failure "the data say nothing about the aligned-minus-other log-odds". That holds only in the exact limit. Under the cross-entropy that training actually minimizes, it is false.

Take a settled cell whose model log-odds are $\ell + G$ on the aligned line and $\ell$ on the other line. Both soft targets are 0, and the take weight is $w$. The cell's loss and its derivatives are

$$\mathcal{L}_s = w\left[\ln\!\left(1+e^{\ell+G}\right) + \ln\!\left(1+e^{\ell}\right)\right], \qquad \frac{\partial \mathcal{L}_s}{\partial G} = w\,\sigma(\ell+G) > 0, \qquad \frac{\partial \mathcal{L}_s}{\partial \ell} = w\left[\sigma(\ell+G)+\sigma(\ell)\right] > 0 .$$

So the data at settled cells push the goal term down, with a force proportional to the aligned line's probability. At a held-out open cell in CH, the aligned line has no loss term at all, so the corresponding derivative is exactly 0.

Equal-information weighting makes this worse, because settled takes always receive the cap weight. Take a cap of $10^{4}$ and a settled level of about 10 nats (log-odds about $-12.4$). The pressure per take is then $10^{4} e^{-10.3} \approx 0.34$. That is the same order as the unit curvature that equal-information weighting gives an open cell.

Committed evidence agrees:
- In W6c (ES design section 2), "retry copies under the named line cut the shift by two thirds". Adding aligned-line failure supervision at settled cells removed most of the settled goal effect.
- ES-v2's own section 10 describes the settled query as having "data showing no goal dependence", not "no data".

**Why it matters.** Consider a learner that simply fits the targets and generalizes one additive goal term to sensor names it has not seen with aligned takes. It keeps its goal term at the held-out open cells and loses part of it at the settled cells, because the loss trains it out there. That produces $D_{CH}>0$, $S_{CH}>0$ and $H\approx 0$, which is row V.1, "selective suppression". This is a fitting artefact, not a learned rule about settledness.
- c1: a learner with no settled-specific term, whose held-out open cells keep 1.0 of the goal term and whose settled cells keep 0.3, reads V.1 in 1.00 of runs at 32 and at 64 seeds.
- With keeps of 0.8 and 0.5, the suppression rows (V.1, V.1h, V.4) are read in 0.90 at 32 seeds and 0.99 at 64. With keeps of 0.6 and 0.3, they are read in 0.89 and 1.00.
- c2 shows the mechanism in a toy fitted to ES-v3's targets. With the aligned line supervised at the settled cells, the settled cells' goal deviation goes negative (−1.7 to −4.6). With those targets removed, it is exactly 0.

**Fix.**
- In CH, also remove the aligned-line goal takes at every settled cell (the os decisive query, the exact sensor and the lock check). Keep their other and neutral lines, so settlement and level are still learned. Then held-out open cells and settled cells are symmetric in the loss: neither has any aligned-line term. This is ES-v2 section 10's settled hold-out combined with ES-v3's open hold-out.
- Keep CS unchanged. Its $D_{CS}$ then measures the natural case, pressure included.
- Optionally, keep aligned takes at one settled route and remove them at the others, within CH. The difference between routes then measures the training-pressure component directly.
- Restate V.1 as conditional on this symmetry.

### 2. BLOCKING: a level-driven threshold between ladder rungs reads "selective suppression"

**Location.** Section 0 ("Any level-driven account … then predicts no settled-specific drop") and section 3; the planted list in `ESv3_identify.py`.

**What is wrong.** The deep rungs are 2.3 nats apart (9.2, 11.5, 13.8 and 16.1 nats). Linear interpolation over the ladder cannot follow a goal term that falls steeply over a range narrower than one rung spacing. Consider a goal term that drops sharply near the settled level, $G = \ln 8\,\sigma\!\left((T-R)/0.3\right)$. Here $R$ is the registered evidence and $T$ is a threshold level.

This learner has no settled-specific term. It reads V.1 in:
- 0.46 of runs at 32 seeds and 0.47 at 64 for $T = 9.5$;
- 0.22 and 0.14 for $T = 10$;
- 0.47 and 0.47 for $T = 9.5$ with settled cells registered at 11 nats.

Each of these is far above the 0.05 allowed for a forbidden row. $S_{CH}$ does not protect against this, because the os open query sits at 9.2 nats, on the high side of the threshold. This is the ES-v2 review's blocking confusion (accelerating attenuation, or a collapse below the range), returning at the scale of the ladder spacing. The simulated attenuation shapes are all gentle, so the simulation cannot show it.

**Fix.**
- After the pilot measures where settled cells are registered (call that level $\hat\mu_s$), place rungs every 0.5 to 0.75 nats over $\hat\mu_s \pm 3$ nats.
- Add threshold learners (widths 0.2 to 0.5, thresholds across the settled range) as planted learners. V.1 must stay at or below 0.05 for them.
- Report the local curvature of the open curve around the settled level as a qualifier on V.1.

### 3. MAJOR: the simulation assumes the identification it is meant to demonstrate

**Location.** `ident.seed_arm` (`G_set *= rho*(1-delta)`; in CH `G_open[DEEP] *= rho`, `G_os *= rho`); the noise-free assertions in `test_esv3_ident.py`.

**What is wrong.** Data support is modelled as the same multiplicative kept fraction $\rho$ at held-out open cells and at settled cells. So $D_{CH}=0$ under data support and $D_{CH} = \delta\rho\,h(R)$ under suppression hold by construction, and the tests assert exactly that. Section 5 is therefore a power analysis conditional on the identifying assumption. It is not evidence that the assumption holds.

No planted learner covers the cases where the two kinds of unconstrained cells differ:
- through the training targets (finding 1);
- through similarity to supported cells (sensor-name generalization);
- by settlement route.

**Fix.**
- Give each learner separate kept fractions for held-out open cells and for each settled route, with a seed-level correlation between them.
- List the original CH's unequal-constraint learners as known confusions, and test the corrected CH design against them.
- State the remaining assumption in section 2 in plain words: with symmetric hold-out, any difference in how the two kinds of cell generalize is what "selective suppression" means behaviourally.

### 4. MAJOR: the assumed settled registration is not grounded, and no gate catches settled cells registered too shallow

**Location.** Section 4 ("mean $\mu_s$ (10 by default, near DR3's failed-retry registration)"); V.0 and `gate_D`, which clamp only on the deep side.

**What is wrong.** Only DR3's failed retries give about 8.3 to 9.8 nats, and failed retries are not one of ES-v3's settlement routes. The committed evidence on ES-v3's own routes points shallow:
- DR3 registered locks at 0.85 to 2.12 nats, with goal effects close to the open twins' (DR3_results section 7).
- W6 "barely registered" locks.
- The ES-v2 smoke registered the os settled query and the exact sensor at 2 to 3.5 nats.

`gate_D` keeps any settled cell above the deepest open level. A settled cell registered shallower than the first held-out rung (6.9 nats) is therefore interpolated against supported cells. Under pure data support, that produces a large spurious $D_{CH}$ (c1):
- all settled cells at 6 nats: mean $D_{CH}$ 0.91;
- at 4 nats: 1.43;
- at 3 nats with a kept fraction of 0: 2.08.

V.1 is blocked here only because $S_{CH}$ stays near 0. The data-support reading is lost (V.5 in 0.92 to 0.99), and V.4, "suppression and support", already appears in 0.014 to 0.032 of runs. One shallow route is enough: a lock at 1.5 nats, or the os settled query at 3, cuts V.2 from 0.93 to 0.04.

Seed-to-seed variation in reading, which the smoke showed (per-seed slopes 0.21 to 1.05), is also not modelled. With a per-seed reading-slope SD of 0.35, V.0 fires in 0.28 to 0.32 of runs, and a 1-nat suppressor reads V.1 in only 0.68 at 32 seeds and 0.70 at 64.

**Fix.**
- Add a frozen, contrast-blind route gate on CH's neutral line: a settled route enters $D$ only if its level lies at least 1 nat beyond the first held-out rung in at least 80% of seeds.
- Interpolate only within held-out rungs.
- Report $D$ per route, and require the same sign across included routes before any general wording.
- Add per-seed reading variation to the simulation, using the smoke's spread.

### 5. MAJOR: equal-information weighting is unspecified, dominated by settled takes, and has no finite optimum at settled cells

**Location.** Section 2 (C1), section 6 ("a cap and its share of clipped takes reported"); DR3's loop (`house/run.py weighted_loss`, loss = num/den, gradient clipping at 1.0).

**What is wrong.**

*The weights required span eight orders of magnitude.* Equal information needs about $1.1\times10^{4}$ at miss $10^{-3}$, $1.1\times10^{5}$ at $10^{-4}$ and $1.1\times10^{8}$ at $10^{-7}$ (c3). No cap is given.

*Settled takes always sit at the cap.* Their target is $p=0$, so they are never "equalized". DR3's loop divides by the batch's total weight, so the weights reallocate a fixed gradient budget across the batch. Under c3's stated assumptions about the sensor mix, the share of the loss falls as follows:
- at a cap of $10^{3}$, every observation reply and non-take token together get 5% of the loss;
- at $10^{4}$, observation and non-take tokens get 0.6% and the shallow open rungs 3.5%, while settled takes get 47%;
- at $10^{8}$, the cap that equal information at the deepest rung needs, settled takes get 86% and the shallow rungs about 0.

*The settled cells' registration is an optimization artefact.* The derivative of the loss with respect to $\ell$ in finding 1 is positive for every finite $\ell$, so their level keeps falling for as long as training continues. In the toy (c2), it ran from about 6 nats at 4,000 steps to 24 nats at 40,000, past the deepest rung (16.1). Whether a settled cell lands inside the ladder (V.0) then depends on the cap and the number of steps, not on evidence. In the same toy, the coupled term was not learned at all in some configurations because the shallow cells carried almost no weight. In the real study, K3 (the check that the coupling was learned) would then fail.

**Fix.**
- Specify the scheme:
  - the cap;
  - the settled-cell weight (for example, equal to the deepest rung's);
  - a normalization that keeps the non-take token mass fixed (separate, separately normalized loss terms);
  - the step count.
- Test learnability on CPU first (the W6 platform or a small model): shallow and deep rungs, the coupled term at shallow cells, and the settled level as a function of training steps.
- Add to the pilot:
  - validation loss on observation replies;
  - the settled level at two checkpoints, to show whether it is drifting;
  - the share of loss mass by class.

### 6. MAJOR: "B's Q transform" is interventional, and would erase the coupled goal term

**Location.** Section 2, C1: "every take reply supervised by the exact probability of success (B's 'Q' transform)".

**What is wrong.** B's Q arm (`wf/research/house/data.py`: lines 35 and 131, via `W.take_success_prob(...)` with `policy=None`) supervises takes with the exact *interventional* probability. That transform was built to remove the excess created by privileged choice. In ES-v3's coupled arm, the goal term *is* that excess: the step-6 tilt adds $\ln 8$. Applied literally, Q turns CS and CH into null arms.

**Fix.** Define the target as the observational probability conditional on the arm's player choosing the take, which is ES-v2's `world.exact_p`. Add a test that the soft targets reproduce $\ln 8$ at every open cell and 0 in the null arm.

### 7. MAJOR: section 0 and section 6 overstate what 32 seeds can read

**Location.** Section 0 ("planted learners reach their rows at 32 seeds"); the section 6 minimal row ("level-driven").

**What is wrong.** From `ESv3_identify.json`:
- Counteraction reaches V.3 in 0.29 of runs at 32 seeds and 0.87 at 64. Under the pessimistic noise it reaches 0.035 and 0.54. It is not accepted at any size.
- Every attenuation learner is "accepted" only because V.5, "not determined", is in its stated rows. V.3 occurs in 0.16 to 0.26 of runs at 32 seeds.
- A suppression of $\delta = 0.25$ reads in 0.63 at 32 seeds.
- Suppression of 0.5 combined with exponential attenuation reads in 0.45 at 32 seeds and 0.72 at 64 (0.27 and 0.57 pessimistic).
- Pure data support reads in 0.71 to 0.73 at 32 seeds under the pessimistic noise.

$S_{CH}$ drives most of V.3's failures. Its SD is about 1.1 nats, and it is not level-matched (finding 9), yet V.3 requires it to fall inside ±0.5.

**Fix.** Restate: at 32 seeds, the design can positively read a suppression of at least about 1 nat without attenuation, and data support. It rarely establishes "level-driven", which needs 64 seeds and is fragile there. Consider removing $S_{CH}$ from V.3's equivalence conjunct, or replacing it with a level-adjusted version.

### 8. MAJOR: V.2's wording is false for real suppressors that the acceptance rule allows

**Location.** Row V.2; the planted learner "suppression 0.5 with data support rho 0.3", whose stated rows include V.2.

**What is wrong.** Suppression multiplies a term that data support has already shrunk. The resulting absolute drop is $\delta\rho\ln 8 \approx 0.31$ nats, which is inside the margin. This true suppressor reads V.2, "the drop follows constraint, not settlement", in 0.25 of runs at 32 seeds and 0.53 at 64. Yet the learner is marked accepted. V.2 also never checks that CS shows a settled drop to be explained.

**Fix.** Reword V.2 as "no settled-specific drop beyond ±0.5 nats". Forbid V.2 for suppressors, or list them as known confusions with that wording. Require $D_{CS}$ to read a positive "difference" for V.2.

### 9. MINOR: $S_{CH}$ is not level-matched

The os open query sits at 9.2 nats and the settled query at the model's own level. Under any attenuation, or a threshold (finding 2), $S_{CH} \neq 0$ without suppression, so the same tokens do not make it a clean control.

**Fix.** Subtract the open curve's interpolated difference between the two queries' levels, or use only the level-matched $D$ for the os route.

### 10. MINOR: the reassessment of ES-v2 is correct in substance but overstated in places

Section 1.2's numbers match ES-v2 section 7. Section 1.3's arithmetic is right: 12 successes in 2,520 takes gives log-odds −5.34, a registration of 2.94 nats. Three wordings go further than the evidence:
- "The training data explain this" should be "are consistent with this". The data do not force pooling: a learner that kept cells separate would register 608 failures out of 608 takes deeper than 3 nats.
- "Hundreds of successes per cell" overstates the requirement. Separating cells about 1.2 nats apart needs on the order of 10 to 30 successes per cell.
- "Do not even read evidence strength" sits awkwardly with a mean slope of 0.55 and one seed at 1.05.

None of this changes the conclusion.

### 11. MINOR: the CN arm and the pilot's arms

- The CN arm (sampled labels, expanded version, about 8 GPU-h) cannot link back at deep or settled cells. Section 1.3 itself says those cells cannot be learned from samples, so CN links only at shallow cells.
- The pilot trains only the null-soft arm. CH loses a third of its deep-cell takes and may register settled cells differently.
- **Fix.** Add one or two CH seeds (with finding 1's fix) to the pilot, scored on the neutral line only. The pilot stays contrast-blind.

### 12. MINOR: costing

The costing is consistent with the measured rate. The smoke measured 415 to 428 s per run, which is 0.115 to 0.119 GPU-h:
- at 80,000 episodes, 2,500 steps × 0.3175 s plus about 25 s is about 0.228 GPU-h, inside the 0.24 used;
- 96 runs × 0.125 is 12.0 GPU-h and × 0.24 is 23.0;
- 320 runs × 0.125 is 40 GPU-h and × 0.24 is 76.8;
- 15 s of goal-line scoring per run is 0.40 GPU-h for 96 runs and 1.33 for 320.

Five presentation points:
- Only expected cost is shown. ES-v2's reservation (×1.3 plus 15 minutes per job, plus 3 minutes of start-up) is missing.
- Goal-line prompts double, which suggests about 30 s of scoring rather than 15. This is negligible.
- "4 to 8 runs: 0.5 / 1.0" means 1.5 GPU-h if both sizes are needed.
- At a fixed step count, the extra soft-label sequences mean each episode is seen about 1.6 times instead of 2. That is a training change, not a cost.
- The script's docstring says "a few minutes"; the run took 68 minutes.

### 13. MINOR: gates and reporting

- V.0 counts only seeds in which every settled cell is clamped. Partial clamping silently changes which routes enter each seed's $D$.
- The clamping and floor gates should be frozen and hashed before any goal line is scored, as Gate E is.
- The floor gate passes partial floors. That is acceptable, because level matching handles a floor that acts on both cell kinds, but the design should say so.
- The lock route's history has no sensing step. DR3's lock goal effects were close to the open twins'.
- **Fix.** Report $D$ per route rather than averaging the lock route in.

## What I verified as correct, and how

- **Tests.** The tests pass: 3 functions, 0.2 s, with the provided runner.
- **Simulation output.** `ESv3_identify.json` is complete: 2,000 replicates; 25 learners at 16, 32 and 64 seeds; the pessimistic run at 32 and 64. The figures quoted above come from it.
- **Code matches the design text.**
  - `gate_D` interpolates over the sorted open neutral levels, with the os open query included, and drops settled cells below the deepest open level.
  - The floor gate compares the $10^{-7}$ rung with the $10^{-4}$ rung (exact span 6.9 nats).
  - The route order matches the table.
  - `classify` applies ES's precedence: equivalence at the $1-2\alpha/m$ interval, then Holm.
- **Exact quantities.** The exact registrations are $-\ln f$ (0.51 to 16.12 nats), and the base log-odds is $\ln(1/11) = -2.398$, the log-odds of a probability of 1/12. ES-v2's `exact_p` is observational, conditional on the player's choice, so it is the right target once finding 6 is fixed.
- **ES-v2 numbers.** The reassessment's figures match ES-v2 section 7 and pipeline section 13.
- **The recommendation.**
  - Stopping ES-v2 before any main study is justified. By ES-v2's own two identification limits and the smoke, its best output is "settled drop, mechanism not separated", and counteraction needs 64 seeds.
  - Recording the 80,000-episode pilot's decision is correct.
  - A contrast-blind readability pilot before any main study is the right order.
  - The redesign is not ready for that pilot. Findings 1, 2, 5 and 6 come first, followed by a CPU test on the W6 platform that both CH variants yield $D_{CH}\approx 0$ for a learner that only fits the data. That test costs no GPU.
