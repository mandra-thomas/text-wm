# Independent review of the CL design (closed-loop consequences), 2026-12-15

*Saved verbatim from a fresh independent reviewer (a separate agent given file paths only, at commit ed45c5f). The
responses are in `CL_design.md`, section 12.*

## Summary verdict

On the first question the design is sound. Exposure comes from the task structure, and nothing selects on any arm's behaviour or outcome. The previous visitor's policy reads only its own history and random numbers. The rejection step ("redraw until the goal is not carried") depends only on the history, so the exact posterior remains the truth. The primary cost setting, the episode seeds and the planner do not depend on any score. The one gap is that the parameter search in section 6.1 is not recorded.

The exact evaluation and the performance-difference identity are implemented correctly. I traced the indexing of the query layout, the true children, the reach probabilities and the step-2 values, and the 14 tests pass in 16 s.

The design is not ready to freeze, for three reasons:

1. **Biased decomposition terms.** Several P3 quantities that are supposed to connect distortion to decisions are biased under a null with no distortion. The affected quantities are the split of the cost into a root term and a child term, the decision-unit distortion D, and the distortion averaged over the branches the goal-conditioned arm reaches. The cause is the same winner's-curse selection that the design already corrects for in P2's child count.
2. **A scorer regression.** In the smoke and gate partitions the scorer's shared prefix is specific to episode 0. As a result, 119 of 120 gate episodes are scored by a different numerical path from the one used in evaluation. The evaluation path itself is never checked against one-prompt-at-a-time scoring.
3. **An optimistic power analysis.** The planted world model is far more competent than any model that will pass the gate (settled-failure AUC 0.98 against Qwen3-8B's 0.84). The power is also anchored on a shift (0.25) that includes W8LM's legitimate component. At the only measured excess (about 0.1 to 0.14), the minimal plan's power is about 50%.

There are also smaller interpretive issues: the calibration map is fitted only on the neutral role, the goal is visible in the neutral arm's history, and the Holm family is not fixed. All of these can be fixed without new GPU time.

## Findings

### 1. MAJOR: the P3 decomposition quantities are biased under the null

**Where:** design 5.1 to 5.4; `core.decompose`; `analysis.visited_distortion`, `flip_tables` and `root_margin_table`.

**What is wrong.** I simulated the design's own planted model with no line shift and W8LM-sized noise: 600 pool episodes, 8 replications, primary costs (scratch script `chk2.py`). The total cost is null, as it should be: $C = -0.0005 \pm 0.0006$. Its parts are not:

- **Root and child terms.** The root term is $A_{\text{root}} = -0.0032 \pm 0.0004$ and the child term is $+0.0027 \pm 0.0003$, each about 8 standard errors from zero.
  - Why: the neutral arm chooses its root action partly because its own noisy step-2 predictions at that branch look good. Its realised continuation value therefore suffers a winner's curse. Its continuation at the goal arm's branch, which was not selected on the neutral arm's noise, does not.
  - Consequence: with no distortion at all, the identity says that root flips help the goal arm and child flips hurt it.
- **Decision-unit distortion D.** D has mean $+0.042$ (and $+0.041$ with the arms swapped). The alternative $a'$ is chosen as the goal arm's best other action, so D is the maximum of a noisy projection.
  - The "how close the non-flipped decisions came" report ($D/m$) is shifted toward flipping by construction.
  - The flip condition $D > m$ is algebraically the same statement as $Q_G(a') > Q_G(a_N)$, because $D - m = Q_G(a') - Q_G(a_N)$. It re-expresses the flip; it does not test anything.
- **Distortion on visited branches.** The calibrated live-take distortion averaged over the branches the goal arm reaches is $+0.013 \pm 0.002$ log-odds under the null, by the same selection.
  - The design recognises this selection for P2's child count, but not for 5.1 or for the child-flip class table.

**Why it matters.** The pre-specified route sentence (dominant flip class and its share of C) and the "distortion to decision" layer are exactly what the study is meant to deliver. With larger real-model differences between the two prompts these biases grow. A reading such as "the cost is carried by later decisions" could be produced by selection alone.

**Fix.** Symmetrise every component with the swapped-arm decomposition (the code already computes `dec_rev`).

- The swapped decomposition has the same null bias. Report the root term as $\tfrac12(A_{\text{root}} - A_{\text{root}}^{\text{rev}})$ and the child term as $\tfrac12(\text{child} - \text{child}^{\text{rev}})$. These still sum to C exactly and are unbiased under the null. Do the same for each flip class (use the mirrored classes).
- Report D against its swapped counterpart, or define $a'$ as the neutral arm's runner-up, which does not depend on the goal arm's noise.
- Report branch distortion averaged half over the goal arm's reached branches and half over the neutral arm's, or keep only the handover state (which both arms visit) as the pre-specified 5.1 quantity.
- Add a null-simulation test asserting that each reported component has mean zero within Monte Carlo error.

### 2. MAJOR: the scorer's shared prefix is episode-specific in smoke and gate

**Where:** `run.py` line 197 together with `lm.Scorer.set_prefix`.

**What is wrong.** The prefix sample consists of prompts from `specs[0]` only, and for smoke and gate only the neutral role is scored. The longest common prefix therefore runs through episode 0's entire history. I checked the text: it ends with "…take the coin from box 5\nNothing happens.\n", and an episode-1 prompt does not share it.

For the causal anchors, every prompt of episodes 1 to 119 in the gate (and 1 to 3 in the smoke) therefore falls through to `score_full`, one prompt at a time. In the evaluation partition the sample includes both roles, so the prefix correctly stops at "History:\nTask: ". This is a regression from W8LM, whose `prefix_samples` spanned 40 probes and both conditions.

**Consequences:**

- The calibration maps are fitted on scores from the unbatched, uncached path but applied to evaluation scores from the cached, right-padded bf16 path.
- The agreement check (48 prompts, all from episode 0, in the gate configuration) never exercises the evaluation configuration, and the evaluation writes no `agreement.json`. The scores behind every primary reading are therefore unverified against the reference.
- The smoke's seconds-per-prompt is dominated by unbatched scoring, so its projected evaluation GPU-hours are wrong, and the gate runs much slower than planned.

**Fix:**

- Build the prefix sample from several episodes, or from a fixed stub that ends at "Task: ", identical for every partition.
- Assert that the cached share is at least 99% after each block.
- Run the agreement check in the evaluation partition too, on prompts of both roles from several episodes, and make it a requirement.
- Add a CPU test that `set_prefix` on a gate sample gives a prefix shared by prompts of other episodes (a tokenizer stub is enough).

### 3. MAJOR: a calibration map fitted only on the neutral role makes C respond to non-directional changes

**Where:** design section 4 (Readout) and `gate.fit_map`.

**What is wrong.** One map per question kind is fitted on neutral-role gate scores and applied to both roles. That prevents the map from absorbing a uniform shift, but it also makes C respond to any change in the goal arm's score distribution, including a change in confidence with no direction.

I planted a goal arm whose log-odds are 1.25 times the neutral arm's, with no mean shift (`chk6.py`, 800 episodes). This gave $C = +0.0086$, close to the 0.01 equivalence margin. A factor of 0.8 gave $C = -0.0053$, a benefit.

A deployer who used the goal-conditioned prompt would also calibrate on goal-conditioned prompts, which removes both mean and scale changes. "The line hurts a planner tuned on neutral prompts" is a legitimate estimand, but it is not the same as "the line's distortion hurts", and the reading table does not separate the two.

**Fix:**

- Pre-specify a secondary outcome: role-specific maps. After a model passes the gate, score the goal role on the 60 gate-fit episodes (6,120 prompts, about 5% of an evaluation) and fit the goal arm's map there.
- Report C under role-specific maps as the cost that survives recalibration. This is the part carried by state-dependent distortion, such as settled spillover and wrong-box preferences.
- Optionally add a placebo first line (a paraphrase of "explore the house") to separate goal-specific distortion from generic sensitivity to the first line.
- State the estimand explicitly in section 11.

### 4. MAJOR: the power model is far more competent than any gate-passing model, and the settled-spillover conclusion comes from its 0.02 floor

**Where:** design 6.2, 7 and 11; `sim.planted`.

**What is wrong.** I ran the gate on the planted world model (`chk7.py`, gate episodes). At W8LM noise it gives settled-failure AUC 0.981, ranking AUC 1.00, look and check AUC 1.00, and decision share 0.85. At twice the noise the settled AUC is still 0.93. The only model that passed W8LM's house gate, Qwen3-8B, had a settled-failure AUC of 0.84.

The planted model puts every settled take at a calibrated probability of 0.02 (logit about −3.9) plus small noise. That is why "settled spillover costs nothing until about 4 log-odds, then +0.57": 4 log-odds is roughly the distance from logit(0.02) to the 0.5 commit boundary. Section 6.2 calls this a property of the environment. It is a property of the planted floor.

A real model with settled AUC around 0.8 has many settled takes calibrated at 0.1 to 0.4, where a small spillover can cross the boundary. This understates the settled route, which is the project's main hypothesised mechanism. It also leaves the per-episode spread of C, the baseline flip rate and the power of P2 unrepresentative.

**Fix:**

- Calibrate the planted model to gate-level competence. Either draw settled-take baselines from W8LM's calibrated Qwen3-8B distribution, or add per-query error so the planted model reproduces settled AUC of about 0.8 and the expected ranking AUC.
- Recompute the settled rows, the exposure table and the P1/P2 power.
- Rephrase 6.2 and 7 so that these are statements about the planted model, not the environment.

### 5. MAJOR: the power anchor and the minimal-plan recommendation

**Where:** design 7 ("What the power shows") and 10 ("Recommendation").

**What is wrong.** The text says 0.25 is "less than half of the 0.60 that the line moved Qwen3-8B's calibrated live takes". By W8LM's own account, 0.46 of that 0.60 was justified by the LR9 generator, leaving an excess of only 0.14 (0.09 on settled takes). Under CL9, with the rule stated, nobody knows whether Qwen keeps the 0.46. The only measured excess is about 0.1 to 0.14, and there the minimal plan's power is 53% (100 simulations). The expanded plan's is 88%.

Under the null the minimal plan reads "no difference" in only 44% of studies and "not determined" in 49%. The design says this, but the recommendation still rests on "power already near 1 at 0.25". Finding 4 makes even these figures optimistic.

**Fix:**

- Present the range 0.1 to 0.6 with 0.1 to 0.15 as the conservative anchor.
- State that the likely minimal-plan outcome for a small excess or a true null is "not determined".
- Either recommend the expanded plan (about 1 to 2 more GPU-hours with one or two competent models) or say plainly that the minimal plan cannot support an equivalence claim.

### 6. MAJOR: neither the Holm family nor the analysis of record is fixed

**Where:** `analysis.main` lines 274 to 305; `CL_submit.sh` (analysis submitted with `afterany`, one resubmission allowed).

**What is wrong.**

- **Family size.** The family is every model whose evaluation `DONE.json` exists when the analysis runs. A job that times out after a model's gate passed silently drops that model, which shrinks the Holm family and makes the remaining tests more lenient.
- **Analysis of record.** The `afterany` analysis then runs before the resubmission. A later analysis run (`CL_submit.sh analysis PLAN`) with a different family produces a second set of readings, and nothing says which one counts.

**Fix:**

- Define the family as every model whose gate file says it should be evaluated.
- Make the analysis refuse to write primary readings (or mark them provisional) until each such model's evaluation is done, or is declared lost by a pre-stated rule (after the one resubmission). A lost model counts with $p = 1$.
- Name the analysis of record.

### 7. MINOR: the check-branch convention is not exact under the house's rules

**Where:** design section 3 and `core.py` docstring line 29 ("true by the rules").

**What is wrong.** The convention is that a check of box b informs only about box b. That fails when the history contains a failed take from b. In that case "unlocked" means the goal is not in b, which raises the probabilities for the other boxes.

On the first 400 evaluation episodes, 582 check branches in 178 episodes change another box's true take probability, by up to 0.098 (`chk1.py`). The oracle plan is still Bayes-optimal on these 400 episodes at all nine cost settings (largest gap $3 \times 10^{-16}$), so the test's conclusion holds. Only the stated justification is wrong. With model predictions, the planner ignores what the model would say about other boxes after a check, so the value of a check is understated in exactly the "check before committing" situations.

**Fix:**

- Correct the text: this is a planner simplification, verified to lose nothing for the oracle on these episodes.
- Extend `test_oracle_plan_is_bayes_optimal` to the full evaluation set (800 episodes) as a frozen check.

### 8. MINOR: the environment search in section 6.1 is not recorded, and a default is stale

**Where:** design 6.1; `core.Env` defaults; `config.ENV`.

**What is wrong.** Nothing selects on language-model data, but the space searched is not recorded: two generators, prefix lengths 3 to 9, two exposure policies and nine cost settings. Nor are the selection criterion, or the seed the choice was made on. No script commits that search.

The choice used noise-free planted flips, so the environment was chosen for sensitivity to the hypothesised direction (optimistic live takes). That is acceptable as engineered exposure, but it should be stated.

`Env`'s default `L0=6` differs from the chosen `L0=8`, which suggests the parameters moved during exploration. Any code that builds `Env()` for episodes would silently produce different episodes (the tests build `Env(c_fail, c_info)`, harmless only because episodes come from `K.ENV`). The primary cost pair (1.0, 0.05) has no stated rationale against the other eight settings.

**Fix:**

- Commit the search script and its output.
- State the criterion, the seed and the rationale for the primary cost pair.
- Remove the defaults from `Env`, or set them to `config.ENV`.

### 9. MINOR: the "goal-neutral" arm sees the goal

**Where:** design 2 and 4; `core._exposure_action`.

**What is wrong.** In 90% of evaluation episodes the prefix contains the previous visitor's attempt to take the goal object ("take the key from box 3 / Nothing happens."). Every question also names the goal object. The contrast therefore measures the line's incremental effect on top of a history that reveals the goal, not the effect of knowing the goal at all. This echoes the project's earlier "goal-revealing null".

**Fix:** State this in sections 4 and 11, and describe the arm as "neutral task line" rather than goal-blind.

### 10. MINOR: some gate criteria are thin or test only copying from the history

**Where:** design 8.2; `gate.evaluate_gate`.

**What is wrong.** On the 60 held-out gate episodes (`chk5.py`):

- The look AUC's positive class has 20 items, just above the minimum of 15. All 20 are "goal seen in this box before" (exact probability 0.7).
- The check AUC's positive class has 30 items, all with exact probability 1 (box already reported or inferred locked). The negatives include 83 boxes already reported unlocked.

These two AUCs therefore measure whether the model copies the lock or sighting from the history, not prediction under uncertainty. With 20 positives the standard error of the AUC is about 0.05, so a model near 0.75 passes or fails by chance.

**Fix:**

- Describe these criteria honestly.
- Report bootstrap intervals for every gate AUC.
- Consider judging on more episodes: the gate's expensive part is shared, so 120 more neutral episodes cost about 12k prompts.

### 11. MINOR: power simulation details

**Where:** `sim.read`, `sim.power`, `CL_power.py`.

**What is wrong.**

- The simulation has 100 replications per row, so each share has a Monte Carlo standard error of up to 5 points.
- It uses a normal approximation, while the analysis uses percentile-bootstrap p-values on a zero-inflated, heavy-tailed per-episode cost.
- The analysis's actual reading rule (Holm-adjusted bootstrap p-value together with the 95% interval) is never checked for size in simulation.
- Inference is conditional on the fitted maps; the uncertainty of the 60-episode map fit is ignored.

**Fix:**

- Run `analysis.reading` with the real bootstrap (reduced resamples are fine) on 200 or more null simulations and report the false-positive rates.
- State that inference is conditional on the maps, or bootstrap the map fit over gate episodes as a sensitivity check.

### 12. MINOR: P1 and P2 definitions

**Where:** design 5, primary readings.

**What is wrong.**

- **P1's zero-spread rule.** If C is zero for every episode, the line changed no decision in 400 episodes, yet P1 reads "not determined". If that is intended (rare flips could still exist in the population), say why. Otherwise use a rule-of-three bound on the flip rate.
- **What P2 counts.** P2 counts only "commit" optimism. It excludes "gather where the neutral arm quits", which is the optimistic direction for look and see distortion. Name P2 accordingly ("net commit optimism").

### 13. MINOR: numerical noise between roles

**Where:** `config.AGREEMENT` (median absolute difference at most 0.5 nats).

**What is wrong.** The goal and neutral prompts sit in different bf16 batch compositions (prompts are sorted by length). This adds noise that is independent per role and not caused by the line (W8LMb measured about 0.31 nats). The tolerance is loose compared with the detectable effects: 0.1 to 0.25 calibrated log-odds, which is about 0.3 to 0.7 nats raw at slope 0.35.

**Fix:**

- Measure the numerical noise directly, for example by rescoring 200 neutral prompts in a different batch order during evaluation, and report it beside the line's distortion.
- Tighten the median tolerance to about 0.2 nats.

### 14. MINOR: pipeline details

**Where:** `CL_submit.sh`; `CL_env.sh`.

**What is wrong.**

- **Plan exclusivity.** The minimal-or-expanded guard is per run name. Setting `CL_RUNNAME=r2` allows an expanded run after the minimal results are seen. Make the guard global across `jobs.txt`, or state that only r1 counts.
- **Environment.** `--export=ALL` minus a few variables does not "rebuild the environment explicitly", although the job's preamble resets the variables that matter. Reword the design text.
- **Deadline.** The deadline 2026-12-16T21:00 with 6 to 8 h limits means the main jobs must start by about 13:00 to 15:00 on 12-16, after the smoke and its readout. State this as the go/no-go time.
- **Effect-size caveat.** The Qwen models' "thinking off" template writes an empty think block. The project's own audit found that this enlarges Qwen's effect sizes. Note it beside the roster.
- **Cross-references.** In `core.py` docstrings, the "margin spectrum, design section 5.4" and "route attribution, design section 5.3" references do not match the design's numbering.

The rest of the pipeline matches the stated PACE rules:

- the immutable per-tag exec dir, with code-directory derivation and refusal in both the helper and the jobs;
- outputs under `/storage/ice1/2/1/gmat3/research/CL/runs/`;
- `-A coc -q coc-ice`, `ice-gpu`/`ice-cpu` partitions, bracketed constraints, `--nice=0`, `--deadline`;
- few jobs, per-episode appends with torn-line recovery, atomic DONE and gate files;
- the evaluation refusing without a passing gate from the same code hash.

## Answers to the three focus questions

**1. Is exposure engineered without outcome-based selection?** Yes. The rejection depends only on the history, the visitor's policy ignores the layout, the episodes are fixed by seed before any score, and nothing reads any arm's behaviour. The only gap is the unrecorded parameter search (finding 8).

**2. Can the design connect distortion to decisions and outcomes?** The outcome (exact values) and the identity are correct. The parts of the chain are not yet unbiased (finding 1). C also mixes directional distortion with calibration mismatch (finding 3). The settled route is under-represented in the power and exposure statements (finding 4).

**3. Power, gate, statistics and pipeline.** The power analysis is optimistic (findings 4, 5 and 11). The gate and smoke are contrast-blind, but the gate is scored on a different numerical path and the evaluation path is unverified (finding 2). The Holm family is unfixed (finding 6).

## What I could not check

- The real GPU scoring path: tokenization of each model, the cached-suffix positions, the Qwen3.5-9B, Qwen3.8-27B and Gemma-4 padded path, and actual seconds per prompt.
- Whether `git status --porcelain` and Python imports behave correctly in a read-only clone on ICE, and whether the pinned torch/transformers versions exist in `serve2`.
- The weights manifests and `weights.py` download route (skimmed only).
- The full power script: I did not rerun it. My null and planted checks used smaller pools (600 to 800 episodes, 6 to 8 replications).
- W8's `planner.py` internals beyond `Spec`, `EpisodeState` and `spec_hash` as used here.
- Whether `closed_loop_status.md`'s summaries of natcons, agent-harm and the gap audit match their sources (only W8LM's numbers were checked).
- The review file `review_closed_loop_2026-12-15.md` named in the design's status line does not exist yet.

Scratch scripts used for the checks are in `/private/tmp/claude-501/s/713173697456/scratchpad/` (`chk1.py` to `chk7.py`). I edited, committed and pushed nothing.
