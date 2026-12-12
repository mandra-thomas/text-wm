# Methodological review of W8d (design note at 980e6c0, branch research/W8d)

**Overall verdict.** W8d is careful in its mechanics. The 7B and 1B models of a seed were trained on identical data: I checked that `data_sha` matches for all 12 arm-and-seed pairs in the archived B7Bt and B2 runs. The 1B and 7B units are paired by episode hash, W8c's code is unchanged (`git diff 5acfd27 HEAD -- wf tests` shows additions only), the reading rules follow the standing ones, and the 17 W8d tests pass locally in about 6 s.

Its central problem is a mismatch between the question and the design, and it is fatal to the question as the title and section 1 word it. The owner asked whether the 7B models' reduced probability-level distortion translates into reduced planning harm. By the design's own analysis (section 5), the distortion that 7B reduces has no material route into this planner's harm. At 1B it carried at most about 1 to 2 points, which is inside the 2-point margin. So no S3 outcome can show whether the reduction translates. What S3 actually tests is narrower and largely predictable from the probe data: does 7B training reduce a harm that runs through uncertain-take optimism, which the probes show 7B does not reduce? That question is legitimate, but it is not the owner's, and the owner should be told this before approving 4.92 GPU-hours.

The other problems fixable before the freeze:
- The primary family rests entirely on the 0.5-threshold planner, which the owner asked not to rely on exclusively.
- The probe table pools settled and uncertain strata whose components move in different directions.
- Several S3 outcomes have no row in the reading table or are mis-read.
- The variance assumptions sit below the floor set by episode sampling.
- The single-shot job chain has failure paths that would lose the planner job.

Option (b) is the right choice on feasibility grounds. If the design is re-scoped and the major items are addressed, it is worth running as a clean, cheap boundary condition.

What I did: I read every file named in the brief. I reran the precision simulation at more spreads (below 2 s). From the archived B2 and B7Bt probe scores (`text-wm-runs-archive/research_2026-12/{B2,B7Bt}`), I recomputed the section 5 probe table split by probe kind; no W8c outcome was read. I checked the training-data hashes, W8c's runner, gate and analysis functions, and the W8d job scripts.

---

## M1. FATAL as framed: the design cannot answer the question in its title. S3 tests a different, largely predetermined question.

**Evidence.**
- *What the title and section 1 ask (lines 1 and 42–48):* "does the 7B models' smaller probability-level distortion reduce planning harm?"
- *The design's own admission (lines 136–141):* "U and Sd are **not** separable in this configuration: both predict S3 within the margin, because the settled route was small at 1B already … It cannot show that a reduction of settled-outcome distortion would reduce harm".
- *W8's measurement:* the 1B privileged models (P) make 0.01 to 0.04 strict settled-failing takes per episode with or without the line. Their cost is "committing too soon" on uncertain boxes (W8_results.md, T3).
- *My recomputation from stored scores (LR9 `int` probes, P, mean of seeds 3 to 8)* shows how little 7B changes the uncertain route:
  - Uncertain "mid" probes: the decision flips between task lines on 0.876 of probes at 1B and 0.858 at 7B.
  - The share predicted at least 0.5 with the line is 0.876 at 1B and 0.858 at 7B.
- *The cell that over-reads a null (S3 no difference × S2 no difference, line 230):* "The smaller probability-level distortion at 7B does not translate into smaller harm for this planner". This is close to vacuous. Under every explanation the design lists, the reduced distortion could move this estimand by at most about the margin.

So the likely result, S3 "no difference", was close to determined by the probe data before the design was written. A positive S3 would support G, stronger use of evidence on the planner's own path. It would not support "the reduction of settled distortion translates". The memory rule "pick experiments by information gain" applies here.

**Recommendation.**
- Retitle and restate the question. A suggested wording: "Does 7B training under B7Bt's recipe reduce the threshold planner's task-line cost, which at 1B runs through uncertain-take optimism; and does the probe-level absence of improvement on uncertain outcomes carry over to the planner's own histories?"
- Rewrite every S3 cell so that a null reads: "7B training does not reduce this planner's line cost. The settled-outcome reduction found by B7Bt has no material route in this planner and is not tested."
- In the proposal summary for the owner, state plainly that:
  - the owner's literal question is not answerable in any existing configuration;
  - the most probable reading is S3 "no difference";
  - what that reading would and would not add.
- Let the owner decide with that information.
- Separately, cost a settled-route configuration as the real answer to the owner's question (section 11 already names it); see also M2.

## M2. Major: the primary family relies only on the 0.5-threshold planner, against the owner's explicit instruction.

**Evidence.**
- *The owner's instruction (Addendum 5, section 5, line 100):* "Use actual task success, action selection, value of information and regret where possible, rather than relying exclusively on predictions crossing 0.5."
- *W8d's primary tests:* all three are on the threshold planner (line 167). The value-of-information planner is exploratory, runs on 100 episodes per model, has a minimum detectable effect of about 4.5 points (lines 279–282), and the design calls it unable to "show no difference or a moderate scale change".
- *Why the value-of-information planner matters here:* it is the planner that ignores a constant level shift (W8c Table B: +2 nats on every goal take costs it 0.0). It reads exactly the history-varying level that explanation G invokes (W8c section 3; P's perfect learner costs it 7.4 points through the per-history level).
- *Realised success:* actual task success enters only as each arm's own realised line cost. There is no scale contrast on it (analysis.py lines 245–247).

**Recommendation.**
- Either justify the exclusive reliance on 0.5 crossings in the summary to the owner as a deliberate deviation, or reallocate within the same budget. One option: run the value-of-information planner for P only at 7B, on 200 episodes (6 × 430 s × 0.4 × 4 ≈ 69 min, the same as the planned 12 × 100). Then make "P at 1B minus 7B, value of information" a named secondary with a reading. That lowers its minimum detectable effect from about 4.5 to about 3.5 points.
- Add the realised-success version of S3 as a named secondary: P's realised line cost at 1B minus 7B.
- Add the regret contrast, P's cost with the line at 1B minus 7B. It equals S3 plus the size gap without the line, but it should be computed and reported as its own quantity.

## M3. Major: the probe table pools strata whose components move differently; this mis-states what 7B reduced and weakens the Sd and H predictions.

**Evidence.**
- *What the design says:* "What B7Bt reduced at 7B is the probability-level distortion on *settled* failures" (lines 112–113). The table's settled row is pooled: 0.223 against 0.081 decision changes.
- *Per-kind recomputation (P, LR9 `int` probes, seeds 3 to 8),* which I have checked reproduces the design's pooled numbers. The settled stratum is 235 retry, 24 locked, 29 carried and 12 other probes. Share of probes whose decision flips between lines:

| Probe kind | 1B | 7B |
|---|---|---|
| Retry | 0.232 | 0.061 |
| Locked | 0.514 | 0.410 |
| Carried and other | 0 | 0 |

So locked probes supply about 40% of 7B's pooled settled flips, and the reduction there is small. This agrees with B7Bt_results.md line 170: P's decisions change toward success on 35% and 48% of locked probes at 7B.

- *The uncertain pool hides opposite movements:*

| Uncertain stratum | Share predicted at least 0.5 with the line, 1B | Same, 7B |
|---|---|---|
| Low | 0.099 | 0.166 |
| High | 0.856 | 0.976 |
| Mid | 0.876 | 0.858 |

- *Why it matters for the planner:* its "strict settled-failing takes" include takes from boxes reported locked. Locked is the settled kind that 7B barely fixes. On low-probability boxes 7B crosses 0.5 more often, which is a route for H.
- *The standing rule (shared brief, line 117):* "Never let a pooled mean hide opposite per-model results."

**Recommendation.**
- Report the probe table per kind (retry, locked) and per uncertain stratum (low, mid, high), in the design and in `probe_layer`.
- Restate Sd as specific to retries, and note that the locked route is not reduced.
- Split the settled-route secondary into retries and takes from locked boxes. This can be derived on CPU from the stored action lists and episode specs.
- Add the low-stratum wrong-crossing increase to H's basis.

## M4. Major: a smaller line cost at 7B is read as reduced harm even when it comes from a worse planner without the line.

**Evidence.**
- *The design's own algebra:* the line cost is the cost with the line minus the cost without it (lines 161–165).
- *The reading:* the S3 × S2 table reads "S3 positive" as "The 7B models' improvement reduces the planning harm" (line 229).
- *The safeguard is too weak:* the size gap without the line only "qualif[ies] the wording, never the reading" (lines 183–186).

The line cost is the difference of two error costs:

$$c_m = r_m^{\text{with}} - r_m^{\text{without}}.$$

So S3 can be positive because the 7B planner without the line is worse, that is, its cost without the line is larger, while its harm with the line is unchanged. The 7B models read evidence differently (B7Bt), so the two sizes' neutral-line planners need not match.

**Recommendation.** Add a reading condition: "reduced harm" requires S3 to be positive *and* P's cost with the line, 1B minus 7B, to be positive. Pre-specify this regret contrast with a reading. If S3 is positive but the regret contrast is not, the reading should be: "the line cost is smaller because the 7B planner without the line is worse; harm with the line is not reduced." Mirror this for S3 negative.

## M5. Major: the likely outcome "difference, negligible" has no row in the S3 × S2 table, so it would be mis-read.

**Evidence.**
- W8c's `_reading` returns "difference (positive, within the margin: negligible)" whenever Holm p is at most 0.05 and the 90% interval lies inside ±2.
- The S3 × S2 table (lines 225–232) has only "positive", "no difference", "negative" and "not determined". A negligible positive starts with "difference (positive", so it would fall into the "S3 positive" row: "The 7B models' improvement reduces the planning harm".
- The design itself predicts small positive effects under Sd ("at most about 1 to 2 points", line 132) and possibly under weak G. In my simulation, a true 1-point effect with a seed-level spread of 0.5 to 0.7 reads "difference" with probability 0.54 to 0.85 at Holm's strictest step, and mostly as "negligible".
- S1 has a "negligible" row (line 220); S2 and S3 do not.

**Recommendation.** Add explicit "S3 difference, negligible" (and "S2 negligible") rows reading: "a reduction smaller than the margin (Sd or weak G); not a material reduction of harm". Also state what "seeds disagree in sign" means under a true null for S3: it is expected, and it does not change the reading.

## M6. Major: the variance assumptions are optimistic; the stated spreads sit below the floor set by episode sampling.

**Evidence.**
- *The design's assumption (lines 247–254):* seed-level spread 0.25 for P's line cost (three seeds), and therefore "about 0.4 to 1.0 points for S3".
- *The sampling floor:* W8 measured a per-episode spread of the line cost of 0.15 to 0.16 in probability units (W8_results.md line 139). At 1,000 episodes that alone gives each seed's line cost a sampling error of about 0.5 points:

$$\mathrm{SE} \approx \frac{15.5}{\sqrt{1000}} \approx 0.49 \text{ points}.$$

The observed three-seed spread of 0.25 is therefore below the sampling floor, which is plausible with only two degrees of freedom. The 95% chi-square interval of a three-seed SD of 0.25 runs from 0.13 to 1.57. For 0.69 (W8's T3 seeds) it runs from 0.36 to 4.34.

- *The floor for S3:* S3 differences two models' line costs on the same episodes. With per-episode correlation ρ between the sizes, its sampling error alone is

$$\mathrm{SE}_{S3} \approx 0.49\sqrt{2(1-\rho)},$$

which is 0.5 to 0.7 for ρ between 0 and 0.5, before any variation between training runs. A realistic seed-level spread is 0.7 to 1.4 points.
- *What that does to S3 (my simulation, six seeds):*
  - At a spread of 1.2, the probability that a true null reads "no difference" is 0.89; at 1.4 it is 0.79.
  - At a spread of 1.4, the power for a true 2-point reduction is 0.54 at the strictest step and 0.64 at α/2.
- *Where S3 sits in Holm:* S1 is almost certain to have the smallest p, so S3 is usually judged at α/2, not at the "strictest / last" values tabulated.
- *S2's spread:* the 1.6 points assumed for S2 comes from W8b's P − PR interval, which included the incompetent PR seed 0. This one may be pessimistic.

**Recommendation.**
- Rewrite section 8 with the sampling floor stated, and tabulate operating characteristics for spreads of 0.7, 1.0 and 1.4 at α/2.
- Say in the summary that S3 has roughly a 10 to 20% chance of reading "not determined" even under a true null.
- State that a reduction of 1 to 2 points (up to about a third of the 1B cost) is not resolvable.
- Report the realised seed-level spread beside the assumption.

## M7. Major (operational, single-shot budget): three failure paths would lose the planner job; a pre-freeze 7B check is possible.

**Evidence and recommendations.**

1. *The training gate never runs if the training job times out.*
   - `train_gate` is the last step of `W8d_train.sbatch`. If the job hits its 2 h 10 min limit (expected about 106 min; a retry or a slow node eats the 24-minute slack), no `train_gate.json` is written.
   - The planner job (`afterok`, `--kill-on-invalid-dep=yes`) is then cancelled. Section 10's "the gate then decides" never happens.
   - *Recommendation:* stop starting new training runs after about 115 minutes, so the gate always runs.
2. *The 1-hour limit on the prepare job is not backed by a measurement.*
   - The prepare job must compute the references for all 12 of B2's seeds, because W8c's gate requires `complete` over `SEEDS["b2"]` = 3 to 14. It also runs the W8d, W8c and W8 test suites.
   - W8c's first prepare job ran tests plus references within about 58 minutes before its smoke began (W8c-D1). That is near this limit.
   - A timeout cancels the planner job while training spends about 2 GPU-hours.
   - *Recommendation:* raise the CPU limit to 2 hours (this costs no GPU time), or cite a measured time.
3. *No 7B pipeline check before the freeze, although 7B adapters exist.*
   - B's collapsed 7B expansion runs kept adapters: `text-wm-runs-archive/research_2026-12/B/runs/OLMo-2-1124-7B/LR9/{P,S,...}/seed0/adapter_final` (presumably also on ICE).
   - A timing smoke of at most 0.3 GPU-hours with no treatment contrast is allowed by the coordinator's rules. It would de-risk:
     - the bf16 rescoring check at 7B against stored scores (the tolerance was only validated at 1B);
     - batch size 384 at 7B;
     - the assumed factor of 4 in run time.
   - *Recommendation:* run it before the freeze.
4. *The smoke is tied to seed 3.* The training gate also requires P and PR seed 3 to exist for the smoke. A single failed seed-3 run stops the whole planner job even if five other seeds are good. *Recommendation:* use the lowest seed whose two runs are usable.

## M8. Major: the test separating U from G is weaker than stated; sharper, cheap readouts exist.

**Evidence.**
- *The claim (lines 136–137):* "U and G make opposite predictions for S3 and the mediator". But G's size is never stated. A G effect below about 2 points reads "no difference" or "negligible" and would be credited to U.
- *G's own mechanism (line 131):* G acts "after looks that found nothing". That is a stratum the design never isolates.
- *A strength to exploit:* the first planner decision comes after the forced prefix, so 1B and 7B face *identical histories* there. The mediator can be paired episode by episode, which is stronger than comparing seed means.
- *The current mediator is diluted:* it is the mean share of wrong crossings over all open takes (analysis.py lines 48–65). The decision-relevant quantity is whether the best box crosses 0.5, which is close to "first planner action is a take". That quantity is in the layers table but has no paired 1B − 7B test.

**Recommendation.** Pre-specify, as secondaries with readings:
- the line cost and the first-decision take share, stratified by whether the prefix contains a look that found nothing (W8 already reported "by looks in the prefix"). G predicts a 7B reduction concentrated in that stratum; U predicts none.
- the paired 1B − 7B difference in the share of episodes whose first action, with the line, is a take.

State G's predicted size, or admit that G effects below the margin are not separable from U.

## M9. Minor to major: S2 adds little, costs S3 power, and compares comparators of different competence.

**Evidence.**
- PR's line cost is about 0 at 1B (W8b +0.3) and expected about 0 at 7B (probe uncertain shift 0.048 at 1B, 0.032 at 7B). So S2 is roughly S3 plus noise, on five seeds.
- Being in the Holm family moves S3 from about α to about α/2 when S1 ranks first.
- The comparator's competence differs across sizes. At 1B, PR is marginal: it learned the dynamics in 11 of 12 LR9 seeds and 7 of 12 in stage 1 (B2_results.md line 19). At 7B, every PR run is clearly competent: sighting about 0.77, retry registration 3.80 nats. So S2 mixes a change in P's information-attributable distortion with a change in the comparator's quality.

**Recommendation.** Move S2 to the secondaries (descriptive). Keep the primary family as S1 and S3, or S3 alone with S1 as a precondition. State the comparator-competence asymmetry among the confounds.

## M10. Minor: the list of confounds between the sizes is incomplete.

**Evidence.** Lines 241–243 name only the two learning rates.

The two runs differ in more than size:
- **Base checkpoints with different pretraining histories:** `OLMo-2-0425-1B` (April 2025) against `OLMo-2-1124-7B` (November 2024).
- **Midpoint scoring:** the 1B runs had `mid_sets "bal,twin"`, the 7B runs `""` (archived `config.json` files). This is probably harmless to training, but it is a recipe difference.
- **GPU:** H100 for 1B training, H200 for 7B.
- **Model selection:** the learning rate was calibrated differently at each size. At 7B the arm-S calibration also passed 3e-4, which was not used.

**Recommendation.** Replace "compare *recipes at two sizes*" with an explicit list. Make "two checkpoints of one family, each with its own recipe" the scope of any scale statement. Never write "scale" without that qualifier.

## M11. Minor: option (b) is justified, but one argument against (a) overreaches.

**Evidence.**
- *What carries the choice:* the first and third bullets (lines 28–31 and 38–40): no DR3 models in time, and the cost.
- *The overreach:* the second bullet (lines 32–37) predicts sub-detectable planning effects for *pretrained* DR3 models from W8c's perfect-learner and partial-learner tables. Those tables come from the symbolic LR1 platform. Pretrained models can generalise a dependence beyond the exact observational distribution, which is the very error the owner's synthesis distinguishes, so learner-fraction bounds need not hold for them.

**Recommendation.** Keep (b). Rest the choice on feasibility, and soften the second bullet to "if DR3 models behave like DR's symbolic learners".

## M12. Minor: preservation and provenance gaps.

**Evidence.**
- *Copy-off is not in the pipeline.* It is promised "by Dec 16 evening" (line 374), but no job or script performs it. The planner deadline is Dec 16 17:00, and ICE access ends Dec 17.
- *The manifest covers too little.* It hashes only `adapter_model.safetensors`; `adapter_config.json` is unhashed.
- *The 7B planner metadata names the wrong base model.* W8c's runner writes `"base_id": BASE_ID` with the 1B constant hard-coded (lm.py lines 44 and 350), so every 7B unit's `run_meta.json` names `allenai/OLMo-2-0425-1B`. The path in `base` is correct.

**Recommendation.**
- Copy the adapters to `text-wm-runs-archive` with a SHA-256 manifest and a verify file immediately after the training gate passes, independent of the planner.
- Include `adapter_config.json`, `config.json`, `train_meta.json`, `train_log.jsonl`, `run_meta.json` and `scores_final.jsonl` in the manifest.
- Record in the design that `base_id` in the 7B units' metadata is W8c's constant and must be read from `base`. Have the analysis write the true base into `metrics.json`.

## M13. Minor: the cost estimate implies the exploratory units will be cut; say so.

**Evidence.**
- At the budgeted factor of 4, the planner work is about 154 minutes (line 331), but no unit starts after 150 minutes (`STOP_MIN=150`). The last value-of-information units, those of the highest seeds, are therefore likely to be marked not run.
- The 1B timings (98 s and 410–450 s) are taken from W8c's runs. W8c's P paired units included the decomposition hybrids, so they are not like-for-like with W8d's 7B units, which run no hybrids.
- The factor of 4 is probably conservative for W8's configuration, where Python overhead dominates.

**Recommendation.** State the expected number of value-of-information seeds at factors 3.1 and 4. Better, measure the factor with the 7B pre-check in M7.

## M14. Minor: using W8c's 1B units is valid, with two safeguards.

**Evidence.**
- What makes it valid:
  - the training data are identical (hashes checked);
  - the planner code is unchanged (git diff);
  - the episode sets are identical and checked by spec hash (analysis.py line 103 and `same_episodes`);
  - units at another commit are rejected (`unit_ok` with `--w8c-commit 5acfd27`).
- Two risks remain:
  - *Blindness.* W8c's outcomes will be read by the coordinator and others soon. W8d is blind only if it is frozen before anyone feeding into it reads them.
  - *A pinned commit.* If any W8c unit for seeds 3 to 8 was produced at a commit other than 5acfd27 (for example after a future W8c deviation), it is silently dropped.

**Recommendation.**
- Freeze before W8c is read, and record the freeze time against W8c's analysis time.
- Before the freeze, check from W8c's `DONE` and `check.json` metadata only, with no outcomes, that units for P and PR seeds 3 to 8 exist at 5acfd27 for both configurations.
- Add a test asserting that `wf/research/w8c`, `w8` and `house` are byte-identical to the W8c tag.

## M15. Minor: controls, calibration and wording.

**Evidence and recommendations.**
- *The goal-free control and the oracle* are premise checks; they cannot fail in this world. The real negative control for the scale question is PR's own line cost at each size. Label it so in the report.
- *The calibration control* has no reading for the size comparison, and the calibrated view exists only with the line, so it is a regret, not a line cost. Pre-specify "P's calibrated cost with the line, 1B minus 7B" and the strict settled-failing takes in the calibrated view. Removing the level error is the closest this configuration comes to exposing a settled route (W8c Table B shows the configuration has one: 25.6 points for a planted 3-nat settled bias).
- *"Measured" overstates the source.* The "measured per-seed sampling error (about 1.3 points at 500 episodes)" (line 35) comes from W8c's design simulation, not from model runs; say so.
- *The 7B-to-1B ratio* (lines 204 and 271) has no interval. Report per-seed ratios beside the pooled one, as the pooling rule asks.

---

**Owner's checklist (Addendum 5, sections 5 and 6):**

| Owner's requirement | Status in W8d | Where addressed |
|---|---|---|
| Task success | Present only as each arm's own realised line cost; no scale contrast on it | M2 |
| Action selection | Present (secondary) | — |
| Value of information | Exploratory only and underpowered | M2 |
| Regret | Computed, but without its own scale contrast or reading role | M4 |
| Retaining nulls and mixed findings | Satisfied by the reading rules | — |
| Not relying solely on 0.5 crossings | Not met | M2 |
| Preservation with hashes and provenance | Partly met: no archive step; one metadata field mislabelled | M12 |
| Storage checked before training | Stated; needs the coordinator's agreement (2.5 GB against 279 of 300 GB used) | — |
