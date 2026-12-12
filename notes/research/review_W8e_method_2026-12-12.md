# Methodological review of W8e (research/W8e at 1949d17), pre-freeze

**Verdict.** I found nothing fatal. The routing code does what the design says. The paired, common-random-number comparisons are sound. Exclusions are fixed in advance and not selected on outcomes, and the reading rules follow W8c's. The study's weakness is what it can teach. The confirmatory primary T1 measures the isolated harm: the cost of the task line's effect on settled-failing goal takes, in a planner that is exact everywhere else. Its direction is almost fixed by the probe scores already known. Up to the first settled take that wins, the isolated planner follows the oracle's path, which is the same for every model on a seed. So T1 is in substance a loss-weighted rate at which the model's settled predictions beat a decision threshold, on a fixed set of oracle-path settled queries. I ran the scoping simulation with instrumentation (scratch scripts under `/private/tmp/claude-501/s/713173697456/scratchpad/w8e_methrev/`). In the bracket the design calls realistic, about 80% of that harm comes from takes at steps where the forced-take rule can apply, compared against exact competitors that neither model ever presents. The deployed answer to the owner's literal question is capped by how rare settled takes are (0.01 to 0.04 per episode at 1B). It cannot be resolved, and it is largely known already. On top of this, three things the interpretation needs are not built in. The runs do not save the predictions, so explanation O and the registration account cannot be tested. The negative control PR has no consequence for the wording, although the isolated planner amplifies small settled shifts. And the scoping's request for a breakdown by step and decision rule was dropped on an incorrect premise. All of these can be fixed cheaply before the freeze (findings M2 to M5). Once they and the wording fixes are in, W8e is worth running as a clearly labelled counterfactual decomposition. Without them, the most likely outcome is a confirmed, foregone "yes" that will be misread as "7B reduces planning harm".

---

**M1 (major). The primary answers a counterfactual whose sign is nearly implied by the probes, and the outcome table's "Yes" invites misreading as deployed planning harm.**
- *Evidence.* The scoping says so itself: "The isolated estimand is largely a decision-level rendering of the probe-level reduction, so its direction is predictable" (`W8e_scoping.md` 109–110).
- In the isolated runs, everything except settled-failing goal takes is exact. Each seed's 1B and 7B runs share their episodes. So until a settled take first wins, every model on a seed walks the same oracle path and is queried on the same settled keys. T1 is then roughly a sum, over those fixed queries, of "the model's settled prediction beats the best exact live box (or reaches 0.5 at step 0)" times the success forgone.
- Only explanations N and L predict anything other than a positive T1. The design's own probe table makes both unlikely (design 76–81). The simulation puts the locked route's contribution to the 1B harm at well under a point (sensitivity runs: locked level 0.35 against 0.52 changes the isolated harm by only 0.1 to 0.8 points).
- Outcome table row 1 (design 130) reads "Yes: the 7B models' smaller settled-retry distortion reduces the planning harm it would cause a planner exposed to it". No deployed planner of either size is exposed this way, because uncertain-take optimism (+1.6 nats at both sizes, B7Bt section 11) shields settled boxes.
- *Recommendation.*
  - Rename T1 throughout, for example "settled-prediction cost in an otherwise exact planner (counterfactual)".
  - Make it mandatory for the report's headline sentence to pair T1 with each size's deployed settled-route harm and its settled-takes-per-episode counts.
  - Reword row 1 to "would reduce … in a counterfactual planner whose other predictions are exact; in the planner as deployed the route carries [bound] at either size".
  - Say in section 1 that the information gain of T1's sign is low, and that its value lies in the magnitude, the split by kind (M5) and the level of the settled predictions on the planner's path (M3).

**M2 (major). The isolation is dominated by the forced-take rule and exact competitors. The step and rule breakdown was dropped on an incorrect premise.**
- *Evidence.* With H = 3 and K = 2, step 1 is forced whenever step 0 was a look (h = 2 ≤ k = 2), and step 2 is forced whenever a take remains. So the planner looks at most once and then takes the argmax.
- I instrumented `W8e_scoping_sim.py` (scratch `attr.py`, 600 episodes) and attributed each episode's isolated harm to its first settled take:

  | Bracket and size | Isolated harm (points) | Share from takes the forced rule chose |
  |---|---|---|
  | Low (realistic), 1B | 11.1 | 9.1 (82%) |
  | Low, 7B | 3.4 | 2.8 (82%) |
  | Probe, 1B | 19.0 | 48% |
  | Probe, 7B | 6.4 | 75% |

- About a third of the 1B settled takes are retries of a box the isolated planner itself had just failed, taken at the last forced step (scratch `instr.py`).
- The relevant threshold is therefore the exact live-box probability, which in LR9 is low (six boxes, locks 0.2, roughly 0.13 to 0.35). That sets an exchange rate between settled distortion and harm that neither deployed model faces.
- The scoping asked for exactly this breakdown (`W8e_scoping.md` 164–166). The design drops it because "the records do not store it" (design 191). But records store the ordered planner `actions`, and episodes regenerate deterministically from `make_specs(EPISODE_BASE+seed)`: take and check outcomes are deterministic, and look outcomes come from `look_u`. So history, exact probabilities, h and k at every step can be rebuilt on CPU.
- *Recommendation.*
  - Pre-specify a descriptive CPU replay in `analysis.py` that splits the isolated harm by the first settled take's step; by whether the step was threshold-only or forced-eligible (exact once predictions are saved, M3); by kind (retry, locked, elsewhere); and by whether a retry repeats a prefix failure or the planner's own.
  - State plainly that W8e's harm is mostly a ranking error under a forced commit.
  - Consider a cheap sensitivity bracket: the scoping's "settled" mode, which uses the model's neutral-line predictions everywhere except with-line predictions on settled takes. It puts the model's own competitors in place of exact ones, and its keys are mostly cached already.

**M3 (major). Predictions are not saved, so O, registration and the link back to the probes cannot be tested.**
- *Evidence.* `run.py` 102–106 writes only `C.run` records with `diagnostics=False`. These hold actions, `xsuccess` and counts, but no `p_hat`. `run_meta` keeps only `n_scored`. The scored caches are thrown away.
- Explanation O ("on the planner's own histories the settled predictions differ from the probes", design 80) is therefore judged only by comparing T1's size with a simulation bracket (6.6 to 14). That is not a test.
- The scoping's open point 3 (report the share of settled queries at histories the model never reaches itself) is also silently dropped.
- *Recommendation.* For each model, save the keys and probabilities of every settled-failing goal-take query under both lines. This is a few thousand rows, kilobytes, and needs no extra GPU time. Pre-specify these readouts by size, arm and kind:
  - mean predicted probability with the line and under the neutral line;
  - the line's log-odds effect;
  - the share of settled queries crossing the exact competitor;
  - the share of queries at histories off the model's own deployed path.

  This is what makes T1 "more than a relabelled probe statistic". Also make O two-sided: B7Bt reports a larger settled effect on short histories (+3.14 against +1.74 nats), and the planner-made retries are short histories.

**M4 (major). The registration confound: a "smaller distortion" in probability is not a smaller line effect.**
- *Evidence.* B7Bt (section 12, item 3): "The task-line effect on settled retries stays about the same in log-odds". P's retry registration (how strongly a failed take lowers the neutral-line prediction) is 4.1 nats at 7B against 1.4 at 1B. P's neutral-line retry prediction is 0.003 to 0.006 at 7B against 0.02 at 1B (B2 results line 106).
- A positive T1 therefore most likely means that 7B places a failed take so low that an unchanged log-odds distortion rarely crosses the competitor. That is a competence gain masking the shortcut, not a reduced shortcut.
- The explanations table (design 76–81) has no row for this. Rows R and O, and outcome row 1, would all be read as "7B distorts less".
- *Recommendation.*
  - Add an explanation row "Rg: better registration lowers the baseline; the line's log-odds effect is unchanged". It predicts the same sign of T1 as R.
  - Say that T1 cannot separate R from Rg.
  - Word every positive reading as "the line's effect on settled predictions costs less at 7B" with no causal claim about the shortcut's strength.
  - With the M3 data, add an exploratory decomposition. The settled keys coincide across sizes up to the first divergence, so one can replay the isolated planner with 1B's neutral log-odds plus 7B's line effect, and the reverse, to apportion T1 between baseline and line effect.

**M5 (major). The negative control has no consequence, and the isolated planner amplifies small generic shifts.**
- *Evidence.* The design predicts "PR's isolated harm about 0 at both sizes" (design 96) and calls PR the negative control (157), but no reading or wording depends on it. T1 uses P only (`analysis.py` 137).
- In the simulation (scratch `prlike.py`), raising 1B's with-line settled mean from about 0.03 (neutral) to 0.05, 0.07 and 0.09 gives isolated harms of 0.7, 2.1 and 4.4 points. The harm is convex in the settled level near the competitor range.
- W8d's probe table puts PR's shifts at up to 0.07 on every kind at both sizes (W8d design, just after its probe table). B7Bt also reports a settled-retry goal effect for PR in LR9 (+0.52 nats at 7B) that is common to all arms.
- So a size-dependent generic line response, present in PR too, can make up a material part of T1, especially at 1B where the baseline is higher.
- *Recommendation.*
  - Add the across-size difference of P − PR as a named secondary: (1B P − 1B PR) − (7B P − 7B PR), on 5 seeds because 1B PR seed 8 is excluded.
  - Add a wording condition: if 1B PR's isolated harm has a 95% interval above 0, or that difference is not shown positive, T1 is worded as "the cost of P's whole line response on settled takes", not "of the privileged-data distortion".
  - Add the matching row to section 7.

**M6 (major, not fatal). The precision argument rests on a proportional scaling the simulation contradicts, so power is overstated at the realistic end.**
- *Evidence.* Section 8 scales the isolated harm in proportion to the spread of the probe-level shift between seeds: coefficient of variation one third, giving a seed-level SD of 3.5 at 1B, 0.4 at 7B and 3.6 for the contrast.
- In the simulation the harm is steeper than proportional at the low bracket. Raising the 1B retry level from 0.12 to 0.17 moves the harm from 8.2 to 13.0 points, an elasticity of about 1.4 (scratch `sens.py`). From 0.12 to 0.36 it moves from 8.2 to 23.5.
- With the probe-level SD of 0.075 that gives a seed-level SD of about 4.5 to 5 at 1B. That SD also ignores between-seed variation in locked predictions and in the spread of the predictions.
- Two-sided one-sample t test with 6 seeds:

  | Seed-level SD of the contrast (points) | Minimum detectable effect at 80% power | Power at 6.6 points |
  |---|---|---|
  | 3.6 (the design's value) | 5.2 | 0.94 |
  | 4.8 | 6.9 | 0.77 |
  | 6.0 | 8.7 | 0.58 |

- The design claims power of 0.85 to 1 (design 149). With 5 seeds it is lower still.
- The 7B SD comes from B7Bt's runs, which were not kept. W8e uses W8d's retrains.
- The low bracket's 7B values (0.06 and 0.30) are scaled guesses, not calibrated to anything measured.
- *Recommendation.*
  - The per-seed probe means are known at both sizes. Plug them into the simulation (one run per seed and size) and report the implied seed-level distribution of T1 and its operating characteristics.
  - State power as a range, roughly 0.6 to 0.95 at the low bracket.
  - Print the realised seed-level SDs and every seed's contrast in the report.

**M7 (major). The deployed estimand is capped by design, and its key interpretive claim has no rule.**
- *Evidence.* The deployed settled-route harm can differ from zero only in episodes where the model running with the line actually made a settled take. Lowering a non-argmax prediction cannot change the threshold planner's choice. With W8's 0.01 to 0.04 such takes per episode, it is capped at about 1 to 1.5 points. So "no difference" for its scale contrast is foregone (design 150–151 concedes this).
- Outcome row 1 then asserts "With the deployed harm below 1 point, the settled route carries little harm…" (design 130), with no rule. Is that the point estimate or the interval? Per size or pooled?
- The design's own probe bracket gives 2.8 points at 1B (design 91).
- *Recommendation.*
  - Pre-specify "below 1 point" as: the 95% upper limit of each size's deployed harm is below 1.
  - Add a row for when that fails.
  - Report the analytic cap: settled takes per episode times the mean success forgone, per size.
  - Note that W8d's runs already record these counts, so the deployed half adds little beyond W8d.

**M8 (minor). The explanations and outcome table are incomplete, and some of their bases are weak.**
- (a) Explanation L and the locked numbers (51% and 41%; means 0.519 and 0.397) rest on 24 locked probes (W8d's probe table). Say so.
- (b) R and L are to be told apart only by settled-take counts by kind (design 123). The harm by kind is not estimated, and the counts are path-dependent: a wasted settled take creates a new retry opportunity. Add harm by kind, either through the M2 attribution or with two cheap extra isolated runs that route only retries and only locked boxes. Those runs need almost no model queries.
- (c) Section 7 has no rows for:
  - seeds disagreeing in sign;
  - "without the line not shown to match";
  - the precondition failing while T1 is a difference;
  - PR non-zero (M5);
  - deployed harm of at least 1 point (M7).
- (d) The simulation's isolated run without the line puts every settled kind at the floor (`W8e_scoping_sim.py` line 36). But 1B barely registers lock reports (0.12 to 0.42 nats, B7Bt section 12), so its neutral-line predictions on locked boxes sit near untouched-box levels. Flag that the predictions for the runs without the line, and for the "without the line" condition, are optimistic.
- (e) W8's "0.13 to 0.20" (design 80) is a mean over all settled kinds at the first decision, while 0.26 is the retry-probe mean. These are not comparable.

**M9 (minor). The run order does not protect the primary.**
- *Evidence.* The 7B phase runs by seed, P then PR (`run.py` 43–44). Within a model the two isolated runs come last (`core.py` 58–64), and DONE is written only after all five runs. No model starts after 160 minutes, and the 7B per-model cost is extrapolated rather than measured on the planner.
- If time runs short, 7B P seeds 7 and 8 are lost, which can leave T1 "not computed".
- *Recommendation.* In the 7B phase, run P seeds 3 to 8 before any PR. Within each model, run the two isolated runs first and save each run as it finishes (already done).

**M10 (minor). The owner's asks and the standing rules are only partly met in the reporting.**
- The owner listed value of information. It is "not done" (design 190), but the summary for the owner should say plainly that this ask is unmet and why.
- "Action selection": `decision_change_iso` is computed (`analysis.py` 58) but never reported, and has no direction. The rules ask for decision changes with direction.
- No d_z (effect over seed-level SD) is reported for T1.
- The report table prints a literal "n/a" for settled takes in the isolated run without the line (`analysis.py` 269), although the summary computes them.
- Per-seed values of T1's contrast are not printed. The rule says pooled means must not hide opposite per-model results.
- The secondaries are labelled "pre-specified, unadjusted". The standing rule asks for "confirmatory" or "exploratory".
- The "replication of W8d's S3 within W8e's runs" (design 122) uses the same models, episodes and planner. It is a recomputation and must not be counted as independent evidence.

**M11 (minor). The gate's routing check is a pass-through.**
- `routing_check` wraps exact predictors on both branches (`core.py` 76–79). The hybrids then equal the oracle whatever the routing selects, so the gate cannot detect misrouting.
- The unit tests do check the routing properly with constant fake predictors (`test_w8e.py` 58–74).
- *Recommendation.* Describe the gate check accurately ("the wrapper passes exact predictions through"), or add a gate case with a planted settled-only predictor whose expected isolated harm is known.

**M12 (minor). Size confounds are stated but not carried into the wording.**
- Section 4 lists the differences between sizes: base checkpoint and its release (0425 against 1124), learning rate 1e-3 against 1e-4, midpoint scoring, training GPU.
- Section 7's readings say "the 7B models" without the "two checkpoints, each with its own recipe" qualifier.
- Together with M4, a positive T1 is about this pair of recipes and their competence difference, not about scale.
- *Recommendation.* Put the qualifier into every reading sentence the analysis generates and into the outcome table.
