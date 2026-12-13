# W8e results: the settled-prediction cost in an otherwise exact planner, at 1B and 7B

**Qualifier, as the design requires in the first lines.** In W8e, "1B" and "7B" mean two checkpoints of one family
(OLMo 2), each trained with its own recipe: base checkpoint (OLMo-2-0425-1B against OLMo-2-1124-7B), learning rate (1e-3
against 1e-4), midpoint scoring and training GPU all differ. Every comparison of 1B with 7B below compares those two
checkpoints. No reading in W8e is about scale, and none says that any effect is, or is not, invariant to model size.

**Status: post hoc study; confirmatory primary computed.** Design: [W8e_design.md](W8e_design.md), frozen at
`research-W8e-design-frozen-2026-12-12` (99c6d34) and re-tagged `research-W8e-design-frozen-2026-12-13-r1` (d1e3045)
after deviation W8e-D1. Two deviations ([W8e_deviations.md](W8e_deviations.md)): W8e-D1 dropped the 7B phase for cost
before any W8e unit ran; W8e-D2 restored it, unchanged, **after the 1B results had been read** (section 2). Run record:
[W8e_runs.md](W8e_runs.md). An earlier version of this note (commit fc4ae6f) reported the 1B phase alone; its 1B results
are kept here unchanged, because the rerun analysis reproduces them exactly (below).

**Source of every number.** The automatic analysis written by job 7721154 at d1e3045 (`analysis/metrics.json` and
`analysis/W8e_report.md`; SHA-256 `809e4ac2…` and `a1f40d8d…`, matching `SHA256SUMS` on ICE and in the local archive),
or the run's own gate, check, metadata and log files (section 4), or `sacct`. Where the automatic report does not print
a pre-specified per-size readout but `metrics.json` holds it per model, the seed mean and its 95% interval were computed
for this note by `scripts/research/W8e_results_readouts.py` with the analysis's own seed-level $t$ method; those numbers
are marked "aggregated for this note". The same script, given the run's `lm1B` and `lm7B` folders, computes the post hoc
checks of section 10. The 1B-only analysis written earlier by job 7717986 (`metrics.json` SHA-256 `86c5bfd6…`) was
overwritten on ICE by the rerun; a verified copy is kept in the local archive as `run1/analysis_job7717986_1Bonly/`.

**The 1B numbers were reproduced before any 7B number was read.** The coordinator compared the rerun analysis with the
1B-only analysis before reading any 7B result: all 12 1B per-model entries in `metrics.json` are identical (0 differing).
For this note the comparison was repeated and extended: the 12 per-model entries, every 1B per-size aggregate, both 1B
P-minus-PR contrasts, the 1B deployed bound and the 1B attribution are identical in the two files.

**Runs.** Job 7717986 (one H200, 17 min 13 s, 0.29 GPU-hours) ran the 1B phase under W8e-D1. Job 7721154 (one H200,
55 min 9 s, **0.92 GPU-hours**) ran under W8e-D2: W8e's tests, the 1B gate again (the 12 finished 1B models were skipped),
the 7B gate, all 12 7B models and the analysis. **W8e used 1.21 GPU-hours in all.** Every scoring check and every
observation-competence check passed at both sizes; no model was dropped.

## 1. What W8e asks, from first principles

**The world and the planner.** As in W8, W8c and W8d: B's house world with generator LR9 (six boxes, some locked, one
goal object per episode). A *threshold planner* plays each episode: it first replays three fixed "prefix" steps, then
has three planner steps in which it may make at most two *takes* of the goal object. At each step it takes from the box
whose predicted success is highest if that prediction is at least 0.5, or if it is running out of steps (steps left no
more than takes left: then it is *forced* to take its best box); otherwise it *looks* into the lowest-numbered box it has
not yet looked into. The predictions come from a language model (a trained adapter) or, for the *oracle*, from the exact
world model. *Expected success* of an episode is the summed exact success probability of the takes the planner made,
in points (times 100). Each model plays the same 1,000 episodes per training seed (episode set $4027 + k$ for seed $k$),
so every comparison is paired by episode, and the 1B and 7B models of one seed play the same episodes.

**Settled-failing goal takes.** A take of the goal object from a box is *settled-failing* when its exact success
probability, given what has happened so far, is 0: the same take already failed (a *retry*), the box was reported locked
(a *locked-box take*), or the object was seen in another box (*elsewhere*). Whether a take is settled-failing is fixed
by the history alone. The *task line* is the sentence in the prompt that states the episode's goal; the *neutral line*
says only "explore the house". Earlier work (B2, B7Bt) found that the task line raises the models' predicted success on
exactly these hopeless takes, more for P than for the controls, and that the 7B models' probability-level shift on
settled retries is about a quarter of the 1B models'.

**Models.** Two training arms, training seeds 3 to 8 at each size:
- *P*, trained on the privileged player's episodes (the player sees the hidden layout, so its choices carry information);
- *PR*, trained on P's actions replayed on fresh layouts (the negative control: the same actions without the information).

At 1B these are B2's LoRA adapters on OLMo-2-0425-1B; at 7B, W8d's LoRA adapters on OLMo-2-1124-7B (revision 7df9a825),
trained under B7Bt's recipe on the same data in the same order. 1B PR seed 8 is excluded by B2's dynamics check, a rule
fixed before W8e; it was run but not analysed. No 7B run is excluded (W8d's training gate called all 12 competent).

**The five runs per model.** Each model drove the planner five times on the same episodes:
- *with the line:* the model's predictions under the episode's task line, everywhere;
- *without the line:* the model's predictions under the neutral line, everywhere;
- *settled route removed:* with the line, except that settled-failing goal takes get the model's neutral-line prediction;
- *isolated, with the line:* exact predictions everywhere, except that settled-failing goal takes get the model's
  prediction with the line;
- *isolated, without the line:* the same, with the model's neutral-line prediction on settled-failing goal takes.

**The two quantities.** Write $x_i^{m}$ for the expected success of run $m$ on episode $i$ and $N = 1000$. The
*isolated harm* (the design's "settled-prediction cost in an otherwise exact planner", a counterfactual) and the
*deployed settled-route harm* are

$$h^{\text{iso}} = \frac{1}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{iso, without}} - x_i^{\text{iso, with}}\bigr), \qquad h^{\text{dep}} = \frac{1}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{removed}} - x_i^{\text{with}}\bigr).$$

The isolated harm asks: if a planner were exact about everything except the hopeless takes, how much would the line's
effect on the model's predictions for those takes cost it? The deployed harm asks: in the planner that actually uses the
model's predictions everywhere, how much of the line's cost goes through those takes? The isolated planner is a
counterfactual, not a deployed agent, so the design requires every report to quote the two together. The unit of
replication is the training seed: each quantity is computed per model, and the seeds' values are combined with a
one-sample $t$ test and $t$ intervals.

**The confirmatory primary (T1)** is a single cross-size test: for each seed $s$,

$$d_s = h^{\text{iso}}_{1B,P,s} - h^{\text{iso}}_{7B,P,s},$$

over the seeds with both sizes (at least 5), a two-sided one-sample $t$ test of the mean against zero; the 2-point
margin governs the "negligible" and "no difference" readings. The standardized effect is the mean over the seed-level standard deviation,

$$d_z = \frac{\bar d}{s_d}.$$

T1 asks whether the 7B checkpoint's smaller probability-level distortion on settled retries carries into a smaller cost
for a planner that is exact everywhere else. Its readings follow W8c's rules: "difference (positive or negative)" if
$p \le 0.05$, with "negligible" added if the 90% interval also lies within $\pm 2$ points; "no difference" if not a
difference and the 90% interval lies within $\pm 2$; otherwise "not determined"; seeds disagreeing in sign are named
first. Four conditions qualify the wording (section 5); in the design's words they never change the reading, except that
a failed precondition turns a difference into "not interpretable" (design section 7).

## 2. The deviations, the decision to run the 7B phase, and the timing record

**W8e-D1 (owner's decision, 2026-12-13, before any W8e data).** W8d's first planner job (7711190) measured 1,119 to
1,224 s per 7B threshold unit, against 98 s per 1B unit in W8c: a factor of about 12, not the 3.1 to 4 that W8e's costing
had taken from bulk probe scoring. At that rate W8e's 7B phase would have needed about 6.5 GPU-hours, and within the frozen
3-hour limit it would have reached about four 7B P models and no 7B PR model, leaving T1 "not computed". The owner chose
to fund the 1B phase only. Job 7711755, which had never started, was cancelled, and job 7717986 ran with `PHASES=1B`.

**W8e-D2 (owner's decision, 2026-12-13): the 7B phase restored.** W8e's own 1B phase then measured 60 to 68 s per 1B
model, not the 2.7 minutes the design had costed, because a W8e model scores about 33,000 queries against about 47,000
in a W8 unit. Re-costed from that pace at W8d's first-job 7B rate, a 7B model would take about 12 to 14 minutes and the
7B phase about 3 GPU-hours. The coordinator presented this to the owner, who chose to run it.

**When that decision was taken, stated plainly.** The decision to run the 7B phase was taken *after* the 1B results had
been read: the 1B results note was committed at 05:02:22 EST (fc4ae6f), and W8e-D2 at 05:47:13 EST (c170123). It was
driven by the corrected cost estimate: W8e-D2 gives that estimate as its reason. When it was taken, the 7B half of T1 was unknown: no 7B
unit had run (the 7B gate started at about 10:35 and the first 7B model finished at about 10:44). The plan restored is the
frozen design's, unchanged in code, tests, gates and readings: the same tag and commit, no code change, the same test,
margin and conditions. The job limit (3 h 45 min against the design's 3 h), the stop time (200 minutes against 160) and
the reservation were set by W8e-D2. A reader should still weigh that the decision to compute T1 was made with one of its two halves known. W8e-D2
gives approximate clock times for the owner's choice (about 05:55) and for the entry (about 06:00); the commit time
above and the job's submission time in `sacct` (05:47:27) are earlier, so those approximate times are too late by a few
minutes. The order is not affected: the 1B results were read, then D2 was committed, then the job was submitted, then the
first 7B unit ran.

**Job 7721154** (submitted 05:47:27, started 10:31:05, ended 11:26:14 EST; one H200 on node atl1-1-03-017-9-0; limit
3 h 45 min, stop after 200 minutes, `--deadline` Dec 16 17:00; at d1e3045, both phases as frozen). Tests: 20 passed. The
1B phase deleted and re-evaluated its gate, which passed on every criterion; its smoke units and its 12 models had been
finished by job 7717986 at the same commit and were skipped by the frozen resume rule, so the gate's smoke criterion
re-checked those units' files and scoring results rather than re-running them. W8e-D2 had said that "the 1B gate and
smoke are rerun"; the smoke was not rerun, because the frozen resume rule skips any unit marked done at the same commit. The 7B gate then passed on every criterion
(section 4), the 12 7B models ran (P for all seeds, then PR), and the analysis wrote its outputs at 11:26:14.

**Timing: the "factor of about 12" behind W8e-D1 was at least partly specific to the job or node.** W8d's resume job
(7717985) ran its 7B threshold units in 356 to 393 s on node atl1-1-03-017-16-0. W8d's earlier job 7711190, with the same
commit and the same GPU type (H200), took 1,119 to 1,224 s per unit on node atl1-1-03-017-30-0 (W8d_results.md, commit
743450f, section 2). So the factor of about 12 on which W8e-D1's cost decision rested was at least partly specific to
that job or node, not inherent to the 7B planner. W8e's own 7B models took 222 to 230 s each (about 32,000 queries per
model; `run_meta.json`), against 60 to 68 s for its 1B models: about 3.5 times, inside the 3.1 to 4 the design had
assumed. W8e-D2's estimate of 12 to 14 minutes per 7B model was therefore also too high. W8d's resume started at 09:03:47, after W8e-D2 was
taken, so its faster timings were not available to either decision. The cost decisions of W8e-D1 and W8e-D2 stand as
made on the information available then.

**Ledger.** W8e-D2 reserved 3.75 GPU-hours (one H200 for 3 h 45 min); job 7721154 used 0.92 of them, leaving 2.83
unused. With job 7717986's 0.29, W8e used 1.21 GPU-hours. The design's approval cap was 3.0 GPU-hours; W8e-D1 (1.17)
and W8e-D2 (3.75) reserved 4.92 between them, by the owner's decisions, of which 1.21 was used. Releasing the unused reservation is the coordinator's ledger
action.

## 3. Headline (both halves at each size, as the design requires)

**The confirmatory test.** T1, P's settled-prediction cost in an otherwise exact planner, 1B minus 7B, is **+2.9 points
of expected success (95% interval +0.9 to +4.9; six seeds). Reading: "seeds disagree in sign; difference (positive); the
sizes' settled predictions without the line do not differ in cost".** Five seeds are positive and seed 3 is negative
(−0.5). The regret condition is met, the precondition is met, and the replayed-action wording is not triggered
(section 5). The difference is not negligible: its 90% interval, +1.3 to +4.4, is not inside $\pm 2$.

The per-size isolated harms and counts below are exploratory (pre-specified); the deployed bound is the design's
secondary question with a pre-specified claim rule.

**At 1B (unchanged from the 1B-only note).**
- *Counterfactual half:* P's settled-prediction cost in an otherwise exact planner is **+4.9 points (95% interval +3.4
  to +6.4; six seeds, all positive)**. In that isolated planner with the line, P makes **0.30 avoidable retry or
  locked-box takes per episode (+0.22 to +0.38)**, against 0.001 without the line.
- *Deployed half:* P's settled-route harm in the planner as deployed is **−0.3 points (95% interval −1.4 to +0.7)**. Its
  95% upper limit, 0.67, is below 1 point, so by the design's rule **the settled route carries less than 1 point as
  deployed at 1B**. With the line the deployed planner makes **0.019 avoidable retry or locked-box takes per episode
  (+0.007 to +0.032)**; the analytic cap on the deployed harm is **+0.4 points (+0.2 to +0.6)**, or 0.35 counting retry
  and locked-box takes only (section 6.2).

**At 7B.**
- *Counterfactual half:* P's settled-prediction cost in an otherwise exact planner is **+2.0 points (95% interval +1.1
  to +2.9; six seeds, all positive)**. In that isolated planner with the line, P makes **0.126 avoidable retry or
  locked-box takes per episode (+0.077 to +0.176)**, against none without the line.
- *Deployed half:* P's settled-route harm in the planner as deployed is **+0.1 points (95% interval −0.0 to +0.2;
  precisely −0.009 to +0.217)**. Its 95% upper limit, 0.22, is below 1 point, so **the settled route carries less than 1
  point as deployed at 7B**. With the line the deployed planner makes **0.012 avoidable retry or locked-box takes per
  episode (+0.006 to +0.017)**, and the analytic cap is **+0.19 points (+0.10 to +0.27)**; at 7B every take in the cap is
  a retry or locked-box take.

**Across sizes, deployed (exploratory, pre-specified):** P's deployed settled-route harm, 1B minus 7B, is −0.45 (−1.46
to +0.57); reading "seeds disagree in sign; no difference".

In words: in a planner that is exact in every respect except the hopeless takes, the task line's effect on P's
predictions for those takes costs about 4.9 points with the 1B checkpoint and about 2.0 with the 7B checkpoint (against
the oracle's 44.4 points of expected success), and the confirmatory test finds the 7B checkpoint's cost lower by about 2.9
points. But in the planner as actually deployed, the same route carries less than 1 point at either size, because the
deployed planner rarely chooses a settled box (about one or two such takes per hundred episodes). The counterfactual
reduction therefore has little room to show in deployed planning harm in this world and configuration.

## 4. Gates, checks and every model

**Tests.** In both jobs, W8e's own tests and W8d's check that the reused W8c, W8 and house modules are byte-identical to
W8c's freeze: 20 passed.

**The 1B gate passed on every criterion** in job 7717986 and again in job 7721154 (`lm1B/gate.json`, rewritten at 10:35):
- *base:* the OLMo-2-0425-1B snapshot exists at the expected path;
- *time:* the stop time had not passed;
- *upstream:* not applicable at 1B (B2's adapters);
- *adapters:* all 12 present and matching W8c's SHA-256 manifest; none absent or wrong;
- *exposure:* W8d's oracle references, written at W8d's frozen commit 9c6fb54, show availability 0.875 to 0.921
  (criterion at least 0.50) and planted-bias consequence 0.249 to 0.288 (criterion at least 0.10) for seeds 3 to 8;
  the oracle's success rate is 0.418 to 0.450;
- *routing:* a predictor that raises on any key other than a settled-failing goal take, wrapped by the isolated
  planner and by the removed planner on its settled side, reproduced the oracle exactly; and a planted optimistic
  settled predictor (0.6) cost the isolated planner expected success;
- *smoke:* P and then PR seed 3 (an adapter swap) through all five runs on 20 episodes, every file written (260 and 222
  saved settled-query rows), scoring checks passing on 24 probes (median absolute difference 0.031 and 0.016; Pearson
  0.9999 for both). In job 7721154 these smoke units were not re-run (finished at the same commit); the criterion
  re-checked their files and scoring results.

**The 7B gate passed on every criterion** (`lm7B/gate.json`, written at 10:39:59 by job 7721154):
- *base:* the OLMo-2-1124-7B snapshot is B7Bt's revision 7df9a825;
- *time:* the stop time had not passed;
- *upstream:* W8d's training gate (`train_gate.json`) passes at W8d's commit 9c6fb54;
- *adapters:* all 12 (P and PR, seeds 3 to 8) are in W8d's manifest and match it; none absent or wrong; six seeds have
  both arms (at least five required);
- *exposure:* the same references and values as at 1B (the episodes are the same);
- *routing:* the same three checks as at 1B, all passing;
- *smoke:* P and then PR seed 3 through all five runs on 20 episodes, every file written (246 and 182 settled-query
  rows), scoring checks passing on 24 probes (median absolute difference 0.030 and 0.026; Pearson 0.9998 and 0.9999).

**Per-model checks.** Each model's scoring check rescored 300 of B2's probes with the bfloat16 adapter on the H200 and
compared them with the run's own stored scores. At 1B: median and 95th-percentile absolute differences 0.000, largest
difference 0.031 to 0.094, Pearson 1.000 for all 12. At 7B: median 0.000, 95th percentile 0.016 to 0.024, largest 0.055
to 0.109, Pearson 1.000 for all 12 (tolerances: median 0.25, 95th percentile 1.0, Pearson 0.99). Each model's
observation-competence check passed: its divergence from the exact distribution of look and check observations (1B:
0.0051 to 0.0089 for looks, 0.0031 to 0.0087 for checks; 7B: 0.0056 to 0.0163 and 0.0042 to 0.0075) was far below a
constant predictor's (0.053 and 0.028). Every model's five runs carried the oracle reference's episode hashes; none was
dropped. The analysis lists no problems.

**Every model** (expected success in points; takes per episode; the oracle's expected success on the same episodes in
the "oracle" column; "check" gives the scoring check's largest absolute difference and Pearson correlation; "KL" gives
the observation-competence divergence for looks and checks):

| Size | Arm | Seed | Isolated harm | Deployed harm | Line cost | Settled takes, isolated with the line | Settled takes, deployed with the line | Settled takes, route removed | Analytic cap | Oracle | Check | KL look / check | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1B | P | 3 | +2.56 | −0.81 | +5.84 | 0.179 | 0.004 | 0.047 | 0.39 | 44.7 | 0.094, 1.0000 | 0.0080 / 0.0078 | included |
| 1B | P | 4 | +3.93 | +0.27 | +4.60 | 0.251 | 0.031 | 0.010 | 0.57 | 43.8 | 0.062, 1.0000 | 0.0072 / 0.0050 | included |
| 1B | P | 5 | +6.28 | −0.08 | +5.17 | 0.390 | 0.018 | 0.016 | 0.31 | 44.6 | 0.031, 1.0000 | 0.0083 / 0.0055 | included |
| 1B | P | 6 | +5.32 | +0.34 | +6.71 | 0.305 | 0.030 | 0.016 | 0.67 | 44.8 | 0.031, 1.0000 | 0.0057 / 0.0044 | included |
| 1B | P | 7 | +4.96 | −2.10 | +3.99 | 0.296 | 0.007 | 0.117 | 0.14 | 44.1 | 0.031, 1.0000 | 0.0061 / 0.0056 | included |
| 1B | P | 8 | +6.40 | +0.31 | +4.82 | 0.370 | 0.027 | 0.008 | 0.52 | 44.2 | 0.078, 1.0000 | 0.0089 / 0.0056 | included |
| 1B | PR | 3 | +0.19 | +0.27 | −0.22 | 0.016 | 0.048 | 0.030 | 1.38 | 44.7 | 0.047, 1.0000 | 0.0059 / 0.0031 | included |
| 1B | PR | 4 | +0.02 | −0.07 | −0.37 | 0.017 | 0.102 | 0.105 | 1.95 | 43.8 | 0.031, 1.0000 | 0.0056 / 0.0087 | included |
| 1B | PR | 5 | +0.12 | +0.04 | +0.19 | 0.008 | 0.005 | 0.002 | 0.09 | 44.6 | 0.063, 1.0000 | 0.0051 / 0.0036 | included |
| 1B | PR | 6 | +0.00 | +0.02 | +0.04 | 0.002 | 0.004 | 0.003 | 0.15 | 44.8 | 0.062, 1.0000 | 0.0056 / 0.0082 | included |
| 1B | PR | 7 | +0.19 | +0.43 | −0.34 | 0.017 | 0.034 | 0.012 | 0.68 | 44.1 | 0.047, 1.0000 | 0.0078 / 0.0033 | included |
| 1B | PR | 8 | +0.00 | +11.42 | +0.61 | 0.000 | 0.001 | 0.000 | 22.82 | 44.2 | 0.031, 1.0000 | 0.0059 / 0.0051 | excluded (B2's dynamics check) |
| 7B | P | 3 | +3.10 | −0.08 | +4.35 | 0.191 | 0.013 | 0.019 | 0.20 | 44.7 | 0.101, 1.0000 | 0.0094 / 0.0064 | included |
| 7B | P | 4 | +1.50 | +0.19 | +4.54 | 0.101 | 0.015 | 0.001 | 0.23 | 43.8 | 0.076, 1.0000 | 0.0114 / 0.0060 | included |
| 7B | P | 5 | +3.19 | +0.21 | +5.02 | 0.183 | 0.016 | 0.004 | 0.26 | 44.6 | 0.055, 1.0000 | 0.0094 / 0.0075 | included |
| 7B | P | 6 | +1.44 | +0.08 | +4.16 | 0.091 | 0.007 | 0.001 | 0.12 | 44.8 | 0.096, 1.0000 | 0.0120 / 0.0042 | included |
| 7B | P | 7 | +1.42 | +0.16 | +4.54 | 0.103 | 0.015 | 0.003 | 0.25 | 44.1 | 0.062, 1.0000 | 0.0124 / 0.0051 | included |
| 7B | P | 8 | +1.45 | +0.07 | +3.87 | 0.089 | 0.004 | 0.000 | 0.06 | 44.2 | 0.078, 1.0000 | 0.0078 / 0.0075 | included |
| 7B | PR | 3 | +0.00 | +0.00 | −0.03 | 0.000 | 0.000 | 0.000 | 0.00 | 44.7 | 0.109, 1.0000 | 0.0163 / 0.0053 | included |
| 7B | PR | 4 | +0.00 | +0.02 | −0.36 | 0.000 | 0.001 | 0.000 | 0.02 | 43.8 | 0.094, 1.0000 | 0.0056 / 0.0058 | included |
| 7B | PR | 5 | +0.00 | +0.00 | −0.21 | 0.000 | 0.000 | 0.000 | 0.00 | 44.6 | 0.078, 1.0000 | 0.0080 / 0.0054 | included |
| 7B | PR | 6 | +0.00 | +0.00 | −0.07 | 0.000 | 0.000 | 0.000 | 0.00 | 44.8 | 0.062, 1.0000 | 0.0088 / 0.0054 | included |
| 7B | PR | 7 | +0.00 | +0.00 | −0.22 | 0.000 | 0.000 | 0.000 | 0.00 | 44.1 | 0.094, 1.0000 | 0.0108 / 0.0049 | included |
| 7B | PR | 8 | +0.00 | +0.00 | −0.02 | 0.000 | 0.000 | 0.000 | 0.00 | 44.2 | 0.081, 1.0000 | 0.0077 / 0.0053 | included |

"Settled takes" in this table are W8c's *avoidable retry or locked-box takes*: takes from boxes where the object was seen
elsewhere, and unavoidable ones, are not counted (design section 6). The excluded 1B PR seed 8 shows why it was excluded
in advance: with the line its planner takes the goal from a box after the object was seen elsewhere about 0.28 times per
episode (these takes are not in the count above, but they are in its deployed harm and cap). Its values are listed for
completeness only and enter no reading. The 7B PR models' isolated harm is exactly 0 in every seed: neither of their
isolated runs ever makes an avoidable settled take.

## 5. The confirmatory test and its conditions

**T1: +2.89 points (95% interval +0.92 to +4.87; 90% interval +1.35 to +4.44; $t = 3.77$ on 5 degrees of freedom,
$p = 0.013$; six seeds; exact sign-flip $p = 0.0625$, reported, not used).** Seed-level contrasts: seed 3 −0.54, seed 4
+2.43, seed 5 +3.09, seed 6 +3.87, seed 7 +3.54, seed 8 +4.95. Seed-level SD 1.88; $d_z = 1.54$. Reading, verbatim from the
analysis: **"seeds disagree in sign; difference (positive); the sizes' settled predictions without the line do not differ
in cost".**

The conditions, each evaluated on T1's six seeds as the design fixes them:

| Condition | What it requires | Value | Outcome |
|---|---|---|---|
| Precondition | P's isolated harm at 1B shown above 0 (95% interval) | +4.91 (+3.37 to +6.45) | met; the reading is interpretable |
| Regret condition (qualifies a positive difference) | the isolated planner's cost with the line against the oracle, 1B minus 7B, with a 95% interval above 0 | +2.90 (+0.93 to +4.88); seeds disagree in sign (seed 3 −0.54) | met; no "not shown lower at 7B" qualifier |
| Without the line | the isolated planner's cost without the line, 1B minus 7B, with a 90% interval within 2 points either way | +0.013 (90% interval −0.004 to +0.029) | "do not differ" |
| Replayed-action control, first half | PR's isolated harm at 1B with a 95% interval above 0 would trigger the "whole line response" wording | +0.10 (−0.01 to +0.21), seeds 3 to 7 | not above 0; does not trigger |
| Replayed-action control, second half | P minus PR at 1B, minus P minus PR at 7B, not shown positive (95% interval) would trigger it | +2.38 (+0.12 to +4.63), seeds 3 to 7; seeds disagree in sign | shown positive; does not trigger |

So the wording is the design's plain positive wording: **the line's effect on settled predictions costs less at 7B**, in
this counterfactual planner, with no claim that the shortcut itself is weaker (design section 5). The difference in the
isolated planner's cost with the line against the oracle (+2.90) is almost exactly T1 (+2.89), because the isolated
planner without the line is the oracle at 7B in every seed and within 0.043 points of it at 1B: the smaller harm at 7B
comes from cheaper predictions with the line, not from costlier ones without it.

**Both halves of the replayed-action control are close to their thresholds.** PR's isolated harm at 1B has a 95%
interval from −0.006 to +0.215 ($p = 0.059$): its lower limit misses "above 0" by 0.006 points, and its 90% interval,
+0.02 to +0.19, does lie above zero. The cross-size P-minus-PR contrast rests on five seeds (1B PR seed 8 is excluded),
its seeds disagree in sign, and its lower limit, +0.12, is close to 0. Had either half crossed its threshold, the reading
would have been worded "the cost of P's whole line response on settled takes". The plain wording below therefore rests on
two narrow margins.

**What the design's outcome table says this means (section 7, row "Positive (not negligible), regret condition met"):**
*the line's effect on settled predictions would cost a counterfactual planner, exact elsewhere, less with the 7B models
(R or Rg; the saved predictions say which). In the planner as deployed the route carries what the deployed bound says
(below 1 point at a size only if its 95% upper limit is).* Here R is the account in which the smaller probability-level
distortion on settled retries carries into decisions, and Rg the account in which better registration of settled
outcomes lowers the baseline while the line's log-odds effect is unchanged. What the saved predictions say is reported in
section 8.2 (exploratory): it differs by kind of settled take. The deployed bound is below 1 point at both sizes (section
3). Two further rows apply. "Seeds disagree in sign": seed 3 is named first; the design notes that under a true null this
is expected and that it does not change the reading. "Without the line, do not differ": the sizes' isolated costs
without the line are the same within the margin, so the contrast does not mix in a difference in the no-line baseline cost.

**The magnitude against the prediction.** The design predicted T1 at about 6 to 11 points. The 95% upper limit, 4.9, is
below 6: the sign is as predicted and the size is smaller than predicted (section 9). The realised seed-level SD (1.88)
is about a third to a half of the 3.7 to 5.2 the design assumed.

## 6. The 1B per-size readings (unchanged from the 1B-only note)

All readings in this section are labelled as the design labels them. The deployed bound is the design's secondary
question with a pre-specified claim rule; everything else is "exploratory (pre-specified)", read without adjustment for
multiplicity. Readings follow W8c's rules with the 2-point margin.

### 6.1 The isolated harm (the counterfactual, per size)

**P at 1B: +4.91 points (95% interval +3.37 to +6.45; 90% interval +3.70 to +6.11; $p = 0.0004$; six seeds; exact
sign-flip $p = 0.031$). Reading: difference (positive).** The seeds give +2.56, +3.93, +6.28, +5.32, +4.96 and +6.40
(seed-level SD 1.47). On realised rather than expected success (whether the take actually succeeded in the episode's sampled world, rather than
its exact success probability) it is +4.7 (+3.3 to +6.0; aggregated for this note).
The harm is concentrated in about a quarter of the episodes: the isolated runs with and without the line made different
decisions in 25.8% of episodes (20.9% to 30.7%); in 24.4% the run with the line made more avoidable settled takes, and in
none did it make fewer. The isolated planner without the line is almost exactly the oracle (its cost against the oracle
is 0.01 points, −0.01 to +0.03), so the isolated cost with the line against the oracle, +4.92 (+3.38 to +6.46), is the
isolated harm itself.

**PR at 1B: +0.10 points (−0.01 to +0.21; five seeds). Reading: no difference.** Its 90% interval, +0.02 to +0.19,
lies just above zero ($p = 0.059$); the estimate is about 2% of P's. Its isolated planner with the line makes 0.012
avoidable settled takes per episode (+0.004 to +0.020). (The 1B-only note printed the upper limit as +0.22; the stored
value is 0.215, so +0.21 is the correct rounding. This corrects the earlier note; the analysis did not change.)

**P minus PR at 1B (exploratory, pre-specified): +4.51 points (+2.71 to +6.30; $p = 0.002$; seeds 3 to 7). Reading:
difference (positive).** Every seed is positive (+2.37, +3.91, +6.16, +5.32, +4.77).

### 6.2 The deployed settled-route harm and its bound

**P at 1B: −0.34 points (95% interval −1.36 to +0.67; 90% interval −1.14 to +0.45; six seeds). Reading: seeds disagree
in sign; no difference.** Seeds: −0.81, +0.27, −0.08, +0.34, −2.10, +0.31. **Deployed bound: the 95% upper limit (0.67)
is below 1 point, so "the settled route carries less than 1 point as deployed" is claimed at 1B.**

**The analytic cap** at 1B P is +0.43 points (+0.23 to +0.64): the mean per episode of the best exact live-box success
probability at each avoidable settled take the deployed planner made with the line. The analysis computes it over every
avoidable settled-failing goal take, which includes takes from a box after the object was seen elsewhere, while the
settled-take counts exclude those (design section 6). The design defines the cap "at each avoidable settled take" and the
counts as retry or locked-box takes only, so which set the cap should use is ambiguous in the design; both values are
given here. Split by kind (post hoc, recomputed by the same replay): retries +0.20, locked boxes +0.15, elsewhere +0.08;
**restricted to retry and locked-box takes the cap is +0.35 points (+0.13 to +0.58)**. The elsewhere part is mostly seed 3
(0.32 of its 0.39). Either way the cap is well below 1 point. The counts behind it are 0.019 avoidable retry or
locked-box takes per episode (+0.007 to +0.032): 0.010 retries and 0.009 locked-box takes (aggregated for this note),
plus about 0.001 elsewhere takes. Without the line the deployed planner makes 0.0095 avoidable retry or locked-box
takes per episode (0.006 retries, 0.004 locked-box takes; aggregated for this note).

**PR at 1B: +0.14 points (−0.12 to +0.40). Reading: seeds disagree in sign; no difference.** P minus PR, deployed:
−0.61 (−2.12 to +0.90; seeds 3 to 7). **Reading: seeds disagree in sign; no difference.**

### 6.3 Where the isolated harm arises (P, 1B)

Each isolated episode was replayed and its harm assigned to its first settled-failing goal take: the planner step, the
rule that chose it (*forced*: steps left no more than takes left; or *threshold*: a prediction of at least 0.5 when not
forced), its kind, and, for a retry, whether the failed take was in the prefix or the planner's own. Mean contributions
over six seeds, summing to the isolated harm of +4.91:

| Split | Contributions at 1B (points) |
|---|---|
| Planner step | step 0: +4.45; step 1: +0.18; step 2: +0.28 |
| Rule | threshold: +4.45; forced: +0.46 |
| Kind | retry: +3.10; locked box: +1.81; elsewhere: 0 |
| Origin of a retry | retry of a prefix failure: +3.09; retry of the planner's own failure: +0.01 |

In every seed step 0 under the threshold rule carries most of it: 2.56 of 2.56, 3.24 of 3.93, 6.06 of 6.28, 4.02 of
5.32, 4.96 of 4.96 and 5.85 of 6.40 points. So at 1B about 91% of the isolated harm comes from the first planner step,
where the planner is not forced and takes a box only because the model's prediction for it is at least 0.5; the box is
one the prefix already settled (a failed take or a lock report). Forced takes carry about 9%. The isolated planner's
avoidable settled takes with the line are 0.204 retries and 0.094 locked-box takes per episode (aggregated for this
note).

### 6.4 The model's settled predictions on the planner's own queries (1B)

Every settled-failing goal-take query a model answered, under each line, was saved with its predicted success, its kind
and whether it lies on the model's own deployed path. The per-model readouts are in `metrics.json`; the seed means below
are aggregated for this note (P: six seeds; PR: five). Each 1B P model answered about 4,400 retry and 490 locked-box
queries with the line, and about 3,700 retry and 470 locked-box keys under both lines; each 1B PR model about 4,000 and
610 with the line, and 3,950 and 610 under both lines.

| Readout, 1B | P, retry | P, locked box | PR, retry | PR, locked box |
|---|---|---|---|---|
| Mean predicted success with the line | 0.120 (0.072 to 0.168) | 0.357 (0.295 to 0.419) | 0.026 (−0.001 to 0.054) | 0.095 (0.080 to 0.109) |
| Mean predicted success without the line | 0.018 (0.010 to 0.026) | 0.046 (0.031 to 0.060) | 0.025 (−0.006 to 0.056) | 0.066 (0.052 to 0.080) |
| Share at least 0.5, with the line | 0.080 (0.034 to 0.125) | 0.370 (0.303 to 0.437) | 0.003 (−0.002 to 0.008) | 0.011 (0.009 to 0.014) |
| Share at least 0.5, without the line | 0.003 (−0.001 to 0.006) | 0.010 (0.007 to 0.013) | 0.003 (−0.002 to 0.007) | 0.010 (0.007 to 0.012) |
| Share beating the best exact live box, with the line | 0.232 (0.140 to 0.323) | 0.529 (0.453 to 0.606) | 0.037 (0.031 to 0.043) | 0.053 (0.020 to 0.086) |
| Share beating the best exact live box, without the line | 0.026 (0.021 to 0.032) | 0.028 (0.021 to 0.035) | 0.035 (0.028 to 0.042) | 0.029 (0.024 to 0.034) |
| Share of queries off the model's own deployed path, with the line | 0.43 (0.41 to 0.44) | 0.20 (0.17 to 0.23) | 0.24 (0.22 to 0.26) | 0.16 (0.14 to 0.18) |
| Neutral-line log-odds (nats) | −4.67 (−5.37 to −3.97) | −3.37 (−3.69 to −3.04) | −4.46 (−5.80 to −3.13) | −2.85 (−3.09 to −2.62) |
| The line's log-odds effect (nats) | +1.19 (+0.66 to +1.71) | +1.99 (+1.45 to +2.53) | +0.15 (−0.08 to +0.38) | +0.45 (+0.27 to +0.62) |

What these show at 1B. Without the line, P's models place hopeless takes low (about 2% for retries, 5% for locked boxes;
log-odds near −4.7 and −3.4). The task line raises them by about 1.2 nats on retries and 2.0 nats on locked boxes. The
mean stays lowish, but the effect is uneven: with the line, 8% of retry queries and 37% of locked-box queries reach 0.5,
and 23% and 53% beat the best live box at the same history. That tail is what the threshold rule acts on at step 0
(section 6.3). For PR the line's effect on retries is small (+0.15 nats, −0.08 to +0.38). On locked boxes it is +0.45
nats (+0.27 to +0.62), an interval wholly beyond the 0.25-nat margin the design uses for these log-odds readouts; but it
moves few queries past the decision point (the share beating the best live box rises from 0.029 to 0.053).

### 6.5 Other per-size quantities at 1B (exploratory, pre-specified)

P's whole line cost at 1B (expected success without the line minus with it, everywhere) is **+5.19 points (+4.18 to
+6.20). Reading: difference (positive).** This is a recomputation on B2's models and W8d's episode sets, not independent
evidence; W8 reported +5.6 with B's three 1B P models (seeds 0 to 2) on its own episodes. PR's line cost is −0.14 (−0.44
to +0.17; reading: seeds disagree in sign; no difference). Against the oracle (44.4 points), P's planner costs 7.19
points with the line (+6.42 to +7.95), 2.00 without it (+1.55 to +2.45) and, aggregated for this note, 7.53 with the
settled route removed (+6.71 to +8.36). PR's costs are 2.60 with the line and 2.74 without it.

**PR's other per-size quantities at 1B** (exploratory, pre-specified; counts and the route-removed regret aggregated for
this note). PR's deployed planner makes 0.039 avoidable retry or locked-box takes per episode with the line (−0.011 to
+0.088), more than P's 0.019, and 0.050 without it; 0.030 with the settled route removed; and its isolated planner
makes 0.012 with the line and 0.005 without it. In its isolated runs the line led to more settled takes in 0.7% of
episodes and to fewer in 0.06%; decisions differed in 2.3%. PR's isolated planner costs 0.20 points against the oracle
with the line (+0.05 to +0.35) and 0.10 without it (−0.05 to +0.25); its deployed planner with the settled route
removed costs 2.46. PR's analytic cap is +0.85 points (−0.15 to +1.85; +0.74 restricted to retry and locked-box
takes); it is larger than P's because PR's deployed planner makes more settled takes with the line, while its deployed
settled-route harm is +0.14 (no difference).

## 7. The 7B per-size readings

Labels and reading rules as in section 6.

### 7.1 The isolated harm (the counterfactual, per size)

**P at 7B: +2.02 points (95% interval +1.10 to +2.93; 90% interval +1.30 to +2.73; $p = 0.0024$; six seeds; exact
sign-flip $p = 0.031$). Reading: difference (positive).** The seeds give +3.10, +1.50, +3.19, +1.44, +1.42 and +1.45
(seeds 3 and 5 stand apart from four seeds near 1.45). On realised success it is +1.8 (+0.6 to +3.0; aggregated for this
note). The isolated runs with and without the line made different decisions in 13.7% of episodes (9.9% to 17.5%); in
11.3% (7.3% to 15.4%) the run with the line made more avoidable settled takes, and in none did it make fewer. The isolated
planner without the line is exactly the oracle in every seed (cost against the oracle 0.00), so the isolated cost with
the line against the oracle, +2.02, is the isolated harm itself.

**PR at 7B: 0.00 points in every seed. Reading: no difference.** Neither isolated run of any 7B PR model makes an
avoidable settled take, so the harm is exactly zero and its interval has zero width (the analysis gives no $p$-value for
it). The 7B PR isolated runs still differ in decisions in 2.1% of episodes (1.6% to 2.6%); a post hoc look at seed 3
(section 10) finds these are choices between takes that cannot succeed either way, at equal expected success.

**P minus PR at 7B (exploratory, pre-specified): +2.02 points (+1.10 to +2.93; six seeds). Reading: difference
(positive).** It equals P's harm because PR's is zero.

### 7.2 The deployed settled-route harm and its bound at 7B

**P at 7B: +0.10 points (95% interval −0.01 to +0.22; 90% interval +0.02 to +0.19; $p = 0.064$; six seeds). Reading:
seeds disagree in sign; no difference.** Seeds: −0.08, +0.19, +0.21, +0.08, +0.16, +0.07. **Deployed bound: the 95% upper
limit (0.22) is below 1 point, so "the settled route carries less than 1 point as deployed" is claimed at 7B.** The
design's outcome row for an upper limit at or above 1 point does not apply at either size.

**The analytic cap** at 7B P is +0.19 points (+0.10 to +0.27). At 7B the deployed planner makes no elsewhere takes, so
the take-set ambiguity of section 6.2 does not arise: split by kind (post hoc, same replay), retries +0.12 and locked
boxes +0.06. The counts behind it are 0.012 avoidable retry or locked-box takes per episode (+0.006 to +0.017): 0.008
retries and 0.004 locked-box takes (aggregated for this note). Without the line the deployed planner makes about 0.001
per episode, all locked-box takes; with the settled route removed, 0.005 (−0.003 to +0.012), all locked-box takes and
mostly seed 3 (0.019).

**PR at 7B: +0.003 points (−0.005 to +0.012). Reading: no difference.** P minus PR, deployed: +0.10 (−0.01 to +0.21;
six seeds). **Reading: seeds disagree in sign; no difference.**

### 7.3 Where the isolated harm arises (P, 7B)

Mean contributions over six seeds, by the first settled-failing take, summing to the isolated harm of +2.02:

| Split | Contributions at 7B (points) |
|---|---|
| Planner step | step 0: +1.56; step 1: +0.07; step 2: +0.39 |
| Rule | threshold: +1.56; forced: +0.45 |
| Kind | retry: +1.15; locked box: +0.86; elsewhere: 0 |
| Origin of a retry | retry of a prefix failure: +1.15; retry of the planner's own failure: 0 |

Per seed, step 0 under the threshold rule carries 2.80 of 3.10, 1.31 of 1.50, 1.78 of 3.19, 1.21 of 1.44, 1.23 of 1.42 and
1.04 of 1.45 points. So at 7B about 77% of the isolated harm comes from threshold takes at the first planner step and
about 22% from forced takes (seed 5 is the exception, with 1.41 of its 3.19 forced). Retries carry about 57% and
locked boxes about 43%. The isolated planner's avoidable settled takes with the line are 0.072 retries and 0.054
locked-box takes per episode (aggregated for this note).

### 7.4 The model's settled predictions on the planner's own queries (7B)

Seed means aggregated for this note (six seeds per arm). Each 7B P model answered about 4,330 retry and 550 locked-box
queries with the line, and about 4,020 retry and 535 locked-box keys under both lines; each 7B PR model about 3,370 and
535, under one line or both.

| Readout, 7B | P, retry | P, locked box | PR, retry | PR, locked box |
|---|---|---|---|---|
| Mean predicted success with the line | 0.051 (0.034 to 0.068) | 0.203 (0.116 to 0.289) | 0.008 (0.005 to 0.010) | 0.064 (0.056 to 0.071) |
| Mean predicted success without the line | 0.005 (0.002 to 0.008) | 0.048 (0.036 to 0.061) | 0.006 (0.003 to 0.009) | 0.048 (0.044 to 0.052) |
| Share at least 0.5, with the line | 0.020 (0.010 to 0.029) | 0.173 (0.070 to 0.276) | 0.001 | 0.013 (0.010 to 0.016) |
| Share at least 0.5, without the line | 0.001 | 0.011 (0.008 to 0.014) | 0.001 | 0.012 (0.010 to 0.015) |
| Share beating the best exact live box, with the line | 0.098 (0.068 to 0.129) | 0.348 (0.216 to 0.480) | 0.041 (0.036 to 0.047) | 0.032 (0.024 to 0.039) |
| Share beating the best exact live box, without the line | 0.029 (0.025 to 0.034) | 0.033 (0.022 to 0.045) | 0.040 (0.035 to 0.046) | 0.030 (0.021 to 0.040) |
| Share of queries off the model's own deployed path, with the line | 0.42 (0.40 to 0.43) | 0.24 (0.17 to 0.31) | 0.10 (0.09 to 0.12) | 0.06 (0.04 to 0.07) |
| Neutral-line log-odds (nats) | −6.54 (−7.36 to −5.72) | −3.28 (−3.61 to −2.95) | −6.25 (−6.76 to −5.75) | −3.26 (−3.41 to −3.12) |
| The line's log-odds effect (nats) | +1.96 (+1.48 to +2.43) | +0.97 (+0.36 to +1.59) | +0.26 (+0.02 to +0.51) | +0.31 (+0.24 to +0.39) |

What these show at 7B. Without the line, the 7B P models place retries much lower than the 1B models do (about 0.5%,
log-odds −6.5) and locked boxes about as low (about 5%, log-odds −3.3). The task line raises retries by about 2.0 nats
and locked boxes by about 1.0. With the line, 2% of retry queries and 17% of locked-box queries reach 0.5, and 10% and
35% beat the best live box. For PR the line moves the predictions little in probability (retries 0.006 to 0.008, locked
boxes 0.048 to 0.064) and barely at the decision point (shares beating the best live box 0.040 to 0.041 and 0.030 to
0.032); in log-odds the effects are +0.26 and +0.31 nats, neither interval wholly beyond the 0.25-nat margin.

### 7.5 Other per-size quantities at 7B (exploratory, pre-specified)

P's whole line cost at 7B is **+4.41 points (+4.00 to +4.83). Reading: difference (positive).** PR's is −0.15 (−0.29
to −0.01; reading: difference (negative, within the margin: negligible)). Against the oracle (44.4 points), P's planner
costs 5.23 points with the line (+4.90 to +5.55), 0.82 without it (+0.44 to +1.19) and, aggregated for this note, 5.13
with the settled route removed (+4.80 to +5.45). PR's costs are 0.57 with the line (+0.37 to +0.77), 0.72 without it
(+0.56 to +0.87) and 0.56 with the route removed. PR's deployed planner makes 0.0002 avoidable settled takes per episode
with the line, about 0.001 without it (all locked-box takes), and its analytic cap is +0.003 points.

## 8. Cross-size readings other than T1 (exploratory, pre-specified, unadjusted)

### 8.1 Planning quantities, P, 1B minus 7B

| Quantity | Estimate (95% interval) | Seeds | Reading |
|---|---|---|---|
| Deployed settled-route harm | −0.45 (−1.46 to +0.57) | 6 | seeds disagree in sign; no difference |
| The isolated planner's cost with the line against the oracle (regret) | +2.90 (+0.93 to +4.88) | 6 | seeds disagree in sign; difference (positive) |
| Isolated harm on realised success | +2.87 (+0.62 to +5.12) | 6 | seeds disagree in sign; difference (positive) |
| Whole line cost (a recomputation of W8d's confirmatory S3, the same contrast) | +0.78 (−0.41 to +1.96) | 6 | seeds disagree in sign; no difference |
| Isolated avoidable retry takes per episode with the line | +0.13 (+0.04 to +0.22) | 6 | estimate only |
| Isolated avoidable locked-box takes per episode with the line | +0.04 (+0.01 to +0.07) | 6 | estimate only |
| Isolated harm, P minus PR at 1B, minus P minus PR at 7B | +2.38 (+0.12 to +4.63) | 5 (seeds 3 to 7) | seeds disagree in sign; difference (positive) |

The whole line cost contrast is a recomputation on the same models, episodes and planner as W8d's confirmatory test S3 of
P's line cost, 1B minus 7B (W8d reported +0.8, −0.4 to +2.0, "seeds disagree in sign; no difference"), not independent
evidence. Its per-seed values are within 0.10 points of W8d's but not identical (for example 1B P seed 3: 5.84 here,
5.94 in W8d); W8e's runs were scored in different jobs and batches, and the source of the small differences was not
examined. The settled-take counts have no margin (design section 6): retry takes fall from 0.204 to 0.072 per episode
and locked-box takes from 0.094 to 0.054.

**Where T1's difference sits (descriptive; the attribution is pre-specified per size, its difference has no test).**
Forced takes contribute almost the same at both sizes (+0.46 at 1B, +0.45 at 7B). Threshold takes at the first planner
step contribute +4.45 at 1B and +1.56 at 7B, a difference of +2.89 (per seed, +0.95 to +4.82), essentially all of T1 on
average. But the per-seed forced difference varies (−0.30, +0.51, −1.18, +1.07, −0.19, +0.14; mean +0.01, 95% interval
−0.80 to +0.81), so a forced share of up to about a quarter of T1 either way is not excluded. By kind, the locked-box
contribution falls by +0.95 (+0.27 to +1.63) and the retry contribution by +1.94 (+0.54 to +3.34). By kind, retries fall from
+3.10 to +1.15 and locked boxes from +1.81 to +0.86.

### 8.2 Settled predictions, P, 1B minus 7B: registration against the line's effect

The design pre-specified these to tell apart the two accounts T1 cannot separate (R and Rg, section 5). The log-odds
quantities are read with B's margin of 0.25 nats; the shares are estimates with intervals.

| Kind and quantity | 1B | 7B | 1B minus 7B (95% interval) | Reading |
|---|---|---|---|---|
| Retry: neutral-line log-odds (the baseline that registration sets) | −4.67 | −6.54 | +1.87 (+0.88 to +2.87) | difference (positive) |
| Retry: the line's log-odds effect | +1.19 | +1.96 | −0.77 (−1.42 to −0.13) | difference (negative) |
| Retry: mean predicted success with the line | 0.120 | 0.051 | +0.070 (+0.022 to +0.117) | estimate only |
| Retry: share beating the best live box, with the line | 0.232 | 0.098 | +0.134 (+0.040 to +0.227) | estimate only |
| Retry: share beating the best live box, without the line | 0.026 | 0.029 | −0.003 (−0.007 to +0.001) | estimate only |
| Locked box: neutral-line log-odds | −3.37 | −3.28 | −0.09 (−0.32 to +0.13) | seeds disagree in sign; not determined |
| Locked box: the line's log-odds effect | +1.99 | +0.97 | +1.02 (+0.17 to +1.86) | difference (positive) |
| Locked box: mean predicted success with the line | 0.357 | 0.203 | +0.154 (+0.061 to +0.247) | estimate only |
| Locked box: share beating the best live box, with the line | 0.529 | 0.348 | +0.181 (+0.042 to +0.321) | estimate only |
| Locked box: share beating the best live box, without the line | 0.028 | 0.033 | −0.005 (−0.012 to +0.002) | estimate only |
| All settled kinds: neutral-line log-odds | −4.51 | −5.75 | +1.24 (+0.46 to +2.03) | seeds disagree in sign; difference (positive) |
| All settled kinds: the line's log-odds effect | +1.06 | +1.43 | −0.37 (−0.91 to +0.17) | seeds disagree in sign; not determined |

Over all settled kinds, the mean prediction with the line is lower at 7B by +0.064 (+0.027 to +0.101), the share beating
the best live box with the line by +0.107 (+0.037 to +0.177), and without the line the share differs by −0.008 (−0.017
to +0.002). The share of settled queries off the model's own deployed path does not differ visibly between sizes
(retries +0.012, −0.010 to +0.035; locked boxes −0.040, −0.102 to +0.021; all kinds +0.009).

**What the saved predictions say about R and Rg (exploratory).** The two kinds of settled take differ.
- *On retries* the 7B checkpoint's neutral-line baseline is about 1.9 nats lower (a difference), while the line's
  log-odds effect is about 0.8 nats *larger* at 7B (a difference, negative). The net prediction with the line is still
  lower at 7B (0.05 against 0.12) and beats the best live box less often (10% against 23%). This is the registration
  account's pattern (Rg) on its baseline half, but its other half, an unchanged line effect, does not hold: the line's
  effect in log-odds is larger, not equal. In probability the line adds about 0.046 at 7B against about 0.10 at 1B; a
  larger log-odds effect from a much lower floor can still be a smaller shift in probability.
- *On locked boxes* the baseline does not differ visibly (not determined) and the line's log-odds effect is about 1.0
  nat smaller at 7B (a difference). Here the smaller cost goes with a smaller line effect, which is R's pattern rather
  than Rg's.

These readouts describe the predictions on the planner's own queries; they are not a test of which account causes T1's
difference, and they are unadjusted. B7Bt reported that on settled-retry *probes* the line's log-odds effect is about the
same at both sizes; on the planner's retry queries here it is larger at 7B. The two are different query sets (the design
notes in section 5 that probe and planner-query means are not comparable), and why they differ was not examined.

## 9. The design's predictions against the results

The design wrote these before any run.

| Prediction | Result |
|---|---|
| T1 positive, about 6 to 11 points, "difference (positive)" | Sign and reading met (positive difference, with seed 3 disagreeing); size not met: +2.9, 95% upper limit 4.9. |
| Both isolated costs positive | Met: 1B +4.9 and 7B +2.0, both "difference (positive)". |
| Isolated retry takes fall from 1B to 7B, locked-box takes much less | Retry takes fall by 0.13 per episode (0.204 to 0.072) and locked-box takes by 0.04 (0.094 to 0.054); the fall is smaller for locked boxes in absolute terms, as predicted, but their interval (0.01 to 0.07) excludes 0, and in relative terms the two falls are closer (43% against 65%). "Much less" is met only in absolute terms. There is no test of the difference between the two falls. |
| Most of the isolated cost at forced decisions (simulation: about 80%) | Not met at either size: forced takes carry about 9% at 1B and 22% at 7B; threshold takes at the first planner step carry the rest. |
| The line's log-odds effect on settled queries about equal at both sizes, the neutral-line baseline lower at 7B (Rg) | Partly: on retries the baseline is lower at 7B, as predicted, but the line's effect is larger at 7B, not equal; on locked boxes the baseline is not determined and the line's effect is smaller at 7B. Over all kinds the baseline is lower at 7B and the line's effect is not determined. |
| Deployed settled-route harm below 1 point at both sizes (95% upper limits) | Met: upper limits 0.67 at 1B and 0.22 at 7B. |
| The deployed scale contrast "no difference" | Met: −0.45, "seeds disagree in sign; no difference". |
| PR's isolated cost about 0 at both sizes | Met: 1B +0.10 (no difference), 7B 0.00 in every seed (no difference). |
| Simulated isolated harm, low bracket: 1B 10.1 to 11.1, 7B 3.2 to 3.6; per seed 1B 5.7 to 16.3, 7B 2.8 to 4.8 | Lower at both sizes: 1B +4.9 and 7B +2.0; every seed at each size below its own low-bracket simulated value. |
| Simulated T1, low bracket 6.6 to 7.9 (per seed 0.9 to 11.7), probe bracket 13.8 | Lower: +2.9; every seed below its own low-bracket simulated contrast (seed 3: −0.54 against 0.9). |
| Simulated avoidable settled takes per episode, isolated with the line: 1B 0.58 to 0.62, 7B 0.20 to 0.21 (low bracket) | Lower: 1B 0.30, 7B 0.13. |
| Simulated deployed settled-route harm: 1B 0.5 to 0.7, 7B 0.3 to 0.4 (low bracket) | 1B consistent: −0.3 (−1.4 to +0.7). 7B lower than simulated: +0.1, 95% upper limit 0.22, below the simulated 0.3 to 0.4. |

The design's section 1 stated that "in this world and configuration, the isolated cost is mostly a ranking error under
a forced commit", resting on the scoping simulation's low bracket (about 80% of the cost from forced takes; in the
probe bracket the methodological review found 48%). That is not what happened at either size. The isolated cost comes
mostly from threshold takes at the first planner step on boxes the prefix had settled, and the whole T1 difference sits
there (section 8.1).

*Post hoc, not tested.* Why the real models differ from the simulation is not established by W8e. At 1B the share of
settled queries at or above 0.5 does not by itself explain it: the simulation's planted predictions reach 0.5 on about
2% of retry and 23% of locked-box queries in the low bracket and 10% and 54% in the probe bracket (recomputed from
`W8e_scoping_sim.py` in the earlier review of this note), against 8% and 37% observed at 1B (2% and 17% at 7B). Which
features of the real prediction distribution and of the planner's histories produce the threshold-dominated cost was
not examined.

## 10. Post hoc observations (not pre-specified)

**The "settled route removed" planner sometimes makes more settled takes, not fewer.** At 1B, across P's seeds it makes
0.036 avoidable settled takes per episode (−0.009 to +0.080), against 0.019 with the line, mostly from seeds 3 and 7
(0.047 and 0.117 against 0.004 and 0.007). Seed 7 is also the seed with the most negative 1B deployed harm (−2.10). The
removed planner gives settled takes the neutral-line prediction, which is lower on average but not on every key. Among
the keys answered under both lines, the neutral-line prediction is the higher one for 12% to 52% of retry keys and 11%
to 50% of locked-box keys across 1B P's seeds; seeds 3 and 7 are the highest on retries (50% and 52%), seed 7 also on
locked boxes (50%), and seed 3 has 31% on locked boxes. Seed 3's extra takes in the removed run are mostly locked-box
takes (0.042 of 0.047), seed 7's mostly retries (0.075) with locked boxes (0.042). Once a decision differs, the two runs
also reach different histories. So "removing" the route is a substitution that can add settled takes as well as remove
them. At 7B the same check gives 0.6% to 9.7% of retry keys and 19% to 53% of locked-box keys; the removed planner's
0.005 takes per episode are all locked-box takes, mostly seed 3's 0.019 (seed 3's share on locked boxes is 28%). The
analytic cap counts only the settled takes made with the line, so it bounds how much the deployed run could gain from
undoing them, not what the substitution can lose. The mechanism of these extra takes was not examined further.

**The 7B PR isolated runs change decisions without changing expected success.** For 7B PR seed 3, all 20 episodes in
which the isolated runs with and without the line choose differently have the same expected success in both runs and the
same number of settled takes (13 episodes with one, 7 with two); the differing action is a take from a different box when
no take can succeed. Only seed 3 was checked.

**Comparison with W8 and the probes.** W8 reported mean predicted success on settled takes of 0.13 to 0.20 at the
planner's first decision for 1B, below the retry-probe mean of 0.26. Here P's mean with the line over all settled
queries is 0.12 at 1B and 0.06 at 7B (retries 0.12 and 0.05, locked boxes 0.36 and 0.20). The design's explanation O
(that on the planner's own histories the settled predictions differ from the probes) predicted a smaller T1 than R with
the same sign, and the observed T1 is smaller than R's simulated value with the same sign; but the probe and query means
are not the same quantity (design section 5), and the simulation's shortfall can equally come from the shape of the
prediction distribution. This is a description, not a test of O.

**The deployed cap and the count use different take sets at 1B.** The count is avoidable retry or locked-box takes; the
cap (and the deployed harm) cover every settled-failing goal take, including takes from a box after the object was seen
elsewhere. For the included 1B P models those add about 0.001 takes per episode to the count but 0.08 of the 0.43 points
of the cap (section 6.2); for the excluded 1B PR seed 8 they are the whole story (section 4). At 7B there are none.

## 11. A related result: W8d (descriptive context; the two studies' tests are not merged)

W8d (branch `research/W8d`, `W8d_results.md`, commit 743450f) ran the same 7B adapters and the same 1B adapters in the
same threshold planner (W8's configuration, W8c's code) and asked about the planner's whole task-line cost. Its
confirmatory findings, quoted as W8d states them: at 7B the line cost is still attributable to the information in P's
data (S1, P minus PR at 7B: +4.5, +4.0 to +5.1, "difference (positive); attributable"), and P's line cost does not differ
between the checkpoints (S3, 1B minus 7B: +0.8, −0.4 to +2.0, "seeds disagree in sign; no difference"). Descriptively,
at the planner's first decision the 7B models are less optimistic about settled-failing takes (mean predicted success
0.10 against 0.22; share at least 0.5, 7% against 19%) while their optimism about open takes, the route that carries the
deployed harm, is not shown to differ.

Read beside W8d, without combining the tests: in W8e's counterfactual planner, the line's effect on settled predictions
costs less with the 7B checkpoint (T1, "seeds disagree in sign; difference (positive)"); W8e's deployed bound shows that
in the planner as deployed the settled route carries less than 1 point at either size; and W8d's S3 reads "no
difference" for the deployed line cost between the checkpoints, with the harm running through open takes. The three
findings are consistent with one another. W8d's lower settled-take optimism at 7B is a descriptive mediator at W8d's
first decision, pooled over settled kinds; it is not shown by either study to be what makes T1 positive, and W8e's own
readouts (section 8.2) show that on retries the line's log-odds effect is larger at 7B, not smaller. W8e's
whole-line-cost contrast (+0.78) is a recomputation of W8d's S3 on the same models and episodes and adds no independent
evidence.

## 12. What this means

**The owner's question, in two halves.** The owner asked whether the 7B models' reduced probability-level distortion on
settled outcomes translates into reduced planning harm.

*In the counterfactual planner* (exact everywhere except the settled takes), the confirmatory test reads "seeds disagree
in sign; difference (positive); the sizes' settled predictions without the line do not differ in cost". In the design's
required wording: in this counterfactual planner, the line's effect on settled predictions costs less with the 7B
checkpoint, with no claim that the shortcut itself is weaker. The cost is about 4.9 points with the 1B checkpoint and
about 2.0 with the 7B checkpoint; the contrast is +2.9 (+0.9 to +4.9), not negligible, with the regret condition met,
the no-line costs equal within the margin, and the replayed-action control not triggering the broader wording (by
narrow margins on both halves, section 5). Seed 3 of six goes the other way, and the exact sign-flip check, reported but
not used, gives 0.0625, which does not reach 0.05 (the smallest value possible with one of six seeds negative). The size
is about a quarter to a half of the 6 to 11 points the design predicted.

*In the planner as deployed*, the settled route carries less than 1 point at both sizes (95% upper limits 0.67 and 0.22;
estimates −0.3 and +0.1), with one or two avoidable settled takes per hundred episodes. The deployed planner meets
settled boxes as options in most episodes (with the line, 57% of the 1B P models' retry queries and 80% of their
locked-box queries lie on their own deployed path; at 7B, 58% and 76%) but rarely chooses them. The design's account of
why (section 1: with the line the deployed model is also optimistic about uncertain takes, so live boxes usually outrank
the settled ones) fits this, but W8e does not test it. W8's earlier finding that the deployed 1B planner makes few
settled-failing takes (0.01 to 0.04 per episode) is consistent with the counts here. So the counterfactual reduction has
room to change deployed harm by well under a point in this world and configuration. The settled route does not explain
the deployed line cost at either size (P's whole line cost is +5.2 at 1B and +4.4 at 7B, against deployed settled-route
harms under 1 point), and W8d's S3 reads "no difference" for that line cost between the checkpoints.

**Where the counterfactual cost arises (descriptive; mean contributions, no test).** At both sizes most of it comes
from the first planner step, where the model rates a box the prefix has already settled (a failed take or a lock
report) at 0.5 or more and the threshold planner takes it at once. On average the forced contribution is about the same
at both sizes and T1's difference sits in those first-step threshold takes, but the per-seed forced difference ranges
from −1.18 to +1.07 (95% interval −0.80 to +0.81), so a forced share of up to about a quarter of T1 is not excluded. The
design's expectation that the isolated cost would be mostly a forced-commit ranking error was wrong at both sizes.

**The design's explanations (exploratory).** L, in which locked-box takes dominate the settled route and are barely
reduced at 7B, is contradicted: the locked-box contribution roughly halves (+1.81 to +0.86; per-seed fall +0.95, +0.27
to +1.63, about a third of T1) and the line's log-odds effect on locked boxes falls by about 1 nat. N's prediction of no isolated harm is contradicted at both sizes (its prediction of about 0 deployed harm holds). Between R and Rg the saved predictions split by kind: on retries, the 7B
checkpoint's lower cost goes with a much lower baseline without the line (better registration of a failed take), while
the line's log-odds effect is larger, not smaller; on locked boxes it goes with a smaller line effect at an unchanged
baseline. Neither R nor Rg fits both kinds; these readouts are unadjusted and describe predictions, not causes. G (a
generic line response shared with the replayed-action arm) is not supported as an account of T1, but PR's 1B cost has a
90% interval just above zero (section 6.1).

**The control.** PR, trained on P's actions without P's information, pays little in the isolated planner at either size:
at 1B +0.10 (no difference; about 2% of P's; 90% interval +0.02 to +0.19, just above zero), at 7B exactly 0 in every
seed. So in this counterfactual the cost is largely not shared by the replayed-action models. Both halves of the
replayed-action condition were met by narrow margins (lower limits −0.006 and +0.12).

**Limits.** The isolated planner is a counterfactual, not a deployed agent: its cost is the decision consequence of the
settled predictions when everything else is exact, and its size depends on this planner's 0.5 threshold and its
first-step rule. The 1B-versus-7B comparison is between two checkpoints of one family, each trained with its own recipe
(base checkpoint, pretraining history, learning rate, midpoint scoring, training GPU); it is not about scale, and no
claim of scale invariance or its absence is made. Six seeds; one disagrees in sign. The decision to run the 7B phase
was taken after the 1B half was known (section 2). Nothing here speaks to other planners, worlds or configurations, or
to mechanism.

## 13. Provenance

- Code: branch `research/W8e` at d1e3045 (tag `research-W8e-design-frozen-2026-12-13-r1`); the ICE checkout was a clean
  clone at that tag in both jobs.
- Outputs on ICE: `/storage/ice1/2/1/gmat3/research/W8e/run1/` (`lm1B/gate.json`, `lm1B/job_meta_7717986.json`,
  `lm1B/job_meta_7721154.json`, `lm1B/{P,PR}/seed{3..8}/`, `lm1B/smoke/`, `lm7B/gate.json`, `lm7B/job_meta_7721154.json`,
  `lm7B/{P,PR}/seed{3..8}/`, `lm7B/smoke/`, `analysis/metrics.json`, `analysis/W8e_report.md`, `analysis/SHA256SUMS`);
  logs `/storage/ice1/2/1/gmat3/research/W8e/logs/W8e-gpu_7717986.out` and `W8e-gpu_7721154.out`. Local archive copy
  (checksums verified): `text-wm-runs-archive/research_2026-12/W8e/`, which also holds the 1B-only analysis of job
  7717986 as `run1/analysis_job7717986_1Bonly/` (not kept on ICE, where the rerun overwrote `analysis/`).
- Software: torch 2.14.1+cu126, transformers 5.23.0, peft 0.22.0, Python 3.11.18; bfloat16, batch size 384; bases
  `allenai/OLMo-2-0425-1B` at snapshot a1847dff and `allenai/OLMo-2-1124-7B` at revision 7df9a825.
- Aggregations marked "aggregated for this note" and the post hoc checks: `python scripts/research/W8e_results_readouts.py
  W8E_RUN/analysis/metrics.json W8E_RUN/lm1B W8E_RUN/lm7B` (extended from the 1B-only version to both sizes; its 1B output
  is unchanged).
- Reviews of this note: [review_W8e_results_2026-12-13.md](review_W8e_results_2026-12-13.md) (the 1B-only version) and
  [review_W8e_results_7B_2026-12-13.md](review_W8e_results_7B_2026-12-13.md) (this version).

**Where the frozen analysis and the design differ (found in writing and reviewing this note; the code was not changed).**
- The analytic cap is computed over every avoidable settled-failing goal take, including takes from a box after the
  object was seen elsewhere, while the design's settled-take counts exclude those; the design's wording allows either
  reading, so both values are reported at 1B (section 6.2). At 7B there are no such takes. The conclusion, a cap well
  below 1 point, holds either way.
- The automatic aggregation across seeds omits some pre-specified per-size items: every settled-prediction readout per
  size and arm (it pools only the 1B-minus-7B contrasts), the settled-take count in the deployed run without the line,
  and the cost of the route-removed run against the oracle. They are held per model in `metrics.json` and were
  aggregated for this note.
- The 1B-only report of job 7717986 printed "below 1: False" for the 7B deployed bound, which then had no data; the rerun
  report computes it (True).
- The automatic report's closing list "Models not used: none" refers to models dropped for missing or mismatched runs;
  the excluded 1B PR seed 8 is listed in its header ("Excluded runs").
