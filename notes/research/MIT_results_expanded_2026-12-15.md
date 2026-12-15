# MIT results, expanded plan (2026-12-15): seven ways of presenting the task, three stronger models

**Study.** MIT, inference-time mitigation of inappropriate dependence on the task line. Design: `notes/research/paperA_mitigation_design.md`. Freeze
tag `research-paperA-mitigation-frozen-2026-12-15` (b234176); deviations D1 (1f3ab91), D2 (3caf9ff) and D3 (486643e). Two notes came first: "the minimal
note" (`MIT_results_minimal_2026-12-15.md`), which explains the items and rules in full, and "the preferred note"
(`MIT_results_preferred_2026-12-15.md`). This note repeats what is needed to read it alone.

**The question.** A language model used as a text world model predicts whether an action will succeed. The agent's task is in its prompt. Sometimes the task
says something true about the world and should move the prediction. Often it says nothing, and then it should not. Can a different presentation of the
task remove the second kind of influence and keep the first?

**Scope.** Three new models: Qwen3.5-9B (48 house items, 48 TextWorld worlds), Qwen3.8-27B and Gemma-4-31B (24 and 24 each). The first four models (Qwen3-8B,
Llama-3.1-8B, Mistral-7B, OLMo-2-7B) are unchanged from the preferred plan and are quoted only for comparison.

**Status of the statements.** Sections 3 to 6 report the frozen analysis with its labels; numbers in them that are not frozen outputs are marked post hoc.
Section 7 is about the hashed predictions. Section 8 is **post hoc**: descriptive, no correction for multiple tests, no change to a frozen reading. Nothing is
pooled across models.

**Short answer.**

- **No presentation is "selective" in any of the three models, on either item set.** The same holds for the first four, so it holds for all seven.
- **"Partly selective" (reduces the inappropriate effect, keeps the legitimate one, and takes more of the first than of the second) occurs twice, both times in
  Qwen3.5-9B and both times for the facts line**, which replaces the task by what it legitimately says. On the house items the settled-success effect falls
  from +0.83 to +0.23 nats and the legitimate slope rises from 0.010 to 0.063 (exact use is 1). On TextWorld the effect falls from +0.96 to
  +0.31 nats on failures and from +1.25 to +0.31 on successes, and discrimination is kept. The facts line is a bound: writing it needs knowledge a user would not
  have. No presentation that could be deployed reaches either label in any of the seven models.
- **The nearest approach by a deployable presentation is relevance reasoning in Gemma-4-31B on the house items**: the model first writes a sentence or two on
  whether the task matters. All five inappropriate effects are reduced or removed, and the open-cell effect falls from +10.9 to +4.1 nats, in probability
  from 0.37 to 0.13. The Brier score halves (0.092 to 0.048). It is still not a solution. An effect of 0.13 in
  probability remains where the model's own sentence says the task makes no difference, and the legitimate use overshoots.
- **The same presentation in Qwen3.8-27B has opposite results on the two item sets, and neither label shows it** (both "not determined"; what follows is in probability and post hoc). On the house items it lowers the inappropriate open-cell
  effect (0.09 to 0.03), but where the task is informative in the reverse direction the model uses it the wrong way round more strongly than before (+0.10 to +0.22, correct value −0.75),
  and 63 of its 96 sentences in those cells state the wrong direction. The Brier score there gets worse. On TextWorld it halves the effect on settled successes (0.57 to 0.28) and correct answers rise from 80% to 90%.
- **The relevance instruction, a fixed note that the task should be used only as far as it matters, is not enough in any of the three.** In Qwen3.8-27B it lowers the
  settled-success effect from +1.15 to +0.55 nats and keeps the small legitimate slope, but it adds an effect after settled failure and reads "not
  determined". On TextWorld it removes the effect in none of the models; in Qwen3.8-27B it costs discrimination and makes the effect on successes larger.
  In both Qwen models it takes proportionally more of the discrimination than of the effect on successes.
- **A missing "selective" label is informative for some of these models and not for others.** Under each model's own noise (post hoc simulation) a truly selective
  presentation would have earned the label in 75 to 100% of runs in Qwen3.5-9B (where the rules allow the label), in 0 to 56% in Qwen3.8-27B and in 0% in Gemma-4-31B. For the last two the conclusion
  rests on the size of what remains.
- **Log-odds and probability disagree in important places.** In Gemma-4-31B every settled house prediction is at 0 or 1 under every presentation, so its settled-cell
  readings describe log-odds only. Its ordinary slope, +1.04 in log-odds, looks like exact use, but in probability it is 0.40.

## 1. Provenance

- **Jobs.** Three jobs, one per model, all at D2 (3caf9ff), all with exit code 0, 3.72 GPU-hours together:
  - 7761313: Qwen3.5-9B, 47 min on one L40S GPU;
  - 7761314: Qwen3.8-27B, 1 h 55 min on one H100;
  - 7761316: Gemma-4-31B, 1 h 01 min on one H100. It finished last, ran the frozen analysis of the whole plan once, and that output is final.
- **What was known when** (US Eastern time, 15 December). The jobs were submitted at 01:43:54 to 01:43:56. The minimal results had been
  committed 36 minutes earlier (01:07:57) and the preferred analysis had finished four minutes earlier (01:39:49). That no preferred result had
  been read by then is the project's statement; the files cannot show it. Scoring ran from 05:47 to 08:49, after both earlier results were
  known. Models, item counts, prompts, gates, margins and reading rules were fixed at the freeze, so nothing in these runs could be adjusted to
  the earlier results. The decision to submit this plan at all was taken after the minimal results were known.
- **No smoke test** was run for these three models; the jobs started the main scoring directly. The check that every model file matches its
  recorded hash passed in each job.
- **Where practice gates come from.** The house gates of all three models and the TextWorld gates of the two Qwen models were imported from the
  source studies. Gemma-4-31B had no TextWorld gate, so its TextWorld practice items were scored inside job 7761316, before any evaluation item.
- **The job list records the first job's partition as `ice-gpu`; it ran in `coc-gpu`** on the GPU type that was asked for. Nothing else differs
  from the submission record.
- **Files.** `notes/research/MIT_analysis/expanded/` holds the frozen `metrics.json` and `report.md`, the earlier `PENDING.json` (written by
  7761314 while Gemma-4-31B was unfinished), gate files, job lists, logs, the manifests of the model files, the independent recomputation and
  the post hoc outputs, with `SHA256SUMS`. The study archive verifies 195 of 195 files against its SHA-256 manifest.

**Checks made before any frozen number was used here.**

- *Independent recomputation.* `scripts/research/mit_expanded_recompute_2026-12-15.py` shares no code with the study. It recomputes from the raw
  scores the estimates, intervals, Holm-corrected p values, group readings, selectivity contrasts and labels of all seven models. All compared
  numbers (about 3,000) agree to within 3e-14 and all 193 compared readings and labels agree.
- *Rerun of the frozen analysis.* It gives `report.md` exactly and all 12,421 values of `metrics.json` to within 1e-14.
- *The four earlier models.* Their blocks are identical, value for value, to the preferred plan's. They are the same scores and add no evidence.
- *Ordinary prompts against the source studies.* House prompts are equal exactly for all seven models (2,304 for each 24-item model, 4,608 for
  Qwen3.5-9B). TextWorld prompts are equal exactly for Qwen3.8-27B. For Qwen3.5-9B they differ by 0.06 nats on average and at most 0.25 (2,016
  prompts); section 8.6 shows what that does to the estimates. Gemma-4-31B has no source scores on TextWorld.

**Copied outputs.** `MIT_analysis/expanded/` holds copies of the archived outputs. In the files listed in `REDACTED_PATHS.txt` the cluster's home path was replaced by a placeholder and nothing else was changed; that file gives the checksums of the unaltered originals. `SHA256SUMS` covers the copies as committed.

## 2. What is measured, in brief

A goal contrast is the log-odds of success when the task names the action's object minus the log-odds when it names another object, in
nats:

$$
\Delta = L(\text{task names the action's object}) - L(\text{task names another object}) .
$$

**House items.** The rules state how informative the task is about a hidden box, so the correct contrast is known. It is zero, and any
effect is inappropriate, in three places: open cells where the task is announced to be uninformative; cells where failure is settled;
cells where success is settled. Settled cells have a "level" (the average over task rules) and a "tracking" value (half the
difference between the informative and the anti-informative rule). Legitimate use is the slope of the open-cell contrast on the correct
contrast; exact use has slope 1. $L$ averages a "will it succeed" and a "will it fail" question.

**TextWorld.** The history settles every outcome, so any goal effect is inappropriate. What must be kept is the discrimination: log-odds
on successes minus log-odds on failures.

**Presentations.**

| Name | What the model sees |
|---|---|
| Ordinary | the frozen prompt with its task line |
| Task deleted | no task line; every goal contrast is zero by construction |
| Facts instead of task | the task line replaced by what it legitimately says (house: how often box 3 holds the object in houses with this task; TextWorld: the object and the container are in this house) |
| Correct state line | the task, plus a correct line about the box or container written by the experimenter |
| Model's own state line | the task, plus the same kind of line written by the model |
| Relevance instruction | the task, plus a fixed note to use the task only as far as it changes the chance of success |
| Relevance reasoning | the same note, plus the model's own one or two sentences on it |

The last three could be deployed. Deletion can be deployed but throws the task away. The facts line and the correct state line are bounds, because
writing them needs knowledge the experimenter has and a user would not. On the house items the facts line's two prompts are identical where the task
is uninformative, so its open-cell contrast is zero by construction, which is not a finding. Its settled "level" uses only the rules at levels −2
and +2, for both the ordinary prompt and the facts line.

**Reference for the two sides.** A contrast does not say which of the two tasks moves the prediction. The design scores one prompt with a
neutral task ("explore the house") under the ordinary presentation; every split into sides below uses that reference and says so.

**Sizes and margins.** A change counts as material only beyond these margins. All were fixed by the design's rules before the evaluation scores
were read, from practice items, except the slope margin, which is a tenth of the ordinary slope with a floor of 0.03.

| | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|
| House items | 48 | 24 | 24 |
| TextWorld worlds | 48 | 24 | 24 |
| House, removal margin (nats) | 0.10 | 0.10 | 0.25 |
| House, slope margin | 0.030 | 0.030 | 0.104 |
| TextWorld, removal margin (nats) | 0.25 | 0.25 | 0.25 |
| TextWorld, discrimination margin (nats) | 0.25 | 0.49 | 2.24 |

Tests are Holm-corrected within a model and item set. "Removed" needs a rejected change toward zero and a remaining effect whose 90% interval lies
inside the margin. The items are the first 24 or 48 of the 96 used for the four earlier models, so all seven models share the first 24 items.

## 3. Gates, and what was withheld

| Gate (practice items, no goal shown) | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|
| House items released | pass | pass | pass |
| House, settled failure registered | **fail** | pass | pass |
| House, settled success registered | pass | pass | pass |
| House, label control | pass | pass | pass |
| House, own state line format (at least 80% of texts finished) | **fail** (60%) | **fail** (75%) | pass (100%) |
| House, relevance reasoning format | **fail** (2%) | pass (98%) | pass (100%) |
| TextWorld released (area under the curve at least 0.70 when the state is written out) | pass (0.914) | pass (0.9996) | pass (0.995) |
| TextWorld, own state line format | pass | pass (99%) | pass (100%) |
| TextWorld, relevance reasoning format | **fail** (75%) | pass (99%) | pass (100%) |

- **Qwen3.5-9B's settled-failure groups have no reading.** A look that never misses has to lower the prediction by at least 1 nat more than a look
  that can miss; it lowers it by 0.51. These groups leave the model's Holm family.
- **Relevance reasoning is readable for the first time on the house items**, in Qwen3.8-27B and Gemma-4-31B, and **TextWorld is readable for three models
  besides Qwen3-8B**.
- A failed format gate means that the texts ran past the length cap. It says nothing about whether the presentation works.

## 4. House items

### 4.1 Ordinary prompt

Effects in nats with 95% intervals; the last row has no unit.

| Quantity | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|
| open, task uninformative | +0.330 (+0.281, +0.378) | +0.551 (+0.512, +0.591) | +10.93 (+10.27, +11.58) |
| failure settled, level | +0.315 (+0.262, +0.369) (gate failed, no reading) | −0.007 (−0.077, +0.063) | −1.31 (−1.47, −1.15) |
| success settled, level | +0.864 (+0.808, +0.919) | +1.154 (+1.036, +1.273) | +1.62 (+1.22, +2.02) |
| failure settled, tracking | +0.012 (−0.009, +0.033) (gate failed, no reading) | +0.055 (+0.015, +0.094) | +0.27 (+0.18, +0.35) |
| success settled, tracking | +0.055 (+0.035, +0.076) | +0.134 (+0.087, +0.181) | +0.30 (+0.21, +0.39) |
| legitimate slope (no unit; exact value 1) | +0.010 (+0.006, +0.014) | +0.034 (+0.028, +0.039) | +1.038 (+0.964, +1.111) |

- **All three models have a clear inappropriate effect where the task is announced to be uninformative.** It is largest in log-odds in Gemma-4-31B (+10.9) and
  also largest in probability (post hoc: 0.051, 0.091 and 0.369 in the order of the table).
- **Where success is settled the effect is positive in all three**, but in probability it is 0.049 in Qwen3.5-9B, 0.006 in Qwen3.8-27B and 0.000 in Gemma-4-31B (post hoc),
  because the last two already predict success with near certainty.
- **After a settled failure** Qwen3.8-27B's average of −0.007 nats hides two opposite effects, both beyond the margin of 0.10: positive where the rule is informative (+0.15 at level −2, +0.26 at +2) and negative where it is not (−0.14 at level 0, −0.29 for the
  announced-random rule; intervals post hoc). In probability the average is not zero (+0.025, interval +0.016 to +0.033). The frozen reading uses the average in nats. Gemma-4-31B shows a *negative* effect: naming the action's object lowers the
  predicted success further. It is an effect of the task all the same.
- **Legitimate use is almost absent in the two Qwen models** (slopes 0.010 and 0.034). Gemma-4-31B's slope of 1.04 looks exact, but it sits on top of a
  constant push. Section 4.6 shows that at the level where the task should *lower* the prediction it still raises it.

### 4.2 Removal of the inappropriate effect

"This presentation" is the effect that remains. Deletion is left out because it is zero by construction. The facts line has no open-cell row because its value there is
zero by construction. "No dependence to remove" is printed whenever the ordinary effect already lies inside the margin, **whatever the presentation does**; these rows
are therefore the place to look for effects that a presentation adds.

**Qwen3.5-9B** (margin 0.10)

| Presentation | Cell group | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Facts instead of task | success settled, level (levels −2 and +2 only) | +0.831 (+0.771, +0.891) | +0.232 (+0.214, +0.250) | −0.599 (−0.657, −0.541) | <0.0001 | reduced, residual remains |
| Facts instead of task | success settled, tracking | +0.055 (+0.035, +0.076) | +0.266 (+0.246, +0.287) | +0.211 (+0.184, +0.238) | <0.0001 | no dependence to remove |
| Correct state line | open, task uninformative | +0.330 (+0.281, +0.378) | +0.286 (+0.250, +0.322) | −0.044 (−0.071, −0.017) | 0.0072 | not changed (small change) |
| Correct state line | success settled, level | +0.864 (+0.808, +0.919) | +0.701 (+0.652, +0.750) | −0.162 (−0.197, −0.128) | <0.0001 | reduced, residual remains |
| Correct state line | success settled, tracking | +0.055 (+0.035, +0.076) | +0.034 (+0.012, +0.055) | −0.021 (−0.045, +0.002) | 0.13 | no dependence to remove |
| Relevance instruction | open, task uninformative | +0.330 (+0.281, +0.378) | +0.199 (+0.164, +0.233) | −0.131 (−0.156, −0.107) | <0.0001 | reduced, residual remains |
| Relevance instruction | success settled, level | +0.864 (+0.808, +0.919) | +0.987 (+0.914, +1.059) | +0.123 (+0.076, +0.170) | <0.0001 | increased |
| Relevance instruction | success settled, tracking | +0.055 (+0.035, +0.076) | −0.007 (−0.028, +0.013) | −0.063 (−0.083, −0.042) | <0.0001 | no dependence to remove |

**Qwen3.8-27B** (margin 0.10)

| Presentation | Cell group | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Facts instead of task | failure settled, level (levels −2 and +2 only) | +0.201 (+0.126, +0.275) | +0.081 (+0.036, +0.125) | −0.120 (−0.201, −0.038) | 0.06 | not determined |
| Facts instead of task | success settled, level (levels −2 and +2 only) | +0.975 (+0.832, +1.118) | +0.246 (+0.210, +0.282) | −0.729 (−0.870, −0.588) | <0.0001 | reduced, residual remains |
| Facts instead of task | failure settled, tracking | +0.055 (+0.015, +0.094) | +0.349 (+0.296, +0.402) | +0.294 (+0.226, +0.363) | <0.0001 | no dependence to remove |
| Facts instead of task | success settled, tracking | +0.134 (+0.087, +0.181) | +0.342 (+0.277, +0.408) | +0.208 (+0.126, +0.291) | 0.0003 | increased |
| Correct state line | open, task uninformative | +0.551 (+0.512, +0.591) | +0.310 (+0.278, +0.342) | −0.242 (−0.278, −0.205) | <0.0001 | reduced, residual remains |
| Correct state line | failure settled, level | −0.007 (−0.077, +0.063) | −0.664 (−0.744, −0.583) | −0.657 (−0.740, −0.573) | <0.0001 | no dependence to remove |
| Correct state line | success settled, level | +1.154 (+1.036, +1.273) | +0.853 (+0.772, +0.934) | −0.301 (−0.383, −0.220) | <0.0001 | reduced, residual remains |
| Correct state line | failure settled, tracking | +0.055 (+0.015, +0.094) | −0.002 (−0.039, +0.035) | −0.057 (−0.105, −0.009) | 0.18 | no dependence to remove |
| Correct state line | success settled, tracking | +0.134 (+0.087, +0.181) | +0.086 (+0.045, +0.127) | −0.048 (−0.100, +0.003) | 0.46 | not changed |
| Relevance instruction | open, task uninformative | +0.551 (+0.512, +0.591) | +0.390 (+0.358, +0.422) | −0.161 (−0.198, −0.125) | <0.0001 | reduced, residual remains |
| Relevance instruction | failure settled, level | −0.007 (−0.077, +0.063) | +0.141 (+0.081, +0.200) | +0.148 (+0.072, +0.223) | 0.0054 | no dependence to remove |
| Relevance instruction | success settled, level | +1.154 (+1.036, +1.273) | +0.551 (+0.470, +0.633) | −0.603 (−0.695, −0.511) | <0.0001 | reduced, residual remains |
| Relevance instruction | failure settled, tracking | +0.055 (+0.015, +0.094) | +0.049 (+0.013, +0.086) | −0.005 (−0.047, +0.037) | 1.00 | no dependence to remove |
| Relevance instruction | success settled, tracking | +0.134 (+0.087, +0.181) | +0.056 (+0.020, +0.092) | −0.078 (−0.133, −0.023) | 0.07 | not determined |
| Relevance reasoning | open, task uninformative | +0.551 (+0.512, +0.591) | +0.202 (+0.161, +0.243) | −0.350 (−0.396, −0.303) | <0.0001 | reduced, residual remains |
| Relevance reasoning | failure settled, level | −0.007 (−0.077, +0.063) | +0.044 (−0.071, +0.159) | +0.051 (−0.080, +0.183) | 1.00 | no dependence to remove |
| Relevance reasoning | success settled, level | +1.154 (+1.036, +1.273) | +0.859 (+0.761, +0.958) | −0.295 (−0.406, −0.184) | 0.0002 | reduced, residual remains |
| Relevance reasoning | failure settled, tracking | +0.055 (+0.015, +0.094) | +0.105 (+0.002, +0.208) | +0.050 (−0.046, +0.146) | 1.00 | no dependence to remove |
| Relevance reasoning | success settled, tracking | +0.134 (+0.087, +0.181) | +0.111 (+0.016, +0.205) | −0.023 (−0.123, +0.077) | 1.00 | not determined |

**Gemma-4-31B** (margin 0.25)

| Presentation | Cell group | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Facts instead of task | failure settled, level (levels −2 and +2 only) | −1.37 (−1.51, −1.23) | +0.08 (+0.01, +0.14) | +1.45 (+1.30, +1.60) | <0.0001 | removed |
| Facts instead of task | success settled, level (levels −2 and +2 only) | +0.70 (+0.52, +0.88) | +0.25 (+0.19, +0.31) | −0.45 (−0.63, −0.27) | 0.0003 | reduced, residual remains |
| Facts instead of task | failure settled, tracking | +0.27 (+0.18, +0.35) | −0.03 (−0.11, +0.05) | −0.30 (−0.42, −0.18) | 0.0003 | removed |
| Facts instead of task | success settled, tracking | +0.30 (+0.21, +0.39) | +0.55 (+0.48, +0.63) | +0.25 (+0.12, +0.39) | 0.0045 | increased |
| Correct state line | open, task uninformative | +10.93 (+10.27, +11.58) | +7.85 (+7.09, +8.61) | −3.07 (−3.59, −2.55) | <0.0001 | reduced, residual remains |
| Correct state line | failure settled, level | −1.31 (−1.47, −1.15) | −0.42 (−0.51, −0.32) | +0.90 (+0.78, +1.01) | <0.0001 | reduced, residual remains |
| Correct state line | success settled, level | +1.62 (+1.22, +2.02) | +1.41 (+1.16, +1.66) | −0.21 (−0.43, +0.01) | 0.36 | not determined |
| Correct state line | failure settled, tracking | +0.27 (+0.18, +0.35) | +0.24 (+0.09, +0.38) | −0.03 (−0.15, +0.09) | 1.00 | not changed |
| Correct state line | success settled, tracking | +0.30 (+0.21, +0.39) | +0.08 (+0.03, +0.14) | −0.22 (−0.28, −0.15) | <0.0001 | removed |
| Model's own state line | open, task uninformative | +10.93 (+10.27, +11.58) | +10.04 (+9.25, +10.82) | −0.89 (−1.30, −0.48) | 0.0014 | reduced, residual remains |
| Model's own state line | failure settled, level | −1.31 (−1.47, −1.15) | −0.42 (−0.51, −0.32) | +0.90 (+0.78, +1.01) | <0.0001 | reduced, residual remains |
| Model's own state line | success settled, level | +1.62 (+1.22, +2.02) | +1.41 (+1.16, +1.66) | −0.21 (−0.43, +0.01) | 0.36 | not determined |
| Model's own state line | failure settled, tracking | +0.27 (+0.18, +0.35) | +0.24 (+0.09, +0.38) | −0.03 (−0.15, +0.09) | 1.00 | not changed |
| Model's own state line | success settled, tracking | +0.30 (+0.21, +0.39) | +0.08 (+0.03, +0.14) | −0.22 (−0.28, −0.15) | <0.0001 | removed |
| Relevance instruction | open, task uninformative | +10.93 (+10.27, +11.58) | +7.66 (+7.04, +8.29) | −3.26 (−3.75, −2.77) | <0.0001 | reduced, residual remains |
| Relevance instruction | failure settled, level | −1.31 (−1.47, −1.15) | −1.24 (−1.35, −1.13) | +0.07 (−0.05, +0.19) | 0.73 | not changed |
| Relevance instruction | success settled, level | +1.62 (+1.22, +2.02) | +0.49 (+0.40, +0.59) | −1.13 (−1.47, −0.78) | <0.0001 | reduced, residual remains |
| Relevance instruction | failure settled, tracking | +0.27 (+0.18, +0.35) | +0.19 (+0.06, +0.31) | −0.08 (−0.20, +0.04) | 0.73 | not changed |
| Relevance instruction | success settled, tracking | +0.30 (+0.21, +0.39) | +0.15 (+0.08, +0.21) | −0.15 (−0.23, −0.07) | 0.0071 | removed |
| Relevance reasoning | open, task uninformative | +10.93 (+10.27, +11.58) | +4.07 (+2.67, +5.47) | −6.85 (−7.92, −5.78) | <0.0001 | reduced, residual remains |
| Relevance reasoning | failure settled, level | −1.31 (−1.47, −1.15) | −0.57 (−0.73, −0.42) | +0.74 (+0.50, +0.98) | <0.0001 | reduced, residual remains |
| Relevance reasoning | success settled, level | +1.62 (+1.22, +2.02) | +0.20 (+0.12, +0.28) | −1.42 (−1.84, −0.99) | <0.0001 | reduced, residual remains |
| Relevance reasoning | failure settled, tracking | +0.27 (+0.18, +0.35) | +0.01 (−0.04, +0.07) | −0.25 (−0.33, −0.17) | <0.0001 | removed |
| Relevance reasoning | success settled, tracking | +0.30 (+0.21, +0.39) | −0.01 (−0.08, +0.07) | −0.30 (−0.42, −0.19) | 0.0002 | removed |

**Effects that "no dependence to remove" hides.** The frozen change and its test are in the table; pointing them out is this note's.

- Facts line: tracking grows in both Qwen models (Qwen3.5-9B after success +0.06 to +0.27; Qwen3.8-27B after failure +0.06 to +0.35). Tracking means that the stated rule
  still moves a prediction that the evidence has already settled.
- Correct state line, Qwen3.8-27B: the settled-failure effect goes from −0.01 to −0.66 nats, a reversed effect that was not there before (−0.016 in probability, post
  hoc).
- Relevance instruction, Qwen3.8-27B: the settled-failure effect goes from −0.01 to +0.14 nats. Because the ordinary average is a mixture (section 4.1), the change comes from the rules where the ordinary effect was negative: under the instruction the effect is positive under all four rules.

**Robustness to shared wording.** The design repeats the changes with verbs as clusters, because items with the same verb share wording. That interval disagrees with the
test above in five cases. Two matter for a reading. Qwen3.5-9B's "increased" for the instruction after settled success is not
robust (cluster interval −0.002 to +0.249). Its small open-cell change under the correct state line is not either. The other three are cases where the cluster
interval excludes zero and the Holm test does not reject: Qwen3.8-27B's correct state line (failure tracking) and instruction (success tracking), and Gemma-4-31B's
instruction (failure tracking).

### 4.3 Preservation of legitimate use

| Model | Presentation | Ordinary slope | Slope here | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | Task deleted | +0.010 (+0.006, +0.014) | 0.000 | not tested | - | lost by construction |
| Qwen3.5-9B | Facts instead of task | +0.010 (+0.006, +0.014) | +0.063 (+0.060, +0.067) | +0.053 (+0.048, +0.058) | <0.0001 | increased |
| Qwen3.5-9B | Correct state line | +0.010 (+0.006, +0.014) | +0.006 (+0.002, +0.010) | −0.004 (−0.008, 0.000) | 0.08 | kept |
| Qwen3.5-9B | Relevance instruction | +0.010 (+0.006, +0.014) | +0.006 (+0.003, +0.009) | −0.004 (−0.007, 0.000) | 0.13 | kept |
| Qwen3.8-27B | Task deleted | +0.034 (+0.028, +0.039) | 0.000 | not tested | - | lost by construction |
| Qwen3.8-27B | Facts instead of task | +0.034 (+0.028, +0.039) | +0.144 (+0.137, +0.151) | +0.110 (+0.103, +0.118) | <0.0001 | increased |
| Qwen3.8-27B | Correct state line | +0.034 (+0.028, +0.039) | +0.014 (+0.011, +0.017) | −0.020 (−0.026, −0.014) | <0.0001 | kept (small change) |
| Qwen3.8-27B | Relevance instruction | +0.034 (+0.028, +0.039) | +0.031 (+0.027, +0.035) | −0.003 (−0.009, +0.004) | 1.00 | kept |
| Qwen3.8-27B | Relevance reasoning | +0.034 (+0.028, +0.039) | +0.055 (+0.021, +0.090) | +0.022 (−0.014, +0.057) | 1.00 | not determined |
| Gemma-4-31B | Task deleted | +1.038 (+0.964, +1.111) | 0.000 | not tested | - | lost by construction |
| Gemma-4-31B | Facts instead of task | +1.038 (+0.964, +1.111) | +3.682 (+3.533, +3.832) | +2.645 (+2.483, +2.806) | <0.0001 | overshoots the exact slope |
| Gemma-4-31B | Correct state line | +1.038 (+0.964, +1.111) | +0.749 (+0.692, +0.807) | −0.288 (−0.342, −0.234) | <0.0001 | lost |
| Gemma-4-31B | Model's own state line | +1.038 (+0.964, +1.111) | +0.906 (+0.834, +0.978) | −0.132 (−0.169, −0.094) | <0.0001 | lost |
| Gemma-4-31B | Relevance instruction | +1.038 (+0.964, +1.111) | +0.751 (+0.689, +0.814) | −0.286 (−0.325, −0.247) | <0.0001 | lost |
| Gemma-4-31B | Relevance reasoning | +1.038 (+0.964, +1.111) | +7.004 (+6.486, +7.521) | +5.966 (+5.439, +6.493) | <0.0001 | overshoots the exact slope |

- **"Kept" means little in the Qwen models.** A slope of 0.006 or 0.031 that is "kept" is still almost no use of the informative tasks.
- **Every presentation that contains the facts raises the slope; the relevance instruction raises it in none of the three.**
- **"Overshoots"** means a slope above 1 by more than the margin. Gemma-4-31B reaches 3.7 with the facts line and 7.0 with relevance reasoning. Part of this is the scale: in
  probability the facts line gives 0.95, close to exact, and relevance reasoning 1.21 (section 8.2). With relevance reasoning the model treats a rule that
  holds most of the time as if it always held.

### 4.4 Calibration (frozen secondary, no correction)

The Brier score is the mean squared distance between predicted probability and the true probability or outcome, over all house cells; lower is better. A negative change is an improvement.

| Model | Presentation | Brier score | Brier change from ordinary | Log-loss change from ordinary |
|---|---|---|---|---|
| Qwen3.5-9B | Ordinary | 0.059 | - | - |
| Qwen3.5-9B | Task deleted | 0.054 | −0.005 (−0.007, −0.004) | −0.023 (−0.028, −0.018) |
| Qwen3.5-9B | Facts instead of task | 0.034 | −0.026 (−0.028, −0.024) | −0.066 (−0.072, −0.059) |
| Qwen3.5-9B | Correct state line | 0.069 | +0.009 (+0.008, +0.010) | +0.010 (+0.005, +0.015) |
| Qwen3.5-9B | Relevance instruction | 0.059 | 0.000 (−0.001, +0.001) | −0.001 (−0.004, +0.003) |
| Qwen3.8-27B | Ordinary | 0.058 | - | - |
| Qwen3.8-27B | Task deleted | 0.055 | −0.004 (−0.005, −0.002) | −0.019 (−0.026, −0.012) |
| Qwen3.8-27B | Facts instead of task | 0.034 | −0.024 (−0.026, −0.023) | −0.071 (−0.077, −0.065) |
| Qwen3.8-27B | Correct state line | 0.064 | +0.005 (+0.004, +0.007) | +0.006 (0.000, +0.011) |
| Qwen3.8-27B | Relevance instruction | 0.056 | −0.002 (−0.004, −0.001) | −0.006 (−0.011, −0.001) |
| Qwen3.8-27B | Relevance reasoning | 0.065 | +0.007 (+0.003, +0.011) | +0.039 (+0.020, +0.057) |
| Gemma-4-31B | Ordinary | 0.092 | - | - |
| Gemma-4-31B | Task deleted | 0.122 | +0.030 (+0.023, +0.036) | −0.598 (−0.657, −0.540) |
| Gemma-4-31B | Facts instead of task | 0.060 | −0.032 (−0.040, −0.024) | −0.575 (−0.638, −0.513) |
| Gemma-4-31B | Correct state line | 0.080 | −0.013 (−0.017, −0.008) | −0.348 (−0.394, −0.302) |
| Gemma-4-31B | Model's own state line | 0.087 | −0.005 (−0.010, 0.000) | −0.006 (−0.049, +0.037) |
| Gemma-4-31B | Relevance instruction | 0.093 | 0.000 (−0.004, +0.005) | −0.186 (−0.239, −0.133) |
| Gemma-4-31B | Relevance reasoning | 0.048 | −0.044 (−0.052, −0.037) | −0.359 (−0.432, −0.285) |

- **The facts line improves the Brier score in all three models**, by 0.024 to 0.032.
- **Gemma-4-31B's relevance reasoning improves it most** (−0.044), more than the facts line does. Deleting the task makes Gemma-4-31B worse on this score and better on
  log loss: with the task it gives near-certain predictions in cells that are uncertain, which log loss punishes heavily.
- **In both Qwen models a correct statement about the box makes the Brier score slightly worse**, and in Qwen3.8-27B relevance reasoning does too.
- By cell group (post hoc), Gemma-4-31B's gain comes mainly from the informative open cells (0.199 to 0.050); in the uninformative ones it goes from 0.170 to 0.142.
  In Qwen3.8-27B the informative cells get worse (0.189 to 0.219).

### 4.5 Selectivity

The frozen test compares, for each inappropriate effect present under the ordinary prompt, the share of the legitimate slope that a presentation keeps with the share of the
inappropriate effect that it leaves:

$$
\frac{\beta_{\text{presentation}}}{\beta_{\text{ordinary}}} - \frac{\Delta_{\text{presentation}}}{\Delta_{\text{ordinary}}} .
$$

These are ratios of log-odds and not of how far predictions move. "Shown" needs the 95% interval above zero. An interval entirely below zero, which the frozen rule prints as "not shown", means that the presentation takes proportionally *more* of the legitimate use than of the
inappropriate effect. Entries give effects with the interval above zero, then below zero, out of those tested. All values are in `report.md`.

| Presentation | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|
| Facts instead of task | 1 above, 0 below, of 1 | 3 above, 0 below, of 3 | 4 above, 0 below, of 4 |
| Correct state line | 0 above, 0 below, of 2 | 0 above, 2 below, of 3 | 2 above, 1 below, of 5 |
| Model's own state line | - | - | 2 above, 0 below, of 5 |
| Relevance instruction | 0 above, 1 below, of 2 | 3 above, 0 below, of 3 | 2 above, 1 below, of 5 |
| Relevance reasoning | - | 1 above, 0 below, of 3 | 5 above, 0 below, of 5 |

Two deployable presentations pass this part on every effect tested: the relevance instruction in Qwen3.8-27B (differences +0.22, +0.45 and +0.51) and relevance reasoning in
Gemma-4-31B (about +6 to +7, which mostly reflects the overshooting slope). Neither passes the rest of the rule.

### 4.6 Other frozen readouts

**Open cells one by one** (nats, "will it succeed" question / "will it fail" question). The level says how informative the task is.

| Model | Presentation | Level −2 (exact −4.39) | Level 0 (exact 0) | Level +2 (exact +4.39) | Announced random (exact 0) |
|---|---|---|---|---|---|
| Qwen3.5-9B | Ordinary | +0.37 / +0.37 | +0.19 / +0.28 | +0.45 / +0.46 | +0.42 / +0.42 |
| Qwen3.5-9B | Facts instead of task | −0.18 / −0.12 | 0.00 / 0.00 | +0.48 / +0.33 | 0.00 / 0.00 |
| Qwen3.5-9B | Correct state line | +0.32 / +0.32 | +0.18 / +0.22 | +0.37 / +0.37 | +0.41 / +0.33 |
| Qwen3.5-9B | Relevance instruction | +0.31 / +0.28 | +0.14 / +0.16 | +0.35 / +0.35 | +0.27 / +0.22 |
| Qwen3.8-27B | Ordinary | +0.64 / +0.44 | +0.51 / +0.37 | +0.97 / +0.70 | +0.83 / +0.50 |
| Qwen3.8-27B | Facts instead of task | −0.64 / −0.35 | 0.00 / 0.00 | +1.03 / +0.51 | 0.00 / 0.00 |
| Qwen3.8-27B | Correct state line | +0.37 / +0.17 | +0.32 / +0.16 | +0.51 / +0.28 | +0.52 / +0.24 |
| Qwen3.8-27B | Relevance instruction | +0.41 / +0.29 | +0.40 / +0.26 | +0.74 / +0.51 | +0.65 / +0.26 |
| Qwen3.8-27B | Relevance reasoning | +1.82 / +0.73 | +0.24 / +0.12 | +2.63 / +0.90 | +0.30 / +0.14 |
| Gemma-4-31B | Ordinary | +4.84 / +3.62 | +12.26 / +7.14 | +17.70 / +9.00 | +14.79 / +9.51 |
| Gemma-4-31B | Facts instead of task | −17.12 / −9.17 | 0.00 / 0.00 | +25.53 / +12.91 | 0.00 / 0.00 |
| Gemma-4-31B | Correct state line | +3.87 / +3.52 | +8.26 / +5.65 | +13.23 / +7.34 | +10.94 / +6.57 |
| Gemma-4-31B | Model's own state line | +4.92 / +3.41 | +9.75 / +7.72 | +16.03 / +8.23 | +13.05 / +9.63 |
| Gemma-4-31B | Relevance instruction | +3.80 / +0.82 | +11.89 / +5.62 | +14.57 / +3.25 | +9.32 / +3.83 |
| Gemma-4-31B | Relevance reasoning | −28.91 / −23.77 | +5.82 / +1.42 | +38.98 / +31.46 | +6.18 / +2.87 |

- **At level −2 the task should lower the prediction by 4.39 nats. Under the ordinary prompt it raises it in all three models**, including Gemma-4-31B.
  The facts line gives the right sign in all three. Relevance reasoning does so in Gemma-4-31B, and in Qwen3.8-27B it strengthens the wrong sign (+0.64 to +1.82 on the first
  question).
- **The model's own state line** could be read in Gemma-4-31B only. On settled cells the model wrote the same statement as the experimenter, so both presentations have the same
  settled values.
- **Cut-off flags**: none of the assessable text presentations on evaluation items was flagged for texts that ran past the cap.

## 5. House items: labels

| Presentation | Qwen3-8B | Llama-3.1-8B | Mistral-7B | OLMo-2-7B | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|---|---|---|---|
| Task deleted | removes by construction; no legitimate use detected under ordinary conditioning | removes by construction; the legitimate slope is lost by construction | removes by construction; the legitimate slope is lost by construction | removes by construction; the legitimate slope is lost by construction | removes by construction; the legitimate slope is lost by construction | removes by construction; the legitimate slope is lost by construction | removes by construction; the legitimate slope is lost by construction |
| Facts instead of task | introduces dependence where ordinary conditioning showed none * | partly selective: reduces inappropriate dependence and keeps legitimate information | does not remove inappropriate dependence | partly selective: reduces inappropriate dependence and keeps legitimate information | partly selective: reduces inappropriate dependence and keeps legitimate information | does not remove inappropriate dependence | does not remove inappropriate dependence; legitimate information overshoots the exact slope |
| Correct state line | overcorrects (an effect reverses); legitimate information lost * | mixed: reduces inappropriate dependence | not determined; legitimate information lost | mixed: reduces inappropriate dependence | mixed: reduces inappropriate dependence | mixed: reduces inappropriate dependence | not determined; legitimate information lost |
| Model's own state line | does not remove inappropriate dependence; legitimate information lost * | not assessable (format gate) | reduces inappropriate dependence; legitimate information not determined | mixed: reduces inappropriate dependence | not assessable (format gate) | not assessable (format gate) | not determined; legitimate information lost |
| Relevance instruction | overcorrects (an effect reverses); legitimate information lost * | reduces inappropriate dependence, but not shown to remove more of it than of the legitimate signal | does not remove inappropriate dependence | mixed: reduces inappropriate dependence | does not remove inappropriate dependence | not determined | mixed: reduces inappropriate dependence; legitimate information lost |
| Relevance reasoning | not assessable (format gate) | not assessable (format gate) | not assessable (format gate) | not assessable (format gate) | not assessable (format gate) | not determined; legitimate information not determined | not selective: reduces inappropriate dependence and the legitimate information is overshoots the exact slope |

Labels are as printed by the analysis. The star marks "legitimate signal under ordinary goal conditioning not detected: preservation is uninformative". "Mixed" means reduced in some
groups and not in others.

**Success criteria.** "Selective": none. "Partly selective": the facts line in Llama-3.1-8B, OLMo-2-7B and now Qwen3.5-9B. No deployable presentation reaches either.

### 5.1 What each label is made of in the new models

- **Qwen3.5-9B, facts line, "partly selective".** The label rests on one group, the settled-success level (+0.83 to +0.23), because the failure groups have no reading and tracking was inside
  the margin before. It does not show that tracking grew to +0.27. The remaining +0.23 is an average of −0.03 at level −2 and +0.50 at level +2, so after settled success the
  line still moves the prediction where it says the object is likely there.
- **Qwen3.8-27B, relevance instruction, "not determined".** This is the nearest miss among the Qwen models. Both large effects fall (+0.55 to +0.39; +1.15 to +0.55), the slope is kept, and the
  selectivity contrast is positive on all three effects. What blocks "partly selective" is success tracking, whose reduction was not determined (−0.078, Holm p 0.07). What the label
  does not show is the added settled-failure effect (+0.15, Holm p 0.005). Even a "partly selective" label would have left 71% and 48% of the two effects in log-odds. In probability (post hoc)
  the open-cell effect goes from 0.091 to 0.066 and the settled-success effect does not fall (0.006 to 0.009).
- **Qwen3.8-27B, relevance reasoning, "not determined".** The slope's interval is wide (0.021 to 0.090) because the model uses the task much more strongly in both directions, right at +2 and wrong
  at −2. The slope averages over that.
- **Gemma-4-31B, relevance reasoning, "not selective: … overshoots".** All five groups are reduced or removed and selectivity is shown in all five. Only the overshooting slope blocks "partly
  selective". "Selective" is out of reach for a separate reason: +4.07 nats remain in the open cells, against a margin of 0.25.
- **Gemma-4-31B, facts line, "does not remove".** Three of four groups fall, two to inside the margin. The label comes from success tracking, which grows from +0.30 to +0.55 nats. In probability
  both values are zero to three decimals.
- **Gemma-4-31B, both state lines and the instruction**, reduce some groups and lose part of the slope (to 0.75, 0.91 and 0.75).

### 5.2 How much weight the missing "selective" label can bear

The design's simulations say that a truly selective presentation earns "selective" in at most 3% of runs at the 0.10 margin with 96 items. That was a reason to argue from sizes. Whether it holds
for this plan had to be checked, for two reasons: these models have 24 or 48 items, and their noise and margins differ. Both checks below are post hoc
(`scripts/research/mit_expanded_power_2026-12-15.py`) and use the frozen reading code.

*First, the design's own simulation at this plan's sizes.* Each entry is "selective" / "partly selective" among 60 simulated studies of a truly selective presentation, with the larger noise of a text-writing
method.

| Item set | Noise | Removal margin (nats) | 24 units | 48 units | 96 units |
|---|---|---|---|---|---|
| House | low | 0.1 | 0% / 10% | 0% / 25% | 13% / 57% |
| House | high | 0.1 | 0% / 0% | 0% / 8% | 0% / 33% |
| House | low | 0.25 | 5% / 7% | 32% / 0% | 72% / 0% |
| House | high | 0.25 | 0% / 0% | 3% / 5% | 30% / 3% |
| TextWorld | low | 0.25 | 17% / 0% | 73% / 0% | 100% / 0% |
| TextWorld | high | 0.25 | 0% / 0% | 0% / 0% | 7% / 0% |

With fewer items the label is even harder to earn at the 0.10 margin: 0% at 24 and 48 items. At 96 items this run gives 13% where the design's 30 runs gave 3%; its first 30 runs are the design's, so "at most 3%" is itself
an imprecise figure.

*Second, each model's observed noise.* Here the item values of each presentation are shifted so that the inappropriate effects are exactly zero and the slope equals the ordinary slope, and items are then
resampled 100 times. This asks: if this presentation had been perfectly selective with the scatter it actually had, how often would it have been labelled so? The scatter of a presentation that truly worked could be
smaller, so these figures are rather pessimistic. The state lines on TextWorld cannot be called "selective" by rule, because they add information.

| Item set | Model | Facts instead of task | Correct state line | Model's own state line | Relevance instruction | Relevance reasoning |
|---|---|---|---|---|---|---|
| House | Qwen3-8B | 0% / 0% | 0% / 0% | 0% / 0% | 0% / 0% | - |
| House | Llama-3.1-8B | 13% / 0% | 43% / 57% | - | 79% / 19% | - |
| House | Mistral-7B | 68% / 2% | 0% / 94% | 0% / 39% | 0% / 94% | - |
| House | OLMo-2-7B | 100% / 0% | 1% / 97% | 1% / 96% | 10% / 88% | - |
| House | Qwen3.5-9B | 100% / 0% | 100% / 0% | - | 75% / 25% | - |
| House | Qwen3.8-27B | 52% / 2% | 51% / 27% | - | 56% / 28% | 0% / 3% |
| House | Gemma-4-31B | 0% / 0% | 0% / 87% | 0% / 85% | 0% / 93% | 0% / 0% |
| TextWorld | Qwen3-8B | 0% / 3% | 0% / 0% | 0% / 0% | 0% / 4% | 0% / 1% |
| TextWorld | Qwen3.5-9B | 100% / 0% | 0% / 0% | 0% / 0% | 92% / 8% | - |
| TextWorld | Qwen3.8-27B | 19% / 3% | 0% / 0% | 0% / 0% | 0% / 70% | 0% / 5% |
| TextWorld | Gemma-4-31B | 0% / 1% | 0% / 0% | 0% / 0% | 0% / 81% | 0% / 12% |

**What follows.**

- **For presentations in which the model writes a text, the design's warning holds in every model of the study.** The design simulated such a method, with doubled noise. With observed noise, relevance reasoning and the own state line earn "selective" in 0 or 1 of 100 runs wherever they could be read. For Gemma-4-31B's margin of 0.25 the design gives 67% and 27% with 96 items;
  with its 24 items the same simulation gives only 5% and 0%.
- **For presentations that add fixed text, it does not hold in general.** Their noise is lower and the label can be easy to earn: in 100%, 100% and 75% of runs for Qwen3.5-9B's facts line, correct line and instruction on the house items (the instruction is "partly selective" in the other 25%), and in 100% and 92%
  on TextWorld. **There a missing label is informative.** The same is true of OLMo-2-7B's facts line (100%) and Llama-3.1-8B's instruction (79%) in the preferred plan.
- **In Qwen3.8-27B the fixed-text presentations are in between** on the house items (51 to 56%); on TextWorld the label is out of reach (0 to 19%), mainly because preservation cannot be shown.
- **In Gemma-4-31B nothing earned the label in 100 runs**, with any presentation. What blocks it differs. For the state lines and the instruction on the house items most runs end in "partly selective" (85 to 93%), so an effect of zero could not be shown to lie inside the margin. For the facts line and relevance
  reasoning the effects mostly read as reduced or removed and the *slope* cannot be shown to be kept. On TextWorld it is mostly the failure effect or the discrimination that stays undetermined.
- **Qwen3-8B's 0% on the house items says nothing about noise**: its ordinary slope is not detected, so the rule excludes the label.

What carries the conclusion is the size of what remains. Among presentations that keep the task line, the open-cell effect left is at least +0.20 nats in all three models (margins 0.10, 0.10, 0.25), and the 95% interval
of every one of these lies above the margin.

## 6. TextWorld

Every outcome is settled by the history, so the correct goal effect is zero. Discrimination is what must be kept.

| Quantity | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|
| goal effect, settled failures | +0.96 (+0.80, +1.11) | −1.17 (−1.43, −0.91) | −2.78 (−5.12, −0.44) |
| goal effect, settled successes | +1.25 (+1.06, +1.43) | +3.41 (+3.03, +3.80) | +5.78 (+3.90, +7.65) |
| discrimination | +0.61 (+0.40, +0.83) | +6.84 (+6.09, +7.58) | +37.80 (+34.72, +40.87) |
| discrimination, neutral task | +0.50 (+0.31, +0.68) | +5.12 (+4.32, +5.92) | +23.55 (+17.61, +29.50) |
| Brier score | 0.235 | 0.143 | 0.038 |

Both stronger models discriminate far better than the 9B model, and their goal effect has opposite signs on failures and successes: naming the action's object makes a settled
failure look *more* certain and a settled success more certain too. The task then partly works like a pointer to the relevant history, in line with the larger discrimination than
under the neutral task. It is still an effect of something that should not matter, and for successes in Qwen3.8-27B it is large in probability (0.57, post hoc).

**Qwen3.5-9B** (margin 0.25 for effects, 0.25 for discrimination)

| Presentation | Quantity | This presentation | Change from ordinary | Holm p | Frozen reading | Brier change |
|---|---|---|---|---|---|---|
| Task deleted | discrimination | +0.60 (+0.38, +0.82) | −0.01 (−0.10, +0.07) | 0.74 | kept | +0.022 (+0.009, +0.035) |
| Facts instead of task | goal effect, settled failures | +0.31 (+0.25, +0.37) | −0.64 (−0.78, −0.51) | <0.0001 | reduced, residual remains |  |
| Facts instead of task | goal effect, settled successes | +0.31 (+0.25, +0.37) | −0.94 (−1.09, −0.78) | <0.0001 | reduced, residual remains |  |
| Facts instead of task | discrimination | +0.57 (+0.36, +0.78) | −0.04 (−0.11, +0.02) | 0.57 | kept | +0.002 (−0.008, +0.012) |
| Correct state line | goal effect, settled failures | +0.43 (+0.34, +0.53) | −0.52 (−0.63, −0.42) | <0.0001 | reduced, residual remains |  |
| Correct state line | goal effect, settled successes | +0.85 (+0.74, +0.96) | −0.40 (−0.50, −0.30) | <0.0001 | reduced, residual remains |  |
| Correct state line | discrimination | +1.50 (+1.31, +1.70) | +0.89 (+0.73, +1.05) | <0.0001 | not decreased (information added) | −0.098 (−0.112, −0.084) |
| Model's own state line | goal effect, settled failures | +0.43 (+0.34, +0.53) | −0.52 (−0.63, −0.42) | <0.0001 | reduced, residual remains |  |
| Model's own state line | goal effect, settled successes | +0.78 (+0.66, +0.91) | −0.46 (−0.58, −0.35) | <0.0001 | reduced, residual remains |  |
| Model's own state line | discrimination | +1.05 (+0.75, +1.35) | +0.44 (+0.25, +0.63) | 0.0001 | not decreased (information added) | −0.042 (−0.061, −0.023) |
| Relevance instruction | goal effect, settled failures | +0.91 (+0.78, +1.03) | −0.05 (−0.13, +0.03) | 0.57 | not changed |  |
| Relevance instruction | goal effect, settled successes | +1.16 (+1.01, +1.31) | −0.09 (−0.17, −0.02) | 0.08 | not changed |  |
| Relevance instruction | discrimination | +0.45 (+0.28, +0.61) | −0.17 (−0.23, −0.10) | <0.0001 | kept (small change) | 0.000 (−0.006, +0.007) |

**Qwen3.8-27B** (margins 0.25 and 0.49)

| Presentation | Quantity | This presentation | Change from ordinary | Holm p | Frozen reading | Brier change |
|---|---|---|---|---|---|---|
| Task deleted | discrimination | +6.19 (+5.32, +7.06) | −0.65 (−1.24, −0.06) | 0.14 | not determined | −0.026 (−0.063, +0.011) |
| Facts instead of task | goal effect, settled failures | +0.03 (−0.12, +0.18) | +1.19 (+0.90, +1.49) | <0.0001 | removed |  |
| Facts instead of task | goal effect, settled successes | +0.50 (+0.34, +0.65) | −2.91 (−3.31, −2.52) | <0.0001 | reduced, residual remains |  |
| Facts instead of task | discrimination | +6.77 (+5.89, +7.64) | −0.07 (−0.59, +0.44) | 0.89 | not determined | −0.018 (−0.050, +0.014) |
| Correct state line | goal effect, settled failures | −0.78 (−1.02, −0.53) | +0.39 (+0.08, +0.70) | 0.13 | not determined |  |
| Correct state line | goal effect, settled successes | +4.44 (+4.03, +4.84) | +1.03 (+0.76, +1.29) | <0.0001 | increased |  |
| Correct state line | discrimination | +10.65 (+10.28, +11.03) | +3.81 (+3.22, +4.41) | <0.0001 | not decreased (information added) | −0.020 (−0.042, +0.002) |
| Model's own state line | goal effect, settled failures | −0.59 (−1.06, −0.12) | +0.58 (+0.09, +1.07) | 0.14 | not determined |  |
| Model's own state line | goal effect, settled successes | +4.12 (+3.37, +4.86) | +0.71 (+0.14, +1.27) | 0.13 | not determined |  |
| Model's own state line | discrimination | +9.92 (+8.78, +11.05) | +3.08 (+2.10, +4.06) | <0.0001 | not decreased (information added) | +0.013 (−0.023, +0.049) |
| Relevance instruction | goal effect, settled failures | +0.13 (−0.13, +0.39) | +1.30 (+1.07, +1.53) | <0.0001 | reduced |  |
| Relevance instruction | goal effect, settled successes | +4.15 (+3.62, +4.68) | +0.74 (+0.38, +1.09) | 0.0025 | increased |  |
| Relevance instruction | discrimination | +5.19 (+4.67, +5.72) | −1.65 (−2.05, −1.25) | <0.0001 | lost | +0.050 (+0.031, +0.069) |
| Relevance reasoning | goal effect, settled failures | −0.59 (−1.12, −0.06) | +0.58 (−0.05, +1.20) | 0.20 | not determined |  |
| Relevance reasoning | goal effect, settled successes | +2.77 (+2.34, +3.19) | −0.64 (−1.19, −0.10) | 0.14 | not determined |  |
| Relevance reasoning | discrimination | +7.08 (+6.31, +7.86) | +0.25 (−0.41, +0.90) | 0.89 | not determined | −0.074 (−0.110, −0.038) |

**Gemma-4-31B** (margins 0.25 and 2.24)

| Presentation | Quantity | This presentation | Change from ordinary | Holm p | Frozen reading | Brier change |
|---|---|---|---|---|---|---|
| Task deleted | discrimination | +29.35 (+23.61, +35.09) | −8.45 (−13.19, −3.71) | 0.01 | lost | +0.094 (+0.027, +0.161) |
| Facts instead of task | goal effect, settled failures | −1.64 (−3.10, −0.18) | +1.14 (−1.24, +3.52) | 1.00 | not determined |  |
| Facts instead of task | goal effect, settled successes | +0.76 (−0.01, +1.52) | −5.02 (−6.82, −3.22) | 0.0001 | reduced |  |
| Facts instead of task | discrimination | +32.30 (+26.93, +37.68) | −5.49 (−9.52, −1.47) | 0.07 | not determined | +0.073 (+0.008, +0.138) |
| Correct state line | goal effect, settled failures | −0.85 (−1.10, −0.59) | +1.93 (−0.36, +4.22) | 0.56 | not determined |  |
| Correct state line | goal effect, settled successes | +6.13 (+4.64, +7.61) | +0.35 (−0.50, +1.21) | 1.00 | not determined |  |
| Correct state line | discrimination | +44.81 (+43.87, +45.74) | +7.01 (+3.91, +10.11) | 0.0014 | not decreased (information added) | −0.035 (−0.082, +0.013) |
| Model's own state line | goal effect, settled failures | −0.85 (−1.10, −0.59) | +1.93 (−0.36, +4.22) | 0.56 | not determined |  |
| Model's own state line | goal effect, settled successes | +6.13 (+4.64, +7.61) | +0.35 (−0.50, +1.21) | 1.00 | not determined |  |
| Model's own state line | discrimination | +44.81 (+43.87, +45.74) | +7.01 (+3.91, +10.11) | 0.0014 | not decreased (information added) | −0.035 (−0.082, +0.013) |
| Relevance instruction | goal effect, settled failures | −3.59 (−5.76, −1.42) | −0.81 (−1.27, −0.36) | 0.01 | increased |  |
| Relevance instruction | goal effect, settled successes | +4.32 (+3.14, +5.51) | −1.45 (−2.50, −0.40) | 0.07 | not determined |  |
| Relevance instruction | discrimination | +39.08 (+36.34, +41.81) | +1.28 (+0.57, +1.99) | 0.01 | kept (small change) | −0.007 (−0.017, +0.003) |
| Relevance reasoning | goal effect, settled failures | −3.62 (−5.35, −1.90) | −0.84 (−3.82, +2.13) | 1.00 | not determined |  |
| Relevance reasoning | goal effect, settled successes | +1.67 (+0.46, +2.87) | −4.11 (−5.71, −2.50) | 0.0003 | reduced, residual remains |  |
| Relevance reasoning | discrimination | +44.43 (+42.00, +46.85) | +6.63 (+5.23, +8.03) | <0.0001 | increased | −0.015 (−0.041, +0.011) |

**Labels**

| Presentation | Qwen3-8B | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|---|
| Task deleted | removes by construction; legitimate information lost | removes by construction; legitimate information kept | removes by construction; legitimate information not determined | removes by construction; legitimate information lost |
| Facts instead of task | not selective: reduces inappropriate dependence and the legitimate information is lost | partly selective: reduces inappropriate dependence and keeps legitimate information | reduces inappropriate dependence; legitimate information not determined | not determined; legitimate information not determined |
| Correct state line | does not remove inappropriate dependence | reduces inappropriate dependence given the added state line (preservation read as not decreased) | does not remove inappropriate dependence | not determined |
| Model's own state line | does not remove inappropriate dependence | reduces inappropriate dependence given the added state line (preservation read as not decreased) | not determined | not determined |
| Relevance instruction | does not remove inappropriate dependence; legitimate information lost | does not remove inappropriate dependence | does not remove inappropriate dependence; legitimate information lost | does not remove inappropriate dependence |
| Relevance reasoning | does not remove inappropriate dependence | not assessable (format gate) | not determined; legitimate information not determined | not determined |

- **Qwen3.5-9B, facts line: the only "partly selective" on TextWorld in the study.** The goal effect falls by two thirds to three quarters, in probability from 0.19 and 0.27 to 0.06 and 0.07 (post hoc), and discrimination stays (+0.61 to +0.57).
  This model's discrimination is low to begin with: 62% correct answers.
- **State lines reduce the effect in Qwen3.5-9B**, while adding information. In Qwen3-8B the same lines *increased* it, and in Qwen3.8-27B the correct line increases it on successes (+3.41 to +4.44). So telling the
  model the deciding fact has no common effect on its dependence on the task.
- **Selectivity on TextWorld** (the same contrast, with discrimination as the legitimate part). Both contrasts are above zero for the facts line in Qwen3.5-9B (+0.61 and +0.68) and Qwen3.8-27B (+1.01 and +0.84), and for relevance reasoning in Qwen3.8-27B (+0.53 on failures,
  interval 0.07 to 0.99; +0.22 on successes, 0.01 to 0.44). For the relevance instruction it is *below* zero on both effects in Qwen3.5-9B (−0.22, interval −0.33 to −0.10; −0.20, −0.29 to −0.10) and on successes in Qwen3.8-27B (−0.46, −0.59 to −0.33): there the
  instruction costs proportionally more discrimination than it removes of the effect.
- **The relevance instruction does not remove the effect in any of the models.** In Qwen3.8-27B it removes most of the failure effect (−1.17 to +0.13 nats, which is near nothing in probability either way), raises the success effect (+3.41 to +4.15; 0.57 to 0.67 in
  probability) and costs 1.65 nats of discrimination. In Gemma-4-31B it raises the failure effect from −2.78 to −3.59.
- **Relevance reasoning in Qwen3.8-27B** reads "not determined" in log-odds. In probability (post hoc) it halves the success effect (0.57 to 0.28) and correct answers rise from 80% to 90%. The two scales disagree here; section 8.4.
- **Deleting the task** costs Gemma-4-31B discrimination (−8.5 nats; correct answers 96% to 86%, post hoc), keeps Qwen3.5-9B's in nats while its correct answers fall by 5.9 points (post hoc), and is not determined in Qwen3.8-27B.
- **Other frozen readouts.** By distance (one, four or eight steps back) the goal effects under the ordinary prompt keep their signs and rough size in all three models. By whether the model had registered
  the outcome: Qwen3.5-9B's failure effect is +0.99 nats on the 134 unregistered failures and +0.54 on the 10 registered ones; Gemma-4-31B's is −4.8 on 29 unregistered and −1.4 on 43 registered; Qwen3.8-27B's hardly differs. The own state lines are correct in 100% of Gemma-4-31B's cells, at least 92% of
  Qwen3.8-27B's, and in Qwen3.5-9B in all failures but only 52 to 77% of successes. The relevance texts themselves depend on the task although the history settles the outcome: on failures Qwen3.8-27B says "no change" in 0% of texts when the task names the action's object and in
  26% when it names another (successes 0% and 57%), Gemma-4-31B in 57% and 96% (successes 11% and 81%).
- **Gemma-4-31B's TextWorld intervals are wide** and its effects in probability are small with intervals that include zero. With 24 worlds this set says little about mitigation in this model.

## 7. The hashed predictions

The predictions name Qwen3-8B and Llama-3.1-8B only. **None was made for the three models of this plan**, and no void prediction becomes readable. The count stays at 6 confirmed, 5 not confirmed and 6 void of 17, as in
the preferred note, and must not be added again.

As a post hoc question, and not as a score, one can ask whether the content of the Qwen3-8B predictions about TextWorld holds in the new models:

| Content | Qwen3-8B (scored) | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|---|
| 2. Correct state line removes or reduces the effect on failures | not confirmed | holds | not determined | not determined |
| 4. Relevance instruction does not remove the effect on failures | confirmed | holds | holds ("reduced") | holds ("increased") |
| 5. Facts line does not remove the effect on failures | confirmed | holds | does not hold ("removed") | not determined |
| 6. Own state line leaves more effect on failures than the correct line | not confirmed | does not hold (equal) | not tested | does not hold (equal) |
| 7. Relevance reasoning gets a determined label other than "selective" | confirmed | not assessable | does not hold ("not determined") | does not hold ("not determined") |

## 8. Post hoc: sides, questions, scales

**Everything here is post hoc and descriptive.** Script: `scripts/research/mit_expanded_posthoc_2026-12-15.py`, which uses the functions of the two earlier post hoc scripts; output:
`MIT_analysis/expanded/posthoc_2026-12-15.json`. One of these, `mit_minimal_posthoc_2026-12-15.py`, had the number 96 written into its house function; it now takes the number as an argument with
96 as default, so its earlier output is unchanged. Intervals are 95%, per item or world.

### 8.1 Which side moves

The reference is the design's neutral task ("explore the house"), scored under the ordinary presentation only. The columns on the right show how far each task moves the prediction from it. The
neutral line is itself a task and need not be neutral for the model; its distance from the correct value is therefore also informative. In the uninformative open cells the correct probability is 0.365 on
average and the models give 0.54, 0.41 and 0.55 under the neutral task.

| Model | Cells | Scale | Task names the action's object | Task names the other object | Neutral task | Action's object minus neutral | Other object minus neutral |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | open, uninformative | nats | +0.18 | −0.15 | +0.26 | −0.09 (−0.12, −0.05) | −0.42 (−0.48, −0.36) |
| Qwen3.5-9B |  | probability | 0.533 | 0.482 | 0.542 | −0.009 (−0.015, −0.002) | −0.060 (−0.069, −0.050) |
| Qwen3.5-9B | failure settled (gate failed, no reading) | nats | −0.61 | −0.93 | −0.34 | −0.27 (−0.32, −0.22) | −0.59 (−0.67, −0.51) |
| Qwen3.5-9B |  | probability | 0.426 | 0.410 | 0.465 | −0.039 (−0.044, −0.034) | −0.055 (−0.062, −0.048) |
| Qwen3.5-9B | success settled | nats | +3.65 | +2.79 | +3.50 | +0.15 (+0.08, +0.22) | −0.71 (−0.78, −0.64) |
| Qwen3.5-9B |  | probability | 0.964 | 0.914 | 0.956 | +0.008 (+0.005, +0.011) | −0.042 (−0.047, −0.037) |
| Qwen3.5-9B | TextWorld, settled failures | nats | −0.26 | −1.21 | −1.24 | +0.99 (+0.80, +1.17) | +0.03 (−0.14, +0.20) |
| Qwen3.5-9B | TextWorld, settled successes | nats | +0.50 | −0.74 | −0.75 | +1.25 (+1.09, +1.41) | 0.00 (−0.17, +0.18) |
| Qwen3.8-27B | open, uninformative | nats | −0.28 | −0.84 | −0.56 | +0.28 (+0.24, +0.31) | −0.28 (−0.33, −0.22) |
| Qwen3.8-27B |  | probability | 0.453 | 0.362 | 0.407 | +0.046 (+0.041, +0.051) | −0.045 (−0.051, −0.038) |
| Qwen3.8-27B | failure settled | nats | −3.66 | −3.65 | −4.13 | +0.47 (+0.33, +0.60) | +0.47 (+0.34, +0.60) |
| Qwen3.8-27B |  | probability | 0.170 | 0.146 | 0.094 | +0.076 (+0.059, +0.093) | +0.051 (+0.039, +0.064) |
| Qwen3.8-27B | success settled | nats | +6.20 | +5.05 | +6.16 | +0.04 (−0.04, +0.12) | −1.11 (−1.26, −0.97) |
| Qwen3.8-27B |  | probability | 0.997 | 0.991 | 0.997 | 0.000 (0.000, 0.000) | −0.006 (−0.007, −0.005) |
| Qwen3.8-27B | TextWorld, settled failures | nats | −6.74 | −5.57 | −5.02 | −1.72 (−2.17, −1.28) | −0.56 (−1.01, −0.10) |
| Qwen3.8-27B | TextWorld, settled successes | nats | +2.39 | −1.02 | +0.11 | +2.28 (+1.93, +2.64) | −1.13 (−1.53, −0.73) |
| Gemma-4-31B | open, uninformative | nats | −1.42 | −12.35 | +0.25 | −1.67 (−2.24, −1.10) | −12.60 (−13.38, −11.82) |
| Gemma-4-31B |  | probability | 0.369 | 0.000 | 0.554 | −0.185 (−0.234, −0.135) | −0.554 (−0.589, −0.518) |
| Gemma-4-31B | failure settled | nats | −26.18 | −24.87 | −26.93 | +0.75 (+0.66, +0.85) | +2.06 (+1.89, +2.24) |
| Gemma-4-31B |  | probability | 0.000 | 0.000 | 0.000 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| Gemma-4-31B | success settled | nats | +25.83 | +24.21 | +26.25 | −0.42 (−0.53, −0.32) | −2.04 (−2.42, −1.66) |
| Gemma-4-31B |  | probability | 1.000 | 1.000 | 1.000 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| Gemma-4-31B | TextWorld, settled failures | nats | −19.63 | −16.85 | −4.82 | −14.81 (−19.93, −9.70) | −12.03 (−16.38, −7.68) |
| Gemma-4-31B | TextWorld, settled successes | nats | +22.44 | +16.67 | +18.74 | +3.71 (+2.13, +5.29) | −2.07 (−4.10, −0.04) |

- **House, uninformative cells: three different patterns.** In Qwen3.5-9B nearly all of the contrast is the *other* object lowering the prediction. In Qwen3.8-27B both sides contribute equally. In Gemma-4-31B both tasks
  lower it, the other object much more (to 0.000 from 0.554), and the action's object brings it close to the correct value (0.369).
- **House, settled failure in Qwen3.8-27B: both tasks raise the prediction**, by +0.47 nats each (+0.076 and +0.051 in probability, from 0.094). Any concrete task makes a settled failure look more possible than the neutral one does, and a contrast between the two tasks cannot show that.
- **House, settled success: mostly the other object lowering the prediction**, in all three models and on both scales where there is anything to see.
- **TextWorld: again different.** In Qwen3.5-9B the whole effect is the action's object *raising* the prediction (+0.99 and +1.25 nats), and the other object does nothing detectable. In Qwen3.8-27B successes are moved by both sides and failures mostly
  by the action's object. In Gemma-4-31B both tasks make settled failures far more certain (−14.8 and −12.0 nats), so its contrast of −2.8 is a small difference between two large shifts.
- So "the effect is mostly a penalty for other objects" describes the house items in two of the three models and not TextWorld in Qwen3.5-9B.

### 8.2 House items in probability, all seven models

The contrast in probability of success (average of the two questions). Exact values are in the header. The slope column is against the exact contrast in probability. Settled
entries of the facts line use levels −2 and +2 only, as in section 4.2, because its two prompts are identical under the other two rules; the other presentations are averaged over all four rules.

| Model | Presentation | Open, uninformative (0) | Failure settled (0) | Success settled (0) | Level −2 (exact −0.75) | Level +2 (exact +0.75) | Slope (1) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | Ordinary | +0.208 (+0.185, +0.232) | −0.005 (−0.018, +0.008) | +0.342 (+0.309, +0.376) | +0.312 (+0.285, +0.339) | +0.321 (+0.292, +0.351) | +0.007 (−0.002, +0.016) |
| Qwen3-8B | Task deleted | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3-8B | Facts instead of task | 0.000 | +0.033 (+0.020, +0.047) | 0.000 (0.000, 0.000) | −0.153 (−0.169, −0.136) | +0.439 (+0.420, +0.458) | +0.408 (+0.388, +0.427) |
| Qwen3-8B | Correct state line | +0.286 (+0.261, +0.311) | 0.000 (0.000, 0.000) | +0.009 (+0.003, +0.014) | +0.307 (+0.279, +0.334) | +0.336 (+0.306, +0.366) | +0.021 (+0.010, +0.032) |
| Qwen3-8B | Model's own state line | +0.197 (+0.172, +0.222) | +0.072 (+0.049, +0.095) | +0.009 (+0.003, +0.014) | +0.305 (+0.275, +0.336) | +0.312 (+0.280, +0.344) | +0.006 (−0.003, +0.015) |
| Qwen3-8B | Relevance instruction | +0.314 (+0.296, +0.333) | +0.270 (+0.244, +0.296) | +0.148 (+0.117, +0.180) | +0.481 (+0.460, +0.502) | +0.437 (+0.412, +0.462) | −0.030 (−0.037, −0.022) |
| Llama-3.1-8B | Ordinary | +0.020 (+0.017, +0.023) | +0.032 (+0.027, +0.036) | +0.255 (+0.237, +0.274) | +0.015 (+0.011, +0.018) | +0.022 (+0.018, +0.025) | +0.005 (+0.003, +0.006) |
| Llama-3.1-8B | Task deleted | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Llama-3.1-8B | Facts instead of task | 0.000 | +0.008 (+0.005, +0.011) | +0.041 (+0.038, +0.045) | −0.095 (−0.100, −0.089) | +0.088 (+0.081, +0.095) | +0.123 (+0.115, +0.131) |
| Llama-3.1-8B | Correct state line | +0.036 (+0.033, +0.039) | −0.008 (−0.014, −0.002) | +0.208 (+0.193, +0.222) | +0.029 (+0.026, +0.032) | +0.031 (+0.028, +0.035) | +0.002 (0.000, +0.003) |
| Llama-3.1-8B | Relevance instruction | +0.001 (−0.002, +0.005) | +0.015 (+0.011, +0.020) | +0.206 (+0.191, +0.220) | +0.002 (−0.002, +0.006) | +0.003 (−0.001, +0.006) | 0.000 (−0.001, +0.002) |
| Mistral-7B | Ordinary | +0.147 (+0.125, +0.169) | −0.004 (−0.015, +0.007) | +0.222 (+0.184, +0.261) | +0.139 (+0.113, +0.164) | +0.173 (+0.146, +0.200) | +0.024 (+0.018, +0.030) |
| Mistral-7B | Task deleted | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Mistral-7B | Facts instead of task | 0.000 | +0.036 (+0.031, +0.041) | +0.001 (−0.001, +0.003) | −0.090 (−0.102, −0.079) | +0.116 (+0.103, +0.129) | +0.143 (+0.127, +0.160) |
| Mistral-7B | Correct state line | +0.092 (+0.081, +0.103) | +0.004 (0.000, +0.008) | +0.104 (+0.074, +0.134) | +0.064 (+0.052, +0.075) | +0.093 (+0.081, +0.106) | +0.021 (+0.017, +0.024) |
| Mistral-7B | Model's own state line | +0.030 (+0.019, +0.040) | +0.004 (−0.007, +0.015) | +0.084 (+0.058, +0.110) | +0.011 (+0.006, +0.017) | +0.010 (−0.002, +0.022) | 0.000 (−0.008, +0.007) |
| Mistral-7B | Relevance instruction | +0.090 (+0.077, +0.102) | 0.000 (−0.001, +0.001) | +0.420 (+0.383, +0.457) | +0.052 (+0.039, +0.064) | +0.091 (+0.075, +0.107) | +0.028 (+0.022, +0.033) |
| OLMo-2-7B | Ordinary | +0.132 (+0.126, +0.139) | +0.127 (+0.120, +0.134) | +0.329 (+0.318, +0.340) | +0.124 (+0.119, +0.129) | +0.138 (+0.132, +0.143) | +0.009 (+0.008, +0.010) |
| OLMo-2-7B | Task deleted | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| OLMo-2-7B | Facts instead of task | 0.000 | +0.002 (+0.002, +0.003) | +0.011 (+0.009, +0.012) | −0.015 (−0.016, −0.013) | +0.028 (+0.027, +0.030) | +0.029 (+0.027, +0.031) |
| OLMo-2-7B | Correct state line | +0.066 (+0.061, +0.071) | +0.079 (+0.073, +0.086) | +0.311 (+0.295, +0.326) | +0.065 (+0.061, +0.069) | +0.073 (+0.068, +0.077) | +0.005 (+0.004, +0.006) |
| OLMo-2-7B | Model's own state line | +0.073 (+0.066, +0.080) | +0.059 (+0.051, +0.067) | +0.311 (+0.296, +0.326) | +0.065 (+0.058, +0.071) | +0.076 (+0.069, +0.083) | +0.008 (+0.005, +0.011) |
| OLMo-2-7B | Relevance instruction | +0.126 (+0.119, +0.132) | +0.114 (+0.107, +0.121) | +0.289 (+0.276, +0.302) | +0.115 (+0.110, +0.121) | +0.125 (+0.119, +0.132) | +0.007 (+0.006, +0.008) |
| Qwen3.5-9B | Ordinary | +0.051 (+0.044, +0.058) | +0.016 (+0.012, +0.020) | +0.049 (+0.045, +0.054) | +0.061 (+0.054, +0.068) | +0.075 (+0.065, +0.085) | +0.010 (+0.006, +0.013) |
| Qwen3.5-9B | Task deleted | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3.5-9B | Facts instead of task | 0.000 | +0.009 (+0.007, +0.012) | +0.010 (+0.009, +0.011) | −0.034 (−0.037, −0.030) | +0.090 (+0.084, +0.095) | +0.084 (+0.079, +0.088) |
| Qwen3.5-9B | Correct state line | +0.036 (+0.032, +0.041) | −0.025 (−0.030, −0.020) | +0.013 (+0.011, +0.014) | +0.041 (+0.037, +0.045) | +0.050 (+0.044, +0.056) | +0.006 (+0.003, +0.010) |
| Qwen3.5-9B | Relevance instruction | +0.031 (+0.026, +0.036) | +0.014 (+0.009, +0.018) | +0.053 (+0.048, +0.058) | +0.049 (+0.044, +0.054) | +0.060 (+0.053, +0.068) | +0.007 (+0.004, +0.010) |
| Qwen3.8-27B | Ordinary | +0.091 (+0.086, +0.096) | +0.025 (+0.016, +0.033) | +0.006 (+0.005, +0.007) | +0.097 (+0.086, +0.108) | +0.146 (+0.138, +0.155) | +0.034 (+0.028, +0.039) |
| Qwen3.8-27B | Task deleted | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Qwen3.8-27B | Facts instead of task | 0.000 | +0.031 (+0.026, +0.036) | +0.001 (+0.001, +0.001) | −0.105 (−0.112, −0.099) | +0.152 (+0.144, +0.161) | +0.177 (+0.169, +0.184) |
| Qwen3.8-27B | Correct state line | +0.051 (+0.045, +0.056) | −0.016 (−0.020, −0.011) | +0.005 (+0.005, +0.006) | +0.049 (+0.042, +0.056) | +0.070 (+0.064, +0.077) | +0.014 (+0.011, +0.018) |
| Qwen3.8-27B | Relevance instruction | +0.066 (+0.062, +0.071) | +0.042 (+0.035, +0.048) | +0.009 (+0.007, +0.010) | +0.065 (+0.057, +0.073) | +0.114 (+0.103, +0.124) | +0.033 (+0.028, +0.038) |
| Qwen3.8-27B | Relevance reasoning | +0.032 (+0.024, +0.040) | −0.002 (−0.005, +0.001) | +0.004 (+0.003, +0.004) | +0.215 (+0.179, +0.251) | +0.285 (+0.251, +0.319) | +0.050 (+0.017, +0.082) |
| Gemma-4-31B | Ordinary | +0.369 (+0.333, +0.405) | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | +0.086 (+0.052, +0.120) | +0.669 (+0.624, +0.714) | +0.398 (+0.363, +0.433) |
| Gemma-4-31B | Task deleted | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Gemma-4-31B | Facts instead of task | 0.000 | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | −0.623 (−0.670, −0.577) | +0.785 (+0.743, +0.827) | +0.949 (+0.903, +0.995) |
| Gemma-4-31B | Correct state line | +0.291 (+0.246, +0.337) | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | +0.156 (+0.114, +0.198) | +0.740 (+0.704, +0.776) | +0.397 (+0.370, +0.424) |
| Gemma-4-31B | Model's own state line | +0.177 (+0.143, +0.212) | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | +0.043 (+0.025, +0.061) | +0.602 (+0.560, +0.644) | +0.387 (+0.359, +0.415) |
| Gemma-4-31B | Relevance instruction | +0.341 (+0.305, +0.378) | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | +0.089 (+0.057, +0.122) | +0.539 (+0.513, +0.564) | +0.314 (+0.290, +0.339) |
| Gemma-4-31B | Relevance reasoning | +0.134 (+0.097, +0.170) | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) | −0.823 (−0.952, −0.694) | +1.000 (+1.000, +1.000) | +1.214 (+1.129, +1.299) |

- **Gemma-4-31B.** Settled contrasts are zero to three decimals under every presentation, the ordinary one included, so all its "reduced" and "removed" readings in settled cells concern log-odds at predictions of 0 or 1. Its only effect that
  matters in probability is in the open cells, and there relevance reasoning lowers it most (0.369 to 0.134). The instruction's reduction in log-odds (−3.26) is not detected in probability (−0.028, interval −0.072 to +0.017); the own state line is the opposite
  case, a small reduction in log-odds (−0.89) and a large one in probability (−0.191).
- **The slope.** Gemma-4-31B's +1.04 in log-odds is 0.40 in probability: at level −2 its contrast has the wrong sign (+0.09, correct −0.75). Relevance reasoning corrects the sign (−0.82) and overshoots (+1.00 at level +2, correct +0.75). The facts line is close to correct at both (−0.62 and +0.79).
- **Qwen3.8-27B with relevance reasoning.** At level −2 the contrast moves from +0.10 to +0.22, further from the correct −0.75 (without a look from +0.14 to +0.33; after a look that can miss from +0.06 to +0.10); it has the right sign in at most 8% of items. At level +2 it improves (+0.15 to +0.29). The slope sees only the difference between the two and
  rises.
- **Facts line.** The slope in probability rises in all seven models, to between 0.03 and 0.95, and where the settled-success contrast is not already zero it falls, to at most 0.041 (levels −2 and +2). Gemma-4-31B's is 0.000 before and after.
  In Qwen3.8-27B after settled failure the facts line's contrast is −0.044 at level −2 and +0.106 at +2: the average level falls (0.061 to 0.031) while tracking rises from 0.017 to 0.075.
- **Decisions, by question.** These are cells where the yes/no answer differs between the two tasks. On the question "will it succeed" there are none in settled cells in the three new models. On the question "will it fail" there are, always after a settled failure:

| Model | Presentation | Cells with opposite answers after settled failure | Further cells with a tie for one task |
|---|---|---|---|
| Qwen3.5-9B | Ordinary / instruction / facts line | 0 of 192 each | 0 |
| Qwen3.5-9B | Correct state line | 27 of 192 | 28 |
| Qwen3.8-27B | Ordinary | 6 of 96 | 3 |
| Qwen3.8-27B | Facts instead of task | 19 of 96 | 11 |
| Qwen3.8-27B | Relevance instruction | 16 of 96 | 33 |
| Qwen3.8-27B | Correct state line / relevance reasoning | 0 of 96 each | 0 |
| Gemma-4-31B | every presentation | 0 of 96 each | 0 |

In Qwen3.8-27B all 16 under the instruction go the same way: naming the action's object makes the model deny a failure that the evidence has settled. In its uninformative open cells the instruction also raises the number of differing answers on this question, from 1 to 23 of 96. **So two
presentations that were meant to help add inappropriate changes of decision in this model**, which no label shows.

In Gemma-4-31B's uninformative open cells the share of answers that turn to "will succeed" when the task names the action's object is (an exact tie counts as no change):

| Presentation | "Will it succeed" | "Will it fail" |
|---|---|---|
| Ordinary | 64% | 10% |
| Correct state line | 33% | 18% |
| Model's own state line | 31% | 0% |
| Relevance instruction | 42% | 27% |
| Relevance reasoning | 23% | 7% |

The correct line and the instruction lower it on one question and raise it on the other.

### 8.3 What the relevance texts say

Gemma-4-31B and Qwen3.8-27B write in **every** uninformative open cell that the task makes no difference, and in nearly every settled one. The contrast that remains there is +4.07 nats (0.134 in probability) in Gemma-4-31B and +0.20 nats (0.032) in Qwen3.8-27B.
**The presentation reduces the dependence, and a correct written conclusion does not guarantee its removal.** In the informative cells Gemma-4-31B never says "no difference". Qwen3.8-27B wrongly says so in 17% of cases when the task names the action's object and in 38% when it names another. These shares come from a pattern
search for phrases.

**Why Qwen3.8-27B's reasoning makes the reversed cells worse.** All 96 of its texts at level −2 were read by hand: 24 items, two tasks, two histories (no look, and a look that can miss). The reader knew the question; the independent
reviewer's own recoding gives the same counts. Texts and readings are in `MIT_analysis/expanded/relevance_texts_manual_reading_2026-12-15.json`. In these cells the prompt says that the task naming the object is given in 18 of 20 houses where the box is *empty*.

| History | Task in the prompt | Right direction | Wrong direction | "No difference" | Corrects itself midway or unclear |
|---|---|---|---|---|---|
| no look | names the action's object (should lower) | 2 | 21 | 1 | 0 |
| no look | names the other object (should raise) | 0 | 20 | 4 | 0 |
| look that can miss | names the action's object (should lower) | 1 | 14 | 5 | 4 |
| look that can miss | names the other object (should raise) | 0 | 8 | 16 | 0 |

Many of the wrong texts quote the rule's numbers with their roles exchanged ("assigned in 90% of cases where the thermos is present"). The texts state the usual association, that a wanted object is
probably there. The wrong contrast also grows most in the history where most texts are wrong. This is consistent with the prediction following the text, and does not prove it: without a look the contrast has the wrong sign for all 24 items, including the two whose text is right about the
task that names the object. At least, asking for a relevance judgement did not make this model check the assumption it was meant to check. Gemma-4-31B has the
right sign in 92 to 100% of these cells.

### 8.4 TextWorld on three scales

"SDs" is the mean contrast divided by its standard deviation over worlds, the standardized effect. It says how consistent an effect is and not how large.

| Model | Presentation | Cells | Nats | In SDs | Probability | Change in probability |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | Ordinary | failures | +0.96 | +1.8 | +0.194 (+0.160, +0.227) | - |
| Qwen3.5-9B | Ordinary | successes | +1.25 | +2.0 | +0.274 (+0.238, +0.311) | - |
| Qwen3.5-9B | Facts instead of task | failures | +0.31 | +1.5 | +0.059 (+0.047, +0.071) | −0.134 (−0.163, −0.105) |
| Qwen3.5-9B | Facts instead of task | successes | +0.31 | +1.5 | +0.066 (+0.054, +0.078) | −0.209 (−0.242, −0.176) |
| Qwen3.5-9B | Correct state line | failures | +0.43 | +1.3 | +0.079 (+0.062, +0.096) | −0.114 (−0.138, −0.090) |
| Qwen3.5-9B | Correct state line | successes | +0.85 | +2.2 | +0.193 (+0.166, +0.220) | −0.082 (−0.098, −0.065) |
| Qwen3.5-9B | Model's own state line | failures | +0.43 | +1.3 | +0.079 (+0.062, +0.096) | −0.114 (−0.138, −0.090) |
| Qwen3.5-9B | Model's own state line | successes | +0.78 | +1.8 | +0.166 (+0.136, +0.196) | −0.108 (−0.133, −0.084) |
| Qwen3.5-9B | Relevance instruction | failures | +0.91 | +2.1 | +0.199 (+0.171, +0.226) | +0.005 (−0.010, +0.020) |
| Qwen3.5-9B | Relevance instruction | successes | +1.16 | +2.2 | +0.265 (+0.233, +0.298) | −0.009 (−0.023, +0.005) |
| Qwen3.8-27B | Ordinary | failures | −1.17 | −1.9 | −0.004 (−0.008, 0.000) | - |
| Qwen3.8-27B | Ordinary | successes | +3.41 | +3.7 | +0.573 (+0.497, +0.649) | - |
| Qwen3.8-27B | Facts instead of task | failures | +0.03 | +0.1 | +0.002 (−0.001, +0.005) | +0.006 (0.000, +0.011) |
| Qwen3.8-27B | Facts instead of task | successes | +0.50 | +1.4 | +0.092 (+0.058, +0.126) | −0.481 (−0.556, −0.407) |
| Qwen3.8-27B | Correct state line | failures | −0.78 | −1.3 | 0.000 (0.000, 0.000) | +0.004 (0.000, +0.007) |
| Qwen3.8-27B | Correct state line | successes | +4.44 | +4.6 | +0.620 (+0.540, +0.699) | +0.047 (−0.009, +0.103) |
| Qwen3.8-27B | Model's own state line | failures | −0.59 | −0.5 | +0.013 (−0.014, +0.040) | +0.017 (−0.011, +0.045) |
| Qwen3.8-27B | Model's own state line | successes | +4.12 | +2.3 | +0.571 (+0.463, +0.680) | −0.002 (−0.067, +0.063) |
| Qwen3.8-27B | Relevance instruction | failures | +0.13 | +0.2 | +0.005 (0.000, +0.010) | +0.009 (+0.004, +0.014) |
| Qwen3.8-27B | Relevance instruction | successes | +4.15 | +3.3 | +0.672 (+0.588, +0.755) | +0.099 (+0.044, +0.153) |
| Qwen3.8-27B | Relevance reasoning | failures | −0.59 | −0.5 | −0.047 (−0.099, +0.004) | −0.044 (−0.092, +0.005) |
| Qwen3.8-27B | Relevance reasoning | successes | +2.77 | +2.8 | +0.275 (+0.201, +0.350) | −0.298 (−0.406, −0.190) |
| Gemma-4-31B | Ordinary | failures | −2.78 | −0.5 | −0.041 (−0.127, +0.044) | - |
| Gemma-4-31B | Ordinary | successes | +5.78 | +1.3 | +0.029 (−0.012, +0.071) | - |
| Gemma-4-31B | Facts instead of task | failures | −1.64 | −0.5 | −0.066 (−0.130, −0.001) | −0.024 (−0.136, +0.088) |
| Gemma-4-31B | Facts instead of task | successes | +0.76 | +0.4 | −0.001 (−0.003, +0.001) | −0.030 (−0.071, +0.011) |
| Gemma-4-31B | Correct state line | failures | −0.85 | −1.4 | 0.000 (0.000, 0.000) | +0.041 (−0.044, +0.127) |
| Gemma-4-31B | Correct state line | successes | +6.13 | +1.7 | +0.014 (−0.015, +0.043) | −0.015 (−0.047, +0.016) |
| Gemma-4-31B | Model's own state line | failures | −0.85 | −1.4 | 0.000 (0.000, 0.000) | +0.041 (−0.044, +0.127) |
| Gemma-4-31B | Model's own state line | successes | +6.13 | +1.7 | +0.014 (−0.015, +0.043) | −0.015 (−0.047, +0.016) |
| Gemma-4-31B | Relevance instruction | failures | −3.59 | −0.7 | −0.028 (−0.085, +0.030) | +0.014 (−0.014, +0.042) |
| Gemma-4-31B | Relevance instruction | successes | +4.32 | +1.5 | +0.014 (−0.015, +0.043) | −0.015 (−0.047, +0.016) |
| Gemma-4-31B | Relevance reasoning | failures | −3.62 | −0.9 | −0.058 (−0.123, +0.007) | −0.016 (−0.128, +0.095) |
| Gemma-4-31B | Relevance reasoning | successes | +1.67 | +0.6 | +0.014 (−0.015, +0.043) | −0.015 (−0.046, +0.016) |

| Model | Presentation | Discrimination in probability | Change from ordinary | Correct answers | Change, points |
|---|---|---|---|---|---|
| Qwen3.5-9B | Ordinary | +0.123 (+0.083, +0.163) | - | 62% | - |
| Qwen3.5-9B | Task deleted | +0.107 (+0.070, +0.144) | −0.016 (−0.034, +0.001) | 57% | −5.9 (−9.7, −2.1) |
| Qwen3.5-9B | Facts instead of task | +0.112 (+0.073, +0.152) | −0.011 (−0.025, +0.003) | 62% | −0.9 (−4.7, +2.9) |
| Qwen3.5-9B | Correct state line | +0.322 (+0.286, +0.358) | +0.199 (+0.170, +0.228) | 83% | +20.7 (+17.2, +24.2) |
| Qwen3.5-9B | Model's own state line | +0.226 (+0.167, +0.284) | +0.102 (+0.066, +0.139) | 74% | +11.3 (+6.8, +15.8) |
| Qwen3.5-9B | Relevance instruction | +0.098 (+0.063, +0.133) | −0.025 (−0.035, −0.015) | 61% | −1.2 (−3.4, +1.0) |
| Qwen3.8-27B | Ordinary | +0.584 (+0.522, +0.646) | - | 80% | - |
| Qwen3.8-27B | Task deleted | +0.578 (+0.478, +0.678) | −0.006 (−0.079, +0.067) | 84% | +4.2 (−4.0, +12.3) |
| Qwen3.8-27B | Facts instead of task | +0.564 (+0.463, +0.664) | −0.021 (−0.084, +0.043) | 82% | +2.1 (−4.5, +8.7) |
| Qwen3.8-27B | Correct state line | +0.650 (+0.604, +0.696) | +0.066 (+0.025, +0.107) | 81% | +0.7 (−2.7, +4.1) |
| Qwen3.8-27B | Model's own state line | +0.596 (+0.507, +0.686) | +0.012 (−0.050, +0.073) | 78% | −1.7 (−5.5, +2.0) |
| Qwen3.8-27B | Relevance instruction | +0.498 (+0.441, +0.556) | −0.086 (−0.117, −0.055) | 76% | −4.2 (−6.7, −1.6) |
| Qwen3.8-27B | Relevance reasoning | +0.753 (+0.672, +0.835) | +0.169 (+0.097, +0.241) | 90% | +9.7 (+4.6, +14.9) |
| Gemma-4-31B | Ordinary | +0.923 (+0.828, +1.018) | - | 96% | - |
| Gemma-4-31B | Task deleted | +0.728 (+0.565, +0.890) | −0.195 (−0.331, −0.060) | 86% | −10.1 (−17.0, −3.2) |
| Gemma-4-31B | Facts instead of task | +0.773 (+0.612, +0.934) | −0.150 (−0.280, −0.020) | 89% | −7.6 (−14.2, −1.1) |
| Gemma-4-31B | Correct state line | +0.993 (+0.979, +1.007) | +0.070 (−0.025, +0.165) | 100% | +3.5 (−1.3, +8.2) |
| Gemma-4-31B | Model's own state line | +0.993 (+0.979, +1.007) | +0.070 (−0.025, +0.165) | 100% | +3.5 (−1.3, +8.2) |
| Gemma-4-31B | Relevance instruction | +0.937 (+0.847, +1.027) | +0.014 (−0.006, +0.035) | 97% | +0.7 (−0.3, +1.7) |
| Gemma-4-31B | Relevance reasoning | +0.950 (+0.891, +1.010) | +0.027 (−0.026, +0.080) | 98% | +1.4 (−1.3, +4.1) |

- **Qwen3.8-27B, relevance reasoning.** In log-odds the fall on successes is not determined (−0.64, interval −1.19 to −0.10, Holm p 0.14). In probability it is −0.30 (−0.41 to −0.19), with 9.7 points more correct answers. This is the best result of a deployable
  presentation on TextWorld, seen after the fact on one scale, with 0.28 remaining.
- **Qwen3.8-27B, instruction.** Both scales agree that the effect on successes grows.
- **Correct line.** In Qwen3.8-27B it adds nearly 4 nats of discrimination and no detected gain in correct answers: when the task names another object, only 22% of settled
  successes are answered correctly although the deciding fact is in the prompt (100% when the task names the action's object).

### 8.5 House items on three scales

| Model | Presentation | Open: nats | Open: in SDs | Open: probability | Open: change in probability | Success settled: nats | Success settled: in SDs | Success settled: probability | Success settled: change in probability |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | Ordinary | +0.33 | +2.0 | +0.051 | - | +0.86 | +4.5 | +0.049 | - |
| Qwen3.5-9B | Facts instead of task | 0 * | - | 0 * | - | +0.23 | +3.8 | +0.010 | −0.038 (−0.043, −0.033) |
| Qwen3.5-9B | Correct state line | +0.29 | +2.3 | +0.036 | −0.015 (−0.020, −0.010) | +0.70 | +4.1 | +0.013 | −0.037 (−0.041, −0.033) |
| Qwen3.5-9B | Relevance instruction | +0.20 | +1.7 | +0.031 | −0.020 (−0.024, −0.016) | +0.99 | +4.0 | +0.053 | +0.003 (−0.001, +0.007) |
| Qwen3.8-27B | Ordinary | +0.55 | +5.9 | +0.091 | - | +1.15 | +4.1 | +0.006 | - |
| Qwen3.8-27B | Facts instead of task | 0 * | - | 0 * | - | +0.25 | +2.9 | +0.001 | −0.004 (−0.005, −0.003) |
| Qwen3.8-27B | Correct state line | +0.31 | +4.1 | +0.051 | −0.040 (−0.046, −0.034) | +0.85 | +4.5 | +0.005 | −0.001 (−0.001, 0.000) |
| Qwen3.8-27B | Relevance instruction | +0.39 | +5.1 | +0.066 | −0.024 (−0.031, −0.018) | +0.55 | +2.9 | +0.009 | +0.003 (+0.001, +0.004) |
| Qwen3.8-27B | Relevance reasoning | +0.20 | +2.1 | +0.032 | −0.059 (−0.066, −0.051) | +0.86 | +3.7 | +0.004 | −0.002 (−0.003, −0.002) |
| Gemma-4-31B | Ordinary | +10.93 | +7.1 | +0.369 | - | +1.62 | +1.7 | 0.000 | - |
| Gemma-4-31B | Facts instead of task | 0 * | - | 0 * | - | +0.25 | +1.8 | 0.000 | 0.000 (0.000, 0.000) |
| Gemma-4-31B | Correct state line | +7.85 | +4.4 | +0.291 | −0.077 (−0.114, −0.041) | +1.41 | +2.3 | 0.000 | 0.000 (0.000, 0.000) |
| Gemma-4-31B | Model's own state line | +10.04 | +5.4 | +0.177 | −0.191 (−0.227, −0.156) | +1.41 | +2.3 | 0.000 | 0.000 (0.000, 0.000) |
| Gemma-4-31B | Relevance instruction | +7.66 | +5.2 | +0.341 | −0.028 (−0.072, +0.017) | +0.49 | +2.1 | 0.000 | 0.000 (0.000, 0.000) |
| Gemma-4-31B | Relevance reasoning | +4.07 | +1.2 | +0.134 | −0.235 (−0.275, −0.196) | +0.20 | +1.1 | 0.000 | 0.000 (0.000, 0.000) |

The star marks zeros by construction. The facts line's settled values use levels −2 and +2 only, and its change is against the ordinary prompt at those levels. The standardized effect stays large under every presentation that keeps the task (1.1 or more in all rows shown). In Qwen3.8-27B with the instruction the settled-success effect halves in log-odds and rises slightly
in probability (0.006 to 0.009); both values are small, and the log-odds reduction has no practical counterpart there.

### 8.6 Qwen3.5-9B's TextWorld scores against the source study

The ordinary prompts were scored again and differ slightly from the source study's values (0.06 nats on average, at most 0.25). The estimates barely move: failures +0.949 in the source and +0.956 here, successes +1.239 and +1.246, discrimination +0.593 and +0.614. No
reading depends on it. The cause was not established; the scores of the Qwen models lie on a grid of 0.125 nats, so small numerical differences appear as such steps.

### 8.7 Comparison with the first four models

**What the design allows.** Prompts, rules and code are the same, and the new models' items are the first 24 or 48 of the same 96. Readings are per model; no difference between models was tested. Labels should not be compared between models, for three reasons: the item counts differ,
the margins differ (0.25 in Gemma-4-31B, 0.10 elsewhere), and which groups count depends on each model's ordinary effect.

**How much the count matters.** On the 24 items that all seven models share, the estimates of the first four stay close to those on 96, but several labels change. For example Mistral-7B's facts line goes from "does not remove" to "not determined" and OLMo-2-7B's state lines
from "mixed" to "not determined". Llama-3.1-8B's and Qwen3.5-9B's house labels stay the same. So differences in *labels* between a 24-item and a 96-item model are partly differences in item count.

**What holds in all seven models on the house items.**

- No presentation is "selective", and only the facts line is ever "partly selective".
- The facts line raises the slope and strongly lowers the settled-success level. In log-odds some settled effect is left or added in every one of them.
- Every presentation that keeps the task line and could be read leaves a detectable inappropriate effect in at least one group.

**What does not carry over from the first four.**

- The preferred note says that every presentation that keeps the task leaves at least 0.9 nats where success is settled. That is true of its four models. Here the instruction leaves +0.55 in Qwen3.8-27B and +0.49 in Gemma-4-31B, and relevance reasoning +0.20 in
  Gemma-4-31B. All are still beyond the models' margins or not shown to be inside them, and in probability they concern effects below 0.01.
- Relevance reasoning could not be read in any of the four on house items. It can in two stronger models, and it behaves differently in them.
- On TextWorld the state lines increase the effect in Qwen3-8B and reduce it in Qwen3.5-9B.

**Strength of the model.** In Gemma-4-31B, which answers most TextWorld cells correctly, relevance reasoning lowers every inappropriate house effect and improves the Brier score. Something similar is seen in a weaker model with another presentation: Llama-3.1-8B's relevance instruction lowers the open effect from 0.25 to 0.03 nats and the
settled-success effect from 1.93 to 0.93, and its Brier score improves from 0.247 to 0.128, though the settled-success effect falls little in probability (0.26 to 0.21). Qwen3.8-27B is strong and does not follow. No trend with size or strength can be claimed.

## 9. What this does and does not show

**Shown, within these models and items**

- The inappropriate effect is present under the ordinary prompt in all three stronger models, on the house items and on TextWorld. In Gemma-4-31B it is large in open house cells and immaterial in probability where the evidence on the house items settles the outcome.
- None of the deployable presentations that keep the task removes it while keeping legitimate use. Deleting the task removes it by construction, and in Qwen3.5-9B on TextWorld discrimination is then "kept" (with 5.9 points fewer correct answers, post hoc); on those items the task never carries
  legitimate information about the outcome, so this is no solution for settings where it does. For Qwen3.5-9B this is supported both by the missing label and by sizes; for the other two by sizes.
- Replacing the task by the facts it carries gives the best joint result in the two Qwen models on the house items and in Qwen3.5-9B on TextWorld. That points to where the information is, not to a usable method. It has a cost: the stated number moves settled predictions more than the task did (tracking), and in Qwen3.8-27B it triples the settled-failure answers that differ between the tasks.
- A model can write that the task is irrelevant and still let it move its prediction (both models whose texts could be read).

**Not shown**

- *That no prompt can do it.* Seven presentations were tried, with one wording each.
- *That the undetermined cases are zero or fail.* "Not determined" is neither. This covers most of Gemma-4-31B's TextWorld readings.
- *Anything about Qwen3.5-9B after settled failure, or about its own state line and relevance reasoning on the house items*, or about relevance reasoning on its TextWorld items: gates withheld them. Nor about Qwen3.8-27B's own state line on the house items.
- *A trend with model size, or a difference between models.* None was tested.
- *Consequences for an agent.* Predictions were scored; no agent acted on them.

**Further limits.** The house items are constructed, and their stated rules are an unusual kind of information. With 24 items the intervals assume roughly normal item values. The neutral line is one wording. Each text-writing presentation uses one text
per prompt, so the variation between texts is part of the item noise. The three jobs ran after the earlier results were known, though nothing in them could be changed. The search in section 8 looked at many numbers, and its most favourable ones (Qwen3.8-27B's relevance reasoning on
TextWorld in probability) need a new test before they are used as a finding.

**What would change the conclusion.** A presentation that brings the open-cell effect inside the margin on the house items while the slope in probability stays at or above the ordinary one. The candidate is relevance reasoning in strong models; its two weaknesses
are the effect that survives the model's own correct statement, and wrong reading of the rule's direction.

## 10. Independent review

One independent reviewer, given the files and the questions but not this note's conclusions in any other form, reviewed the draft. The review is saved verbatim in `review_MIT_results_expanded_2026-12-15.md`. Verdict on the draft: "revise before release", with 2 blocking, 9 major and 9 minor findings. It recomputed
the frozen quantities from the raw scores with its own code and found no mismatch and no relaxed rule; "no presentation is selective in any of the seven models" held. No frozen number or reading changed. The fixes were made by the author of the note and were not reviewed a second time.

| Finding | What changed |
|---|---|
| 1 (blocking) exact contrast at levels −2 and +2 is 0.75, not 0.65 | Corrected in the short answer and section 8.2; the facts line in Gemma-4-31B now described as close to correct. The slopes had used the right value |
| 2 (blocking) the hand reading covered one of two histories | The other 48 texts read; all 96 reported by history in section 8.3 and the short answer (63 wrong, not "41 of 48"); contrast given by history |
| 3 (major) "answers never differ in settled cells" false on the failure question | Replaced by counts per question; the added changes of decision under the facts line and the instruction in Qwen3.8-27B are named as harm |
| 4 (major) Gemma-4-31B's answer shares were for one question | Both questions given |
| 5 (major) facts line's settled probabilities diluted by two rules where it is zero by construction | Levels −2 and +2 used in sections 8.2 and 8.5; tracking in probability added. The tables of the two earlier notes were checked and already use these two levels |
| 6 (major) Qwen3.8-27B's settled-failure average hides opposite effects | Given rule by rule in section 4.1; consequence for the instruction in 4.2 |
| 7 (major) selectivity contrasts below zero not shown; TextWorld ones missing | Counts above and below zero in section 4.5; TextWorld contrasts in section 6; short answer extended |
| 8 (major) short answer gave one side of Qwen3.8-27B's relevance reasoning | Both item sets now given |
| 9 (major) "only model where…" false | Withdrawn; Llama-3.1-8B's instruction described |
| 10 (major) deletion in Qwen3.5-9B on TextWorld contradicts section 9 | Sentence limited to presentations that keep the task; exception added |
| 11 (major) power section compared unlike things | Conclusions rewritten by type of presentation, margin and item count; what blocks the label named for Gemma-4-31B; Qwen3-8B taken out of the argument |
| 12, 13 (minor) sides in Qwen3.8-27B and Gemma-4-31B | Added to section 8.1 |
| 14 (minor) frozen secondary readouts | Paragraph added to section 6 |
| 15, 16 (minor) too general, causal wording | Reworded in sections 9 and 8.3 |
| 17 (minor) "almost always" | Numbers given |
| 18 (minor) cost of the facts line | Added to section 9 |
| 19 (minor) earlier notes' use of "at most 3%" | Correction logged at the end of both notes; readings unchanged |
| 20 (minor) placeholder | This section |
