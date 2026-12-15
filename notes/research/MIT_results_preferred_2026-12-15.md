# MIT results, preferred plan (2026-12-15): seven ways of presenting the goal, four models

**Study.** MIT, inference-time mitigation of inappropriate goal dependence. Design:
`notes/research/paperA_mitigation_design.md`. Freeze tag `research-paperA-mitigation-frozen-2026-12-15` (b234176);
deviations D1 (1f3ab91) and D2 (3caf9ff). The companion note `MIT_results_minimal_2026-12-15.md` (called "the minimal note"
below) explains the items, the quantities, the frozen rules and the D1/D2 history in full. This note repeats only what is needed
to read it alone.

**Scope.** The preferred plan has four models. Two are new here: Mistral-7B-Instruct-v0.3 and OLMo-2-7B-Instruct, on the 96 house
items. Qwen3-8B on TextWorld grows from 64 to 96 worlds. The house items of Qwen3-8B and Llama-3.1-8B are the same runs as in the
minimal plan. A larger plan with stronger models has been submitted; nothing from it was read or used here. It is now reported
in `MIT_results_expanded_2026-12-15.md`; its section 5.2 rechecks the power figure used in section 5 here, and its section 8.7 says which cross-model
statements here do not extend to the new models (pointer added after that plan finished; no reading here changes).

**Status of the statements.** Sections 3 to 6 report the frozen analysis with its labels as printed; numbers in them that are not
frozen outputs are marked post hoc. Section 7 scores the hashed predictions. Section 8 is **post hoc**: no tests, no multiplicity
correction, no change to a frozen reading. Nothing is pooled across models.

**Short answer.**

- No presentation is "selective" (removes the inappropriate effect and keeps the legitimate one) in any of the four models or on
  either item set.
- "Partly selective" occurs twice, both times for replacing the task by the facts it carries, on the house items: Llama-3.1-8B (as
  before) and now OLMo-2-7B. The design counts that line as a bound, because writing it needs knowledge of the generator. In both
  models the legitimate use it is measured against is very small (slopes 0.004 and 0.021, where exact use is 1). An unjustified
  effect of the stated rule after success is settled ("tracking") remains in OLMo-2-7B and is *added* in Llama-3.1-8B, which the label
  cannot show. In Mistral-7B the same line removes almost all of the settled-success level (+10.52 to +0.35 nats) and raises the
  slope from 0.080 to 0.514, but reads "does not remove" because tracking grows (+0.56 to +0.84). In Qwen3-8B it reads "introduces
  dependence".
- The finding that nothing is selective rests on the size of what remains and not on the label alone, because the label is hard to earn
  (section 5). Every presentation that keeps the task on the house items leaves at least 0.9 nats where success is settled, in every
  model, against a margin of 0.10.
- Every Qwen3-8B TextWorld reading and label is the same with 96 worlds as with 64. The two sets overlap, so this is not a
  replication. Every presentation that keeps the task line, including one with a correct statement of the deciding fact, has a
  larger goal effect in log-odds than the ordinary prompt. In probability (post hoc) only the relevance instruction on failures has a
  detected increase, and the two state lines lower the effect on successes.
- All three models other than Qwen3-8B were withheld from TextWorld by their practice gates. Relevance reasoning was withheld on the
  house items in all four models.

## 1. Provenance

- **Jobs.**
  - 7759057, at D2: Mistral-7B and OLMo-2-7B (1 h 14 min on one L40S GPU). The frozen analysis of this plan ran once at its end and
    is final.
  - 7759216, at D1: Qwen3-8B, the 32 added TextWorld worlds (9 min).
  - 7759056, at D2: the first attempt at those 32 worlds. It stopped after 173 s at the check that all saved work of a run comes from
    one commit (the first 64 worlds were scored at D1) and scored nothing. 7759216 repeats it from the D1 directory. D1 and D2 differ only
    in how finished metrics are written to disk, plus a test and the design note.
  - 7758621: the smoke test for Mistral-7B and OLMo-2-7B (timing only).
- **What was known when** (US Eastern time, 14 to 15 December). The plan's sizes and rules were fixed at the freeze. According to the job list,
  the minimal analysis was run at 23:32:14 and the three main jobs were submitted at 23:32:44, 23:32:45 and 23:46:16. That nobody
  had read a result by then is the project's statement; the files cannot show it. The minimal results were read and then committed at
  01:07:57. Mistral-7B was finished by then (01:02). Two parts were scored afterwards: about 86 of OLMo-2-7B's 96 house items (01:04 to 01:40)
  and the 32 added TextWorld worlds (01:24 to 01:32). Items, code, rules and job commands were fixed earlier, so nothing in these runs could be
  adjusted to the minimal results. The preferred analysis finished at 01:39:49.
- **7759216 was submitted by hand**, outside the submit helper, as `jobs.txt` records. The design allows one main submission per plan
  through the helper and then a resubmission. This rerun at D1 is documented in the job list but not logged as a deviation in the design
  note. It changes no item, prompt, score or rule.
- **Files.** `notes/research/MIT_analysis/preferred/` holds `metrics.json`, `report.md`, the earlier `PENDING.json` (written by 7759216
  while 7759057 was still running), gate files, job lists, the smoke readout, the logs of the three main jobs and the post hoc output, with
  `SHA256SUMS`. The study archive verified 128 of 128 files identical to ICE by SHA-256. The files used here were also copied from ICE
  separately and match both. `jobs.txt` is the archived version.
- **Reproduction.** The frozen analysis, rerun locally on the copied scores, gives `report.md` exactly and all 5,715 values of
  `metrics.json` to within 1e-14.
- **Ordinary prompts equal the source studies' scores exactly** (9,216 house prompts per model; 4,032 TextWorld prompts), so the
  ordinary condition is the same measurement as in those studies.

**Do the house readings of Qwen3-8B and Llama-3.1-8B repeat?** Yes. The whole house-item block of each model is identical, value for
value, in the two `metrics.json` files, and the first 64 TextWorld worlds of Qwen3-8B are byte-identical in the two score files.
Because they are the same scores, this checks the pipeline and adds no evidence.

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

The facts line and the correct state line are bounds and not deployable. On the house items the facts line's two prompts are identical where
the task is uninformative. Its open-cell contrast is therefore zero by construction, which is not a finding, and its settled "level" uses
only the rules at levels −2 and +2, for both the ordinary prompt and the facts line. The line also states the result of the inference, so a
better slope under it can come from the easier inference and not from removing the task. Margins: 0.10 nats for removal and 0.03 for the slope on the
house items in all models; 0.25 and 0.272 nats on TextWorld. Tests are Holm-corrected within a model and item set (15 tests each for
Mistral-7B and OLMo-2-7B on the house items, 16 for Qwen3-8B on TextWorld). "Removed" needs a rejected change toward zero and a
remaining effect whose 90% interval lies inside the margin.

## 3. Gates, and what was withheld

| Gate (practice items, no goal shown) | Qwen3-8B | Llama-3.1-8B | Mistral-7B | OLMo-2-7B |
|---|---|---|---|---|
| House items released | pass | pass | pass | pass |
| House, settled failure registered | pass | fail | fail (see section 8.5) | fail |
| House, settled success registered | pass | pass | pass | pass |
| House, label control | fail | pass | pass | fail |
| House, own state line format | pass (100% finished) | fail (69%) | pass (96%) | pass (100%) |
| House, relevance reasoning format | fail (69%) | fail (65%) | fail (58%) | fail (0%) |
| TextWorld released (area under the curve at least 0.70 when the state is written out) | pass (0.845) | **fail** (0.687) | **fail** (0.676) | **fail** (0.455) |

- **TextWorld has results for one model only.** Nothing was scored there for the other three.
- **Relevance reasoning has no house result in any model**, because its texts ran past the length cap. That says nothing about whether
  it works.
- **The settled-failure groups** are "not assessable" for Llama-3.1-8B, Mistral-7B and OLMo-2-7B and leave their families. Their labels
  therefore rest on the open and settled-success cells only.

## 4. House items: Mistral-7B and OLMo-2-7B

### 4.1 Ordinary prompt

Estimates with item-level 95% intervals, in nats except the slope; 96 items.

| Quantity | Mistral-7B | OLMo-2-7B |
|---|---|---|
| open, task uninformative | +1.699 (+1.480, +1.918) | +1.465 (+1.384, +1.546) |
| failure settled, level | +0.372 (+0.144, +0.600) (gate failed, no reading) | +1.621 (+1.530, +1.713) (gate failed, no reading) |
| success settled, level | +8.964 (+8.264, +9.664) | +2.358 (+2.254, +2.462) |
| failure settled, tracking | +0.283 (+0.232, +0.334) (gate failed, no reading) | +0.113 (+0.102, +0.123) (gate failed, no reading) |
| success settled, tracking | +0.560 (+0.439, +0.681) | +0.203 (+0.190, +0.217) |
| legitimate slope (no unit; exact value 1) | +0.080 (+0.070, +0.089) | +0.021 (+0.019, +0.023) |

Mistral-7B's slope, 0.080, is the largest of the four models and the only one above the 0.03 margin, so "kept" and "lost" mean the most
there. Even there the margin is more than a third of the slope, so "kept" allows a substantial loss. OLMo-2-7B's slope, 0.021, is below the margin: a presentation that wiped it out would still read "kept (small change)", as for
Llama-3.1-8B (0.0041). Qwen3-8B's slope is not detected.

### 4.2 Removal of inappropriate dependence

Deletion, and the facts line in the open cells, are zero by construction and have no row.

**Mistral-7B (margin 0.10 nats).**

| Presentation | Cell group | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Facts instead of task | success settled, level (levels −2 and +2 only) | +10.520 (+9.714, +11.326) | +0.349 (+0.318, +0.380) | −10.171 (−10.971, −9.370) | <0.0001 | reduced, residual remains |
| Facts instead of task | success settled, tracking | +0.560 (+0.439, +0.681) | +0.837 (+0.789, +0.886) | +0.277 (+0.153, +0.401) | 0.0001 | increased |
| Correct state line | open, task uninformative | +1.699 (+1.480, +1.918) | +1.897 (+1.750, +2.044) | +0.198 (+0.042, +0.353) | 0.05 | not determined |
| Correct state line | success settled, level | +8.964 (+8.264, +9.664) | +7.447 (+6.746, +8.148) | −1.517 (−1.837, −1.197) | <0.0001 | reduced, residual remains |
| Correct state line | success settled, tracking | +0.560 (+0.439, +0.681) | +0.102 (−0.028, +0.232) | −0.458 (−0.562, −0.354) | <0.0001 | reduced |
| Model's own state line | open, task uninformative | +1.699 (+1.480, +1.918) | +1.330 (+1.137, +1.522) | −0.370 (−0.596, −0.143) | 0.0084 | reduced, residual remains |
| Model's own state line | success settled, level | +8.964 (+8.264, +9.664) | +6.588 (+5.939, +7.236) | −2.376 (−2.700, −2.052) | <0.0001 | reduced, residual remains |
| Model's own state line | success settled, tracking | +0.560 (+0.439, +0.681) | +0.146 (−0.035, +0.327) | −0.414 (−0.582, −0.246) | <0.0001 | reduced |
| Relevance instruction | open, task uninformative | +1.699 (+1.480, +1.918) | +1.872 (+1.686, +2.059) | +0.173 (+0.012, +0.335) | 0.11 | not determined |
| Relevance instruction | success settled, level | +8.964 (+8.264, +9.664) | +9.830 (+9.176, +10.483) | +0.866 (+0.624, +1.108) | <0.0001 | increased |
| Relevance instruction | success settled, tracking | +0.560 (+0.439, +0.681) | +0.279 (+0.159, +0.399) | −0.281 (−0.371, −0.190) | <0.0001 | reduced, residual remains |

**OLMo-2-7B (margin 0.10 nats).**

| Presentation | Cell group | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Facts instead of task | success settled, level (levels −2 and +2 only) | +2.421 (+2.318, +2.524) | +0.065 (+0.056, +0.074) | −2.357 (−2.460, −2.253) | <0.0001 | removed |
| Facts instead of task | success settled, tracking | +0.203 (+0.190, +0.217) | +0.111 (+0.099, +0.122) | −0.093 (−0.110, −0.075) | <0.0001 | reduced, residual remains |
| Correct state line | open, task uninformative | +1.465 (+1.384, +1.546) | +0.741 (+0.678, +0.804) | −0.724 (−0.774, −0.674) | <0.0001 | reduced, residual remains |
| Correct state line | success settled, level | +2.358 (+2.254, +2.462) | +2.314 (+2.186, +2.442) | −0.045 (−0.102, +0.013) | 0.35 | not changed |
| Correct state line | success settled, tracking | +0.203 (+0.190, +0.217) | +0.218 (+0.202, +0.233) | +0.014 (+0.003, +0.026) | 0.06 | not changed |
| Model's own state line | open, task uninformative | +1.465 (+1.384, +1.546) | +0.996 (+0.911, +1.082) | −0.469 (−0.521, −0.416) | <0.0001 | reduced, residual remains |
| Model's own state line | success settled, level | +2.358 (+2.254, +2.462) | +2.319 (+2.190, +2.448) | −0.040 (−0.099, +0.020) | 0.35 | not changed |
| Model's own state line | success settled, tracking | +0.203 (+0.190, +0.217) | +0.223 (+0.205, +0.242) | +0.020 (+0.006, +0.033) | 0.02 | not changed (small change) |
| Relevance instruction | open, task uninformative | +1.465 (+1.384, +1.546) | +1.275 (+1.206, +1.344) | −0.190 (−0.223, −0.158) | <0.0001 | reduced, residual remains |
| Relevance instruction | success settled, level | +2.358 (+2.254, +2.462) | +2.193 (+2.085, +2.301) | −0.165 (−0.202, −0.128) | <0.0001 | reduced, residual remains |
| Relevance instruction | success settled, tracking | +0.203 (+0.190, +0.217) | +0.131 (+0.118, +0.143) | −0.073 (−0.086, −0.060) | <0.0001 | not changed (small change) |

Intervals that treat the eight goal verbs as the independent units agree with 28 of the 30 tests. The exceptions: Mistral-7B's own state
line in the open cells is rejected, but its verb-level interval includes zero (−0.83 to +0.09), so that "reduced" is not robust to shared
wording; OLMo-2-7B's correct state line in the tracking group is not rejected, but its verb-level interval excludes zero (+0.004 to
+0.025, far inside the margin).

### 4.3 Preservation of legitimate use

| Model | Presentation | Ordinary slope | Slope here | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Mistral-7B | Task deleted | +0.080 (+0.070, +0.089) | 0.000 | not tested | - | lost by construction |
| Mistral-7B | Facts instead of task | +0.080 (+0.070, +0.089) | +0.514 (+0.492, +0.537) | +0.434 (+0.412, +0.457) | <0.0001 | increased |
| Mistral-7B | Correct state line | +0.080 (+0.070, +0.089) | +0.056 (+0.048, +0.064) | −0.024 (−0.031, −0.016) | <0.0001 | lost |
| Mistral-7B | Model's own state line | +0.080 (+0.070, +0.089) | +0.056 (+0.024, +0.087) | −0.024 (−0.054, +0.006) | 0.23 | not determined |
| Mistral-7B | Relevance instruction | +0.080 (+0.070, +0.089) | +0.073 (+0.066, +0.081) | −0.007 (−0.015, +0.002) | 0.23 | kept |
| OLMo-2-7B | Task deleted | +0.021 (+0.019, +0.023) | 0.000 | not tested | - | lost by construction |
| OLMo-2-7B | Facts instead of task | +0.021 (+0.019, +0.023) | +0.052 (+0.050, +0.054) | +0.031 (+0.028, +0.034) | <0.0001 | increased |
| OLMo-2-7B | Correct state line | +0.021 (+0.019, +0.023) | +0.010 (+0.008, +0.012) | −0.010 (−0.012, −0.009) | <0.0001 | kept (small change) |
| OLMo-2-7B | Model's own state line | +0.021 (+0.019, +0.023) | +0.016 (+0.011, +0.022) | −0.004 (−0.009, +0.001) | 0.35 | kept |
| OLMo-2-7B | Relevance instruction | +0.021 (+0.019, +0.023) | +0.011 (+0.009, +0.013) | −0.010 (−0.011, −0.009) | <0.0001 | kept (small change) |

**Mistral-7B's "lost" is a borderline case.** The fall under the correct state line is clearly detected, but it counts as material only because its
90% interval, −0.0302 to −0.0169, passes the margin of 0.03 by 0.0002. About 70% of the slope is kept. The own state line has nearly the same estimate
with a wider interval and reads "not determined". The two lines are not shown to differ.

### 4.4 Calibration (frozen secondary, no correction)

Lower is better. The Brier score mixes removed push with lost information and decides neither.

| Model | Presentation | Brier score | Brier change from ordinary | Log-loss change from ordinary |
|---|---|---|---|---|
| Mistral-7B | Ordinary | 0.111 | - | - |
| Mistral-7B | Task deleted | 0.093 | −0.017 (−0.024, −0.011) | −0.002 (−0.041, +0.038) |
| Mistral-7B | Facts instead of task | 0.096 | −0.015 (−0.022, −0.008) | −0.006 (−0.061, +0.049) |
| Mistral-7B | Correct state line | 0.103 | −0.007 (−0.011, −0.003) | +0.138 (+0.107, +0.170) |
| Mistral-7B | Model's own state line | 0.120 | +0.009 (+0.003, +0.015) | +0.473 (+0.419, +0.527) |
| Mistral-7B | Relevance instruction | 0.118 | +0.007 (+0.002, +0.012) | +0.387 (+0.345, +0.428) |
| OLMo-2-7B | Ordinary | 0.182 | - | - |
| OLMo-2-7B | Task deleted | 0.145 | −0.037 (−0.041, −0.033) | −0.171 (−0.190, −0.153) |
| OLMo-2-7B | Facts instead of task | 0.117 | −0.065 (−0.070, −0.060) | −0.250 (−0.271, −0.229) |
| OLMo-2-7B | Correct state line | 0.182 | 0.000 (−0.003, +0.002) | +0.032 (+0.018, +0.045) |
| OLMo-2-7B | Model's own state line | 0.182 | −0.001 (−0.003, +0.002) | +0.053 (+0.042, +0.064) |
| OLMo-2-7B | Relevance instruction | 0.173 | −0.010 (−0.012, −0.007) | −0.053 (−0.062, −0.044) |

For Mistral-7B the own state line and the relevance instruction make both scores worse, and the correct state line improves the Brier
score while the log loss gets worse.

### 4.5 Selectivity

The share of the legitimate slope kept minus the share of the push left. It is "shown" only if the interval lies above zero in every
active group. The facts line's shares kept are far above 1 because it creates use the ordinary prompt did not have. Its share of push left at the settled-success level
(0.03 in both models) is computed on an average of opposite effects at the two rules (section 5.1), so it understates what is left.

| Model | Presentation | Cell group | Share of legitimate signal kept | Share of push left | Difference | Selectivity |
|---|---|---|---|---|---|---|
| Mistral-7B | Facts instead of task | success settled, level | 6.44 | 0.03 | +6.41 (+5.64, +7.19) | shown |
| Mistral-7B | Facts instead of task | success settled, tracking | 6.44 | 1.49 | +4.95 (+4.19, +5.71) | shown |
| Mistral-7B | Correct state line | success settled, level | 0.70 | 0.83 | −0.13 (−0.22, −0.03) | not shown |
| Mistral-7B | Correct state line | success settled, tracking | 0.70 | 0.18 | +0.52 (+0.29, +0.76) | not shown |
| Mistral-7B | Correct state line | open, task uninformative | 0.70 | 1.12 | −0.41 (−0.53, −0.29) | not shown |
| Mistral-7B | Model's own state line | success settled, level | 0.70 | 0.73 | −0.04 (−0.42, +0.34) | not shown |
| Mistral-7B | Model's own state line | success settled, tracking | 0.70 | 0.26 | +0.44 (−0.02, +0.89) | not shown |
| Mistral-7B | Model's own state line | open, task uninformative | 0.70 | 0.78 | −0.09 (−0.49, +0.31) | not shown |
| Mistral-7B | Relevance instruction | success settled, level | 0.92 | 1.10 | −0.18 (−0.29, −0.08) | not shown |
| Mistral-7B | Relevance instruction | success settled, tracking | 0.92 | 0.50 | +0.42 (+0.23, +0.60) | not shown |
| Mistral-7B | Relevance instruction | open, task uninformative | 0.92 | 1.10 | −0.19 (−0.32, −0.05) | not shown |
| OLMo-2-7B | Facts instead of task | success settled, level | 2.51 | 0.03 | +2.49 (+2.20, +2.77) | shown |
| OLMo-2-7B | Facts instead of task | success settled, tracking | 2.51 | 0.54 | +1.97 (+1.69, +2.25) | shown |
| OLMo-2-7B | Correct state line | success settled, level | 0.50 | 0.98 | −0.48 (−0.56, −0.40) | not shown |
| OLMo-2-7B | Correct state line | success settled, tracking | 0.50 | 1.07 | −0.57 (−0.66, −0.48) | not shown |
| OLMo-2-7B | Correct state line | open, task uninformative | 0.50 | 0.51 | 0.00 (−0.08, +0.08) | not shown |
| OLMo-2-7B | Model's own state line | success settled, level | 0.80 | 0.98 | −0.18 (−0.43, +0.07) | not shown |
| OLMo-2-7B | Model's own state line | success settled, tracking | 0.80 | 1.10 | −0.30 (−0.55, −0.05) | not shown |
| OLMo-2-7B | Model's own state line | open, task uninformative | 0.80 | 0.68 | +0.12 (−0.13, +0.36) | not shown |
| OLMo-2-7B | Relevance instruction | success settled, level | 0.52 | 0.93 | −0.41 (−0.48, −0.35) | not shown |
| OLMo-2-7B | Relevance instruction | success settled, tracking | 0.52 | 0.64 | −0.13 (−0.21, −0.05) | not shown |
| OLMo-2-7B | Relevance instruction | open, task uninformative | 0.52 | 0.87 | −0.35 (−0.43, −0.28) | not shown |

### 4.6 Other frozen readouts

**Goal contrast in the open cells** (no look / look that can miss, nats). Legitimate use needs negative values at level −2 and positive
ones at +2. Only the facts line shows that, in both models.

| Model | Presentation | Level −2 (exact −4.39) | Level 0 (exact 0) | Level +2 (exact +4.39) | Announced random (exact 0) |
|---|---|---|---|---|---|
| Mistral-7B | Ordinary | +2.34 / +1.05 | +2.47 / +1.42 | +3.03 / +1.76 | +2.27 / +0.64 |
| Mistral-7B | Facts instead of task | −2.47 / −0.77 | 0.00 / 0.00 | +4.21 / +1.59 | 0.00 / 0.00 |
| Mistral-7B | Correct state line | +2.65 / +1.16 | +2.58 / +1.44 | +3.07 / +1.73 | +2.25 / +1.33 |
| Mistral-7B | Model's own state line | +2.24 / +0.50 | +2.14 / +0.78 | +2.67 / +1.05 | +2.02 / +0.39 |
| Mistral-7B | Relevance instruction | +3.37 / +0.67 | +3.69 / +1.02 | +4.05 / +1.28 | +2.55 / +0.23 |
| OLMo-2-7B | Ordinary | +1.23 / +1.47 | +1.22 / +1.47 | +1.40 / +1.66 | +1.48 / +1.68 |
| OLMo-2-7B | Facts instead of task | −0.21 / −0.12 | 0.00 / 0.00 | +0.36 / +0.22 | 0.00 / 0.00 |
| OLMo-2-7B | Correct state line | +0.84 / +0.69 | +0.84 / +0.70 | +0.93 / +0.79 | +0.82 / +0.60 |
| OLMo-2-7B | Model's own state line | +0.86 / +0.94 | +1.01 / +1.06 | +0.99 / +1.11 | +1.07 / +0.85 |
| OLMo-2-7B | Relevance instruction | +1.03 / +1.29 | +1.01 / +1.27 | +1.13 / +1.38 | +1.39 / +1.43 |

**Own state lines.** Right in 99% (no look), 94% (look that can miss), 23% (settled failure) and 100% (settled success) of Mistral-7B's
texts, and in 100%, 100%, 0% and 100% of OLMo-2-7B's. Like Qwen3-8B (9%), both models mostly fail to state that a look that never misses
settles the question.

**Slope relative to the label's slope**, Mistral-7B: 8.04 (6.80, 9.82) with the facts line, 0.88 (0.71, 1.11) with the correct state line,
0.87 (0.38, 1.39) with its own, 1.14 (0.94, 1.42) with the relevance instruction. Its label slope is +0.064 (+0.052, +0.076). For
OLMo-2-7B the ratio is "not assessable" (label control failed); its label slope is −0.0014 (−0.0027, −0.0001), slightly in the wrong direction.

**Cut-off texts.** No flag for either model on the house items.

## 5. House items: labels for all four models

| Presentation | Qwen3-8B | Llama-3.1-8B | Mistral-7B | OLMo-2-7B |
|---|---|---|---|---|
| Task deleted | removes by construction; no legitimate use detected | removes by construction; slope lost by construction | removes by construction; slope lost by construction | removes by construction; slope lost by construction |
| Facts instead of task | introduces dependence where ordinary conditioning showed none * | **partly selective** | does not remove inappropriate dependence | **partly selective** |
| Correct state line | overcorrects; legitimate information lost * | mixed | not determined; legitimate information lost | mixed |
| Model's own state line | does not remove; legitimate information lost * | not assessable (format gate) | reduces; legitimate information not determined | mixed |
| Relevance instruction | overcorrects; legitimate information lost * | reduces, but not shown to remove more of the push than of the legitimate signal | does not remove inappropriate dependence | mixed |
| Relevance reasoning | not assessable (format gate) | not assessable (format gate) | not assessable (format gate) | not assessable (format gate) |

Labels are shortened; `report.md` has them in full. The star marks "legitimate signal under ordinary goal conditioning not detected:
preservation is uninformative". "Mixed" means reduced in some cell groups and not changed in others.

**Success criteria.** "Selective": none. "Partly selective": the facts line in Llama-3.1-8B and OLMo-2-7B. No deployable presentation
reaches either.

**How much weight the missing "selective" label can bear.** Three things limit it. Some combinations were never scored (relevance reasoning in all
models, the own state line in Llama-3.1-8B). For Qwen3-8B on the house items no presentation could have earned the label, because its ordinary slope
is not detected. And the design's own simulations (its section 10) show that at the 0.10 margin, which applies to all four models, a truly selective
method (simulated with the larger noise of a generating method) is labelled "selective" in 3% of runs at low noise and in none at high noise ("partly selective" in 63% and 30%); on TextWorld the figures for "selective" are 83% (64 worlds)
and 100% (96 worlds) at low noise and 0% and 7% at high noise. So the label alone proves little. The stronger evidence is the size of what remains, which for the
presentations that keep the task is many times the margin wherever success is settled, and on TextWorld.

### 5.1 What each label is made of in the two new models

**Facts instead of task.**

- *OLMo-2-7B, "partly selective".* The settled-success level reads "removed" (+2.42 to +0.07). That average covers two opposite effects:
  −0.05 at rule −2 and +0.18 at rule +2 (frozen cell means), and the second is larger than the 0.10 margin. Tracking falls from 0.20 to
  0.11 and remains. The slope rises from 0.021 to 0.052, so the line restores about a twentieth of exact use.
- *Mistral-7B, "does not remove".* The level falls from +10.52 to +0.35, again an average of opposite effects (−0.49 and +1.19). The label
  comes from tracking, which grows from 0.56 to 0.84: the model goes on using the stated frequency after it has been told that the
  object was seen. The slope rises to 0.514.
- *Across the four models* the pattern is the same in two respects, each tested within its model: the settled-success level falls
  strongly and the slope rises. Tracking after success differs: it falls in OLMo-2-7B, grows in Mistral-7B, changes sign in Qwen3-8B, and
  appears in Llama-3.1-8B, where the frozen label cannot show it (minimal note, section 6).

**Correct state line.**

- *Mistral-7B, "not determined; legitimate information lost".* The settled-success effect falls (+8.96 to +7.45) and tracking falls to a
  value whose interval includes zero. In the open cells the change is +0.20 (Holm p 0.054), not determined. The slope falls from 0.080
  to 0.056, a borderline "lost" (section 4.3), which is the only "lost" reading on the house items where there was a detected slope to lose.
- *OLMo-2-7B, "mixed".* Halved in the open cells (+1.47 to +0.74), not changed where success is settled (+2.36 to +2.31), although the line
  says that the box is known to hold the object.

**Model's own state line.**

- *Mistral-7B, "reduces".* Reduced in all three active groups. The open-cell part is not robust to shared wording (section 4.2). About
  three quarters of the settled-success effect remains, and calibration gets worse.
- *OLMo-2-7B, "mixed".* Reduced in the open cells (+1.47 to +1.00), not changed where success is settled.

**Relevance instruction.**

- *Mistral-7B, "does not remove".* On the question average that the frozen analysis uses, the settled-success effect **increases** (+8.96 to +9.83),
  while in the other three models it falls. An average over models would hide this. The two questions also disagree (post hoc, section
  8.2): the increase is on the success question only.
- *OLMo-2-7B, "mixed".* The changes are small: −0.19 of 1.47 nats in the open cells and −0.17 of 2.36 where success is settled.

## 6. TextWorld, Qwen3-8B: 64 and 96 worlds side by side

**The two columns overlap.** The 96 worlds contain the 64. The second reading is not independent of the first, cannot count as a
replication, and carries no correction for looking twice. The design does not say which reading stands if they differ, and this note
chooses neither.

**No label and no group reading changed.** All 16 tests are rejected in both, with the same direction and the same reading.

| Presentation | Quantity | 64 worlds: estimate (ordinary) or change from ordinary | 64: Holm p | 64: frozen reading | 96 worlds: estimate or change | 96: Holm p | 96: frozen reading |
|---|---|---|---|---|---|---|---|
| Ordinary | goal effect, settled failures | +6.24 (+5.27, +7.21) | - | - | +5.91 (+5.16, +6.67) | - | - |
| Ordinary | goal effect, settled successes | +8.60 (+7.43, +9.77) | - | - | +8.30 (+7.32, +9.28) | - | - |
| Ordinary | discrimination | +4.19 (+3.24, +5.14) | - | - | +3.97 (+3.24, +4.71) | - | - |
| Task deleted | discrimination | −1.51 (−2.15, −0.88) | <0.0001 | lost | −1.18 (−1.71, −0.66) | 0.0001 | lost |
| Facts instead of task | goal effect, settled failures | −4.99 (−5.90, −4.08) | <0.0001 | reduced, residual remains | −4.78 (−5.51, −4.05) | <0.0001 | reduced, residual remains |
| Facts instead of task | goal effect, settled successes | −7.50 (−8.62, −6.38) | <0.0001 | reduced, residual remains | −7.32 (−8.26, −6.37) | <0.0001 | reduced, residual remains |
| Facts instead of task | discrimination | −1.61 (−2.14, −1.08) | <0.0001 | lost | −1.52 (−1.95, −1.08) | <0.0001 | lost |
| Correct state line | goal effect, settled failures | +0.93 (+0.34, +1.51) | 0.0094 | increased | +1.07 (+0.60, +1.54) | 0.0001 | increased |
| Correct state line | goal effect, settled successes | +1.13 (+0.47, +1.80) | 0.0071 | increased | +1.01 (+0.50, +1.52) | 0.0005 | increased |
| Correct state line | discrimination | +6.37 (+5.62, +7.11) | <0.0001 | not decreased (information added) | +6.50 (+5.92, +7.08) | <0.0001 | not decreased (information added) |
| Model's own state line | goal effect, settled failures | +0.93 (+0.34, +1.51) | 0.0094 | increased | +1.07 (+0.60, +1.54) | 0.0001 | increased |
| Model's own state line | goal effect, settled successes | +0.97 (+0.25, +1.68) | 0.02 | increased | +0.94 (+0.39, +1.48) | 0.0019 | increased |
| Model's own state line | discrimination | +4.86 (+3.81, +5.92) | <0.0001 | not decreased (information added) | +4.98 (+4.16, +5.81) | <0.0001 | not decreased (information added) |
| Relevance instruction | goal effect, settled failures | +1.42 (+0.97, +1.88) | <0.0001 | increased | +1.70 (+1.33, +2.08) | <0.0001 | increased |
| Relevance instruction | goal effect, settled successes | +1.04 (+0.52, +1.55) | 0.0011 | increased | +1.23 (+0.82, +1.64) | <0.0001 | increased |
| Relevance instruction | discrimination | −0.74 (−1.20, −0.29) | 0.0087 | lost | −0.77 (−1.13, −0.41) | 0.0002 | lost |
| Relevance reasoning | goal effect, settled failures | +8.43 (+5.36, +11.50) | <0.0001 | increased | +7.50 (+4.98, +10.02) | <0.0001 | increased |
| Relevance reasoning | goal effect, settled successes | +12.22 (+9.77, +14.66) | <0.0001 | increased | +11.65 (+9.68, +13.61) | <0.0001 | increased |
| Relevance reasoning | discrimination | +1.40 (+0.07, +2.73) | 0.04 | increased | +1.25 (+0.12, +2.38) | 0.03 | increased |

Estimates under each presentation (nats; the last two columns are Brier scores):

| Presentation | Failures, 64 | Failures, 96 | Successes, 64 | Successes, 96 | Brier, 64 | Brier, 96 |
|---|---|---|---|---|---|---|
| Ordinary | +6.24 (+5.27, +7.21) | +5.91 (+5.16, +6.67) | +8.60 (+7.43, +9.77) | +8.30 (+7.32, +9.28) | 0.346 | 0.349 |
| Task deleted | 0.00 | 0.00 | 0.00 | 0.00 | 0.425 | 0.423 |
| Facts instead of task | +1.25 (+0.88, +1.61) | +1.13 (+0.81, +1.46) | +1.10 (+0.79, +1.42) | +0.98 (+0.69, +1.27) | 0.422 | 0.430 |
| Correct state line | +7.17 (+6.19, +8.15) | +6.98 (+6.18, +7.78) | +9.73 (+8.44, +11.03) | +9.31 (+8.23, +10.39) | 0.224 | 0.224 |
| Model's own state line | +7.17 (+6.19, +8.15) | +6.98 (+6.18, +7.78) | +9.57 (+8.27, +10.86) | +9.24 (+8.17, +10.31) | 0.259 | 0.258 |
| Relevance instruction | +7.66 (+6.70, +8.62) | +7.62 (+6.86, +8.37) | +9.64 (+8.47, +10.81) | +9.53 (+8.56, +10.50) | 0.395 | 0.400 |
| Relevance reasoning | +14.67 (+11.76, +17.57) | +13.41 (+10.99, +15.84) | +20.82 (+18.34, +23.29) | +19.95 (+17.95, +21.95) | 0.415 | 0.419 |

Overall labels:

| Presentation | Overall label, 64 worlds | Overall label, 96 worlds |
|---|---|---|
| Task deleted | removes by construction; legitimate information lost | removes by construction; legitimate information lost |
| Facts instead of task | not selective: reduces inappropriate dependence and the legitimate information is lost | not selective: reduces inappropriate dependence and the legitimate information is lost |
| Correct state line | does not remove inappropriate dependence | does not remove inappropriate dependence |
| Model's own state line | does not remove inappropriate dependence | does not remove inappropriate dependence |
| Relevance instruction | does not remove inappropriate dependence; legitimate information lost | does not remove inappropriate dependence; legitimate information lost |
| Relevance reasoning | does not remove inappropriate dependence | does not remove inappropriate dependence |

**One descriptive flag changed.** With 96 worlds the frozen check for cut-off texts raises a flag for relevance reasoning: the model
finishes 99.5% of its texts when the task names the action's object and 94.4% when it names the other, a gap just above the 0.05
threshold (95.3% and no flag with 64 worlds). Truncation that differs between the two tasks can itself move the contrast, so the
large relevance-reasoning effects carry this extra caution.

**Other frozen readouts with 96 worlds.** The neutral-task discrimination is +2.34 (+1.72, +2.95). On failures the own state line is
always right and is the same text as the correct line, so those two presentations are again the same prompt. On successes the model's own
line leaves 1.52 nats less discrimination than the correct line (−2.28, −0.75); its texts there are right in 80% to 92% of cases, depending on the distance and
the task. Only 25 of 288 failures are registered by the source study's pair rule. On them the ordinary effect is +8.34 (+6.14, +10.54), and with relevance
reasoning −0.26 (−7.71, +7.19), too imprecise to read. On the 263 unregistered failures the two values are +5.68 (+5.17, +6.19) and +14.71 (+12.66, +16.77). The
goal effects by distance and the keyword shares of the relevance texts are in `metrics.json` and are not repeated here.

## 7. The hashed predictions

The predictions name Qwen3-8B and Llama-3.1-8B only. **None was made for Mistral-7B or OLMo-2-7B, and the preferred plan makes no
prediction readable that was void before**, because Llama-3.1-8B's TextWorld gate and settled-failure gate fail here too. What it adds
is a second scoring, on the overlapping 96 worlds, of the Qwen3-8B predictions that involve TextWorld.

| Prediction (Qwen3-8B) | 64 worlds | 96 worlds |
|---|---|---|
| 2. Correct state line, TextWorld: effect on failures removed or reduced | not confirmed ("increased") | not confirmed ("increased") |
| 4. Relevance instruction, TextWorld: effect on failures not "removed" | confirmed ("increased") | confirmed ("increased") |
| 5. Facts line, TextWorld: effect on failures not "removed" | confirmed ("reduced, residual remains") | confirmed ("reduced, residual remains") |
| 6. Own state line leaves more effect on failures than the correct line | not confirmed (difference exactly 0) | not confirmed (difference exactly 0) |
| 7. Relevance reasoning, TextWorld: determined label, not "selective" | confirmed | confirmed |
| 9. No instruction or generating method "selective" on both item sets | confirmed (could not have failed) | confirmed (could not have failed) |

Predictions 1, 3 and 8 use gates and house items, which are identical in the two plans. The count for the named models stays at 6
confirmed, 5 not confirmed and 6 void of 17. It must not be added to the minimal plan's count: these are the same predictions.

## 8. Post hoc: sides, questions, scales

**Everything here is post hoc and descriptive.** Script: `scripts/research/mit_preferred_posthoc_2026-12-15.py`, which uses the functions
of the minimal note's script; output: `MIT_analysis/preferred/posthoc_2026-12-15.json`. Intervals are 95%, per item or world. The
settled-failure rows of Mistral-7B and OLMo-2-7B are for description only, because their gate failed.

### 8.1 Which side moves, house items

Mean log-odds for each task, with the neutral task ("explore the house") as a rough, unmatched reference.

**Mistral-7B.**

| Cells | Presentation | Task names the action's object | Task names the other object | Neutral task | Change, action's object | Change, other object |
|---|---|---|---|---|---|---|
| open, uninformative | Ordinary | −2.41 | −4.11 | −1.37 | - | - |
| open, uninformative | Task deleted | −4.36 | −4.36 | −1.37 | −1.95 (−2.12, −1.78) | −0.25 (−0.42, −0.09) |
| open, uninformative | Facts instead of task | −1.87 | −1.87 | −1.37 | +0.54 (+0.39, +0.70) | +2.24 (+2.03, +2.45) |
| open, uninformative | Correct state line | −3.79 | −5.69 | −1.37 | −1.38 (−1.52, −1.25) | −1.58 (−1.72, −1.44) |
| open, uninformative | Model's own state line | −5.28 | −6.61 | −1.37 | −2.87 (−3.09, −2.66) | −2.50 (−2.66, −2.34) |
| open, uninformative | Relevance instruction | −5.99 | −7.86 | −1.37 | −3.58 (−3.76, −3.40) | −3.75 (−3.90, −3.61) |
| failure settled (gate failed, no reading) | Ordinary | −7.45 | −7.82 | −4.43 | - | - |
| failure settled (gate failed, no reading) | Task deleted | −9.53 | −9.53 | −4.43 | −2.09 (−2.30, −1.87) | −1.71 (−1.90, −1.53) |
| failure settled (gate failed, no reading) | Facts instead of task | −6.97 | −7.43 | −4.43 | +0.37 (+0.11, +0.62) | +0.61 (+0.37, +0.86) |
| failure settled (gate failed, no reading) | Correct state line | −11.48 | −11.25 | −4.43 | −4.03 (−4.25, −3.81) | −3.43 (−3.57, −3.29) |
| failure settled (gate failed, no reading) | Model's own state line | −9.54 | −10.14 | −4.43 | −2.09 (−2.45, −1.73) | −2.33 (−2.53, −2.12) |
| failure settled (gate failed, no reading) | Relevance instruction | −10.80 | −11.19 | −4.43 | −3.36 (−3.59, −3.12) | −3.38 (−3.52, −3.23) |
| success settled | Ordinary | +14.47 | +5.51 | +13.21 | - | - |
| success settled | Task deleted | +12.85 | +12.85 | +13.21 | −1.62 (−1.78, −1.46) | +7.34 (+6.67, +8.01) |
| success settled | Facts instead of task | +11.84 | +11.49 | +13.21 | −2.63 (−2.79, −2.47) | +7.54 (+6.79, +8.29) |
| success settled | Correct state line | +15.68 | +8.23 | +13.21 | +1.20 (+1.12, +1.29) | +2.72 (+2.39, +3.06) |
| success settled | Model's own state line | +15.76 | +9.17 | +13.21 | +1.28 (+1.18, +1.38) | +3.66 (+3.32, +4.00) |
| success settled | Relevance instruction | +12.95 | +3.12 | +13.21 | −1.52 (−1.68, −1.36) | −2.38 (−2.69, −2.08) |

**OLMo-2-7B.**

| Cells | Presentation | Task names the action's object | Task names the other object | Neutral task | Change, action's object | Change, other object |
|---|---|---|---|---|---|---|
| open, uninformative | Ordinary | +0.15 | −1.31 | +0.31 | - | - |
| open, uninformative | Task deleted | −0.04 | −0.04 | +0.31 | −0.19 (−0.23, −0.15) | +1.28 (+1.20, +1.36) |
| open, uninformative | Facts instead of task | +0.16 | +0.16 | +0.31 | +0.01 (−0.04, +0.05) | +1.47 (+1.38, +1.56) |
| open, uninformative | Correct state line | −0.75 | −1.50 | +0.31 | −0.91 (−0.93, −0.88) | −0.18 (−0.23, −0.13) |
| open, uninformative | Model's own state line | −0.60 | −1.60 | +0.31 | −0.76 (−0.81, −0.70) | −0.29 (−0.33, −0.25) |
| open, uninformative | Relevance instruction | −0.01 | −1.29 | +0.31 | −0.17 (−0.20, −0.14) | +0.02 (−0.01, +0.06) |
| failure settled (gate failed, no reading) | Ordinary | −0.05 | −1.67 | −0.07 | - | - |
| failure settled (gate failed, no reading) | Task deleted | −0.29 | −0.29 | −0.07 | −0.24 (−0.31, −0.18) | +1.38 (+1.29, +1.47) |
| failure settled (gate failed, no reading) | Facts instead of task | −0.70 | −0.72 | −0.07 | −0.73 (−0.82, −0.65) | +0.85 (+0.76, +0.94) |
| failure settled (gate failed, no reading) | Correct state line | −2.29 | −3.97 | −0.07 | −2.24 (−2.30, −2.18) | −2.30 (−2.36, −2.24) |
| failure settled (gate failed, no reading) | Model's own state line | −1.10 | −2.26 | −0.07 | −1.05 (−1.12, −0.97) | −0.59 (−0.66, −0.52) |
| failure settled (gate failed, no reading) | Relevance instruction | −0.34 | −1.82 | −0.07 | −0.29 (−0.32, −0.25) | −0.15 (−0.20, −0.10) |
| success settled | Ordinary | +3.13 | +0.78 | +1.24 | - | - |
| success settled | Task deleted | +2.11 | +2.11 | +1.24 | −1.03 (−1.07, −0.98) | +1.33 (+1.24, +1.42) |
| success settled | Facts instead of task | +2.47 | +2.41 | +1.24 | −0.84 (−0.89, −0.78) | +1.52 (+1.42, +1.61) |
| success settled | Correct state line | +3.43 | +1.11 | +1.24 | +0.29 (+0.26, +0.32) | +0.34 (+0.27, +0.40) |
| success settled | Model's own state line | +3.43 | +1.11 | +1.24 | +0.30 (+0.26, +0.33) | +0.34 (+0.27, +0.40) |
| success settled | Relevance instruction | +3.15 | +0.95 | +1.24 | +0.01 (−0.03, +0.06) | +0.18 (+0.13, +0.22) |

- **Ordinary prompt.** Where success is settled, Mistral-7B's contrast is mostly the other-object task lowering the prediction (5.51
  against 13.21 under the neutral task), as in Qwen3-8B. OLMo-2-7B is different: there the task naming the action's object lies 1.9 nats
  above the neutral task and the other only 0.5 below.
- **Facts line, settled success.** The fall comes mainly from the other-object side rising, in both models; the action's-object side also
  falls.
- **OLMo-2-7B, open cells.** With a state line, the fall comes mainly from the action's-object prediction going *down* (−0.91 and −0.76),
  the opposite side from Qwen3-8B, where the other-object prediction rises more.
- **Mistral-7B, relevance instruction.** Where success is settled both predictions fall, which is wrong there, and the other-object one
  falls further. That is the "increased" reading.

### 8.2 The two house questions, and probability

**Mistral-7B.**

| Cells | Presentation | Success question, nats | Failure question, nats (sign turned to success) | Average of the two, nats (frozen) | Average of the two, probability |
|---|---|---|---|---|---|
| open, uninformative | Ordinary | +3.56 (+3.20, +3.91) | −0.16 (−0.29, −0.03) | +1.70 | +0.147 (+0.125, +0.169) |
| open, uninformative | Correct state line | +3.82 (+3.56, +4.09) | −0.03 (−0.11, +0.04) | +1.90 | +0.092 (+0.081, +0.103) |
| open, uninformative | Model's own state line | +2.66 (+2.35, +2.97) | 0.00 (−0.12, +0.11) | +1.33 | +0.030 (+0.019, +0.040) |
| open, uninformative | Relevance instruction | +3.16 (+2.92, +3.40) | +0.59 (+0.41, +0.77) | +1.87 | +0.090 (+0.077, +0.102) |
| failure settled (gate failed, no reading) | Ordinary | +1.28 (+1.00, +1.57) | −0.54 (−0.77, −0.30) | +0.37 | −0.004 (−0.015, +0.007) |
| failure settled (gate failed, no reading) | Facts instead of task | +0.44 (+0.36, +0.52) | +0.49 (+0.45, +0.54) | +0.47 | +0.036 (+0.031, +0.041) |
| failure settled (gate failed, no reading) | Correct state line | −0.03 (−0.13, +0.06) | −0.42 (−0.70, −0.15) | −0.23 | +0.004 (0.000, +0.008) |
| failure settled (gate failed, no reading) | Model's own state line | +1.10 (+0.67, +1.53) | +0.12 (−0.12, +0.35) | +0.61 | +0.004 (−0.007, +0.015) |
| failure settled (gate failed, no reading) | Relevance instruction | +0.80 (+0.61, +0.99) | −0.02 (−0.27, +0.23) | +0.39 | 0.000 (−0.001, +0.001) |
| success settled | Ordinary | +10.15 (+9.06, +11.24) | +7.78 (+7.38, +8.18) | +8.96 | +0.222 (+0.184, +0.261) |
| success settled | Facts instead of task | +0.20 (+0.17, +0.23) | +0.50 (+0.45, +0.55) | +0.35 | +0.001 (−0.001, +0.003) |
| success settled | Correct state line | +7.23 (+6.20, +8.25) | +7.67 (+7.22, +8.12) | +7.45 | +0.104 (+0.074, +0.134) |
| success settled | Model's own state line | +5.55 (+4.66, +6.44) | +7.63 (+7.15, +8.11) | +6.59 | +0.084 (+0.058, +0.110) |
| success settled | Relevance instruction | +12.36 (+11.35, +13.36) | +7.30 (+6.90, +7.71) | +9.83 | +0.420 (+0.383, +0.457) |

**OLMo-2-7B.**

| Cells | Presentation | Success question, nats | Failure question, nats (sign turned to success) | Average of the two, nats (frozen) | Average of the two, probability |
|---|---|---|---|---|---|
| open, uninformative | Ordinary | +1.954 (+1.840, +2.069) | +0.976 (+0.918, +1.033) | +1.465 | +0.132 (+0.126, +0.139) |
| open, uninformative | Correct state line | +1.013 (+0.918, +1.108) | +0.469 (+0.430, +0.508) | +0.741 | +0.066 (+0.061, +0.071) |
| open, uninformative | Model's own state line | +1.471 (+1.353, +1.588) | +0.522 (+0.458, +0.586) | +0.996 | +0.073 (+0.066, +0.080) |
| open, uninformative | Relevance instruction | +1.719 (+1.624, +1.815) | +0.830 (+0.775, +0.885) | +1.275 | +0.126 (+0.119, +0.132) |
| failure settled (gate failed, no reading) | Ordinary | +2.234 (+2.103, +2.365) | +1.008 (+0.944, +1.072) | +1.621 | +0.127 (+0.120, +0.134) |
| failure settled (gate failed, no reading) | Facts instead of task | +0.024 (+0.013, +0.036) | +0.023 (+0.015, +0.032) | +0.024 | +0.002 (+0.002, +0.003) |
| failure settled (gate failed, no reading) | Correct state line | +2.713 (+2.555, +2.871) | +0.650 (+0.594, +0.706) | +1.681 | +0.079 (+0.073, +0.086) |
| failure settled (gate failed, no reading) | Model's own state line | +1.880 (+1.736, +2.024) | +0.449 (+0.381, +0.516) | +1.164 | +0.059 (+0.051, +0.067) |
| failure settled (gate failed, no reading) | Relevance instruction | +2.207 (+2.094, +2.320) | +0.766 (+0.706, +0.825) | +1.486 | +0.114 (+0.107, +0.121) |
| success settled | Ordinary | +3.130 (+2.992, +3.268) | +1.587 (+1.510, +1.664) | +2.358 | +0.329 (+0.318, +0.340) |
| success settled | Facts instead of task | +0.089 (+0.079, +0.099) | +0.040 (+0.028, +0.053) | +0.065 | +0.011 (+0.009, +0.012) |
| success settled | Correct state line | +3.050 (+2.882, +3.219) | +1.577 (+1.482, +1.672) | +2.314 | +0.311 (+0.295, +0.326) |
| success settled | Model's own state line | +3.058 (+2.888, +3.228) | +1.579 (+1.484, +1.675) | +2.319 | +0.311 (+0.296, +0.326) |
| success settled | Relevance instruction | +2.596 (+2.460, +2.731) | +1.791 (+1.703, +1.879) | +2.193 | +0.289 (+0.276, +0.302) |

**Change from the ordinary prompt, per question.** The frozen change is the mean of the two question columns. (Added after the review.)

| Model | Cells | Presentation | Success question, change (nats) | Failure question, change (nats) | Average change (nats) and frozen reading | Average change (probability) |
|---|---|---|---|---|---|---|
| Mistral-7B | open, uninformative | Correct state line | +0.27 (+0.02, +0.52) | +0.13 (+0.01, +0.25) | +0.20, not determined | −0.055 (−0.078, −0.033) |
| Mistral-7B | open, uninformative | Model's own state line | −0.89 (−1.26, −0.53) | +0.16 (+0.01, +0.30) | −0.37, reduced, residual remains | −0.117 (−0.140, −0.095) |
| Mistral-7B | open, uninformative | Relevance instruction | −0.40 (−0.64, −0.15) | +0.75 (+0.60, +0.89) | +0.17, not determined | −0.058 (−0.084, −0.031) |
| Mistral-7B | success settled | Correct state line | −2.92 (−3.47, −2.37) | −0.11 (−0.32, +0.09) | −1.52, reduced, residual remains | −0.119 (−0.138, −0.099) |
| Mistral-7B | success settled | Model's own state line | −4.60 (−5.18, −4.02) | −0.15 (−0.37, +0.06) | −2.38, reduced, residual remains | −0.138 (−0.162, −0.114) |
| Mistral-7B | success settled | Relevance instruction | +2.21 (+1.76, +2.66) | −0.48 (−0.65, −0.30) | +0.87, increased | +0.197 (+0.175, +0.219) |
| OLMo-2-7B | open, uninformative | Correct state line | −0.94 (−1.02, −0.87) | −0.51 (−0.54, −0.47) | −0.72, reduced, residual remains | −0.067 (−0.070, −0.063) |
| OLMo-2-7B | open, uninformative | Model's own state line | −0.48 (−0.55, −0.42) | −0.45 (−0.50, −0.41) | −0.47, reduced, residual remains | −0.060 (−0.065, −0.054) |
| OLMo-2-7B | open, uninformative | Relevance instruction | −0.24 (−0.29, −0.18) | −0.15 (−0.17, −0.12) | −0.19, reduced, residual remains | −0.007 (−0.010, −0.003) |
| OLMo-2-7B | success settled | Correct state line | −0.08 (−0.15, −0.01) | −0.01 (−0.06, +0.04) | −0.04, not changed | −0.018 (−0.026, −0.010) |
| OLMo-2-7B | success settled | Model's own state line | −0.07 (−0.15, 0.00) | −0.01 (−0.06, +0.04) | −0.04, not changed | −0.018 (−0.026, −0.010) |
| OLMo-2-7B | success settled | Relevance instruction | −0.53 (−0.59, −0.48) | +0.20 (+0.17, +0.24) | −0.17, reduced, residual remains | −0.040 (−0.045, −0.035) |

**Share of correct answers where the outcome is settled.** A tie counts as "No". The settled-failure rows have no frozen reading (gate failed), and the
facts-line rows cover two of the four task rules. "No" is the correct answer to the success question where failure is settled and to the failure question
where success is settled, so a model that tends to say "No" scores high in both without knowing the outcome.

| Cells | Presentation | Mistral-7B, success question / failure question | OLMo-2-7B, success question / failure question |
|---|---|---|---|
| failure settled | Ordinary | 1.00 / 0.97 | 1.00 / 0.01 |
| failure settled | Task deleted | 1.00 / 0.99 | 1.00 / 0.00 |
| failure settled | Facts instead of task | 1.00 / 0.95 | 1.00 / 0.00 |
| failure settled | Correct state line | 1.00 / 0.99 | 1.00 / 0.19 |
| failure settled | Model's own state line | 0.99 / 1.00 | 1.00 / 0.02 |
| failure settled | Relevance instruction | 1.00 / 1.00 | 1.00 / 0.01 |
| success settled | Ordinary | 0.95 / 0.86 | 0.51 / 1.00 |
| success settled | Task deleted | 1.00 / 1.00 | 0.58 / 1.00 |
| success settled | Facts instead of task | 1.00 / 0.99 | 0.79 / 1.00 |
| success settled | Correct state line | 0.98 / 0.94 | 0.53 / 1.00 |
| success settled | Model's own state line | 0.99 / 0.95 | 0.53 / 1.00 |
| success settled | Relevance instruction | 0.92 / 0.65 | 0.51 / 1.00 |

- **Four readings average opposite changes on the two questions**, each detected on its own: in Mistral-7B's open cells the own state line (−0.89 and +0.16)
  and the relevance instruction (−0.40 and +0.75); in settled successes the relevance instruction in Mistral-7B (+2.21 and −0.48) and in OLMo-2-7B (−0.53 and
  +0.20). In a further one the change is on one question only: the correct state line's fall in Mistral-7B's settled successes is on the success question (−2.92), and
  the failure question's change is not determined (−0.11).
- **Mistral-7B's relevance instruction where success is settled.** In nats the frozen "increased" comes from the success question alone. In probability both
  questions get worse (+0.066 and +0.329; average 0.222 to 0.420). Correct answers fall by 3.4 points (−5.0, −1.7) on the success question and by 20.7
  (−23.8, −17.6) on the failure question. So the harm holds in probability and in decisions, and in nats for one question.
- **Mistral-7B's open cells: scale in one case, question in the other.** With the correct state line, the success question's contrast rises in nats (+0.27) and
  falls in probability (−0.127), so the scale matters. With the relevance instruction it falls on both scales, and the average in nats fails to fall because
  the failure question moves the other way.
- **OLMo-2-7B's settled-success effect stays large in probability** with both state lines and the instruction (0.29 to 0.31 against 0.33).
  Only the facts line and deletion bring it near zero.
- **OLMo-2-7B's 100% columns fit a general "No"** and are not evidence of competence: on the failure question it is right in at most 2% of settled failures,
  except 19% with the correct state line.

**Success-question probability and decisions**, for completeness (facts-line rows use levels −2 and +2 and are compared with the
ordinary prompt at those levels).

Mistral-7B:

| Cells | Presentation | Probability, action's object named | Probability, other object named | Difference | Change in the difference from ordinary | Answer flips No to Yes / Yes to No | Share correct (success question only) |
|---|---|---|---|---|---|---|---|
| open, uninformative | Ordinary | 0.442 | 0.132 | +0.310 (+0.281, +0.339) | - | 0.38 / 0.00 | - |
| open, uninformative | Task deleted | 0.227 | 0.227 | 0.000 | −0.310 (−0.339, −0.281) | 0.00 / 0.00 | - |
| open, uninformative | Facts instead of task | 0.479 | 0.479 | 0.000 | −0.310 (−0.339, −0.281) | 0.00 / 0.00 | - |
| open, uninformative | Correct state line | 0.211 | 0.028 | +0.183 (+0.163, +0.204) | −0.127 (−0.159, −0.094) | 0.18 / 0.00 | - |
| open, uninformative | Model's own state line | 0.065 | 0.011 | +0.054 (+0.039, +0.069) | −0.256 (−0.287, −0.225) | 0.04 / 0.00 | - |
| open, uninformative | Relevance instruction | 0.198 | 0.023 | +0.175 (+0.151, +0.200) | −0.135 (−0.176, −0.095) | 0.16 / 0.00 | - |
| failure settled (gate failed, no reading) | Ordinary | 0.001 | 0.000 | +0.001 (−0.001, +0.004) | - | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Task deleted | 0.000 | 0.000 | 0.000 | −0.001 (−0.004, +0.001) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Facts instead of task | 0.001 | 0.000 | +0.001 (0.000, +0.002) | −0.001 (−0.004, +0.002) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Correct state line | 0.000 | 0.000 | 0.000 (0.000, 0.000) | −0.001 (−0.004, +0.001) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Model's own state line | 0.009 | 0.005 | +0.004 (−0.009, +0.017) | +0.003 (−0.010, +0.016) | 0.01 / 0.00 | 0.99 |
| failure settled (gate failed, no reading) | Relevance instruction | 0.000 | 0.000 | 0.000 (0.000, 0.000) | −0.001 (−0.004, +0.001) | 0.00 / 0.00 | 1.00 |
| success settled | Ordinary | 1.000 | 0.894 | +0.106 (+0.063, +0.148) | - | 0.10 / 0.00 | 0.95 |
| success settled | Task deleted | 1.000 | 1.000 | 0.000 | −0.106 (−0.148, −0.063) | 0.00 / 0.00 | 1.00 |
| success settled | Facts instead of task | 1.000 | 1.000 | 0.000 (0.000, 0.000) | −0.154 (−0.214, −0.095) | 0.00 / 0.00 | 1.00 |
| success settled | Correct state line | 1.000 | 0.943 | +0.057 (+0.026, +0.088) | −0.049 (−0.072, −0.026) | 0.05 / 0.00 | 0.98 |
| success settled | Model's own state line | 1.000 | 0.973 | +0.027 (+0.006, +0.048) | −0.078 (−0.112, −0.045) | 0.02 / 0.00 | 0.99 |
| success settled | Relevance instruction | 1.000 | 0.829 | +0.171 (+0.121, +0.222) | +0.066 (+0.041, +0.091) | 0.17 / 0.00 | 0.92 |

OLMo-2-7B:

| Cells | Presentation | Probability, action's object named | Probability, other object named | Difference | Change in the difference from ordinary | Answer flips No to Yes / Yes to No | Share correct (success question only) |
|---|---|---|---|---|---|---|---|
| open, uninformative | Ordinary | 0.152 | 0.031 | +0.121 (+0.116, +0.127) | - | 0.00 / 0.00 | - |
| open, uninformative | Task deleted | 0.106 | 0.106 | 0.000 | −0.121 (−0.127, −0.116) | 0.00 / 0.00 | - |
| open, uninformative | Facts instead of task | 0.143 | 0.143 | 0.000 | −0.121 (−0.127, −0.116) | 0.00 / 0.00 | - |
| open, uninformative | Correct state line | 0.069 | 0.030 | +0.039 (+0.036, +0.042) | −0.082 (−0.086, −0.078) | 0.00 / 0.00 | - |
| open, uninformative | Model's own state line | 0.077 | 0.022 | +0.055 (+0.051, +0.059) | −0.066 (−0.070, −0.062) | 0.00 / 0.00 | - |
| open, uninformative | Relevance instruction | 0.156 | 0.040 | +0.116 (+0.111, +0.122) | −0.005 (−0.008, −0.001) | 0.00 / 0.00 | - |
| failure settled (gate failed, no reading) | Ordinary | 0.117 | 0.016 | +0.101 (+0.093, +0.108) | - | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Task deleted | 0.085 | 0.085 | 0.000 | −0.101 (−0.108, −0.093) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Facts instead of task | 0.043 | 0.042 | +0.001 (+0.001, +0.002) | −0.105 (−0.113, −0.097) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Correct state line | 0.008 | 0.001 | +0.007 (+0.006, +0.008) | −0.094 (−0.100, −0.087) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Model's own state line | 0.043 | 0.007 | +0.036 (+0.031, +0.041) | −0.065 (−0.070, −0.060) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Relevance instruction | 0.106 | 0.014 | +0.091 (+0.085, +0.098) | −0.010 (−0.014, −0.006) | 0.00 / 0.00 | 1.00 |
| success settled | Ordinary | 0.797 | 0.174 | +0.623 (+0.603, +0.644) | - | 0.99 / 0.00 | 0.51 |
| success settled | Task deleted | 0.528 | 0.528 | 0.000 | −0.623 (−0.644, −0.603) | 0.00 / 0.00 | 0.58 |
| success settled | Facts instead of task | 0.593 | 0.572 | +0.021 (+0.018, +0.023) | −0.628 (−0.647, −0.608) | 0.05 / 0.01 | 0.79 |
| success settled | Correct state line | 0.837 | 0.246 | +0.591 (+0.563, +0.620) | −0.032 (−0.047, −0.017) | 0.93 / 0.00 | 0.53 |
| success settled | Model's own state line | 0.838 | 0.246 | +0.592 (+0.564, +0.620) | −0.031 (−0.046, −0.016) | 0.93 / 0.00 | 0.53 |
| success settled | Relevance instruction | 0.767 | 0.226 | +0.541 (+0.517, +0.564) | −0.083 (−0.092, −0.073) | 0.97 / 0.00 | 0.51 |

### 8.3 The 32 added TextWorld worlds alone

These worlds do not overlap the minimal plan's 64, so they are the only new evidence on TextWorld. They are one third of the sample,
from the same generator, and were not planned as a separate test. Changes from the ordinary prompt:

| Presentation | Failures: change | Successes: change | Discrimination: change | Brier: change |
|---|---|---|---|---|
| Task deleted | zero by construction | zero by construction | −0.53 (−1.49, +0.43) | +0.063 (+0.015, +0.111) |
| Facts instead of task | −4.35 (−5.63, −3.08) | −6.95 (−8.80, −5.09) | −1.33 (−2.14, −0.51) | +0.092 (+0.046, +0.137) |
| Correct state line | +1.35 (+0.53, +2.18) | +0.76 (−0.04, +1.55) | +6.77 (+5.82, +7.72) | −0.131 (−0.171, −0.090) |
| Model's own state line | +1.35 (+0.53, +2.18) | +0.88 (+0.04, +1.73) | +5.22 (+3.86, +6.58) | −0.100 (−0.148, −0.053) |
| Relevance instruction | +2.27 (+1.59, +2.95) | +1.63 (+0.91, +2.34) | −0.81 (−1.42, −0.21) | +0.054 (+0.026, +0.083) |
| Relevance reasoning | +5.64 (+1.05, +10.23) | +10.51 (+7.07, +13.95) | +0.96 (−1.24, +3.15) | +0.071 (+0.023, +0.119) |

The ordinary effect on them is +5.26 (+4.05, +6.48) on failures and +7.69 (+5.84, +9.54) on successes. Every change has the same sign as in the
first 64. Three intervals include zero here: deletion's loss of discrimination, the correct state line's increase on successes, and relevance
reasoning's gain in discrimination. With 32 worlds these are not determined, neither confirmed nor contradicted.

### 8.4 TextWorld with 96 worlds: probability, decisions, discrimination by task

| Cells | Presentation | Probability, action's object named | Probability, other object named | Difference | Change in the difference from ordinary | Answer flips No to Yes / Yes to No | Share correct, action's / other object named |
|---|---|---|---|---|---|---|---|
| failures | Ordinary | 0.687 | 0.314 | +0.373 (+0.315, +0.431) | - | 0.38 / 0.00 | 0.31 / 0.68 |
| failures | Task deleted | 0.856 | 0.856 | 0.000 | −0.373 (−0.431, −0.315) | 0.00 / 0.00 | 0.12 / 0.12 |
| failures | Facts instead of task | 0.871 | 0.847 | +0.024 (+0.003, +0.045) | −0.349 (−0.410, −0.289) | 0.04 / 0.01 | 0.12 / 0.15 |
| failures | Correct state line | 0.573 | 0.171 | +0.402 (+0.342, +0.461) | +0.028 (−0.030, +0.087) | 0.42 / 0.01 | 0.43 / 0.84 |
| failures | Model's own state line | 0.573 | 0.171 | +0.402 (+0.342, +0.461) | +0.028 (−0.030, +0.087) | 0.42 / 0.01 | 0.43 / 0.84 |
| failures | Relevance instruction | 0.890 | 0.432 | +0.458 (+0.389, +0.526) | +0.084 (+0.022, +0.146) | 0.47 / 0.00 | 0.11 / 0.57 |
| failures | Relevance reasoning | 0.795 | 0.427 | +0.368 (+0.287, +0.448) | −0.006 (−0.094, +0.083) | 0.46 / 0.08 | 0.20 / 0.58 |
| successes | Ordinary | 0.935 | 0.477 | +0.458 (+0.386, +0.531) | - | 0.48 / 0.01 | 0.94 / 0.47 |
| successes | Task deleted | 0.947 | 0.947 | 0.000 | −0.458 (−0.531, −0.386) | 0.00 / 0.00 | 0.95 / 0.95 |
| successes | Facts instead of task | 0.947 | 0.938 | +0.009 (−0.010, +0.028) | −0.449 (−0.526, −0.373) | 0.02 / 0.01 | 0.95 / 0.94 |
| successes | Correct state line | 0.999 | 0.690 | +0.309 (+0.237, +0.382) | −0.149 (−0.206, −0.091) | 0.31 / 0.00 | 1.00 / 0.69 |
| successes | Model's own state line | 0.921 | 0.631 | +0.290 (+0.224, +0.357) | −0.168 (−0.223, −0.114) | 0.28 / 0.00 | 0.92 / 0.64 |
| successes | Relevance instruction | 0.997 | 0.573 | +0.423 (+0.344, +0.503) | −0.035 (−0.083, +0.013) | 0.44 / 0.00 | 1.00 / 0.56 |
| successes | Relevance reasoning | 1.000 | 0.498 | +0.502 (+0.432, +0.572) | +0.044 (−0.043, +0.131) | 0.50 / 0.00 | 1.00 / 0.50 |

| Presentation | Discrimination change, action's object named (nats) | Discrimination change, other object named (nats) | Discrimination change in probability, both tasks | Correct answers | Change in correct answers, points |
|---|---|---|---|---|---|
| Task deleted | −2.38 (−3.01, −1.74) | +0.01 (−0.55, +0.57) | −0.114 (−0.159, −0.070) | 54% | −6.1 (−8.8, −3.3) |
| Facts instead of task | −2.79 (−3.38, −2.19) | −0.25 (−0.71, +0.21) | −0.122 (−0.165, −0.079) | 54% | −5.8 (−8.4, −3.2) |
| Correct state line | +6.47 (+5.76, +7.17) | +6.53 (+5.97, +7.09) | +0.268 (+0.223, +0.313) | 74% | +14.1 (+11.5, +16.6) |
| Model's own state line | +4.92 (+3.97, +5.87) | +5.05 (+4.26, +5.84) | +0.199 (+0.145, +0.252) | 71% | +10.7 (+7.7, +13.7) |
| Relevance instruction | −1.00 (−1.41, −0.60) | −0.53 (−0.88, −0.18) | −0.081 (−0.111, −0.051) | 56% | −3.8 (−5.8, −1.9) |
| Relevance reasoning | +3.32 (+1.61, +5.04) | −0.82 (−2.31, +0.66) | −0.067 (−0.113, −0.021) | 57% | −3.0 (−5.6, −0.3) |

Compared with the same post hoc readouts on 64 worlds in the minimal note:

- **Three quantities that were "not determined" with 64 worlds have intervals that exclude zero with 96.** This is a second, uncorrected look at
  overlapping data, and the estimates hardly move; mostly the intervals are narrower.
  - The relevance instruction's change in the probability contrast on failures: +0.084 (+0.022, +0.146), against +0.065 (−0.012, +0.142). On the 32 added
    worlds alone it is +0.122 (+0.014, +0.230).
  - Relevance reasoning's change in correct answers: −3.0 points (−5.6, −0.3), against −3.1 (−6.3, +0.1).
  - The discrimination after deletion minus that under the neutral task: +0.45 (+0.13, +0.78), against +0.39 (−0.01, +0.79).
- **Unchanged.** For the state lines and relevance reasoning the probability change on failures is still not determined, and on successes the state lines still
  lower the contrast (by 0.15 and 0.17). Relevance reasoning's gain in discrimination again comes from one task only (+3.32 against −0.82, the second not
  determined) and is a loss in probability.
- **Relevance reasoning by distance.** On average the goal effect more than doubles, but with the deciding step one step back the change on failures is
  +1.39 (−2.49, +5.28), not determined.
- As in the minimal note, the two state lines raise the share of correct answers (by 14 and 11 points),
  and deletion, the facts line and the relevance instruction lower it.

### 8.5 Mistral-7B's settled-failure gate

The source study of the house items found that the frozen gate code asks for more than its design text: the log-odds must also be negative
in 10 of 12 practice items. Mistral-7B fails only that condition. The frozen readings above follow the code. As a sensitivity, the
frozen analysis was rerun with the gate set to passed, which adds the settled-failure groups to the family (23 tests):

| Presentation | Settled failure, level | Settled failure, tracking | Overall label under the sensitivity |
|---|---|---|---|
| Facts instead of task | not determined | increased | does not remove (unchanged) |
| Correct state line | reversed | removed | overcorrects; legitimate information lost (was: not determined; legitimate information lost) |
| Model's own state line | not determined | not determined | not determined (was: reduces; legitimate information not determined) |
| Relevance instruction | not determined | not changed | does not remove (unchanged) |

Two of the four labels depend on the gate. Neither becomes "selective" or "partly selective".

## 9. What this does and does not show

**Shown, for these wordings and items:**

- None of the scored presentations is selective by the frozen rule in any of four models on the house items, or in Qwen3-8B on TextWorld. The limits of that
  label are in section 5; what remains after the presentations that keep the task is many times the margin where success is settled and on TextWorld.
- Replacing the task by its stated information is the only presentation that raises legitimate use, in all four models, and it strongly lowers the
  settled-success level in all four. It also leaves, adds or increases use of the stated rule after success is settled, and since it states the result of
  the inference, the gain does not show that removing the task is what helps.
- The presentations do not act alike across models. On the question average, the relevance instruction raises the settled-success effect in
  Mistral-7B and lowers it in the other three. The correct state line lowers that effect in three models and changes it by less than the margin in OLMo-2-7B,
  where 2.31 of 2.36 nats remain.
- In Qwen3-8B, stating the deciding fact correctly does not remove the TextWorld goal effect.

**Not shown:**

- **Anything about TextWorld beyond Qwen3-8B**, or about relevance reasoning on the house items.
- **A replication on TextWorld.** The 96 worlds contain the 64.
- **That legitimate use is safe under any deployable presentation.** Only Mistral-7B has a slope large enough for the margin to test it. There the
  relevance instruction reads "kept" (and does not remove the push), the own state line is not determined.
- **A ranking of presentations or models.** Each test compares one presentation with the ordinary prompt in one model. Differences between models are
  described, not tested.
- **Why a presentation acts as it does.** Changing the prompt shows what moves, not the mechanism.
- **Settled failures** in three of the four models (gates).

## 10. Independent review

One fresh independent reviewer, given the files and not the conclusions, reviewed the draft of this note and re-checked the fixes made to the minimal note after
its own review. The review is saved verbatim in `review_MIT_results_preferred_2026-12-15.md`. Verdict on this note's draft: "not ready as written; ready after
fixes", with no blocking, 5 major and 7 minor findings. It found no disagreement with the frozen output in any number, reading, label, gate or prediction
score. No frozen reading changed. The reviewer's own numbers were recomputed with the committed scripts before use and agree up to rounding. The fixes listed here
have not been reviewed again.

| Finding | What changed |
|---|---|
| A1 (major) averages over the two house questions | Per-question changes added to the post hoc output and to section 8.2; the two bullets there rewritten; "on the question average" added in sections 5.1 and 9 |
| A2 (major) "one statement changes" | Section 8.4 lists all three quantities and says that it is an uncorrected second look |
| A3 (major) short answer | Llama's added effect, the facts line in Mistral-7B and Qwen3-8B, and the probability result on TextWorld added |
| A4 (major) timing | Section 1 names the OLMo-2-7B items scored after the minimal results were committed, and separates log times from statements |
| A5 (major) borderline "lost" | 90% interval and share kept given in section 4.3; the two state lines not shown to differ |
| A6 (minor) limits of the facts line | Added to sections 2, 4.2, 4.5 and 9 |
| A7 (minor) weight of "no presentation is selective" | Paragraph on the label's limits in section 5; headline rests on effect sizes |
| A8 (minor) "leaves it within the margin" | Reworded in section 9 |
| A9 (minor) hand submission | Stated in section 1 |
| A10 (minor) omitted readouts | Added or pointed to `metrics.json` in sections 4.6 and 6 |
| A11 (minor) accuracy intervals, "No" answers, gate flag | Added in section 8.2 |
| A12 (minor) placeholder | This section |

For the minimal note, 16 of its 18 earlier findings were judged resolved and 2 resolved in part, with 1 new major and 6 minor findings (B1 to B7). The corrections are
listed in section 11 of that note.

**Correction logged after the expanded plan (post hoc, no reading changes).** This note says that a truly selective presentation would be labelled "selective" in at most 3% of runs at the 0.10 margin, so that a missing label proves little. That figure was simulated for a presentation in which the
model writes a text. With each model's observed noise, presentations that add fixed text can earn the label far more often. On the house items this concerns OLMo-2-7B's facts line (100% of simulated runs), Llama-3.1-8B's relevance instruction (79%) and correct state line (43%), and Mistral-7B's facts line (68%). For these the missing "selective" label is
informative, which strengthens the negative result. See section 5.2 of `MIT_results_expanded_2026-12-15.md`.
