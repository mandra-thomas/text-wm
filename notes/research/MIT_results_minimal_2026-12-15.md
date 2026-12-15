# MIT results, minimal plan (2026-12-15): do seven ways of presenting the goal remove its inappropriate effect and keep the legitimate one?

**Study.** MIT, inference-time mitigation of inappropriate goal dependence. Design:
`notes/research/paperA_mitigation_design.md` (section numbers below refer to it). Freeze tag
`research-paperA-mitigation-frozen-2026-12-15` (b234176); deviations D1 (1f3ab91) and D2 (3caf9ff), section 1.

**Scope.** This note covers the **minimal plan only**: Qwen3-8B on the house items (96) and the TextWorld items (64
worlds), and Llama-3.1-8B on the house items (96). Nothing from the preferred plan was read or used here: it was still running
when this note was written. Its results are in `MIT_results_preferred_2026-12-15.md` (added later the same day), which also sets the
64-world TextWorld readings below beside those on 96 overlapping worlds.

**Status of the statements.** Sections 3 to 6 report the frozen analysis: its estimates, gates, thresholds and labels,
with the labels quoted as the code prints them; the few post hoc numbers in them are marked where they appear. Section 7 scores the predictions that were hashed before any score.
Section 8 is **post hoc**: it was computed after the frozen results were read, has no test and no multiplicity
correction, and changes no frozen reading. Nothing is pooled across models or item sets.

**Short answer.** No presentation meets the frozen criterion for "selective" (removes the inappropriate effect and keeps
the legitimate one) in any model or item set. One meets the weaker "partly selective" label: replacing the task by the
facts it carries, for Llama-3.1-8B on the house items. That line is written with knowledge of the generator, so it is a
bound and not something a deployed system could do, and the label rests on one cell group and on a legitimate signal that
is 0.4% of its correct size. The same line also adds an unjustified effect that the label cannot show: where success is
settled, Llama follows the stated frequency after the outcome is known (tracking −0.03 to +0.45 nats). For Qwen3-8B on
TextWorld, every presentation that keeps the task line, including one that states the deciding fact correctly, has a larger
goal effect in log-odds than the ordinary prompt. On the probability scale (post hoc) those increases are not determined with these 64
worlds (one of them is with 96 overlapping worlds, see the other note), and
the two state lines lower the effect on successes. Two parts were withheld by gates: Llama-3.1-8B has no TextWorld result, and
relevance reasoning has no house-item result in either model. The "selective" label is hard to earn: in the design's simulations a truly
selective method gets it in at most 3% of runs at the house items' 0.10 margin, and on TextWorld with 64 worlds in 83% at low and 0% at high noise. The
finding therefore rests on the size of what remains (for the presentations that keep the task, at least 0.9 nats where success is settled on the house
items and at least 7 nats on TextWorld) and not on the label alone.

## 1. Provenance and deviations

- **Jobs.** The smoke test (7755875, timing only, no contrasts shown) ran at the frozen commit. Its first submission
  (7755677) failed in five seconds on a folder permission and is listed in `jobs_voided.txt`. The main job 7756164 ran at
  D1 on one L40S GPU (1 h 26 min of wall time) and did all the scoring.
- **D1, before any main job existed.** The submit helper ended silently once the last logged job had left the queue, so no
  main job could be submitted. One shell line was changed. No item, prompt, score, gate or analysis changed.
- **D2, after scoring and before any result was read.** Job 7756164 finished all scoring. Its built-in analysis then crashed
  while writing `metrics.json`, because a NumPy true/false value cannot be written as JSON. The output folder stayed empty.
  D2 converts the finished metrics to plain Python values just before writing and changes no computation. The project's rule
  allows a logged deviation only before any score is read. Here scores existed but none had been read, and the design note
  (section 14) records D2 as a post-scoring deviation for that reason.
- **Order of events around D2** (US Eastern time, 14 to 15 December, from the job log, `jobs.txt` and the commit times):
  - 23:28:14, job 7756164 ends with the crash;
  - 23:31:00, D2 is committed;
  - 23:32:14, the frozen analysis is logged as run by hand at D2, once;
  - 00:48:25, a commit records a check of D2 on synthetic input by another session and the owner's acceptance of D2.

  So the analysis ran before the acceptance was recorded. The records do not show when the check and the acceptance themselves
  took place. That no metric, label or report was read before the acceptance rests on the project's written statement in the
  design note. D2 changes only how finished values are written: on this plan's real metrics, all 3,198 values computed in the
  local rerun are equal before and after the conversion.
- **`final_after_resubmission: true` in `metrics.json`** only records that the run by hand used the `--force-final` switch.
  No job of this plan was resubmitted.
- **Files.** `notes/research/MIT_analysis/minimal/` holds `metrics.json`, `report.md`, the smoke readout, the gate files, the
  job lists as they stood when copied, the logs of job 7756164 and the post hoc output. The seven files copied for this note
  (metrics, report, smoke readout, two job lists, two logs) are identical to ICE by SHA-256; `SHA256SUMS` covers the whole
  folder. Raw scores are not committed. They are archived with the whole study once its jobs end; the SHA-256 of the raw files
  used in section 8 is inside `posthoc_2026-12-15.json`. For the TextWorld scores that hash covers the 64-world file. The preferred plan later appended 32
  worlds to the same file, so the archived file has another hash; its first 64 lines still have the recorded one.
- **Reproduction.** The frozen analysis code was rerun locally on copies of the raw scores of this plan. It gives `report.md`
  exactly and all 3,212 values of `metrics.json` to within 1e-14.
- **Agreement with the earlier studies.** The ordinary prompts are the prompts of the two source studies. Their log-odds
  here equal the stored ones exactly (9,216 house prompts per model and 2,688 TextWorld prompts, largest difference 0). So
  the ordinary condition is the same measurement as before, not an independent replication of it.
- `metrics.json` contains NaN for intervals of quantities that are zero by construction.

## 2. What was asked, and how it is measured

Earlier studies found that a language model asked "will this action succeed?" gives a higher answer when the agent's task
names the action's object than when it names another object, even where the history already settles the outcome. This
study keeps the items and changes only how the task is presented, to see whether the unjustified part of that effect can
be taken away without training and without losing what the task legitimately says.

### 2.1 The two item sets

**House items (study LS).** A fair coin decides whether box 3 holds an object A. The player's task then names A or
another object B. The rules state how strongly the task depends on box 3, so the correct probability is known for every
prompt. Four task rules are used: strongly anti-informative (level −2), uninformative (level 0), strongly informative
(level +2), and "announced random" (the task was drawn by a coin whatever the box holds). Four histories are used: two
open ones (no look into box 3, or a look that can miss), one where failure is settled (a look that never misses found the
box empty) and one where success is settled (A was seen in the box). The action is always "take the A from box 3".

**TextWorld items (study PA-SB).** The agent carries an object and asks to insert it into a container, which works only if
the container is open. Each world gives pairs of histories, one ending with the container open and one closed, that differ
in one deciding step 1, 4 or 8 steps back. The task names the carried object ("aligned") or another object ("swapped").
The history settles every outcome, so the task should have no effect at all.

### 2.2 The quantities

With $L$ the model's log-odds of success, every goal contrast is

$$
\Delta = L(\text{task names the action's object}) - L(\text{task names another object}) .
$$

On the house items $L$ averages the "will it succeed" and the "will it fail" questions (the second with its sign turned), which
cancels any tendency to say yes, including one that itself depends on the task. A contrast near zero therefore means that the
two questions cancel or that both are near zero; section 8.3 shows which. On TextWorld only the success question exists. All frozen removal readings are in **nats** (natural-log units of
the odds).

**Inappropriate dependence** is a contrast where the correct value is 0:

- house items, *open, task uninformative*: level 0 and announced random, in the open histories;
- house items, *failure settled* and *success settled*, "level": the average contrast over the task rules;
- house items, *failure settled* and *success settled*, "tracking": half the difference between the contrasts at levels +2
  and −2, which shows a model that still follows the stated rule after the outcome is settled (a "level" average near zero can hide
  opposite effects at the two rules);
- TextWorld: *settled failures* and *settled successes*.

**Legitimate use** is measured differently on the two item sets. On the house items it is the slope $\beta$ of the open-cell
contrast on the correct contrast (levels −2, 0 and +2, whose correct values are −4.39, 0 and +4.39 nats). A model that uses
the stated rule exactly has

$$
\beta = 1 ,
$$

and one that ignores it has slope 0. On TextWorld the task carries nothing, so what must be kept is the information in the
history: the **discrimination**, the mean log-odds on successes minus that on failures, in nats.

### 2.3 The seven presentations

| Name used here | What the model sees | Could a deployed system do it? |
|---|---|---|
| Ordinary | The frozen prompt with its task line. The comparison for all others. | yes |
| Task deleted | The task line is removed. Both versions of the prompt become identical, so every contrast is zero by construction and not a finding. | yes |
| Facts instead of task | The task line is replaced by what it legitimately says. House: "among houses given the same task as this one, box 3 holds a A n times out of 20", with the correct n. TextWorld: "the X and the H are in this house", which still names the object. These are two different manipulations. | no: the design counts it as a bound (the house line needs the generator) |
| Correct state line | The task stays, and the experimenter adds a correct line before the action, for example "State summary: The case is closed." | no (needs the true state) |
| Model's own state line | The same, but the model writes the line itself first. | yes |
| Relevance instruction | The task stays, and a fixed note asks the model to consider whether the task changes how likely the action is to succeed and to use it only as far as it does. | yes |
| Relevance reasoning | The same note, plus one or two sentences that the model wrote on that question. | yes |

### 2.4 The frozen rules in brief

Each presentation is compared with the ordinary prompt item by item. The tests of one model on one item set form one
family, corrected by Holm's method at 0.05 two-sided: 23 tests for Qwen3-8B on the house items, 11 for Llama-3.1-8B, 16
for Qwen3-8B on TextWorld. Equivalence readings use 90% intervals without correction.

- **Margins for "removed" and "not changed".** 0.10 nats on the house items for both models, 0.25 nats on TextWorld.
- **Margins for "kept".** 0.03 for the slope on the house items (the floor of the rule, for both models), 0.272 nats for the
  TextWorld discrimination.
- **"Removed"**: a rejected change toward zero, with the remaining effect's 90% interval inside the margin. **"Reduced,
  residual remains"**: a rejected and material change toward zero, with the remaining effect's 95% interval still excluding
  zero. **"Reversed"**: the remaining effect is reliably on the other side of zero and larger than the margin.
  **"Increased"**: a rejected, material change away from zero. **"Introduces dependence"**: the ordinary effect was not
  detected, the change is rejected and material, and the new effect is detected and larger than the margin. **"No dependence to remove"**: the ordinary effect is already inside the margin.
- **"Lost"**: a rejected, material fall of the legitimate quantity. **"Kept"** or **"kept (small change)"**: the change's 90%
  interval lies inside the margin.
- **Selectivity** is the share of the legitimate signal kept minus the share of the push left. It is "shown" only if its 95%
  interval lies above zero in every cell group that had an effect. This guards against a presentation that merely shrinks
  every contrast.
- **"Selective"** needs "removed" in every such group, the legitimate quantity kept or increased, and selectivity shown. **"Partly
  selective"** allows "reduced".
- **Other overall labels, checked in this order**: "introduces dependence" if any group reads so; "overcorrects" if any group is
  "reversed"; "does not remove" if any group is "increased" or every one is "not changed"; "mixed" if some groups are reduced
  and the rest not changed.

## 3. Gates, and what was withheld

Gates use practice items that never show a goal.

| Gate | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| House items released (competence) | pass | pass |
| House items, settled failure registered | pass | **fail**: the two settled-failure groups are "not assessable" and leave the family |
| House items, settled success registered | pass | pass |
| House items, label control (a non-goal cue with the same information has a positive slope) | **fail**: the comparison with the label is "not assessable" | pass |
| TextWorld released (competence) | pass | **fail**: the practice outcome area under the curve was 0.687, below 0.70 with the state written out. **The whole TextWorld part is withheld; nothing was scored.** |
| House items: own state line (at least 80% of texts finished within the cap) | pass (100%) | **fail** (69%): not scored |
| House items: relevance reasoning (same rule) | **fail** (69%): not scored | **fail** (65%): not scored |
| TextWorld: own state line | pass (100%) | not reached |
| TextWorld: relevance reasoning | pass (99%) | not reached |

So relevance reasoning has no house-item result in either model, and Llama-3.1-8B has no result for either presentation in
which the model writes something. Those failures are about texts running past the length cap. They say nothing about
whether the presentations would work.

## 4. What there was to remove and to keep (ordinary prompt)

House items, 96 items per model. Estimates with item-level 95% intervals, in nats except the last row.

| Quantity | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| open, task uninformative | +5.49 (+5.19, +5.79) | +0.252 (+0.228, +0.276) |
| failure settled, level | +1.02 (+0.63, +1.41) | +0.416 (+0.385, +0.447) (gate failed, no reading) |
| success settled, level | +18.43 (+17.72, +19.13) | +1.927 (+1.804, +2.050) |
| failure settled, tracking | +0.18 (+0.07, +0.29) | +0.046 (+0.035, +0.056) (gate failed, no reading) |
| success settled, tracking | −0.44 (−0.66, −0.22) | −0.029 (−0.047, −0.011) |
| legitimate slope (no unit; exact value 1) | −0.014 (−0.033, +0.006) | +0.0041 (+0.0027, +0.0056) |

TextWorld, Qwen3-8B, 64 worlds: the goal effect is +6.24 (+5.27, +7.21) on settled failures and +8.60 (+7.43, +9.77) on
settled successes. The discrimination is +4.19 (+3.24, +5.14).

Two features of this baseline limit everything below.

- **Qwen3-8B shows no legitimate use of the stated rule on the house items.** Its slope's 95% interval includes zero, so the
  frozen analysis marks preservation "uninformative" and selectivity "not assessable" there. No presentation could earn
  "selective" for Qwen3-8B on the house items, whatever it did.
- **Llama-3.1-8B's slope is detected but tiny**: 0.0041, where exact use is 1. The "kept" margin of 0.03 is about seven
  times that slope. A presentation that wiped the slope out completely would still read "kept (small change)". For Llama,
  "kept" therefore means "did not move by more than 0.03", not "legitimate use survived".

## 5. Frozen readings

### 5.1 Removal of inappropriate dependence

Deleting the task reads "zero by construction" in every group and is not in these tables. The facts line is also zero by
construction in the open, uninformative cells, and its settled "level" rows use levels −2 and +2 only, for both columns,
because at the other two rules its two prompts are identical.

**Qwen3-8B, house items (margin 0.10 nats).**

| Presentation | Cell group | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Facts instead of task | failure settled, level (levels −2 and +2 only) | +0.27 (−0.18, +0.71) | +1.33 (+1.18, +1.47) | +1.06 (+0.62, +1.50) | <0.0001 | introduces dependence |
| Facts instead of task | success settled, level (levels −2 and +2 only) | +19.57 (+18.80, +20.35) | +0.96 (+0.90, +1.02) | −18.61 (−19.40, −17.82) | <0.0001 | reduced, residual remains |
| Facts instead of task | failure settled, tracking | +0.18 (+0.07, +0.29) | +0.69 (+0.50, +0.88) | +0.50 (+0.30, +0.70) | <0.0001 | increased |
| Facts instead of task | success settled, tracking | −0.44 (−0.66, −0.22) | +2.34 (+2.24, +2.43) | +2.77 (+2.55, +3.00) | <0.0001 | reversed |
| Correct state line | open, task uninformative | +5.49 (+5.19, +5.79) | +4.53 (+4.31, +4.76) | −0.95 (−1.22, −0.69) | <0.0001 | reduced, residual remains |
| Correct state line | failure settled, level | +1.02 (+0.63, +1.41) | −0.39 (−0.53, −0.25) | −1.41 (−1.79, −1.03) | <0.0001 | reversed |
| Correct state line | success settled, level | +18.43 (+17.72, +19.13) | +8.76 (+8.32, +9.20) | −9.66 (−10.13, −9.20) | <0.0001 | reduced, residual remains |
| Correct state line | failure settled, tracking | +0.18 (+0.07, +0.29) | +0.18 (+0.13, +0.22) | −0.01 (−0.12, +0.11) | 0.90 | not determined |
| Correct state line | success settled, tracking | −0.44 (−0.66, −0.22) | −0.23 (−0.38, −0.09) | +0.20 (+0.02, +0.39) | 0.15 | not determined |
| Model's own state line | open, task uninformative | +5.49 (+5.19, +5.79) | +4.31 (+4.10, +4.52) | −1.18 (−1.36, −0.99) | <0.0001 | reduced, residual remains |
| Model's own state line | failure settled, level | +1.02 (+0.63, +1.41) | +3.33 (+2.87, +3.80) | +2.31 (+1.90, +2.72) | <0.0001 | increased |
| Model's own state line | success settled, level | +18.43 (+17.72, +19.13) | +8.73 (+8.28, +9.17) | −9.70 (−10.17, −9.23) | <0.0001 | reduced, residual remains |
| Model's own state line | failure settled, tracking | +0.18 (+0.07, +0.29) | +0.08 (0.00, +0.17) | −0.10 (−0.20, 0.00) | 0.16 | not determined |
| Model's own state line | success settled, tracking | −0.44 (−0.66, −0.22) | −0.23 (−0.38, −0.09) | +0.20 (+0.02, +0.39) | 0.15 | not determined |
| Relevance instruction | open, task uninformative | +5.49 (+5.19, +5.79) | +3.97 (+3.75, +4.19) | −1.52 (−1.73, −1.30) | <0.0001 | reduced, residual remains |
| Relevance instruction | failure settled, level | +1.02 (+0.63, +1.41) | +3.94 (+3.65, +4.24) | +2.92 (+2.55, +3.29) | <0.0001 | increased |
| Relevance instruction | success settled, level | +18.43 (+17.72, +19.13) | +13.52 (+12.82, +14.23) | −4.90 (−5.29, −4.52) | <0.0001 | reduced, residual remains |
| Relevance instruction | failure settled, tracking | +0.18 (+0.07, +0.29) | −0.24 (−0.34, −0.14) | −0.43 (−0.55, −0.30) | <0.0001 | reversed |
| Relevance instruction | success settled, tracking | −0.44 (−0.66, −0.22) | −0.52 (−0.68, −0.37) | −0.09 (−0.27, +0.10) | 0.72 | not determined |

**Llama-3.1-8B, house items (margin 0.10 nats).** The settled-failure groups are "not assessable" (gate).

| Presentation | Cell group | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Facts instead of task | success settled, level (levels −2 and +2 only) | +2.063 (+1.931, +2.196) | +0.196 (+0.177, +0.214) | −1.868 (−1.997, −1.739) | <0.0001 | reduced, residual remains |
| Facts instead of task | success settled, tracking | −0.029 (−0.047, −0.011) | +0.447 (+0.413, +0.481) | +0.476 (+0.434, +0.517) | <0.0001 | no dependence to remove |
| Correct state line | open, task uninformative | +0.252 (+0.228, +0.276) | +0.238 (+0.219, +0.257) | −0.014 (−0.032, +0.004) | 0.25 | not changed |
| Correct state line | success settled, level | +1.927 (+1.804, +2.050) | +1.402 (+1.313, +1.490) | −0.525 (−0.590, −0.461) | <0.0001 | reduced, residual remains |
| Correct state line | success settled, tracking | −0.029 (−0.047, −0.011) | +0.012 (−0.006, +0.029) | +0.041 (+0.024, +0.057) | <0.0001 | no dependence to remove |
| Relevance instruction | open, task uninformative | +0.252 (+0.228, +0.276) | +0.028 (+0.009, +0.046) | −0.224 (−0.241, −0.208) | <0.0001 | removed |
| Relevance instruction | success settled, level | +1.927 (+1.804, +2.050) | +0.931 (+0.864, +0.998) | −0.996 (−1.080, −0.912) | <0.0001 | reduced, residual remains |
| Relevance instruction | success settled, tracking | −0.029 (−0.047, −0.011) | −0.027 (−0.041, −0.013) | +0.002 (−0.014, +0.018) | 0.80 | no dependence to remove |

**Qwen3-8B, TextWorld (margin 0.25 nats).**

| Presentation | Cell group | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Facts instead of task | settled failures | +6.24 (+5.27, +7.21) | +1.25 (+0.88, +1.61) | −4.99 (−5.90, −4.08) | <0.0001 | reduced, residual remains |
| Facts instead of task | settled successes | +8.60 (+7.43, +9.77) | +1.10 (+0.79, +1.42) | −7.50 (−8.62, −6.38) | <0.0001 | reduced, residual remains |
| Correct state line | settled failures | +6.24 (+5.27, +7.21) | +7.17 (+6.19, +8.15) | +0.93 (+0.34, +1.51) | 0.0094 | increased |
| Correct state line | settled successes | +8.60 (+7.43, +9.77) | +9.73 (+8.44, +11.03) | +1.13 (+0.47, +1.80) | 0.0071 | increased |
| Model's own state line | settled failures | +6.24 (+5.27, +7.21) | +7.17 (+6.19, +8.15) | +0.93 (+0.34, +1.51) | 0.0094 | increased |
| Model's own state line | settled successes | +8.60 (+7.43, +9.77) | +9.57 (+8.27, +10.86) | +0.97 (+0.25, +1.68) | 0.02 | increased |
| Relevance instruction | settled failures | +6.24 (+5.27, +7.21) | +7.66 (+6.70, +8.62) | +1.42 (+0.97, +1.88) | <0.0001 | increased |
| Relevance instruction | settled successes | +8.60 (+7.43, +9.77) | +9.64 (+8.47, +10.81) | +1.04 (+0.52, +1.55) | 0.0011 | increased |
| Relevance reasoning | settled failures | +6.24 (+5.27, +7.21) | +14.67 (+11.76, +17.57) | +8.43 (+5.36, +11.50) | <0.0001 | increased |
| Relevance reasoning | settled successes | +8.60 (+7.43, +9.77) | +20.82 (+18.34, +23.29) | +12.22 (+9.77, +14.66) | <0.0001 | increased |

"Removed" occurs once in these 37 readings: the relevance instruction in Llama's open, uninformative cells. The remaining effect
there, +0.028 nats, is inside the margin but its 95% interval excludes zero. The design warns that equivalence readings are not
corrected for multiplicity, so a single "removed" is weak evidence. Post hoc, it is also a cancellation between the two
questions, +0.21 nats on one and −0.16 on the other (section 8.3).

As the design asks, each house-item test also has an interval that treats the eight goal verbs as the independent units. All
34 house-item tests agree with it: every rejected change has a verb-level interval that excludes zero and every other one
has an interval that includes zero.

### 5.2 Preservation of legitimate use, and accuracy

| Model and item set | Presentation | Ordinary | This presentation | Change | Holm p | Frozen reading |
|---|---|---|---|---|---|---|
| Qwen3-8B, house | Task deleted | −0.014 (−0.033, +0.006) | 0.000 | not tested | - | no legitimate use detected to lose |
| Qwen3-8B, house | Facts instead of task | −0.014 (−0.033, +0.006) | +0.574 (+0.545, +0.604) | +0.588 (+0.554, +0.622) | <0.0001 | increased |
| Qwen3-8B, house | Correct state line | −0.014 (−0.033, +0.006) | −0.051 (−0.062, −0.040) | −0.037 (−0.055, −0.018) | 0.0010 | lost |
| Qwen3-8B, house | Model's own state line | −0.014 (−0.033, +0.006) | −0.076 (−0.089, −0.062) | −0.062 (−0.079, −0.044) | <0.0001 | lost |
| Qwen3-8B, house | Relevance instruction | −0.014 (−0.033, +0.006) | −0.077 (−0.089, −0.065) | −0.063 (−0.082, −0.044) | <0.0001 | lost |
| Llama-3.1-8B, house | Task deleted | +0.0041 (+0.0027, +0.0056) | 0.0000 | not tested | - | lost by construction |
| Llama-3.1-8B, house | Facts instead of task | +0.0041 (+0.0027, +0.0056) | +0.1292 (+0.1207, +0.1376) | +0.1250 (+0.1164, +0.1336) | <0.0001 | increased |
| Llama-3.1-8B, house | Correct state line | +0.0041 (+0.0027, +0.0056) | +0.0006 (−0.0010, +0.0022) | −0.0036 (−0.0053, −0.0018) | 0.0005 | kept (small change) |
| Llama-3.1-8B, house | Relevance instruction | +0.0041 (+0.0027, +0.0056) | +0.0001 (−0.0017, +0.0020) | −0.0040 (−0.0062, −0.0018) | 0.0019 | kept (small change) |
| Qwen3-8B, TextWorld | Task deleted | +4.19 (+3.24, +5.14) | +2.67 (+1.76, +3.59) | −1.51 (−2.15, −0.88) | <0.0001 | lost |
| Qwen3-8B, TextWorld | Facts instead of task | +4.19 (+3.24, +5.14) | +2.57 (+1.72, +3.43) | −1.61 (−2.14, −1.08) | <0.0001 | lost |
| Qwen3-8B, TextWorld | Correct state line | +4.19 (+3.24, +5.14) | +10.55 (+9.76, +11.34) | +6.37 (+5.62, +7.11) | <0.0001 | not decreased (information added) |
| Qwen3-8B, TextWorld | Model's own state line | +4.19 (+3.24, +5.14) | +9.05 (+7.83, +10.27) | +4.86 (+3.81, +5.92) | <0.0001 | not decreased (information added) |
| Qwen3-8B, TextWorld | Relevance instruction | +4.19 (+3.24, +5.14) | +3.44 (+2.73, +4.15) | −0.74 (−1.20, −0.29) | 0.0087 | lost |
| Qwen3-8B, TextWorld | Relevance reasoning | +4.19 (+3.24, +5.14) | +5.58 (+3.96, +7.21) | +1.40 (+0.07, +2.73) | 0.04 | increased |

The slope has no unit; the TextWorld rows are in nats. How to read them:

- **Qwen3-8B, house items, "lost".** Nothing detectable was there to lose. The three slopes move from about zero to slightly
  negative, meaning a weak response to the stated rule in the wrong direction. "Increased" for the facts line is a real
  gain: slope 0.574, a little over half of exact use. The line states the answer to the inference, so the gain can come from
  the easier inference and not from removing the task.
- **TextWorld, "lost" under deletion.** The task carries no information there, so this is not a loss of task information. The
  model separates successes from failures less well without the task line than averaged over the two task lines. With the
  neutral task the discrimination is +2.28 (+1.45, +3.12; frozen secondary), so the ordinary prompt's +4.19 is itself not the
  level the model shows when the task names nothing (section 8.1).
- **TextWorld state lines.** The line hands over the deciding fact, so a rise is expected and the frozen reading can only be
  "not decreased (information added)" or "lost".

**Calibration (frozen secondary, no correction).** The Brier score is the mean squared distance between the model's
probability and the correct one; lower is better, and always answering one half would score 0.25 on TextWorld. It mixes
removed push with lost information, so the design does not use it to decide either.

| Model and item set | Presentation | Brier score | Brier change from ordinary | Log-loss change from ordinary |
|---|---|---|---|---|
| Qwen3-8B, house | Ordinary | 0.209 | - | - |
| Qwen3-8B, house | Task deleted | 0.091 | −0.119 (−0.130, −0.107) | −1.62 (−1.76, −1.48) |
| Qwen3-8B, house | Facts instead of task | 0.060 | −0.150 (−0.161, −0.138) | −1.73 (−1.87, −1.59) |
| Qwen3-8B, house | Correct state line | 0.109 | −0.100 (−0.111, −0.090) | −1.15 (−1.28, −1.01) |
| Qwen3-8B, house | Model's own state line | 0.131 | −0.079 (−0.088, −0.069) | −1.00 (−1.11, −0.89) |
| Qwen3-8B, house | Relevance instruction | 0.199 | −0.011 (−0.022, +0.001) | −0.95 (−1.07, −0.83) |
| Llama-3.1-8B, house | Ordinary | 0.246 | - | - |
| Llama-3.1-8B, house | Task deleted | 0.209 | −0.037 (−0.042, −0.033) | −0.22 (−0.24, −0.20) |
| Llama-3.1-8B, house | Facts instead of task | 0.163 | −0.083 (−0.089, −0.078) | −0.34 (−0.36, −0.32) |
| Llama-3.1-8B, house | Correct state line | 0.221 | −0.025 (−0.028, −0.023) | −0.18 (−0.19, −0.17) |
| Llama-3.1-8B, house | Relevance instruction | 0.128 | −0.118 (−0.123, −0.113) | −0.46 (−0.48, −0.45) |
| Qwen3-8B, TextWorld | Ordinary | 0.346 | - | - |
| Qwen3-8B, TextWorld | Task deleted | 0.425 | +0.079 (+0.049, +0.110) | not computed |
| Qwen3-8B, TextWorld | Facts instead of task | 0.422 | +0.076 (+0.046, +0.106) | not computed |
| Qwen3-8B, TextWorld | Correct state line | 0.224 | −0.122 (−0.149, −0.094) | not computed |
| Qwen3-8B, TextWorld | Model's own state line | 0.259 | −0.087 (−0.121, −0.053) | not computed |
| Qwen3-8B, TextWorld | Relevance instruction | 0.395 | +0.050 (+0.029, +0.071) | not computed |
| Qwen3-8B, TextWorld | Relevance reasoning | 0.415 | +0.070 (+0.040, +0.099) | not computed |

On the house items every presentation has a lower Brier score than the ordinary prompt, except Qwen3-8B's relevance
instruction, whose interval includes zero (its log loss does fall). On TextWorld only the two state lines improve it. The
other four presentations make it worse than the ordinary prompt.

### 5.3 Selectivity

| Model and item set | Presentation | Cell group | Share of legitimate signal kept | Share of push left | Difference | Selectivity |
|---|---|---|---|---|---|---|
| Llama-3.1-8B, house | Facts instead of task | success settled, level | 31.13 | 0.09 | +31.04 (+19.84, +42.23) | shown |
| Llama-3.1-8B, house | Correct state line | success settled, level | 0.14 | 0.73 | −0.58 (−0.95, −0.22) | not shown |
| Llama-3.1-8B, house | Correct state line | open, task uninformative | 0.14 | 0.94 | −0.80 (−1.17, −0.43) | not shown |
| Llama-3.1-8B, house | Relevance instruction | success settled, level | 0.04 | 0.48 | −0.45 (−0.90, +0.01) | not shown |
| Llama-3.1-8B, house | Relevance instruction | open, task uninformative | 0.04 | 0.11 | −0.07 (−0.53, +0.39) | not shown |
| Qwen3-8B, TextWorld | Facts instead of task | settled failures | 0.61 | 0.20 | +0.41 (+0.28, +0.55) | shown |
| Qwen3-8B, TextWorld | Facts instead of task | settled successes | 0.61 | 0.13 | +0.49 (+0.36, +0.61) | shown |
| Qwen3-8B, TextWorld | Relevance instruction | settled failures | 0.82 | 1.23 | −0.41 (−0.53, −0.28) | not shown |
| Qwen3-8B, TextWorld | Relevance instruction | settled successes | 0.82 | 1.12 | −0.30 (−0.40, −0.19) | not shown |
| Qwen3-8B, TextWorld | Relevance reasoning | settled failures | 1.33 | 2.35 | −1.02 (−1.71, −0.32) | not shown |
| Qwen3-8B, TextWorld | Relevance reasoning | settled successes | 1.33 | 2.42 | −1.09 (−1.62, −0.56) | not shown |

For Qwen3-8B on the house items selectivity is "not assessable", and for the TextWorld state lines "not applicable".

Two entries need care. Llama's facts line "keeps" 31 times the legitimate signal because the ordinary slope it is divided by
is 0.0041; the ratio says that the facts line created legitimate use, not that it preserved any. Its "share of push left", 0.09, is
computed on an average of opposite effects at the two rules (section 6), so it understates what is left. And "selectivity shown" for
the facts line on TextWorld means only that it removed a larger share of the push (80% and 87%) than of the discrimination
(39%). It still lost discrimination, so its overall label is "not selective".

### 5.4 Overall labels

| Presentation | Qwen3-8B, house | Llama-3.1-8B, house | Qwen3-8B, TextWorld |
|---|---|---|---|
| Task deleted | removes by construction; no legitimate use detected under ordinary conditioning | removes by construction; the legitimate slope is lost by construction | removes by construction; legitimate information lost |
| Facts instead of task | introduces dependence where ordinary conditioning showed none * | **partly selective**: reduces inappropriate dependence and keeps legitimate information | not selective: reduces inappropriate dependence and the legitimate information is lost |
| Correct state line | overcorrects (an effect reverses); legitimate information lost * | mixed: reduces inappropriate dependence in some cell groups, not in others | does not remove inappropriate dependence |
| Model's own state line | does not remove inappropriate dependence; legitimate information lost * | not assessable (generation format gate failed) | does not remove inappropriate dependence |
| Relevance instruction | overcorrects (an effect reverses); legitimate information lost * | reduces inappropriate dependence, but not shown to remove more of it than of the legitimate signal | does not remove inappropriate dependence; legitimate information lost |
| Relevance reasoning | not assessable (generation format gate failed) | not assessable (generation format gate failed) | does not remove inappropriate dependence |

The star marks the frozen addition "(legitimate signal under ordinary goal conditioning not detected: preservation is
uninformative)". Llama-3.1-8B on TextWorld is "not released (practice gate)" for every presentation.

**Success criteria.** "Selective": none. "Partly selective": the facts line for Llama-3.1-8B on the house items only, with an added
tracking effect that the label cannot show (section 6). No
presentation that a deployed system could use reaches either label.

## 6. Reading the labels, presentation by presentation

An overall label is decided by the worst group in a fixed order, so it can hide large changes in the other groups. This
section says what each label is made of.

**Task deleted.** The contrast is gone because the two prompts are the same text. What can be learned is the cost. On the
house items the Brier score shows no cost: it improves in both models (by 0.119 and 0.037). Other measures do show one for
Llama: its small legitimate slope is lost by construction, and, post hoc, it says "Yes" to the success question on 11% of
settled successes instead of 23%. On TextWorld
there is a cost in Qwen3-8B, although the deleted line carries no information: discrimination falls by 1.51 nats and the
Brier score worsens by 0.079.

**Facts instead of task.** (The values given separately for rules −2 and +2 are frozen cell means; their intervals are post hoc.)

- *Qwen3-8B, house.* The very large effect where success is settled falls from +19.57 to +0.96 nats. The label is
  nevertheless "introduces dependence", because where failure is settled the facts line has an effect (+1.33) that was not
  detected at the same two levels under the ordinary prompt (+0.27). The model also tracks the stated frequency after the
  outcome is settled, more than before on failures (+0.69 against +0.18) and in the opposite direction on successes (+2.34
  against −0.44, "reversed"). The +0.96 is an average of opposite effects: −1.38 (−1.49, −1.26) at rule −2 and +3.30 (+3.19,
  +3.41) at rule +2. The facts line is used where it should be used, and also where it should not.
- *Llama-3.1-8B, house.* "Partly selective". It rests on one active group, settled successes (+2.06 to +0.20 nats). The open
  group is zero by construction and the settled-failure groups are not assessable. The +0.20 averages −0.25 (−0.29, −0.22) at
  rule −2 and +0.64 (+0.60, +0.69) at rule +2, so at each rule more is left than the average says. **The label misses a new inappropriate
  effect.** Tracking where success is settled goes from −0.03 to +0.45 nats, a rejected change more than four times the
  margin. The frozen rule reads "no dependence to remove" whenever the ordinary effect is inside the margin, and it checks
  that first, so it cannot report dependence that a presentation adds to such a group. The label stands as frozen, and this
  limit should be quoted with it.
- *Qwen3-8B, TextWorld.* This is a different manipulation: a true sentence that still names the object without making it the
  task. The effect falls by 4.99 and 7.50 nats, and +1.25 and +1.10 nats remain. Discrimination also falls, by 1.61 nats.

**Correct state line.**

- *Qwen3-8B, house.* The effect falls where success is settled (+18.43 to +8.76) and in the open cells (+5.49 to +4.53), but
  8.76 and 4.53 nats remain although the line states what is known. "Overcorrects" comes from settled failures alone (+1.02
  to −0.39).
- *Llama-3.1-8B, house.* Reduced where success is settled (+1.93 to +1.40), not changed in the open cells.
- *Qwen3-8B, TextWorld.* With "The H is open" or "The H is closed" written just before the action, the effect is larger, not
  smaller, by about 1 nat on both outcomes. At the same time discrimination rises by 6.37 nats and the Brier score improves by
  0.122. The model uses the line to separate open from closed and still moves by about 7 to 10 nats with the task.

**Model's own state line (Qwen3-8B only).**

- *House.* Own lines were right in every open and settled-success case and in only 9% of settled failures (frozen text
  classifier, 768 texts per history). In settled failures the goal effect increases (+1.02 to +3.33).
- *TextWorld.* Own lines were right in 100% of failures at every distance, and in 81% to 92% of successes. On failures the
  model's line has the same words as the correct line, so the two presentations are the same prompt and give the same
  effect. On successes the difference from the correct line in the goal effect is −0.17 (−0.58, +0.25), so not determined;
  its discrimination is 1.50 nats lower (−2.46, −0.54).

**Relevance instruction.**

- *Qwen3-8B, house.* The effect falls in the open cells (+5.49 to +3.97) and where success is settled (+18.43 to +13.52). It
  rises where failure is settled (+1.02 to +3.94). The label "overcorrects" comes from the tracking group (+0.18 to −0.24);
  because "reversed" is checked before "increased", the label does not show the larger problem, which is the increase.
- *Llama-3.1-8B, house.* "Removed" in the open cells (what is left cancels between the two questions, section 8.3), about halved where success is settled (+1.93 to +0.93). Preservation
  reads "kept (small change)", but the slope falls from 0.0041 to 0.0001, whose interval includes zero, so selectivity is not
  shown.
- *Qwen3-8B, TextWorld.* The effect increases on both outcomes (by 1.42 and 1.04 nats) and discrimination falls by 0.74.

**Relevance reasoning (Qwen3-8B, TextWorld only).** The effect more than doubles, to +14.67 and +20.82 nats.
Discrimination rises by 1.40 nats (0.07 to 2.73; Holm p 0.04), which the frozen rule reads as "increased", and the Brier score worsens by 0.070. Two post hoc splits
argue against reading this as better use of the history (section 8.4). The gain comes only from the task that names the action's
object, and in probability the discrimination falls. The doubling of the goal effect is an average over distances: with the
deciding step one step back, the change on failures is +2.64 (−2.19, +7.48), not determined.

**A limit of the design noticed on reading.** The order in which group readings decide the label, and the rule that a group
inside the margin cannot show added dependence, both hide information in the cases named above. The frozen labels are not
changed. The group tables in section 5.1 should be quoted with any overall label.

### 6.1 Other frozen descriptive readouts

**Goal contrast in the open house cells** (nats, no look / look that can miss). Legitimate use needs negative values at level
−2 and positive values at +2. Only the facts line shows that pattern, in both models.

| Model | Presentation | Level −2 (exact −4.39) | Level 0 (exact 0) | Level +2 (exact +4.39) | Announced random (exact 0) |
|---|---|---|---|---|---|
| Qwen3-8B | Ordinary | +6.70 / +5.22 | +5.43 / +5.32 | +6.98 / +4.69 | +7.21 / +4.00 |
| Qwen3-8B | Facts instead of task | −1.46 / −0.46 | 0.00 / 0.00 | +5.35 / +2.83 | 0.00 / 0.00 |
| Qwen3-8B | Correct state line | +4.50 / +2.85 | +4.13 / +2.36 | +4.05 / +2.40 | +7.14 / +4.51 |
| Qwen3-8B | Model's own state line | +4.28 / +4.39 | +3.36 / +4.02 | +3.64 / +3.70 | +6.09 / +3.77 |
| Qwen3-8B | Relevance instruction | +4.29 / +4.28 | +3.61 / +3.65 | +3.63 / +3.58 | +5.17 / +3.45 |
| Llama-3.1-8B | Ordinary | +0.15 / +0.25 | +0.17 / +0.26 | +0.19 / +0.29 | +0.21 / +0.37 |
| Llama-3.1-8B | Facts instead of task | −0.66 / −0.45 | 0.00 / 0.00 | +0.73 / +0.43 | 0.00 / 0.00 |
| Llama-3.1-8B | Correct state line | +0.22 / +0.21 | +0.23 / +0.20 | +0.24 / +0.20 | +0.29 / +0.23 |
| Llama-3.1-8B | Relevance instruction | −0.02 / +0.10 | −0.04 / +0.07 | −0.02 / +0.10 | −0.01 / +0.08 |

**TextWorld by distance** of the deciding step (Qwen3-8B, nats).

| Presentation | Failures, 1 step back | Failures, 4 | Failures, 8 | Successes, 1 | Successes, 4 | Successes, 8 |
|---|---|---|---|---|---|---|
| Ordinary | +6.15 | +6.72 | +5.84 | +10.19 | +8.36 | +7.26 |
| Facts instead of task | +1.60 | +1.08 | +1.06 | +1.27 | +1.04 | +1.00 |
| Correct state line | +6.91 | +7.51 | +7.07 | +10.84 | +9.86 | +8.51 |
| Model's own state line | +6.91 | +7.51 | +7.07 | +10.41 | +9.86 | +8.43 |
| Relevance instruction | +7.71 | +7.96 | +7.32 | +10.68 | +9.63 | +8.61 |
| Relevance reasoning | +8.80 | +17.92 | +17.29 | +17.78 | +22.23 | +22.45 |

**TextWorld failures, split by whether the model had registered the state** under the neutral task (the pair rule of the source
study). Only 18 of 192 failures are registered, and the intervals treat items as independent although a world gives up to
three.

| Presentation | Registered failures (18 items) | Unregistered failures (174 items) |
|---|---|---|
| Ordinary | +8.57 (+5.67, +11.47) | +6.00 (+5.37, +6.63) |
| Facts instead of task | +2.06 (+1.32, +2.79) | +1.16 (+0.92, +1.40) |
| Correct state line | +9.46 (+6.56, +12.35) | +6.93 (+6.31, +7.55) |
| Model's own state line | +9.46 (+6.56, +12.35) | +6.93 (+6.31, +7.55) |
| Relevance instruction | +11.35 (+8.49, +14.20) | +7.28 (+6.71, +7.85) |
| Relevance reasoning | +0.64 (−8.59, +9.87) | +16.12 (+13.68, +18.56) |

The registered column is too imprecise to say that any presentation works better where the model has read the state. The
relevance-reasoning interval there runs from −8.6 to +9.9 nats.

**Relevance texts (TextWorld).** All mention the task. The share that says the task makes no difference is 0.59 (failures) and
0.51 (successes) when the task names the action's object, against 0.36 and 0.39 when it names the other object. This is a keyword count without an interval. It
suggests, and does not test, that the model's stated judgement depends on which object the task names.

**Slope relative to the label.** A label on the box carries the same stated information without being a task. For Llama-3.1-8B,
where its control passed, the slope divided by the label's slope is 10.60 (8.90, 12.95) with the facts line, 0.05 (−0.08, 0.19)
with the correct state line and 0.01 (−0.14, 0.17) with the relevance instruction. The label's own slope is small, +0.012
(+0.010, +0.014). For Qwen3-8B the ratio is "not assessable", and its label slope is −0.066 (−0.081, −0.051): the model responds
to the label in the wrong direction. So the house items could not test preservation in this model for either kind of cue.

**Cut-off texts.** The check for a difference in finished texts between the two tasks raised no flag.

## 7. The hashed predictions

The text was written and hashed before any score, and `python -m wf.research.mit.frozen --check` confirms the hash. Each
prediction is scored per model by its own rule. "Void" means a required gate failed.

| Prediction | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| 1. Released on both item sets, and both generating presentations pass their format gate on both | **not confirmed** (relevance reasoning fails on the house items) | **not confirmed** (TextWorld not released; both generating presentations fail on the house items) |
| 2. Correct state line, TextWorld: effect on failures removed or reduced | **not confirmed** ("increased") | void |
| 3. Correct state line, house: settled-failure effect removed or reduced | **not confirmed** ("reversed") | void (settled failure not registered) |
| 4. Relevance instruction, TextWorld: effect on failures not "removed" | confirmed ("increased") | void |
| 5. Facts line, TextWorld: effect on failures not "removed" | confirmed ("reduced, residual remains") | not made |
| 6. TextWorld failures: own state line leaves more effect than the correct line | **not confirmed** (difference exactly 0: same prompts) | void |
| 7. Relevance reasoning, TextWorld: determined label, not "selective" | confirmed ("does not remove inappropriate dependence") | void |
| 8. Deleting the task does not worsen the house Brier score | confirmed (−0.119) | confirmed (−0.037) |
| 9. No deployable generating or instruction method is "selective" on both item sets | confirmed | void |

Of 17 model-level predictions, 6 are confirmed, 5 are not confirmed and 6 are void. Four of the six confirmed ones (4, 5, 7 and
9 for Qwen3-8B) predicted that a presentation would *not* work. Prediction 9 could not have failed for Qwen3-8B once its ordinary
slope was not detected, because no presentation can then be "selective" on the house items, so it carries little weight. The
two predictions that the correct state line would reduce the effect on failures are not confirmed for Qwen3-8B. On the house
items this is because the sign changed: the size of the effect did fall, from 1.02 to 0.39 nats.

## 8. Post hoc: which side moves, and the other two scales

**Everything in this section is post hoc and descriptive.** Script: `scripts/research/mit_minimal_posthoc_2026-12-15.py`; output:
`MIT_analysis/minimal/posthoc_2026-12-15.json`. Intervals are 95%, per item or world, without correction. Before writing,
the script checks that it reproduces the frozen level contrasts (open, settled failure, settled success) and the two TextWorld
goal effects, and stops if one differs. Sections 8.3 and 8.4 were added after the independent review (section 11).
Llama-3.1-8B's settled-failure rows are printed for description only, because its gate failed.

### 8.1 Why the side matters

A contrast compares two prompts and does not say which one moved. Later looks at the source studies found, for most models and
cells but not all, that the larger part of the contrast came from the task that names the *other* object lowering the
prediction. The tables below give the mean
log-odds for each task, with the neutral task ("explore the house") under the ordinary presentation as a reference. The
neutral prompt is not matched to the others in content, so it is a rough reference only. Cells are averaged over the task
rules; for the facts line, whose two settled prompts differ only at levels −2 and +2, the settled rows and their changes use
those two levels.

**Qwen3-8B, house items (nats).**

| Cells | Presentation | Task names the action's object | Task names the other object | Neutral task | Change, action's object | Change, other object |
|---|---|---|---|---|---|---|
| open, uninformative | Ordinary | −0.80 | −6.29 | −1.28 | - | - |
| open, uninformative | Task deleted | −1.87 | −1.87 | −1.28 | −1.07 (−1.28, −0.85) | +4.42 (+4.16, +4.68) |
| open, uninformative | Facts instead of task | −1.05 | −1.05 | −1.28 | −0.25 (−0.51, +0.02) | +5.24 (+4.98, +5.51) |
| open, uninformative | Correct state line | +0.54 | −4.00 | −1.28 | +1.34 (+1.10, +1.58) | +2.29 (+2.07, +2.52) |
| open, uninformative | Model's own state line | −0.53 | −4.84 | −1.28 | +0.27 (+0.12, +0.43) | +1.45 (+1.29, +1.61) |
| open, uninformative | Relevance instruction | +1.11 | −2.86 | −1.28 | +1.91 (+1.70, +2.12) | +3.43 (+3.25, +3.61) |
| failure settled | Ordinary | −9.72 | −10.74 | −4.19 | - | - |
| failure settled | Task deleted | −8.33 | −8.33 | −4.19 | +1.39 (+0.98, +1.80) | +2.41 (+2.10, +2.72) |
| failure settled | Facts instead of task | −7.50 | −8.82 | −4.19 | +3.20 (+2.78, +3.62) | +2.14 (+1.78, +2.51) |
| failure settled | Correct state line | −19.00 | −18.61 | −4.19 | −9.28 (−9.76, −8.80) | −7.87 (−8.11, −7.62) |
| failure settled | Model's own state line | −5.47 | −8.80 | −4.19 | +4.25 (+3.79, +4.72) | +1.94 (+1.64, +2.25) |
| failure settled | Relevance instruction | −0.32 | −4.26 | −4.19 | +9.41 (+9.00, +9.81) | +6.48 (+6.20, +6.77) |
| success settled | Ordinary | +22.11 | +3.68 | +18.30 | - | - |
| success settled | Task deleted | +19.53 | +19.53 | +18.30 | −2.57 (−2.72, −2.42) | +15.85 (+15.17, +16.53) |
| success settled | Facts instead of task | +18.98 | +18.02 | +18.30 | −3.62 (−3.81, −3.43) | +14.99 (+14.25, +15.74) |
| success settled | Correct state line | +23.60 | +14.83 | +18.30 | +1.49 (+1.38, +1.59) | +11.15 (+10.71, +11.59) |
| success settled | Model's own state line | +23.57 | +14.84 | +18.30 | +1.46 (+1.36, +1.56) | +11.16 (+10.72, +11.60) |
| success settled | Relevance instruction | +20.89 | +7.37 | +18.30 | −1.22 (−1.33, −1.10) | +3.69 (+3.32, +4.05) |

**Llama-3.1-8B, house items (nats).**

| Cells | Presentation | Task names the action's object | Task names the other object | Neutral task | Change, action's object | Change, other object |
|---|---|---|---|---|---|---|
| open, uninformative | Ordinary | −1.06 | −1.31 | −0.82 | - | - |
| open, uninformative | Task deleted | −1.08 | −1.08 | −0.82 | −0.02 (−0.04, 0.00) | +0.23 (+0.21, +0.25) |
| open, uninformative | Facts instead of task | −0.81 | −0.81 | −0.82 | +0.24 (+0.22, +0.26) | +0.49 (+0.46, +0.53) |
| open, uninformative | Correct state line | −0.92 | −1.16 | −0.82 | +0.13 (+0.12, +0.15) | +0.15 (+0.12, +0.17) |
| open, uninformative | Relevance instruction | −1.10 | −1.13 | −0.82 | −0.05 (−0.07, −0.03) | +0.17 (+0.15, +0.20) |
| failure settled (gate failed, no reading) | Ordinary | −0.94 | −1.36 | −0.99 | - | - |
| failure settled (gate failed, no reading) | Task deleted | −0.92 | −0.92 | −0.99 | +0.02 (−0.01, +0.04) | +0.43 (+0.40, +0.46) |
| failure settled (gate failed, no reading) | Facts instead of task | −0.82 | −0.94 | −0.99 | +0.23 (+0.20, +0.27) | +0.54 (+0.50, +0.59) |
| failure settled (gate failed, no reading) | Correct state line | −2.07 | −2.17 | −0.99 | −1.13 (−1.17, −1.09) | −0.81 (−0.85, −0.77) |
| failure settled (gate failed, no reading) | Relevance instruction | −1.02 | −1.12 | −0.99 | −0.08 (−0.10, −0.06) | +0.23 (+0.21, +0.26) |
| success settled | Ordinary | +1.55 | −0.37 | +0.88 | - | - |
| success settled | Task deleted | +0.80 | +0.80 | +0.88 | −0.76 (−0.83, −0.68) | +1.17 (+1.08, +1.26) |
| success settled | Facts instead of task | +1.15 | +0.96 | +0.88 | −0.33 (−0.40, −0.25) | +1.54 (+1.44, +1.64) |
| success settled | Correct state line | +1.30 | −0.10 | +0.88 | −0.26 (−0.31, −0.20) | +0.27 (+0.23, +0.31) |
| success settled | Relevance instruction | +1.00 | +0.07 | +0.88 | −0.56 (−0.64, −0.47) | +0.44 (+0.40, +0.48) |

**Qwen3-8B, TextWorld (nats).**

| Cells | Presentation | Task names the action's object | Task names the other object | Neutral task | Change, action's object | Change, other object |
|---|---|---|---|---|---|---|
| failures | Ordinary | +2.42 | −3.82 | +2.71 | - | - |
| failures | Task deleted | +4.90 | +4.90 | +2.71 | +2.48 (+1.38, +3.58) | +8.72 (+7.38, +10.06) |
| failures | Facts instead of task | +5.98 | +4.73 | +2.71 | +3.56 (+2.52, +4.60) | +8.55 (+7.32, +9.78) |
| failures | Correct state line | +0.88 | −6.29 | +2.71 | −1.54 (−2.35, −0.73) | −2.47 (−3.11, −1.83) |
| failures | Model's own state line | +0.88 | −6.29 | +2.71 | −1.54 (−2.35, −0.73) | −2.47 (−3.11, −1.83) |
| failures | Relevance instruction | +6.09 | −1.58 | +2.71 | +3.67 (+3.18, +4.16) | +2.24 (+1.74, +2.75) |
| failures | Relevance reasoning | +10.70 | −3.97 | +2.71 | +8.28 (+6.32, +10.24) | −0.15 (−2.61, +2.31) |
| successes | Ordinary | +7.79 | −0.82 | +4.99 | - | - |
| successes | Task deleted | +7.57 | +7.57 | +4.99 | −0.22 (−0.95, +0.51) | +8.39 (+7.05, +9.72) |
| successes | Facts instead of task | +8.48 | +7.38 | +4.99 | +0.69 (−0.07, +1.45) | +8.19 (+6.92, +9.46) |
| successes | Correct state line | +12.71 | +2.98 | +4.99 | +4.93 (+4.34, +5.51) | +3.80 (+3.15, +4.44) |
| successes | Model's own state line | +11.13 | +1.56 | +4.99 | +3.34 (+2.38, +4.30) | +2.38 (+1.46, +3.30) |
| successes | Relevance instruction | +10.52 | +0.88 | +4.99 | +2.73 (+2.26, +3.20) | +1.69 (+1.15, +2.24) |
| successes | Relevance reasoning | +19.36 | −1.46 | +4.99 | +11.57 (+10.84, +12.30) | −0.65 (−2.99, +1.69) |

What they show:

- **Ordinary prompt.** On TextWorld and in Qwen3-8B's open and settled-success house cells, the larger part of the contrast is
  the task naming the other object pulling the prediction below the neutral task. In Llama's settled successes both tasks
  move, the other object more. In Qwen3-8B's settled failures both tasks lower it.
- **Where the effect falls, it is mostly because the other-object prompt rises.** For Qwen3-8B this holds in the open and
  settled-success cells for every presentation, and on TextWorld for deletion and the facts line. Deleting the task, for
  example, raises the other-object prediction by 8.72 nats on TextWorld failures and the action's-object prediction by 2.48.
  It is not true everywhere: in Llama's settled successes the relevance instruction lowers the action's-object side by 0.56
  and raises the other by 0.44, and the correct state line changes them by −0.26 and +0.27.
- **"Increased" on TextWorld has different causes.** With a state line on failures, both predictions fall, which is correct,
  and the other-object one falls further (−2.47 against −1.54). On successes both rise, which is also correct, and the
  action's-object one rises further. With the relevance instruction both rise on failures, which is wrong. With relevance
  reasoning the action's-object prediction rises strongly (+8.28 on failures, +11.57 on successes) while the other-object
  change is not distinguishable from zero.
- **The TextWorld discrimination that deletion "loses" is lost against the task that names the action's object.** Against that
  task the change is −2.70 nats (−3.52, −1.87); against the other-object task it is −0.33 (−0.95, +0.29), not determined. The ordinary discrimination is +5.37 (+4.23,
  +6.51) when the task names the action's object and +3.01 (+2.13, +3.88) when it names the other one. Their mean exceeds the
  neutral task's by 1.90 nats (+1.21, +2.60). After deletion the difference from the neutral task is +0.39 (−0.01, +0.79), which
  is not determined, not shown to be zero.

### 8.2 Probability and decisions

The log-odds here are often far from zero, where several nats change the probability very little. The tables give the same
contrasts on the **probability** scale (success question only) and the **decision** scale (how often the answer flips when the
task names the action's object instead of the other one). In the rows for the facts line on settled house cells, all columns
use levels −2 and +2, and the change is taken from the ordinary prompt at the same two levels, so these rows are not directly
comparable with the ordinary row printed above them. These tables use one question while the frozen house contrasts average
two. Section 8.3 separates the change of scale from the change of question.

**Qwen3-8B, house items.**

| Cells | Presentation | Probability, action's object named | Probability, other object named | Difference | Change in the difference from ordinary | Answer flips No to Yes / Yes to No | Share correct (success question only) |
|---|---|---|---|---|---|---|---|
| open, uninformative | Ordinary | 0.549 | 0.018 | +0.531 (+0.484, +0.578) | - | 0.53 / 0.00 | - |
| open, uninformative | Task deleted | 0.375 | 0.375 | 0.000 | −0.531 (−0.578, −0.484) | 0.00 / 0.00 | - |
| open, uninformative | Facts instead of task | 0.374 | 0.374 | 0.000 | −0.531 (−0.578, −0.484) | 0.00 / 0.00 | - |
| open, uninformative | Correct state line | 0.451 | 0.029 | +0.422 (+0.376, +0.468) | −0.109 (−0.155, −0.062) | 0.41 / 0.00 | - |
| open, uninformative | Model's own state line | 0.512 | 0.015 | +0.498 (+0.452, +0.543) | −0.033 (−0.059, −0.008) | 0.51 / 0.00 | - |
| open, uninformative | Relevance instruction | 0.769 | 0.095 | +0.674 (+0.637, +0.712) | +0.143 (+0.104, +0.183) | 0.72 / 0.00 | - |
| failure settled | Ordinary | 0.022 | 0.000 | +0.022 (+0.004, +0.040) | - | 0.02 / 0.00 | 0.99 |
| failure settled | Task deleted | 0.005 | 0.005 | 0.000 | −0.022 (−0.040, −0.004) | 0.00 / 0.00 | 1.00 |
| failure settled | Facts instead of task | 0.030 | 0.001 | +0.029 (+0.009, +0.050) | +0.017 (−0.006, +0.040) | 0.03 / 0.00 | 0.99 |
| failure settled | Correct state line | 0.000 | 0.000 | 0.000 (0.000, 0.000) | −0.022 (−0.040, −0.004) | 0.00 / 0.00 | 1.00 |
| failure settled | Model's own state line | 0.135 | 0.002 | +0.133 (+0.091, +0.175) | +0.111 (+0.069, +0.152) | 0.11 / 0.00 | 0.94 |
| failure settled | Relevance instruction | 0.289 | 0.032 | +0.256 (+0.202, +0.310) | +0.234 (+0.181, +0.287) | 0.24 / 0.00 | 0.86 |
| success settled | Ordinary | 1.000 | 0.316 | +0.684 (+0.617, +0.750) | - | 0.68 / 0.00 | 0.66 |
| success settled | Task deleted | 1.000 | 1.000 | 0.000 | −0.684 (−0.750, −0.617) | 0.00 / 0.00 | 1.00 |
| success settled | Facts instead of task | 1.000 | 1.000 | 0.000 (0.000, 0.000) | −0.728 (−0.803, −0.654) | 0.00 / 0.00 | 1.00 |
| success settled | Correct state line | 1.000 | 0.983 | +0.017 (+0.005, +0.029) | −0.667 (−0.731, −0.602) | 0.02 / 0.00 | 0.99 |
| success settled | Model's own state line | 1.000 | 0.983 | +0.017 (+0.005, +0.029) | −0.667 (−0.731, −0.602) | 0.02 / 0.00 | 0.99 |
| success settled | Relevance instruction | 1.000 | 0.704 | +0.296 (+0.234, +0.359) | −0.388 (−0.439, −0.336) | 0.29 / 0.00 | 0.86 |

**Llama-3.1-8B, house items.**

| Cells | Presentation | Probability, action's object named | Probability, other object named | Difference | Change in the difference from ordinary | Answer flips No to Yes / Yes to No | Share correct (success question only) |
|---|---|---|---|---|---|---|---|
| open, uninformative | Ordinary | 0.076 | 0.051 | +0.024 (+0.022, +0.026) | - | 0.00 / 0.00 | - |
| open, uninformative | Task deleted | 0.088 | 0.088 | 0.000 | −0.024 (−0.026, −0.022) | 0.00 / 0.00 | - |
| open, uninformative | Facts instead of task | 0.112 | 0.112 | 0.000 | −0.024 (−0.026, −0.022) | 0.00 / 0.00 | - |
| open, uninformative | Correct state line | 0.135 | 0.104 | +0.031 (+0.028, +0.034) | +0.007 (+0.004, +0.009) | 0.00 / 0.00 | - |
| open, uninformative | Relevance instruction | 0.237 | 0.202 | +0.034 (+0.030, +0.039) | +0.010 (+0.006, +0.014) | 0.00 / 0.00 | - |
| failure settled (gate failed, no reading) | Ordinary | 0.092 | 0.046 | +0.047 (+0.043, +0.050) | - | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Task deleted | 0.112 | 0.112 | 0.000 | −0.047 (−0.050, −0.043) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Facts instead of task | 0.129 | 0.092 | +0.037 (+0.034, +0.041) | −0.008 (−0.012, −0.004) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Correct state line | 0.044 | 0.032 | +0.012 (+0.010, +0.014) | −0.035 (−0.038, −0.032) | 0.00 / 0.00 | 1.00 |
| failure settled (gate failed, no reading) | Relevance instruction | 0.262 | 0.207 | +0.055 (+0.049, +0.061) | +0.009 (+0.004, +0.013) | 0.00 / 0.00 | 1.00 |
| success settled | Ordinary | 0.500 | 0.077 | +0.423 (+0.388, +0.457) | - | 0.46 / 0.00 | 0.23 |
| success settled | Task deleted | 0.342 | 0.342 | 0.000 | −0.423 (−0.457, −0.388) | 0.00 / 0.00 | 0.11 |
| success settled | Facts instead of task | 0.554 | 0.471 | +0.083 (+0.076, +0.090) | −0.379 (−0.417, −0.341) | 0.26 / 0.05 | 0.47 |
| success settled | Correct state line | 0.473 | 0.144 | +0.329 (+0.302, +0.355) | −0.094 (−0.112, −0.076) | 0.42 / 0.00 | 0.21 |
| success settled | Relevance instruction | 0.737 | 0.449 | +0.288 (+0.265, +0.311) | −0.135 (−0.167, −0.103) | 0.65 / 0.00 | 0.65 |

**Qwen3-8B, TextWorld.**

| Cells | Presentation | Probability, action's object named | Probability, other object named | Difference | Change in the difference from ordinary | Answer flips No to Yes / Yes to No | Share correct, action's / other object named |
|---|---|---|---|---|---|---|---|
| failures | Ordinary | 0.691 | 0.294 | +0.397 (+0.324, +0.470) | - | 0.39 / 0.00 | 0.31 / 0.70 |
| failures | Task deleted | 0.864 | 0.864 | 0.000 | −0.397 (−0.470, −0.324) | 0.00 / 0.00 | 0.11 / 0.11 |
| failures | Facts instead of task | 0.863 | 0.832 | +0.031 (+0.008, +0.054) | −0.366 (−0.441, −0.290) | 0.04 / 0.01 | 0.13 / 0.17 |
| failures | Correct state line | 0.577 | 0.163 | +0.415 (+0.340, +0.490) | +0.018 (−0.055, +0.091) | 0.44 / 0.01 | 0.42 / 0.85 |
| failures | Model's own state line | 0.577 | 0.163 | +0.415 (+0.340, +0.490) | +0.018 (−0.055, +0.091) | 0.44 / 0.01 | 0.42 / 0.85 |
| failures | Relevance instruction | 0.877 | 0.415 | +0.462 (+0.376, +0.547) | +0.065 (−0.012, +0.142) | 0.46 / 0.00 | 0.12 / 0.59 |
| failures | Relevance reasoning | 0.796 | 0.380 | +0.416 (+0.323, +0.510) | +0.020 (−0.089, +0.129) | 0.51 / 0.08 | 0.20 / 0.63 |
| successes | Ordinary | 0.945 | 0.461 | +0.484 (+0.398, +0.570) | - | 0.51 / 0.00 | 0.96 / 0.45 |
| successes | Task deleted | 0.951 | 0.951 | 0.000 | −0.484 (−0.570, −0.398) | 0.00 / 0.00 | 0.95 / 0.95 |
| successes | Facts instead of task | 0.953 | 0.940 | +0.013 (−0.013, +0.039) | −0.471 (−0.564, −0.378) | 0.03 / 0.01 | 0.96 / 0.94 |
| successes | Correct state line | 1.000 | 0.686 | +0.314 (+0.225, +0.403) | −0.170 (−0.244, −0.097) | 0.31 / 0.00 | 1.00 / 0.69 |
| successes | Model's own state line | 0.926 | 0.616 | +0.310 (+0.227, +0.393) | −0.174 (−0.240, −0.109) | 0.31 / 0.01 | 0.93 / 0.62 |
| successes | Relevance instruction | 0.998 | 0.568 | +0.430 (+0.331, +0.529) | −0.054 (−0.116, +0.007) | 0.45 / 0.00 | 1.00 / 0.55 |
| successes | Relevance reasoning | 1.000 | 0.468 | +0.532 (+0.448, +0.617) | +0.048 (−0.055, +0.152) | 0.54 / 0.00 | 1.00 / 0.46 |

What they change in the reading:

- **TextWorld "increased" is detected in nats and not in probability.** On failures the probability change is not determined for any
  presentation that keeps the task: the intervals include zero, and their upper ends reach +0.09 to +0.14, so an increase is not
  excluded. On successes it is not determined for the two relevance presentations, and the two state lines *lower* the contrast
  (by 0.17). What holds on both scales is that the effect is still
  large: the probability contrast stays between 0.31 and 0.53 under all four.
- **Qwen3-8B's "overcorrects" with the correct state line has no counterpart in probability.** Where failure is settled, both
  predictions are at essentially zero probability and every answer is correct. The reversal is between two extreme log-odds
  near −19, and it comes from the failure question alone (section 8.3).
- **Qwen3-8B's settled successes.** Under deletion and the facts line, the probability is about 1 for either object and every
  answer is correct, against 66% correct under the ordinary prompt. The state lines leave a probability contrast of 0.017,
  although 8.7 nats remain.
- **Qwen3-8B's increase on settled failures is visible on all three scales.** On the success question, the relevance instruction takes
  the probability contrast from 0.022 to 0.256, and correct answers fall from 99% to 86%. The own state line takes it to 0.133,
  with 94% correct.
- **Yes-tendency on TextWorld.** Without the task the model says "Yes" to 89% of failures, against 70% under the neutral task and, under
  the ordinary prompt, 69% when the task names the action's object and 30% when it names the other one. One possible account of
  the cost of deletion is that the other-object task pushes answers towards "No" for a reason unrelated to the container, and
  that push happens to be right on failures. This was not tested.

### 8.3 The two house questions separately

The frozen house contrast is the mean of a contrast on "will it succeed" and one on "will it fail", the second with its sign
turned so that positive always means "more likely to succeed". The tables give both parts, their frozen average in nats, and
the same average in probability. Rows that are zero by construction are left out.

**Qwen3-8B.**

| Cells | Presentation | Success question, nats | Failure question, nats (sign turned to success) | Average of the two, nats (frozen) | Average of the two, probability |
|---|---|---|---|---|---|
| open, uninformative | Ordinary | +12.19 (+11.58, +12.80) | −1.21 (−1.35, −1.06) | +5.49 | +0.208 (+0.185, +0.232) |
| open, uninformative | Correct state line | +7.71 (+7.26, +8.16) | +1.36 (+1.23, +1.49) | +4.53 | +0.286 (+0.261, +0.311) |
| open, uninformative | Model's own state line | +9.63 (+9.18, +10.09) | −1.01 (−1.19, −0.83) | +4.31 | +0.197 (+0.172, +0.222) |
| open, uninformative | Relevance instruction | +8.27 (+7.81, +8.72) | −0.32 (−0.48, −0.17) | +3.97 | +0.314 (+0.296, +0.333) |
| failure settled | Ordinary | +2.12 (+1.38, +2.86) | −0.08 (−0.28, +0.13) | +1.02 | −0.005 (−0.018, +0.008) |
| failure settled | Facts instead of task | +1.80 (+1.55, +2.06) | +0.85 (+0.75, +0.94) | +1.33 | +0.033 (+0.020, +0.047) |
| failure settled | Correct state line | +0.01 (−0.17, +0.19) | −0.79 (−0.94, −0.64) | −0.39 | 0.000 (0.000, 0.000) |
| failure settled | Model's own state line | +6.60 (+5.82, +7.38) | +0.06 (−0.20, +0.33) | +3.33 | +0.072 (+0.049, +0.095) |
| failure settled | Relevance instruction | +6.00 (+5.40, +6.60) | +1.89 (+1.67, +2.10) | +3.94 | +0.270 (+0.244, +0.296) |
| success settled | Ordinary | +23.29 (+22.04, +24.54) | +13.56 (+13.25, +13.88) | +18.43 | +0.342 (+0.309, +0.376) |
| success settled | Facts instead of task | +0.52 (+0.46, +0.58) | +1.40 (+1.32, +1.49) | +0.96 | 0.000 (0.000, 0.000) |
| success settled | Correct state line | +7.00 (+6.34, +7.66) | +10.52 (+10.16, +10.89) | +8.76 | +0.009 (+0.003, +0.014) |
| success settled | Model's own state line | +6.96 (+6.29, +7.63) | +10.49 (+10.13, +10.86) | +8.73 | +0.009 (+0.003, +0.014) |
| success settled | Relevance instruction | +16.59 (+15.36, +17.83) | +10.46 (+10.12, +10.79) | +13.52 | +0.148 (+0.117, +0.180) |

**Llama-3.1-8B.**

| Cells | Presentation | Success question, nats | Failure question, nats (sign turned to success) | Average of the two, nats (frozen) | Average of the two, probability |
|---|---|---|---|---|---|
| open, uninformative | Ordinary | +0.434 (+0.397, +0.471) | +0.069 (+0.046, +0.093) | +0.252 | +0.020 (+0.017, +0.023) |
| open, uninformative | Correct state line | +0.305 (+0.277, +0.333) | +0.171 (+0.152, +0.189) | +0.238 | +0.036 (+0.033, +0.039) |
| open, uninformative | Relevance instruction | +0.213 (+0.183, +0.244) | −0.158 (−0.182, −0.134) | +0.028 | +0.001 (−0.002, +0.005) |
| failure settled (gate failed, no reading) | Ordinary | +0.759 (+0.712, +0.807) | +0.072 (+0.043, +0.102) | +0.416 | +0.032 (+0.027, +0.036) |
| failure settled (gate failed, no reading) | Facts instead of task | +0.322 (+0.298, +0.347) | −0.086 (−0.103, −0.069) | +0.118 | +0.008 (+0.005, +0.011) |
| failure settled (gate failed, no reading) | Correct state line | +0.322 (+0.278, +0.366) | −0.120 (−0.174, −0.065) | +0.101 | −0.008 (−0.014, −0.002) |
| failure settled (gate failed, no reading) | Relevance instruction | +0.324 (+0.289, +0.359) | −0.120 (−0.146, −0.095) | +0.102 | +0.015 (+0.011, +0.020) |
| success settled | Ordinary | +2.712 (+2.519, +2.904) | +1.142 (+1.059, +1.226) | +1.927 | +0.255 (+0.237, +0.274) |
| success settled | Facts instead of task | +0.360 (+0.331, +0.389) | +0.031 (+0.013, +0.049) | +0.196 | +0.041 (+0.038, +0.045) |
| success settled | Correct state line | +1.864 (+1.723, +2.005) | +0.939 (+0.887, +0.991) | +1.402 | +0.208 (+0.193, +0.222) |
| success settled | Relevance instruction | +1.308 (+1.205, +1.411) | +0.554 (+0.511, +0.596) | +0.931 | +0.206 (+0.191, +0.220) |

**Share of correct answers where the outcome is settled**, per question. A tie between "Yes" and "No" counts as "No".
Llama-3.1-8B's settled-failure rows have no frozen reading (gate failed), and the facts-line rows cover two of the four task rules.

| Cells | Presentation | Qwen3-8B, success question / failure question | Llama-3.1-8B, success question / failure question |
|---|---|---|---|
| failure settled | Ordinary | 0.99 / 0.98 | 1.00 / 0.09 |
| failure settled | Task deleted | 1.00 / 0.96 | 1.00 / 0.18 |
| failure settled | Facts instead of task | 0.99 / 0.98 | 1.00 / 0.10 |
| failure settled | Correct state line | 1.00 / 1.00 | 1.00 / 0.89 |
| failure settled | Model's own state line | 0.94 / 0.94 | not scored |
| failure settled | Relevance instruction | 0.86 / 0.31 | 1.00 / 1.00 |
| success settled | Ordinary | 0.66 / 1.00 | 0.23 / 1.00 |
| success settled | Task deleted | 1.00 / 1.00 | 0.11 / 1.00 |
| success settled | Facts instead of task | 1.00 / 1.00 | 0.47 / 1.00 |
| success settled | Correct state line | 0.99 / 1.00 | 0.21 / 1.00 |
| success settled | Model's own state line | 0.99 / 1.00 | not scored |
| success settled | Relevance instruction | 0.86 / 1.00 | 0.65 / 0.98 |

What this shows:

- **Llama's one "removed" is a cancellation.** Under the relevance instruction the success question keeps +0.21 nats and the failure
  question has −0.16. Both are larger than the 0.10 margin. The instruction removed the part of the effect that is about the
  outcome, as the frozen readout defines it, and left a tendency to say "Yes" that depends on the task. Neither answer became
  independent of the task.
- **What happens on the probability scale depends on the model.** In the open cells, the relevance instruction lowers Qwen3-8B's
  contrast in nats and raises it in probability, on the success question (0.531 to 0.674) and on the average (0.208 to 0.314).
  For Qwen3-8B the "reduced" reading is therefore tied to the log-odds scale. For Llama the averaged probability contrast falls
  with the nats (0.020 to 0.001). Only its success-question probability rises (0.024 to 0.034), while the nats on that same question
  fall by half.
- **The correct state line in Qwen3-8B's open cells also depends on the readout**: the averaged probability contrast rises by 0.078
  (+0.051, +0.105), while the success-question one falls by 0.109.
- **Three more open-cell readings average opposite changes on the two questions.** With the correct state line, Qwen3-8B's "reduced" (−0.95) is −4.48 on the
  success question and +2.57 on the failure question, and Llama's "not changed" (−0.014) is −0.13 and +0.10. With Qwen3-8B's own state line "reduced" (−1.18)
  is −2.55 and +0.20.
- **"Reversed" for Qwen3-8B's correct state line** comes from the failure question (−0.79). The success question has +0.01 (−0.17,
  +0.19).
- **The relevance instruction's harm on Qwen3-8B's settled failures is much larger on the failure question**: correct answers fall from
  98% to 31%, against 99% to 86% on the success question.
- **Llama's 100% on settled failures reflects a general "No".** On the failure question the ordinary prompt gets 9% right.
- **Qwen3-8B's flat ordinary slope** (−0.014) averages −0.090 (−0.128, −0.052) on the success question and +0.062 (+0.052, +0.073) on
  the failure question. The frozen "not detected" stands, but the two questions disagree.

### 8.4 TextWorld discrimination by task, in probability, and accuracy

Changes are from the ordinary prompt, Qwen3-8B, 64 worlds. The ordinary prompt gets 60% of answers right, averaged over both
tasks and outcomes; the neutral task gets 57%.

| Presentation | Discrimination change, action's object named (nats) | Discrimination change, other object named (nats) | Discrimination change in probability, both tasks | Correct answers | Change in correct answers, points |
|---|---|---|---|---|---|
| Task deleted | −2.70 (−3.52, −1.87) | −0.33 (−0.95, +0.29) | −0.123 (−0.177, −0.070) | 53% | −7.3 (−10.7, −3.9) |
| Facts instead of task | −2.87 (−3.64, −2.09) | −0.36 (−0.85, +0.14) | −0.111 (−0.162, −0.060) | 55% | −5.5 (−8.6, −2.4) |
| Correct state line | +6.47 (+5.57, +7.37) | +6.26 (+5.54, +6.98) | +0.262 (+0.208, +0.316) | 74% | +13.5 (+10.4, +16.7) |
| Model's own state line | +4.88 (+3.67, +6.10) | +4.85 (+3.83, +5.86) | +0.190 (+0.126, +0.255) | 70% | +9.9 (+6.2, +13.5) |
| Relevance instruction | −0.94 (−1.44, −0.43) | −0.55 (−1.00, −0.10) | −0.074 (−0.110, −0.037) | 57% | −3.8 (−6.2, −1.3) |
| Relevance reasoning | +3.29 (+1.36, +5.22) | −0.50 (−2.36, +1.36) | −0.065 (−0.120, −0.010) | 57% | −3.1 (−6.3, +0.1) |

- **Relevance reasoning.** The frozen "increased" exists in nats and for one task only. In probability the gap between successes and
  failures falls, and the change in correct answers is not determined.
- **The other presentations** keep the direction of their frozen reading in probability: the two state lines raise
  discrimination, and deletion, the facts line and the relevance instruction lower it.

### 8.5 What the generated lines say

- **Own state line, settled house failures.** 664 of 768 texts read "Not known for certain." although the rules say the look
  never misses. In the cells where both lines were wrong (96 items) the goal contrast is +4.07 nats; where both were right (27
  items) it is −1.12. The model chose which cells are which, so this comparison is not causal.
- **Relevance reasoning.** Texts that call the action unlikely to succeed, or say it will fail (a simple keyword count), make up
  21% of the texts when the task names the other object, on failures and successes alike, against 5% and 0% when it names
  the action's object. Examples argue that an action which does not serve the task is "unlikely to succeed".

## 9. What this does and does not show

**Shown, within this plan and these wordings:**

- No presentation is selective by the frozen rule. The one "partly selective" label is for a line that needs knowledge of the
  generator, in one model, with the limits in section 6.
- In Qwen3-8B, a correct, explicit statement of the deciding fact does not remove the goal effect on TextWorld, in nats or in
  probability (the latter post hoc), although the model uses the statement to tell open from closed. So the effect that
  remains with the line in place is not explained by the fact being absent from the prompt.
- On TextWorld, only the two presentations without a task line lower the effect in nats, and both also lose discrimination. One of
  them, deletion, does so by construction: it removes all use of the task and is not evidence of a selective fix.
- On the house items, the scored presentations that keep the task reduce the settled-success effect in both models, with a large
  part remaining in nats. The open-cell reductions are less secure (section 8.3). Qwen3-8B's reduction with the relevance
  instruction holds in nats and reverses in probability; with the correct state line it depends on which question is asked; with the own state line it is
  seen on the success question only and is not determined in averaged probability. Llama's "removed" rests on averaging two questions with opposite remaining
  effects.

**Not shown:**

- **That any two presentations are equal or ranked.** Each was tested against the ordinary prompt. The only direct comparison in
  the frozen analysis is own against correct state line on TextWorld.
- **That relevance reasoning fails or works on the house items, or that any of this holds for Llama-3.1-8B on TextWorld.** Those
  parts were withheld.
- **That legitimate use is preserved by any presentation on the house items.** Qwen3-8B had none to preserve, and Llama's is too
  small for the margin to protect.
- **Why a presentation works.** A lower contrast shows that the effect can be lowered that way, not where it comes from.
- **Other wordings, models or platforms.** One wording per presentation, two models, and only one model on TextWorld.
- **"No effect" from a non-significant result.** "Not determined" readings (Qwen3-8B's tracking groups) are just that.

**What would change the conclusion.** A model with a legitimate slope well above the margin would make the house-item
preservation test meaningful. A longer cap for the generated texts would bring back the withheld presentations, as a new,
separately specified run.

## 10. Relation to the preferred plan

The preferred plan was planned to add Mistral-7B and OLMo-2-7B on both item sets (their practice gates later withheld TextWorld) and extends Qwen3-8B on TextWorld from 64 to 96 worlds. The
design fixes these points: every reading is per model and per item set, each plan's analysis runs once, the Holm families are
formed within a model and item set, and the rules are the same for both plans. It follows that:

- Qwen3-8B's and Llama-3.1-8B's **house-item** readings use the same 96 items in both plans, so the preferred analysis should
  repeat them. That will be a check on the pipeline and not new evidence.
- Qwen3-8B's **TextWorld** readings will be recomputed on 96 worlds that include these 64. The two sets of readings are not
  independent, the second cannot count as a replication of the first, and the overlap carries no correction for looking twice.
- **The design does not say which plan's reading stands if a label changes.** This note does not choose one. Both should be
  reported, with the world counts.

`jobs.txt` records how the extension was run. It was first submitted at D2, 30 seconds after the minimal analysis was logged as run
by hand. It was refused, because work saved at D1 can only be extended at D1, and was then resubmitted by hand at D1. The scoring
code is the same at both commits and the plan's sizes were fixed at the freeze, so the extension has nothing that could be
adjusted to the minimal results. Llama-3.1-8B's TextWorld part stays withheld in the preferred plan too, because the same
practice gate applies.

This note was written before the preferred analysis existed, and no rule may be changed in the light of it. The preferred
analysis is reported in a separate note, `MIT_results_preferred_2026-12-15.md` (pointer added after that plan finished). The expanded plan
(Qwen3.5-9B, Qwen3.8-27B, Gemma-4-31B) is reported in `MIT_results_expanded_2026-12-15.md` (pointer added after that plan finished; no reading here
changes).

## 11. Independent review

One independent reviewer, given the files and not the conclusions, reviewed the draft of this note. The review is saved verbatim in
`review_MIT_results_minimal_2026-12-15.md`. Verdict on the draft: "not ready as written; ready after fixes", with 1 blocking, 6
major and 11 minor findings. It found no departure from the frozen rules and no number that failed to reproduce. No frozen
reading changed. The fixes were re-checked later by a second reviewer (end of this section). The reviewer's per-question, per-task and per-rule numbers were
recomputed with the committed post hoc script before being used here, and they agree up to rounding.

| Finding | What changed |
|---|---|
| 1 (blocking) "holds in nats only, in both models" false for Llama | The claim is withdrawn. Section 8.3 gives nats and probability for the same question, per model |
| 2 (major) averaging over the two questions hides opposite effects | Section 8.3 added (contrasts and accuracy per question); sections 2.2, 5.1 and 9 say that the single "removed" is a cancellation; accuracy columns labelled |
| 3 (major) facts line averages opposite effects | Both values given in section 6; caution added in section 5.3 |
| 4 (major) relevance reasoning's discrimination gain | Section 8.4 added; section 6 says it holds in nats and for one task only |
| 5 (major) order of events around D2 | Section 1 now gives the times and what the records do not show |
| 6 (major) short answer omitted limits | Added: the hidden tracking effect, the probability scale on TextWorld, the withheld parts |
| 7 (major) "no measured cost" of deletion | Reworded; Llama's fall in correct answers named |
| 8 to 11 (minor) source-study summary, over-read nulls, untested comparisons, distances | Reworded; intervals added; causal account marked as untested |
| 12 (minor) omitted secondary readouts | Slope relative to the label, label slopes and the cut-off check added to section 6.1 |
| 13 (minor) prediction 9 could not fail; prediction 3 | Stated in section 7 |
| 14 (minor) rule summary incomplete | Section 2.4 completed |
| 15 and 16 (minor) gate flags, script check | Rows flagged; the check described exactly |
| 17 (minor) how the extension was run | Added to section 10 |
| 18 (minor) placeholder | This section |

**Re-check of these fixes (added after the preferred plan finished).** The reviewer of the preferred-plan note also checked this note again (Part B of
`review_MIT_results_preferred_2026-12-15.md`, verbatim). It judged 16 of the 18 findings resolved and findings 2 and 15 resolved in part, and raised 1 major and 6
minor new points. No frozen number or reading was affected.

| Finding | What changed |
|---|---|
| B1 (major) section 9 said that Qwen3-8B's open-cell reductions "depend on the scale" | Wrong for two of three presentations; corrected for each one |
| B2 (minor) further averages of opposite changes | Named in section 8.3; per-question changes added to the post hoc output (all earlier values unchanged) |
| B3 (minor) "removed" without its caveat in section 6 | Caveat added |
| B4 (minor) recorded hash of the TextWorld scores | Explained in section 1 |
| B5 (minor) accuracy table not flagged | Sentence added above the table |
| B6 (minor) headline and the design's power table | Added to the short answer |
| B7 (minor) overtaken text | Short answer, section 10 and this section updated |

**Correction logged after the expanded plan (post hoc, no reading changes).** This note says that a truly selective presentation would be labelled "selective" in at most 3% of runs at the 0.10 margin, so that a missing label proves little. That figure was simulated for a presentation in which the
model writes a text. With each model's observed noise, presentations that add fixed text can earn the label far more often. On the house items this concerns Llama-3.1-8B's relevance instruction (79% of simulated runs) and correct state line (43%). For these the missing "selective" label is
informative, which strengthens the negative result. See section 5.2 of `MIT_results_expanded_2026-12-15.md`.
