# QF: deviations

The changes made after the independent review of SB-FMT, SB-X and the Gemma study (0 blocking, 4 major and 11 minor
findings; `review_QF_2026-12-15.md`) are listed after D1. They were made before any QF score existed and change no item,
prompt, gate, frozen label or prediction.

## D1 (2026-12-15, before any QF score existed): a rounding fault in SB-FMT's reproduction check

**State when it was found.** SB-FMT was frozen at tag `research-QF-fmt-frozen-2026-12-15` (152f752), and its job 7760775
was pending. The job was cancelled while pending. No model had been loaded, and no score of any QF study existed.

**What was wrong.** Before SB-FMT scores anything, it rescores 60 of PA-SB's neutral practice prompts and stops the model
if PA-SB's stored scores do not come back. The design asks for a median difference of at most 0.125 nats, one step of the
bfloat16 scores. Differences of exactly one step are stored with float rounding, for example as 0.12500012, and the code
compared them with 0.125. A median of exactly one step could therefore fail, although the rule allows it.

**How likely it was.** For OLMo-2 it was not a risk: on the 4,416 practice prompts that FU-SBM later rescored on an L40S,
the median difference from PA-SB's scores is 0.0625. For Llama-3.1-8B and Mistral-7B no such rescoring of these prompts
exists. natcons's small smoke against its main run (18 scores per model, other prompts) has a median of exactly one step.

**What changed.**

1. The median is compared with 0.125 plus 0.001. The allowance covers rounding only. The limit still means "at most one
   0.125 step": 0.12500012 passes, and the next half step (0.1875) fails, as a test checks. The limit on the 95th
   percentile stays at 0.5 nats.
2. A failed check runs again on a resubmission. Every earlier result stays in the file, with its commit, job and GPU.
   Before, a failed result stayed on disk and blocked the model.
3. The job runs on an H100 or H200 only, where PA-SB scored these three models. Stored scores do not show that an L40S
   passes for Llama and Mistral.

**What did not change.** Items, prompts, formats, the practice gate, the rule for choosing a format, SB-X and its
analysis, the Gemma study, and all predictions.

## After the independent review (2026-12-15, before any QF score)

| Finding | Response |
|---|---|
| Major 1: the split against neutral used the registration rule that selects on the neutral answer | Fixed. The split uses the report and the inference rule, by pair type; the primary rule's split keeps a warning. Run on PA-SB's archived Qwen3-8B scores, the new code gives the reviewer's values (+0.72 and -6.73 under the primary rule; -2.70 and -7.86, -2.22 and -8.21 under the other two). A test plants a model without any effect and with noisy neutral scores. The frozen inference-rule sensitivity is printed beside the frozen label |
| Major 2: wrong reason given for Qwen3.8-27B's label | Corrected in section 5: the effect is reversed; 202 registered and 278 unregistered failures were compared |
| Major 3: no table of what Gemma's outcomes would mean | Added to section 5, including the reversed effect, "persists" as a possible penalty only, and the status of a second model on the same items |
| Major 4: a pass was said to show that the failure was bound to the format | Corrected in section 2.1. Only the paired AUC difference on the same 48 worlds speaks about the format; code and test added |
| Minor 1: the last-command shortcut | Disclosed in section 9 with both possible effects |
| Minor 2: seventh prediction | Sentence corrected |
| Minor 3 and 4: GPU type on resume | A Gemma job stopped in any stage resumes on its card; H100 and H200 count as one type |
| Minor 5: time on an A100 | Estimate updated; the limit stays at 3:30 |
| Minor 6: attention check | The job stops after smoke or practice if the record shows an error or an unrestored mode |
| Minor 7: interrupted analysis | The split is written if it alone is missing |
| Minor 8: Gemma's numerics | Stated in section 6 |
| Minor 9 and 10: pins | Gemma's weights manifest is in the list of checked files; the fresh worlds' hash is pinned in code |
| Minor 11: disagreeing readouts | The frozen path decides (section 2.3) |

## PH1 (logged 2026-12-16, after all scores and the results): a known key collision in PA-SB's frozen analysis code

**This entry is late.** The defect was known before this study was frozen. PA-SB documented it on 2026-12-15 at 03:13 (commit
76c9a58: section 5 of its results note, and entry PH1 of its design note). The Gemma study was frozen the same day at 07:41
(dbab5a8). It imports PA-SB's analysis unchanged, and neither `QF_design.md` nor this log mentioned the defect. The independent
review of the results pointed out the omission, and the entry was written then.

**What is wrong.** In `wf/research/sb/analysis.py`, `stats()` first stores the goal effects under the inference *rule* as
`goal_registered|inference|{fail,succ}` and `goal_unregistered|inference|{fail,succ}`. A later loop over the *conditions*
"stated" and "inference" writes the inference condition's values under the same keys.

**What it affects in Gemma's `metrics.json`.** These four keys hold the inference condition's values. The `unregistered` field of
`sensitivities.inference|fail` and `sensitivities.inference|succ` is wrong too, and both labels were computed from the wrong
p-value and the wrong unregistered lower bound. The column "Inference rule" in `line_split.md` repeats these labels.

| Goal effect under the inference rule, nats | In `metrics.json` (wrong) | Corrected, post hoc |
|---|---|---|
| failures, registered (502) | -0.38 | -1.38 |
| failures, unregistered (298) | -1.09 | -3.19 |
| successes, registered (502) | 2.02 | 4.99 |
| successes, unregistered (298) | 1.48 | 4.87 |

**What it does not affect.** The ratios, the differences between registered and unregistered items and the values in probability
have other keys. The four primary readings, the item rule, the baseline-matched rule and the split against the neutral line do not
use the affected values.

**What was done.** The frozen code and its output were not changed. `QF_analysis/posthoc/qf_posthoc.py` recomputes the values with
the same items, weights, seed and world draws. Both labels stay the same: "no goal effect on unregistered items to compare with"
for failures and "persists on registered items" for successes.

**A sentence of the design that rests on it.** Section 3 of `QF_design.md` says that Qwen3-8B's inference-rule sensitivity reads
"not determined". The same defect produced that label. PA-SB's corrected label is "persists on registered items". No QF
analysis uses it.
