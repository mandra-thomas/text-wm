# PB-E3-SOWN: the same-information run's own excess as a test of the box-blind learner (record)

Status: sections 0 to 3 (question, predictions, rule, disclosure) and the script `scripts/research/pb_e3_sown.py`
were written and pushed on `research/PB-E3` before any S-run score on this subset was opened. Written 2026-12-22.
Section 4 is added after the one run. This is a **test of a prediction made after the data existed but before this
subset was read**: B2's S runs were trained and scored on 2026-12-13, and the two predictions come from the PB-E3-CS
record (section 5), which computed them from the learners' definitions without reading any score.

## 0. Question

The PB-E3-CS record found that the differenced quantity E3b-0 analysed (a mixture run's excess minus the
same-information run's) cannot tell an exact learner from a box-blind (coarse-state) learner. It named the
same-information run's own, undifferenced excess as the clean separating quantity. An exact learner of the
same-information player's data has zero excess on every probe, because that player chooses from the transcript alone,
so once the full history is known the task line carries no further information about the outcome. A learner that
conditions only on SC's box-blind class C1 (goal relation plus the multiset of past events with box numbers erased)
has excess $c_S$, because the player's choices depended on the box numbers the class erases.

The test is made in world LR1 only. In LR1 the interventional difference between the two task lines is zero on every
probe, so the excess is the model's log-odds difference alone. In LR9 a box-aware model that ignores the task line
already produces an apparent effect (slope 0.25 on $c_S$), so LR9 cannot carry the test (CS record, section 5, review
finding M4).

## 1. Data, statistic and predictions

**Data.** B2's same-information runs (`B2/runs/OLMo-2-0425-1B/LR1/S/seed{3..14}/scores_final.jsonl` in
`text-wm-runs-archive/research_2026-12`), each checked against `MANIFEST_B2_2026-12-13_2105.sha256`; the probe file
`B2/probes/probes.jsonl`, whose SHA-256 must begin `39bb76e7`; rows with `tag_mode` "none". Probes: the 900 uncertain
random-tester probes of LR1 (RAND, the probe list of `PB_E3_analysis/per_probe_patterns.jsonl`), restricted to
history lengths 1 to 5 (785 probes).

**Per-probe excess** (as in OP0 section 6 and E3b-0). With $L$ the stored `L_full` and $q_{\text{int}}$ the probe's
interventional success probability,

$$e = [L(\text{aligned}) - L(\text{other})] - [\operatorname{logit} q_{\text{int}}(\text{aligned}) - \operatorname{logit} q_{\text{int}}(\text{other})].$$

**Statistic.** Per seed, the unweighted mean of $e$ over the 785 probes; then the mean over the 12 seeds with a 95%
$t$ interval (11 degrees of freedom).

**Predictions.** The exact learner predicts a mean excess of exactly 0. The box-blind learner predicts the mean of
$c_S$ over the same 785 probes, 1.119 nats (computed from `CS/cs_per_probe.jsonl`; 1.1190, matching the CS record's
table in section 5). Both are predictions of a perfect learner of the respective state; neither allows for imperfect
learning.

## 2. Rule (E3 style, applied mechanically)

Let the interval be the 95% $t$ interval of section 1.

- "box-blind supported" if the interval contains 1.119 and excludes 0;
- "exact supported" if it contains 0 and excludes 1.119;
- "neither" if it excludes both;
- "not determined" if it contains both.

**Descriptive, no rule attached** (computed by the same script, reported beside the reading): the mean excess at
length 0, where both learners predict exactly 0, as a check for a history-independent naming bias; the observed mean
by history length beside the box-blind prediction per length; the per-seed slope of $e$ on $c_S$ with one intercept
per length (exact learner 0, box-blind learner 1; the CS record's section 5 form); and the observed mean on the probes
where $c_S$ is below 0.05 against the top tenth of $c_S$.

**What the reading can and cannot show.** A "neither" reading with an interval between the two values is what a
partially box-blind learner, or an imperfect learner of either kind, would give; the rule does not grade it further.
A mean excess can also come from a history-independent preference for the task line that names the queried object;
the length-0 value and the slope are the guards against that, and they are descriptive. The CS record's further
caution stands: $c_S$ correlates at −0.95 with the exact step-local pattern, so a positive slope excludes the exact
learner and history-independent biases but not every structure-dependent departure.

## 3. What is already public about S's excess (disclosure)

`B_results.md` (section 6.2, table "Excess E") reports the same-information arm's excess at LR1 as +0.14 nats (95%
interval +0.06 to +0.22), with theoretical excess 0, over all unsettled probes, and repeats it in the dose curves.
That is a different probe set from this one (it is not restricted to RAND's random-tester probes or to lengths 1 to 5)
and, as far as this record knows, may come from B's rather than B2's runs. The task packet that commissioned this test
quoted the +0.14 figure, and I read that table line before writing this record, so the predictions and rule were
written with that value known. It cannot have tuned them: both predicted values are fixed by the learners'
definitions and were already committed in the CS record (section 5, `CS/cs_separation.json`) before this note. It does
mean the outcome was foreseeable: a level near 0.14 on unsettled probes makes a level near 1.1 on this subset
unlikely unless the subset differs sharply. Also public, and involving S only through differences: E3b-0's M10-minus-S
values and OP0 section 6.1's P-minus-S values. No file found on this branch reports S's own excess on RAND lengths 1
to 5 (searched `notes/research/` and `PB_E3_analysis/`), and no S-run score file was opened for this record before it
was pushed.

## 4. Result (added after the one run; sections 0 to 3 pushed first in 45d8e35)

**Run.** `scripts/research/pb_e3_sown.py` as pushed in 45d8e35, unchanged, run once on the laptop (it needs the
project environment's scipy; the first call with the system Python stopped at the import, before any file was read).
The probe file's SHA-256 begins `39bb76e7faa06422`; all 12 score files matched `MANIFEST_B2_2026-12-13_2105.sha256`.
The interventional difference is 0 on every one of the 785 probes, as stated. Output:
`PB_E3_analysis/SOWN/sown_result.json`, console log `SOWN/run.log`, checksums `SOWN/SHA256SUMS`.

**Primary.** The 12 seeds' mean excess over LR1 RAND lengths 1 to 5 is 0.048 nats, 95% $t$ interval 0.023 to 0.072
(seed standard deviation 0.039; 11 of 12 seeds positive). The exact learner predicts 0 and the box-blind learner
1.119. The interval excludes both, so **the rule's reading is "neither"**.

**Descriptive (no rule).** The excess at length 0, where both learners predict exactly 0, is 0.056 (0.004 to 0.108),
the same size as on lengths 1 to 5. By length, the observed means for lengths 1 to 5 are 0.048, 0.046, 0.036, 0.038
and 0.068 nats against box-blind predictions of 0.62, 1.00, 1.31, 1.26 and 1.26. The per-seed slope of the excess on
$c_S$, with one intercept per length, is 0.008 (−0.006 to 0.022; 8 of 12 seeds positive), against 0 for the exact
learner and 1 for the box-blind one. On the 484 probes where $c_S$ is below 0.05 the observed mean is 0.040 (0.005 to
0.075); on the top tenth of $c_S$ (80 probes, predicted 3.26 nats) it is 0.074 (0.036 to 0.111).

**Interpretation.** The mechanical reading is "neither", and it is reported as such. The reason the interval
excludes 0 is a small offset of about 0.05 nats that is present at length 0 and is flat across lengths and across
$c_S$; it is what a history-independent preference for the aligned task line would give, and neither learner
predicts it. The box-blind learner's distinctive prediction, an excess that grows with $c_S$ and reaches about 3 nats
on the top tenth, is absent: the slope is 0.008 with an upper limit of 0.022, so at most about 2% of the box-blind
learner's dependence on the erased box numbers appears in this run. On this quantity the 1B same-information model
behaves like an exact (box-aware) learner plus a small constant bias, not like the box-blind learner C1.

**Limits.** This is one world (LR1), one coarse state (C1) and one model family (B2's OLMo-2 1B same-information
runs). A learner that keeps some box information lies between the two predictions; the slope bounds only dependence
of the C1 kind. The S run shows how a model trained on same-information data conditions on history; it does not show
directly how the M10 or P runs do, which are different models, though they share the architecture, the world and the
training size. $c_S$ correlates at −0.95 with the exact step-local pattern, so the near-zero slope also says the S run
shows no step-local-shaped departure here. The test was a prediction made after the data existed but before this
subset was read, and the public +0.14 offset on all unsettled probes (section 3) made a level near 1.1 unlikely
beforehand. The slope and length-0 readings were stated in advance as descriptive and carry no rule.
