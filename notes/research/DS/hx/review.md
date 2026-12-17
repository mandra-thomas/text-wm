# Review of the HX explanatory report

Independent review of `notes/research/DS/hx/report.md` against `notes/research/DS/11_hx_spec.md` (claim rule, line 96), `wf/research/ds_pa/analyze_hx.py`, `tests/test_ds_hx.py`, `notes/research/DS/hx/metrics.json`, and the frozen metrics the report cites. Section 9 contains seven numbered sentences, not ten.

The margin-to-tau rule does not support a mechanism for the cross-model harm. Its only even-half confirmation is Gemma’s “neither.” The policy-curve story and the failing-logit story are after the fact. One of them selects the arm that agrees.

## Major

1. **Mechanisms the claim rule does not allow.** `11_hx_spec.md` line 96: a mechanism is supported only if “Predictions from dev” stated it and the even half, or the predeclared transfer check, agrees. Predictions from dev stated benefit for Mistral and neither for the other three, and neither for house and withlist harm. Qwen3.5-9B’s even-half pv10 fail change is +0.423 [0.192, 0.667] (`hx/metrics.json` `halves_pv10_fail.even`), so “neither” fails. That failure does not license a replacement mechanism. The report still states these:
   - `report.md` line 122: “A lower tau accepts more candidates and those two classes lose their room.” `analyze_hx.py` builds reversal classes for pv10 and argmax only. There is no pv20 class table. Frozen pv20 fail reversals are 61/73 (`dsq_depdag/metrics.json`), which does not identify fallback or inflation. The sentence is unsupported.
   - `report.md` line 124: “The regret drop is the argmax reordering, not the mere absence of a tuned threshold.” The L>0 contrast is a predeclared curve point and is numerically right (regret +0.293 [0.147, 0.453] versus argmax −0.253 [−0.467, −0.040]). The dev rule did not predict reordering as the mechanism.
   - `report.md` line 128: “The large vg10 gap is the FPR10 accepted set, not a property of every aware policy.” Same status. The cited levels match the frozen file (vg10 regret +0.700 [0.527, 0.880]; pv10 regret +0.180).
   - `report.md` line 158: “so a pure location shift is not the whole DepDAG gap.” State-mean 2.613 and global-mean 2.580 are above the failing restore 2.153 and above blind 2.380. Those levels match `hx/metrics.json`. The “so” is a mechanism the dev section did not state. The preface that other patterns are post hoc does not make these sentences supported.

2. **The failing-only restore is the arm that agrees.** `report.md` line 134: “The DepDAG pattern, in which putting failing actions back on the blind logit removes the regret gap, does not appear on withlist.” Two predeclared DepDAG arms disagree with that pattern (`diagnostics_pv10` and `interactions_pv10` for `qwen3.5-9b`):
   - `not_goal_chain` also beats the matched sham and the four global nulls: regret 2.360 [2.133, 2.593], extra removed 0.507.
   - `failing_or_useful` restores every failing score and raises regret from 2.560 to 3.340. It does not beat its sham (extra −0.167).
   Section 5 records both. Line 134, and sentence 5 read as the pattern, do not. Sentence 5’s own numbers for the failing arm and the working arm match the JSON, and the sentence says the restore was not predicted. It does not survive as the DepDAG pattern.

## Minor

1. **Wrong frozen benefit total.** `report.md` line 83: “frozen totals 115 and 122 benefits against 127 and 71 harms.” Mistral 127/115 matches `dsq_depdag/metrics.json`. Qwen3-8B is 71 harmful and **123** beneficial, not 122. The class row on line 81 sums to 123: fallback contributes the missing benefit, `(30/1)`, and other is `(0/122)`. Line 53’s claim that the class counts sum to the frozen totals is true; the “122” in line 83 is not.

2. **Gemma’s full-sample interval is the comparison left out.** The even half is the predeclared confirmation half, and the report does not switch to the odd half. `full_sample_confirms_locked` is false for Gemma. Frozen pv10 fail is −0.140 [−0.247, −0.040], which excludes 0. `report.md` line 120 gives “−0.140 at 0.10” and no interval. Line 160 states the odd half and says the even half agrees with “neither.” The full-sample interval the spec said to report beside the halves is absent. Sentence 2 remains correct for the even half (estimate −0.141, CI [−0.308, +0.013], `prediction_confirmed` true).

3. **Neutral is not reported beside aware.** `hx_context_packet.md` lines 16–17 require that. The report never uses the word. No section-9 aware number is thereby false. The omitted frozen contrasts cut in different directions: DepDAG Qwen3.5-9B `neutral−blind` pv10 fail is −0.053 [−0.167, +0.060], while aware fail is +0.507 [0.333, 0.680]; withlist Mistral `neutral−blind` pv10 fail is +0.171 [+0.014, +0.343], so sentence 7’s Mistral withlist harm is not the only task-line contrast above 0. Line 47’s “task line” sentence is the aware−blind margin contrast, which matches the paired JSON, and is not a neutral split.

4. **Stage 1b mixes two state sets.** `report.md` line 138. In `ds_existing_data_metrics.json` `net_cost_stage1b_7models`, the pv fail figures match `fullinfo_regret_all_2973_states` (Qwen3.5-9B +0.5746, CI 0.291 to 0.866; Mistral +0.1343, CI −0.007 to 0.276). The veto-gain figures match `belief_regret_2948_states` (Qwen3.5-9B +0.5554, CI 0.311 to 0.838; Mistral +0.5498, CI 0.364 to 0.739). The sentence names belief regret for veto and does not name full-info for pv. The belief-set pv fail changes are +0.545 [0.261, 0.836] and +0.127 [−0.015, 0.269]. The digits in the report match a real key. They are not one population.

## Holds

- Constants in `analyze_hx.py` match the spec: `MARGIN_NAT = 0.5`, even-half hash, class priority fallback then inflation then suppression then other. `tests/test_ds_hx.py` checks those classes against `dev_features.json`. No second threshold appears.
- Reproduction: `hx/metrics.json` has 40 matching DepDAG point estimates. Spot checks of pv10, pv20, pv0, argmax, and vg10 fail and regret, including the intervals quoted in section 9, match `dsq_depdag/metrics.json` at the report’s rounding. House pv10 matches `dsq_house_d1/metrics.json`, including the identical Qwen3-8B and Gemma estimates −0.01875 [−0.050, 0.006].
- Withlist tau source: `notes/research/DS/dspa_withlist_interim/metrics.json` is not in the tree. Every tau the run used equals `dspa_withlist/metrics.json` `calibration.*.tau_fpr10` (Mistral 6.0 / 5.671875, Qwen3-8B 9.15625 / 8.390625, Qwen3.5-9B −0.140625 / −0.359375, Gemma 10.03125 / 9.21875). That file’s dev block is 60 games and 2857 candidates. Fail point estimates and intervals match it. Regret does not: the eight anchor mismatches are exactly the withlist regret rows. Confirmatory candidates are 6325, of which 3114 have no `regret` field.
- Gemma’s withlist score keys equal Mistral’s (36,728 keys, 9,182 finite aware scores, 0 missing). Inclusion matches the spec’s coverage rule. The packet’s “incomplete Gemma” line is not the state of these files.
- Qual copies overwritten by the confirmatory directory do not change the dev class. Blind keys differ for Mistral (981 of 2005; median absolute gap 0.094 nat) and Qwen3-8B (1,964 of 2005; median 0.297). Qwen3.5-9B and Gemma agree. Restoring the qual-directory blind scores moves the blind margin by +0.005 nat (Mistral, 3.275 to 3.280) and −0.020 nat (Qwen3-8B, 12.733 to 12.713). Aware near-tau fractions do not change, because aware qual scores exist only in `conf_depdag`. Classes stay benefit, neither, neither, neither. The merged blind taus match frozen `tau_fpr10`; the qual-directory blind taus do not (Mistral 5.5625 versus 5.53125; Qwen3-8B 4.078 versus 3.8125).
- Non-additivity: `(2.560 − 3.340) − (2.560 − 2.15333) − (2.560 − 3.800) = +0.05333`, the stored `failing_plus_useful` interaction. The report’s +0.053 follows. Goal-chain interaction −0.28667 is the report’s −0.287.
- “Beats the sham” is applied only when aware pv10 regret exceeds blind regret (`analyze_hx.py` line 736), which is spec line 79. Only Qwen3.5-9B meets it on DepDAG. The other extras are still stated and match the JSON: +0.113, +0.047, −0.060. Gemma’s negative extra is not dropped. On withlist, Qwen3.5-9B’s aware regret does exceed blind, the failing restore does not beat the sham (extra −0.729), and the fail rate rises from 4.121 to 4.486.
- Paired contrasts in section 3 match `depdag.paired`, including useful up-crossing −0.118, −0.164, and +0.038, each interval excluding 0. Mean signed aware pivotal distances are +0.30, +0.47, +6.38, and +38.39, all positive, so “closer to tau” matches the signed contrast. No slope and no pooled model effect are fit. Qwen3-8B’s even-half benefit (−0.449 [−0.705, −0.205]) is stated in section 10 and is not used to retune.

## Section 9

Seven sentences are in the section.

| # | Survives | Why |
|---|---|---|
| 1 | yes | Classes and the “no house / no withlist harm” prediction match the spec table and `dev_features.json`. |
| 2 | yes | Even-half confirmation is true only for Gemma. The Qwen3.5-9B even-half fail interval matches, and the sentence says that harm was not predicted. |
| 3 | yes | Each estimate and interval matches `dsq_depdag/metrics.json`. |
| 4 | no | The counts match the class table and the frozen reversal totals. “Carried by 122 suppression swaps” is a mechanism the claim rule does not allow. |
| 5 | yes, as a labeled post-hoc measurement | The failing-arm and working-arm numbers match, and the sentence says the restore was not predicted. It is not a supported mechanism, and it is not the only arm that beats the sham. |
| 6 | yes | The three margin-change intervals and the Mistral pivotal-distance interval match `depdag.paired`. |
| 7 | yes | Withlist and house fail estimates and intervals match `dspa_withlist/metrics.json` and `dsq_house_d1/metrics.json`. The sentence reports the three withlist intervals above 0 rather than calling the “neither” prediction confirmed. |
