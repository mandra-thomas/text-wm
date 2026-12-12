# Confirming review of DK (a second fresh reviewer, 2026-12-12), verbatim

Reviewer: a fresh general-purpose agent, given the first review, the revised plan and the code (commit 29dc89e), no
results. Saved verbatim below. Responses are in `DK_plan.md`, section 10 (second table).

---

# Confirming review of the DK plan and code (commit 29dc89e, branch research/DK-dissociation)

## What I did

I read everything on the list in full: the first review, the revised plan with its section 10 response table, `metrics.py`, `DK_analysis.py`, the three extraction and scoring scripts, the six `pace/research/DK_*` files, and the tests. I also checked the code these depend on:

- `W6_posthoc.py` and `wf/research/w6/run.py` at 73a6288;
- `wf/research/w2/analysis.py` at `research-W2-design-frozen-2026-12-11` (b696b79);
- `wf/research/house/run.py`.

The 20 planted tests pass (6 s). I wrote three probe scripts that call the real functions with planted data. They are in `/private/tmp/claude-501/s/713173697456/scratchpad/dkconf/`: `probe1.py`, `probe2.py` and `probe3.py`. I did not modify any repository file and did not access the cluster.

## Part A: was each first-review point fixed?

In this part, "fixed" means the response is right and the code at the cited lines does what it says. "Partly" means some of the point remains, and the remainder appears as a new item in Part B.

### Fatal points

**F1 (item test certified items no model dissociates): fixed.** `metrics.py:360-381` now runs an exact one-sided binomial test on the per-seed indicator. `stats.binom.sf(k-1, n, 0.5)` is the probability of at least k dissociated seeds out of n under a 50% rate, which is the right test of "dissociated in more than half the models".

- Benjamini-Hochberg (`bh`, 347-357) is a correct step-up procedure.
- The secondary test on the conjunction margin is correct. For the reviewer's bimodal item the margin is negative in every seed (about −0.25 in one half, −0.49 in the other), so the item cannot pass.
- The planted test is `test_DK.py:232-253`.
- One caveat: once BH is applied, the "10 of 12" and "6 of 6" thresholds stated in the plan are wrong (new point N3).

**F2 (co-occurrence null built in negative coupling): fixed.** `cooccur` (`metrics.py:134-160`) keeps each item's registration and other-line log-odds, and reassigns goal effects by permuting them within history length. The flip condition is evaluated as $\ell_{\text{other}}(i) + g_{\pi(i)} > 0$, which matches the plan's formula exactly.

- If the goal effect is independent of registration and the baseline, this null is exact. The test at `test_DK.py:143-154` reproduces the artefact under the old product-of-marginals null and shows the new null does not report "less frequent".
- $c_g$ (the same comparison without the flip condition) now carries the "swayed less" wording, and the Spearman correlation is printed beside it.
- What remains is the M8 problem in a new form (N1).

**F3 (lag wordings from percentile bootstrap at 3 to 6 seeds): fixed.** `_direction` (`metrics.py:233-245`) words results from the 95% and 90% t intervals and returns "too few seeds" below 4 seeds. `lag_wording` and `mid_wording` both use it. The reviewer's example values 0.01, 0.02, 0.03 and 0.5 now give "not determined" (test line 294).

- Minor: the plan promises the bootstrap interval "printed beside" the wording. The W6, W2 and T0 lag table (`DK_analysis.py:656-663`) prints only t intervals; the bootstrap exists only in the metrics JSON.
- Minor: the same-bracket rule overrides "too few seeds" (see m2).

### Major points

**M1 (interpolation inside one bracket reported as an order): fixed in substance.** The majority "same interval" rule is at `DK_analysis.py:364-366`, and the resolution is printed per source (654). My probe with T0-like 3-seed curves returned "same interval in most runs". The suggested progress comparison at the end of the shared bracket was not added, which is acceptable.

**M2 (half-times depend on scale): fixed for W6, W2 and T0, partly for B2.** The four-tuple pairs and the scale-agreement rule are at `DK_analysis.py:349-370`, with the pair definitions at 781-815. For B2, agreement among three estimators replaced a second scale. That checks estimator robustness, not scale dependence (N5).

**M3 (falling competence mislabelled): partly.** The loss wordings exist (`metrics.py:460-468`). But "falling" is hard-coded per quantity for every arm and both generators (`DK_analysis.py:363, 785`) rather than read from the data (N4).

**M4 (max mode misses transients): fixed.** `half_time` in max mode is gated on the largest change, and `transient` is at 437-447. Tested at lines 276-280.

**M5 (backbone-registration rule not implemented): fixed in the pair wording only.** The rule is at `DK_analysis.py:229-230` and 294-295 and is tested. The account table bypasses it (N2). When the backbone scores are missing, the rule cannot be checked and nothing says so beside the pair (m9).

**M6 (patterns known before the plan): fixed.** The known-before column is at plan lines 295-306, the cell flags at `DK_analysis.py:456-470`, the section labels at 616 and 653, and the statement of what is new at plan lines 308-311.

**M7 (predictions not operationalised): fixed.** I checked the direction of "met" in all ten cells of `account_cells` (427-476) against the plan's table in section 5.4. All ten are correct:

| Cell | Code setting | Meaning |
|---|---|---|
| Forgetting, few dissociated items | `up_meets=False` at 0.05 | met if the upper bound is below 0.05; contradicted if the lower bound is above 0.05 |
| Forgetting, class D minus class A | `up_meets=True` | met if above 0 |
| Forgetting, registration falls | `False` | met if final minus mid is below 0 |
| Override, dissociated items exist | `True` at 0.05 | met if the lower bound is above 0.05 |
| Override, $c$ against the null | `True`, plus a post-hoc rule | interval inside 0 but lower bound above −0.05 is relabelled "met" |
| Override, share rises | `True` | met if final minus mid is above 0 |
| Shortcut, goal effect shrinks | `False` | met if final minus mid is below 0 |
| Shortcut, distortion further along | `True` on `diff_pi_mid` | met if the progress difference is above 0 |
| Selection, $c_g$ | `False` | met if $c_g$ is below 0 |
| Selection, ratio falls | `False` on final minus mid | met if below 0 |

Override is not contradicted by check 3 failing. Problems remain with which estimate feeds the "shortcut: distortion further along" cell (N2) and with the precedence of the $c$ cell (m5).

**M8 ("unrelated within ±0.05" met automatically): not fixed effectively (N1).** The gate "null share at least 0.10" is the wrong quantity.

**M9 (co-occurrence not stratified by history length): fixed.** The null permutes within history length (`metrics.py:148-155`).

**M10 (two registration sensitivities): fixed.** `VARIANTS` is at `metrics.py:112-117` and `SHARE_VARIANTS` at `DK_analysis.py:124-129`. The aligned-line registration $r_{al}$ is computed as twin aligned minus settled aligned (line 68).

**M11 (backbone scored at a different precision from B2): partly.** The bfloat16 subset re-score and the 0.1-nat flag are in place (`DK_base_score.py:64-71`, `DK_analysis.py:696-713`). Four things are still open:

- the dynamics check (`dyn_certain`) is not compared, though the review asked for it;
- nothing says what happens if the flag trips;
- the subset is the first 15 probes of each type in file order, which may be unrepresentative of history lengths;
- `SNAP` is still hard-coded (`DK_base.sbatch:17`) rather than read from `olmo_revisions.json`, as `B2_runs.sbatch:32` does. The hash `a1847dff` appears in no B2 record in the repository, so I could not verify it.

**M12 (provenance checks only printed): fixed.**

- `DK_w6_extract.py:131-136` refuses unless the export commit is the full 73a6288 hash and the probe hash matches. The constant `b8f77cac…` equals `W6_posthoc.json`'s `probes_sha`.
- The verified commit is written into the output (187).
- The export is committed in `DK_prepare_ice.sh:8-9`.
- The W2 tag check is at `DK_analysis.sbatch:17-19`.
- Minor gaps remain (m7).

**M13 (B2 midpoint progress is a mean of ratios): fixed.** `ratio_of_means` and the median are at 306-324, and the three-way sign agreement at 288-293. Two residues: `ratio_change` is itself still a per-run mean of ratios with a denominator floor of 0.25 (m6), and when the ratio of means is undefined the message wrongly says the estimators "disagree" (m4).

**M14 (one failure killed the whole report): fixed.** The W2 file is written atomically (`DK_w2_extract.py:43-45`), each source is wrapped by `guarded` (`DK_analysis.py:730-819`), and the metrics JSON is written before the report. Residues:

- `read_b2` is not guarded per run, so one finished run missing `scores_mid.jsonl` loses all of B2;
- `report()` is unguarded, though the JSON survives a report crash.

**M15 (tests did not cover the failure modes): mostly fixed.** Gaps remain:

- `analyse()` and `main()` are never run, so the guards, the hash refusals and the JSON dump are untested (I checked separately that `json.dumps(..., default=float)` succeeds on a full synthetic result);
- the W6 extraction functions are untested;
- `ratio_change`, and the $c$, $c_g$ and ratio account cells, are never asserted;
- there is no test for the headroom problem (N1);
- `test_end_to_end` still accepts either "equally" or "negligible" (line 423).

**M16 (H-DK1 re-tested B2): fixed in the plan's section 9.** It inherits N1 (its "no difference" reading) and N3 (H-DK2's 6-seed minimum has almost no power). The seed-level SD of $c$ promised for the precision statement is in the JSON but not in the report.

### Minor points

1. **Partly.** Per-world classes, item histories (B2 only), the "not evidence of absence" sentence and the labels were added. Quartiles are computed but never printed in the report.
2. **Fixed** (`DK_analysis.py:191`).
3. **Stated as a limitation, not adjusted.** Acceptable.
4. **Fixed.** I verified 462 distinct splits for 12 seeds and 10 for 6. For odd seed counts (7, 11), each split silently drops one seed (m10).
5. **Fixed** (184, 549).
6. **Fixed for B2** (`DK_analysis.py:93-114`). There is no item-count check for W6.
7. **Fixed.** The T0 constant equals `DK_inputs/SHA256SUMS`, and W6's step count is read from `config.json`. The W6 resolution string still hard-codes "step 125 of 2000" (786).
8. **Fixed.** The note is at 646-647, and W2's results confirm that all runs passed its inclusion rule.
9. **Fixed.** `dz` is its own kind.
10. **Fixed.**
11. **Partly.** The comparison is computed and recorded (`DK_w6_extract.py:159-170`) but has no tolerance and no consequence.
12. **Fixed** (596-597).

## Part B: new problems

### MAJOR (all have mechanical fixes)

**N1. The "unrelated" gate and H-DK1's "no difference" can still be met automatically.**

*Where:* `metrics.cooccur_wording:248-263`; plan sections 4.2(4) and 9.

*The defect.* What matters is not the null share but the headroom: how far the observed share can rise above the null. The observed dissociated share can never exceed the registration rate. If most items flip (large goal effects, as in B2's P arm), the null share already sits near the registration rate, so the largest possible $c$ is tiny.

*Demonstration (`probe1.py` §1).* 12 runs of 150 items, registration rate 0.3, flip rate 0.9:

- independent goal effects give $c = 0.003$ and the wording "unrelated within ±0.05";
- perfect positive coupling (every registered item flips) gives at most $c = 0.031$, worded "more frequent (negligible)".

So "unrelated" cannot tell independence from perfect co-occurrence. Only the negative direction has room to show. The same holds for $c_g$, and for H-DK1's "no difference" reading.

*Fix.* Per run, compute the largest and smallest observed shares the permutation could produce. A simple upper bound is the following, where $h$ runs over history lengths, $n_{\text{reg},h}$ is the number of registered items of length $h$, $n_{g,h}$ is the number of items of that length whose goal effect exceeds 0.25, and $n$ is the total number of items:

$$\text{max share} \le \sum_h \frac{\min(n_{\text{reg},h},\, n_{g,h})}{n}.$$

The two headrooms are the largest share minus the null share, and the null share minus the smallest share. Then:

- print both headrooms;
- allow "unrelated" and "no difference" only if both are at least twice the margin;
- otherwise print "not determined (headroom up X / down Y)";
- add $c$ divided by the relevant headroom as a normalised value;
- add a planted test with flip rate 0.9.

**N2. The account cell "shortcut: distortion further along at mid than registration" bypasses the M5 and M13 rules.**

*Where:* `DK_analysis.py:465-466` reads the raw `diff_pi_mid` interval.

*Demonstration (`probe2.py`).* With a backbone that already registers retries, the pair's wording is "not interpretable (the untrained backbone already registers retries)", yet the cell prints **"met"** with interval 0.497 to 0.501. Disagreement among the three estimators is ignored in the same way.

*Fix.* Take the cell's status from the pair's final wording: "met" if it starts "distortion further", "contradicted" if "competence further", and otherwise pass the wording through as "not determined" or "not interpretable". Add a test.

**N3. Benjamini-Hochberg makes the stated item thresholds false, and H-DK2's 6-seed minimum has almost no power.**

*Where:* `reliable_items` `min_k_needed` (376-377, printed as "seeds needed"); plan section 4.4(3) ("at least 10 of 12; with 6 seeds, all 6"); plan section 9 (H-DK2).

*The defect.* BH sets a much higher bar than the unadjusted threshold when few items are dissociated.

*Demonstration (`probe1.py` §2):*

- With 12 seeds and 132 items, five items dissociated in 10 or 11 of 12 seeds all fail. A lone item passes only at 12 of 12, yet the report prints "10 of 12".
- With 6 seeds and 150 items, items dissociated in all 6 seeds pass only if at least about 47 of them are. Forty such items give 0 passes.
- PRm's item test, and H-DK2 at 6 seeds, are therefore close to uninformative.

*Fix.*

- Print the lone-item requirement: the smallest $k$ with $P(X \ge k) \le q/m$ for $m$ items.
- Correct the plan text.
- State that PRm's item check can only certify items if many are dissociated in every seed.
- Set H-DK2's minimum from the item count. A lone item can pass only if $0.5^n \le q/m$, which needs about 12 seeds for $m \approx 150$. Add that as the power statement.

**N4. The W6 "falling" flag is hard-coded, not read from the data.**

*Where:* `DK_analysis.py:363` and 785.

*The defect.* The loss wordings are applied to the AUC of every arm and both generators. But W6 stored start scores on LR1 only, so the LR1-trained start model's AUC on LR9 is unknown, and P or PR fine-tuning may raise it. A rising AUC would then be worded "loss of settled reading before distortion" (`probe2.py`, arm C). Runs with opposite directions are also averaged into one lag. Separately, the second scale uses `c in falling` where it should use `cc`; this is harmless only because both W6 competence quantities are flagged.

*Fix.* Take each run's direction from the sign of its final change and count falling against rising runs per arm and world. Use the loss wordings only when every defined run falls. Otherwise print "mixed direction" and report the two directions separately.

**N5. B2's dynamics-check pairs are still scale-dependent (M2 only partly fixed).**

*Where:* `B2_PAIRS` (222). The pairs "settled goal effect against dynamics check" and "twin excess against dynamics check" compare a saturating probability with nats.

*The defect.* Agreement among the mean of ratios, the ratio of means and the medians does not address scale. Progress at mid-training on a probability that saturates near 1 is inflated relative to its log-odds, which favours "competence further along".

*Fix.* Add the logit of `dyn_certain` as a second scale for both pairs, and apply the "scale-dependent" rule exactly as for W6, W2 and T0.

### MINOR

- **m1. Misleading "scale-dependent" label.** When the two scales differ only between non-directional wordings (for example "same interval…" against "order not determined"), the output is "scale-dependent (…)" (`probe2.py`, arm B). Fix: use "scale-dependent" only when at least one scale gives a directional wording; otherwise print "not determined".
- **m2. Same-interval rule overrides "too few seeds".** This happens for T0's 3-seed arms (366). Fix: state the precedence in the plan, or keep "too few seeds" and print the order-class counts beside it.
- **m3. Bootstrap not printed beside the W6, W2 and T0 lag wordings,** as F3's response promises.
- **m4. Wrong reason when the ratio of means is undefined.** `agree` fails and prints "…disagree" (288-293). Fix: say "not determined (ratio of means undefined)".
- **m5. The override $c$ cell's precedence is ambiguous.** A precisely estimated $c = -0.02$ is "contradicted", although the plan's "not below −0.05" would call it met. The cells also carry no "negligible" marker. Fix: settle the precedence in section 5.4 and mark negligible cases in the cells.
- **m6. Ratio-change cell.** It uses the raw twin goal effect, while the account row says "twin excess". It is also a per-run mean of ratios, which reintroduces the M13 heavy-tail problem. Fix: align the wording and add a ratio of means.
- **m7. W2 provenance gaps.** With SKIPW2 set, a stale `w2_curves.json` is still analysed, because `--w2` is always passed (`DK_analysis.sbatch:20-25`). The analysis records no W2 tag. `git describe --exact-match` can return another tag that points at the same commit. Fix: pass `--w2` only if the check passed, and match the tag with `git tag --points-at HEAD | grep -qx`.
- **m8. The W6 start-score comparison has no tolerance or action.** Also, `probes_sha` in the W6 run config is not compared, although `config.json` is already being read.
- **m9. Missing backbone leaves the M5 rule unchecked.** The registration pair is then worded with $X_0 = 0$ and nothing beside it says the rule could not be checked.
- **m10. Odd seed counts.** `split_half` silently drops one seed per split.
- **m11. Report gaps.** Quartiles, the SD of $c$ promised for section 9, and W6 item histories are missing from the report. W6 item counts are not checked. The plan's section 5.3 says max mode keeps "the sign of the final change", but the code uses the sign of the largest change.
- **m12. Wasted startup work.** The W6 curve-stage workers build twin items they never use (`_reading_init`), which adds time inside the 2-hour limit.

## Verdict

**Freeze after the listed fixes.** F1, F2, F3, M4, M9, M10 and M12 are genuinely fixed, and all ten account-cell directions are correct. The five remaining majors (N1 to N5) are small, mechanical changes that need no new data:

- a headroom bound in `cooccur`;
- taking the account cell from the pair's wording;
- a BH-aware item threshold, with corrected plan text and power statement;
- reading the competence direction from each run;
- a logit second scale for `dyn_certain`.

Each should come with a planted test, and the tests should be re-run before tagging.
