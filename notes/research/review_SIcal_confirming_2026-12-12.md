# Confirming review of SIcal version 2 (f244e08), compared with version 1 (3dbf839)

Independent reviewer (fresh agent, briefed with both earlier reviews, the design note, the diff and the milestone note,
not with the author's conclusions). Saved verbatim. Responses: `SIcal_design.md`, section 12.3.

---

## Verdict: **fix first (text only)**

The primary verdict code matches design section 5 exactly. I found no crash path in the report from partial, empty or malformed runs that the runner can actually produce. The runner changes are correct. The operating-characteristics table reproduces exactly.

What remains is mostly wording and readings in the design text, plus one milestone-document problem:

- Section 7 brings back undefined readings, the kind methods point 4 asked to remove.
- A few numbers and facts are wrong.
- The milestone's power claims do not follow from its own design.

None of these needs a code change before the freeze; two are optional code nits.

## What I checked and confirmed

- **Tests.** 29 of 29 CPU tests pass (132 s).
- **Verdict code** (`analysis_cal.py`: `criteria`, `pred_bound`, `verdict`, `run_record`):
  - The branch order is the design's: any usable seed failing part 1 gives "not certified", then fewer than six usable runs gives "not determined", then parts 2 and 3 give "reliable (certified)", otherwise "competent but not certified".
  - Part 1 is the KL ratio at most 0.5, the AUC at least 0.90, SI2's own pass flag, and median readout mass at least 0.90. This matches `analysis2.competence` (`kl_m <= 0.5*kl_b and auc >= 0.90`) and SI2's mass check (median at least 0.90).
  - Part 2 requires every seed at 0.92 or more on F1 and F2 and at 0.90 or more on S.
  - Part 3, the prediction bound, matches the formula in section 5.1: the log-scale SD floored at 0.30, the t quantile at 0.90 with n−1 degrees of freedom, and the factor √(1 + 1/n).
  - Every change from version 1 makes the rule stricter (SD floor, S added). I found no relaxation.
- **Report robustness.** I ran `report()` on planted layouts: empty; a single R0 run; a single RT run; one RT and one R0 at the same seed; three identical R0 runs, so every correlation is computed from three or fewer points; all-perfect RT runs (AUC exactly 1); an unfinished run; and malformed `competence.json`, `config.json`, equivalence, NaN KL, a missing F2 entry and `train_meta.json` = `null`.
  - None crashed.
  - The E5 table with recipes that have no usable run, the correlations with n < 3, and the E6 reading with fewer than two runs all print "n/a" or "not determined".
- **Runner.**
  - `val.json` is recomputed when it is missing or truncated.
  - `competence.json` and the score file are written atomically, and DONE is written last.
  - The adapter hash is taken from `adapter_model.safetensors`, which is the name `save_adapter_bf16` writes.
  - `--dry-cpu` is refused unless it is a smoke run, and refused on a GPU node.
  - The equivalence subset is `PC.subset(recs, 120 // 6)`, which gives 20 per stratum. That equals `EQUIV_N`, and `run_record` checks the count.
- **Operating characteristics (section 5.2).** Every row of the table and the file-SD-0.02 sentence reproduce from `sical_oc.json`, and `SIcal_oc.py` calls the same `AC.criteria`.
- **Measurement simulation (section 2).** The table matches `sical_measure_sim.json`.
- **Milestone gate file.** I rebuilt `probes2.build_all(3201)`. It has 4,000 probes, and its SHA-256 (`fea956f1…`) and coarse digest match `probes_si_next.expected.json`.
- **Milestone power table.** Every cell matches `si_next_power.json` at α = 0.025, including the Part F ranges. Its modelling, however, is wrong (finding 8).
- **Firewall.**
  - The SIcal package calls only `AN.competence` and `AN.masks`.
  - The analysis also refuses equivalence rows under any line other than the neutral U line.
  - The adapter rule is stated.
- **Earlier review points.** Every other point in both earlier reviews was fixed or answered adequately. That includes the target $q \ge 0.95$, the methods review's gate-file point 2, E6's same-recipe reference values and three-way reading, the precision statement, the 1,250 steps, the reloaded-adapter flag, the resubmission rule and the test additions.

## Findings

**1. [Major, text] The E1 "which side moves" rows in section 7 have no decision rule, and one claims equivalence without a margin.**
- **Location:** `SIcal_design.md` section 7, the two "E1: …" rows. The code computes intervals but no reading.
- **Problem:**
  - "Failures' log-odds (mean *or* upper tail) fall" gives no rule (interval? which of the two quantities?).
  - "u_low rise while failures *do not move*" is an equivalence claim, and no margin in nats is defined. That breaks the standing rule that absence of significance is not equivalence.
  - The first row also fires when u_low's log-odds fall as much or more (both sides fall) and the AUC is unchanged. In that case "closes from the failure side" is wrong.
- **Fix:**
  - "Falls" or "rises" means the paired 90% interval lies below or above 0.
  - Replace "do not move" with "interval includes 0 (not shown to move)", or define a margin in nats.
  - Read the side only when E1's AUC reading is "raises the AUC".
  - Otherwise report it as descriptive.

**2. [Major, text; optional small code change] E4 and E5 rows read point estimates and an undefined quantity as evidence. This is a regression on methods point 4.**
- **Location:** section 7, rows "E5: consistency high", "E4: S below F1 and F2 by at least 0.02 on average" and "E4: file variation comparable"; `analysis_cal.probe_consistency`.
- **Problem:**
  - "High" has no threshold.
  - The consistency measure is the correlation over all 600 failures pooled across the three failure kinds. It is dominated by differences between the kinds' means, and those follow their training counts (925, 530 and 220 per 20,000 episodes). So high consistency is expected under the thin-support-per-kind account too, and "probe construction contributes" does not follow from it.
  - The S−F1 row reads a mean with no interval.
- **Fix:** Either remove these three rows from section 7 and label the quantities descriptive, or define them properly:
  - consistency as a within-kind correlation (centre each seed's log-odds by failure kind), with a stated threshold;
  - the S reading as "the S−F1 interval lies below 0 and the mean is at most −0.02".

**3. [Minor, text] Factual and number errors.**
- **Seed 31.** Section 1 says "seed 31 gives three of the four failures". `SI2c_results.md` (lines 13–17) shows that seed 31 gives two failures (L0 0.848 and L1 0.889); L2's failure is seed 32 (0.896), and the fourth is SI2's seed 1.
- **Below-target certification.** Section 5.2 says "largest chance of certifying a recipe below the target is about 0.3". The normal-model maximum is 0.36 (published spread ×1.5, median 0.96, $q = 0.937$). The overall maximum in `sical_oc.json` is 0.53, under the 10% mixture. Say "about 0.35 under the normal model; 0.53 under the mixtures".
- **Failure locations.** Section 2 says the observed AUCs of 0.85 to 0.96 imply failures between −4.4 and −5.5. By the section's own table the range is about −4.0 to −5.6.
- **E2 precision.** The report text says E2 can show changes of about 0.06 or more; section 6 says 0.07. With $t_{0.95,2}\cdot 0.04/\sqrt 3 = 0.067$, use 0.07.
- **Shared file offset.** State that the operating characteristics assume no offset shared between S and F1. A harder S would lower the certification chance.

**4. [Minor, text] E6's precision is not stated.** The Welch half-width is about $1.9\sqrt{0.03^2/4 + 0.023^2/6} \approx 0.034$, which is wider than the ±0.02 margin. So "reproduces within 0.02" is essentially unreachable and "not determined" is the likeliest reading. Say so, as section 6 now does for E1 and E2.

**5. [Minor, report] Some items the response table says were added appear only in the JSON.**
- **Location:** `SIcal_analysis.py` `md()`; `SIcal_report.sbatch`.
- **Problem:**
  - The E4 bootstrap SD (`bootstrap_sd_F1_mean`) and the seed intervals for the E5 shares are not printed. The E5 retry reading uses the mean share alone. Response 12.1 point 8 says "seed intervals given".
  - The report job's probe-file check only echoes a WARNING to the job log; the result is not recorded in the metrics or the report.
  - The "of which exact p below 0.01" column is a share of the *total* shortfall, not of u_low's share.
- **Fix:** Print these in the report, or reword the response; relabel the column.

**6. [Nit, code] A report crash and some misleading labels.**
- **Crash.** If a field the runner should write as a number is parseable but has the wrong type (I tested `kl_ratio: "0.05"`), `md()` crashes in `f()`. The metrics JSON has already been written, but `SIcal_report.md` and `SHA256SUMS` are not. The runner never writes such a field. Fix: `f()` returns "n/a" for anything that is not a real number, or `report()` wraps `md()`.
- **Misleading label.** An unreadable or `null` `train_meta.json` is reported as "held-out settlement in training text". It fails safe, but the label is wrong.
- **Silent exclusion.** `share()` silently drops seeds that have no shortfall. Report how many.

**7. [Nit] The dry-run header promises more than it runs.** `notes/research/sical_dryrun/dryrun.sbatch` says it runs "the report on an empty and on a partial run layout", but only the empty layout is run. The partial layouts are covered by the CPU tests. Reword the header.

**8. [Major for `SI_next_milestone.md`; does not block the SIcal freeze, but the tag will carry the text] The power claims do not follow from the milestone's own design.**
- **(i) The third part of the test is missing.** The table multiplies the power of the removal part by that of the preservation part, which leaves out the intersection-union test's part 2 (removal against the natural arm). I simulated all three parts jointly with the control at the natural level, the most favourable case (`scratchpad/sical_review_confirm/iut.py`):

  | 25% removed, SD 0.041, $\rho$ = 0 | Table says | Simulated, all three parts |
  |---|---|---|
  | 8 seeds | 0.76 | 0.63 |
  | 6 seeds | 0.54 | 0.38 |

  So "eight seeds … about 0.76 or better in every case shown" is wrong.
- **(ii) Mixed inputs.** The "SD 0.022" column pairs SI2's seed SD with SI2c's mean of 0.26. SI2's own mean is 0.19, and with it the 6-seed power falls from 0.88 to 0.67.
- **(iii) The control is assumed to remove nothing.** By SI2's definition (`wf/research/si2/arms2.py` docstring), NCON carries CON's full penalty on settled steps *plus* pairs from open steps. Held-out twins look open to the model, so NCON plausibly removes as much dependence as CON, or more. Part 1 for CON then tests conditional against unconditional penalty, with an expected effect near or below 0, not 25% of 0.26.
- **(iv) Two readings are mislabelled for the same reason.** "Removal against the control below zero → Dependence increased" really means "leaves more dependence than its control". "Within ±0.02 of the control → No transfer of useful size" is wrong when both arms transfer equally.
- **Fix:**
  - Simulate the full three-part test with an explicit assumption about the control's effect, separately for each arm.
  - Read "transfer" and "increased" from the contrast against the natural arm, and "specific to conditioning" from the contrast against the control.
  - Remove the 0.76 claim.

**9. [Minor, milestone] Other gaps in the milestone.**
- **Existence rule.** The readings table's existence rule leaves out SI2's third condition (the signed mean's lower bound above 0; `SI2_design.md` line 266). Section 8 does cite SI2's rule.
- **Part F gate.** Part F, at the thin L0 mixture, has no competence gate of its own, yet SIcal section 11 says another mixture needs its own check.
- **Nats requirement.** Dropping SI2's requirement that the removal also hold in nats is disclosed, but the milestone's own reviews need to look at it specifically.

The milestone does *not* relax SI2's competence rule. It keeps SI2's gate unchanged on fresh seeds 60 to 62 and never reuses seeds 41 to 46.

## Scratch files

All in `/private/tmp/claude-501/s/713173697456/scratchpad/sical_review_confirm/`:
- `partial.py`: the report on partial and malformed layouts, including the type-crash case; generated reports are under `w/`.
- `b3201.py`: the rebuild of the seed-3201 file and its hash.
- `iut.py`: the three-part joint power simulation.
- `pytest.out`: the test run.
