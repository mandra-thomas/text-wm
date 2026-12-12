# Methodological review of the SIcal design (draft at 3dbf839)

Independent reviewer (fresh agent, briefed with the design note, the predecessors' notes and the code paths, not with
the author's conclusions). Saved verbatim. Responses: `SIcal_design.md`, section 12.

---

**Overall verdict: fix first.** I found nothing fatal. The primary verdict is a single rule fixed before any data. It is decided on fresh training seeds and fresh probe files, and it is stricter than SI2's rule, not looser. SI2's and SI2c's readings are left untouched, and SI2c is never called confirmatory. The run plan cannot turn a time cut into a false "reliable".

Several things still need fixing before the freeze:

- The rule never states what "reliable" is meant to guarantee. Its claim that a "reliable" verdict is "strong evidence" holds only under the normal model of $\log(1-\mathrm{AUC})$.
- The probe file the next study will be gated on is not fixed in advance. That leaves room to relax the criterion later by switching to an easier file.
- The outcome table credits the under-training account for a change that is confounded with more data.
- Several exploratory readings are undefined or cannot be reached with three or four seeds. One reading (E6) breaks the standing rule that absence of significance is not equivalence.
- The dependence firewall stops at the code. The saved adapters, and the six-line predictions held in memory, still allow a dependence to be computed.

Most of these fixes are wording or a few lines of code. Points 1 to 7 are major and points 8 to 15 are minor. Point 1 is the most important.

**Checked and found correct.** I rebuilt F1, F2 and S on CPU with SI2's builder.

- The section 2 numbers are right. Under the neutral U line, u_low has median 0.0198 (5% to 95%: 0.006 to 0.027), u_mid 0.062 and u_high 0.70, the same on all three files.
- I re-ran `SIcal_oc.py` and reproduced every row of the section 5.2 table.
- The claim that RT's episodes extend R0's is tested and holds.
- Scoring with SI2's scorer under the neutral line only works as intended: the scorer looks up `data2.SCORE_LINES` when it runs, so the temporary entry takes effect.
- Only neutral-U rows are written, and the analysis refuses any other line.
- Training draws the U-template "explore the house" line (the neutral U line) in about 5% of episodes. This matters for point 3.

---

### 1. [Major] The reliability rule has no stated target, and its error rate depends on the seed model

**Problem.** Section 5 defines "reliable" only as "the rule passes". It never states what the rule is meant to guarantee. The natural target is $q$, the chance that one fresh seed passes 0.90, because the next study's three-seed gate passes with probability $q^3$. The text says a "reliable" verdict "is strong evidence that it [the recipe] is good". That is true only under the assumed normal model.

Under that model, a recipe whose three-seed gate passes only 73% of the time is certified 13% of the time. I re-ran the rule on a plausible heavier-tailed alternative: most seeds good, plus an occasional bad seed near AUC 0.87, like seed 31 in SI2c. The results:

| Seed distribution | Single seed passes | Three-seed gate passes | Rule certifies |
|---|---|---|---|
| Normal, median 0.94, published spread | 0.90 | 0.73 | 0.13 |
| Good seeds near 0.955 (tight), 10% bad seeds | 0.90 | 0.73 | **0.46** |
| Good seeds near 0.955, 15% bad seeds | 0.85 | 0.62 | 0.32 |
| Good seeds near 0.96, 20% bad seeds | 0.81 | 0.52 | 0.26 |
| Normal, median 0.96, spread ×1.5 | 0.94 | 0.82 | 0.36 |

The reason is that the prediction bound (part 3) learns the spread from only six values. A minority failure mode is missed entirely with probability $0.9^6 = 0.53$ when it occurs in one seed in ten. Without the normal model, six passes out of six support only a one-sided 90% lower bound on $q$ of

$$0.1^{1/6} = 0.68 .$$

The historical spread is also imprecise. Its SD on the log scale, 0.40, comes from 12 values that are really six distinct seeds (seed 31 appears three times), and its 90% interval is 0.30 to 0.62.

**Why it matters.** "Reliable" is the result the next study would rely on. A false certification is exactly the failure that stopped SI2 and SI2c.

**Fix.**

- Write the target down. For example, "$q \ge 0.95$, so a three-seed gate passes at least 86% of the time".
- In 5.2, report the largest certification probability among recipes below the target. Do this under the normal model with spread ×0.6, ×1 and ×1.5, and under two bad-seed mixtures. Report power above the target too.
- Reword 5.2. "Reliable" means reliable under a normal model of $\log(1-\mathrm{AUC})$. Six passes in six alone are consistent with roughly a one-in-four failure rate.
- Optionally harden part 3 by flooring the seed SD in the bound. One option is the larger of RT's own SD and 0.30, which is the spread of the six same-recipe historical values.

### 2. [Major] Certification uses F1 and F2, but the next study's gate file is not fixed, which leaves room to relax the criterion later

**Problem.** The verdict uses the fresh files F1 and F2 only. S, the probe file SI2 and SI2c used, appears only in exploratory analyses. The next study, the intervention-and-transfer milestone, will most naturally reuse SI2's frozen file, because its dependence probes are there. E4 may well find that "S is harder than F1 and F2". If the milestone then chooses its gate file after seeing that, it has picked its measuring instrument by outcome. That is a relaxation of SI2's criterion in disguise.

There is a second gap. If RT passes on F1 and F2 but a seed falls below 0.90 on S, no row of section 7 covers it.

**Why it matters.** The owner's instruction is not to relax earlier criteria. A certification on files the milestone will not use also does not tell the milestone what it needs to know.

**Fix.** Before the freeze, state which file the milestone's competence gate will use.

- If the milestone uses S, put S into part 2 of the rule (every seed at least 0.92 on S too), and rerun the operating characteristics.
- If the milestone uses a new file, build and pin it now with SI2's builder. Keep it independent of E4's result.

Either way, add the outcome row "RT certified on F1 and F2 but below 0.90 on S", with its reading.

### 3. [Major] E1 cannot separate under-training from more data; the outcome table overclaims, and one explanation is missing

**Problem.** RT doubles both the number of optimizer steps and the number of episodes (more retry failures, more neutral-line episodes). Section 4 says so. Yet the first row of section 7 reads "the under-training account is supported" when the verdict is reliable and E1 "raises". The thin-support account (section 3) also predicts that RT raises the AUC, and says so itself.

One explanation is not listed at all: the AUC is read under the neutral U line, which only about 5% of training episodes carry. That is about 1,000 of 20,000. Applying the design's own counts, roughly 85 settled repeated-location failures, about 11 of them retry failures, appear under that line per 20,000 episodes. Thin support for the line being scored is a data-mixture explanation in its own right, and RT doubles that support too. A seed effect on that small subset is also a plausible cause of seed-to-seed spread.

**Why it matters.** The owner asked what makes competence unreliable. As designed, a positive E1 is attributed to one account when three accounts predict it.

**Fix.**

- Reword the section 7 row to "twice the training and twice the data raise the AUC; under-training and support are not separated".
- Add "thin support for the scored line" to section 3, and state that SIcal cannot tell it apart from the others.
- If any diagnostic budget can be moved (see point 7), replace RL or a seed of R0 with an arm that separates steps from data. "R0's 20,000 episodes for four epochs" (1,252 steps, same data) costs about the same as RT. "40,000 episodes for one epoch" (626 steps, twice the data) costs about the same as R0. Either one turns E1 into a real discrimination.

### 4. [Major] Several readings in section 7 are undefined and cannot be reached with three or four seeds

**Problem.** Section 7 relies on phrases that no code computes and no rule defines: "RL's spread not larger", "RL's spread clearly larger", "within-seed correlation high", "no recipe narrows the spread". E3 and the within-seed correlations in E7 are labelled descriptive, but the outcome table reads them as evidence. With three to six seeds per recipe, an SD ratio has an interval spanning a factor of several. A correlation over three or four paired seeds is almost uninformative; with three points its interval covers most of −1 to 1.

**Why it matters.** The standing rules say "no difference" only within a pre-set margin, and "not determined" otherwise. Reading "not larger" from three seeds is reading absence of evidence as equivalence. The irreducible-seed account and the learning-rate-noise account rest entirely on these readings.

**Fix.** Either code each reading with an interval and a margin, or remove the spread and correlation rows and state that, with these seed counts, those accounts will be "not determined". An interval for the SD ratio on the log scale would be F-based, for example. I recommend removing them, and saying in section 6 that the irreducible-seed and learning-rate-noise accounts are tested here only through the mean contrasts E1 and E2.

### 5. [Major] E6 reads "consistent" when the interval contains zero, and compares against the wrong historical values

**Problem.** E6 compares R0's AUC on S with the published AUCs using a Welch interval, and reads "consistent" whenever the interval contains 0. With four R0 seeds that interval is roughly ±0.03 to ±0.04 wide, so "consistent" is almost guaranteed. This breaks the standing rule.

The comparison set is also wrong. It uses all twelve published values, including SI2c's thin (L0) and intermediate (L1) mixtures. R0 is SI2's natural arm, which is SI2c's level L2. Only six published values share its recipe: SI2's seeds 0 to 2 and L2's seeds 30 to 32. Those have mean 0.922 and SD 0.023.

**Why it matters.** E6 is the only link between SIcal and SI2 and SI2c. An uninformative "consistent" would be quoted as if it validated the pipeline.

**Fix.** Compare against the six same-recipe values only. Use a three-way reading: within ±0.02 means "reproduces at the stated margin"; an interval excluding 0 means "differs"; anything else is "not determined". Also state that the scorer equivalence check, not E6, is what actually establishes that SIcal measures what SI2's code measured.

### 6. [Major] The firewall stops at the code; the saved adapters and the in-memory scores still allow a dependence

**Problem.** Section 8 says the calibration code is "unable" to compute dependence. Three gaps remain.

- **Saved adapters.** Every run keeps `adapter_final` on scratch. Anyone can load one with SI2's `run2.score_probes` and SI2's frozen probe file and compute every dependence SI2 defined. The firewall therefore holds in the code, not in the saved outputs.
- **In-memory predictions.** On F1, the six-line predictions sit in process memory. They include the 600 settled repeated-location failures under the aligned and other lines, which is exactly SI2's repeated-location dependence (`id_reploc`).
- **Source test.** The test that guards the source bans a list of strings. It does not ban `run_metrics(`, which in `analysis2` computes `id_reploc`, task gains and use slopes. It also does not ban `use_slopes`, `scale(` or `advantage(`. A one-line edit would pass the test.
- **Smaller gap.** The analysis checks only `scores_neU.jsonl` for other lines, not `equiv_si2.jsonl`.

**Why it matters.** The owner asked that the calibration be unable to compute dependence. As built, it does not compute it, which is weaker.

**Fix.**

- Have the report job delete the adapters after the report and checksums are written. Alternatively, freeze a written rule that they are never scored on anything but the competence files, and log their hashes.
- Replace the banned-string list with an allow-list: SIcal may use only `competence` and `masks` from `analysis2`.
- Make the analysis check `equiv_si2.jsonl` as well.
- Reword section 8 to "computes and persists no dependence; F1's six-line predictions exist only in memory to compute SI2's KL; adapters are deleted [or ruled]".
- State that the milestone uses fresh seeds and never reuses seeds 41 to 46 or their adapters. Reusing them would select seeds that are already known to pass.

### 7. [Major] The diagnostic arms are too small to answer question (1), and the design does not say so

**Problem.** E1 has four seed pairs and E2 three. The 90% half-width of a paired difference is about $t_{0.95,3}\,\sigma/\sqrt 4$ for E1 and $t_{0.95,2}\,\sigma/\sqrt 3$ for E2. For a paired SD $\sigma$ of 0.03 to 0.045 that gives 0.035 to 0.053 for E1 and 0.051 to 0.076 for E2. SI2c's levels at the same seed suggest an SD of about 0.04. So E2 can essentially never read "no change of useful size", which needs the interval inside ±0.02. E1 shows only changes of about 0.05 or more. The likeliest diagnostic result is "not determined" almost everywhere. Meanwhile R0 and RL take about 40% of the GPU-hours.

**Why it matters.** Question (1) is half of the owner's charge. As planned it will mostly return "not determined", and the design does not warn of this.

**Fix.** At minimum, state the expected precision in section 6 and say that "not determined" is the likeliest E1 and E2 reading. Better, decide the budget split deliberately:

- RL's three runs (about 0.45 GPU-hours) buy an E2 that can detect only changes of about 0.06 or more.
- The same time could fund the steps-against-data arm from point 3, which separates two named suspects.
- It could instead fund three more RT seeds, which would tighten the prediction bound. Note that part 2 of the rule then has to be retuned, because "every seed at least 0.92" gets harder as the number of seeds grows.

Whichever is chosen, state the reason.

### 8. [Minor] E5's u_low reading is almost guaranteed, and the retry reading cannot show support is the cause

**Problem.** Under the neutral U line, u_mid probes sit at 0.02 or above and most u_high probes at 0.70. Nearly all misordered pairs therefore involve u_low for any model: "mainly from u_low" is close to certain whatever the explanation. The retry-share reading (at least 0.5 against a base share of one third) has no interval. Failure kinds also differ in more than their training counts, for example in history-length mix. So "mainly from retry" places the shortfall but does not show that thin support causes it.

**Fix.** Make these discriminators instead, all computable from the saved neutral-U rows:

- the shortfall by the exact neutral-U probability of the u_low probe (for example below and above 0.01);
- per-probe consistency across seeds of the failures' log-odds, such as an intraclass correlation. If the same probes are misranked by every seed, that points to probe construction; if different probes are misranked, that points to seed variation;
- the upper tail of the failures' log-odds. `failure_logodds_q90` is already computed but never read;
- bootstrap intervals over seeds for the shares.

Reword the retry row of section 7 to "where the shortfall sits; cause not identified".

### 9. [Minor] E7's correlation between AUC and gap is largely mechanical

**Problem.** The AUC is mostly a function of how far u_low sits from the failures, and the gap measures that same distance. They will correlate whatever the cause. The section 7 row "direct support for the sharpening account" overstates this.

**Fix.** Read the account from which component moves under RT, paired by seed: do the failures' tail log-odds fall, or do the u_low log-odds rise? Keep the correlation descriptive only.

### 10. [Minor] E4's estimate of probe-file variation is confounded and too optimistic

**Problem.**

- SD(F2 − F1)/√2 captures only how much the file effect differs from run to run. A file effect shared by every model shows up in the mean of F2 − F1 and is ignored. With two fresh files, the spread of that shared effect cannot be estimated at all.
- Files are not independent. About 14% of F1's probes share their history and query with F2 (and about 14% with S), and roughly 10% are duplicates within a file. So the Hanley–McNeil standard error is optimistic.
- The 0.5 ratio cut-off is applied to a point estimate with no interval.

**Fix.** Per run, bootstrap probes within strata in each file to get an empirical file-sampling SD, and compare it with the seed SD. Report the mean of F2 − F1 as the shared file effect, separately. State the overlap, and label the ratio descriptive.

### 11. [Minor] Operating-characteristics wording and inputs

**Problem.**

- `FILE_SD = 0.01` is described as "about twice the Hanley–McNeil SE … deliberately generous". It sets the SD of F2 − F1, which under that SE is already about 0.009, so it is close to the SE, not double it. With 0.02 instead, certification at median 0.96 drops from 0.68 to 0.52, and at 0.97 from 0.93 to 0.82.
- The "as published" spread pools three logging mixtures and counts seed 31 three times. The same-recipe log SD is 0.30.

**Fix.** Reword, add the `FILE_SD = 0.02` sensitivity row, and add a row at a spread of 0.30.

### 12. [Minor] Seed parity changes the scored line's text

**Problem.** `counterbalance(seed) = seed % 2` swaps the code letter. The neutral U line reads "Task [B]: explore the house." for even seeds and "Task [A]: …" for odd seeds. In the published runs, the four odd-seed runs average 0.893 and the eight even-seed runs 0.934, and three of the four failures are odd. But three of those four odd runs are seed 31, so seed and parity cannot be separated. "Seed" here bundles data, names, initialisation and the prompt letter.

**Fix.** Report a descriptive odd-against-even split, and note it in section 3 as part of what "seed variation" includes. RT is balanced at three odd and three even seeds; RL is not (two odd, one even).

### 13. [Minor] The section 2 simulation is not committed and its inference depends on an arbitrary noise SD

**Problem.** No script produces "0.81, 0.95, 0.99". I reproduced roughly those numbers only when the failures also get noise. The conclusion "failures near −5" depends on the assumed noise SD of 0.6: with SD 0.3 the observed AUCs imply failures near −4.4, with SD 1.0 near −5.5. Location and noise are not identified from the AUC alone.

"Clearly below 2%" also overstates what is needed. Because u_mid and u_high pairs are almost always ordered correctly, 0.90 needs the u_low-against-failure pairs to be ordered correctly only about 70% of the time.

**Fix.** Commit the script, report the sensitivity to the noise SD, and soften the wording.

### 14. [Minor] Scope and wording of the verdict

**Problem.**

- "Competent on every fresh seed, but not reliable at the margin" is false if some F2 AUC is below 0.90.
- The label "not reliable" for one failing seed sounds stronger than the evidence. A single failure in six is consistent with $q = 0.9$.
- SI2's gate also required the template code to be read (slope at least 0.5). Certification cannot cover that check under the firewall.
- RT doubles the per-run cost of every arm in the milestone, and may change the very dependence the milestone studies.

**Fix.** Use "competent by SI2's rule on F1 on every seed" and "not certified". Add to section 11 that the template check and dependence existence are not certified, and give RT's cost implication for the milestone.

### 15. [Minor] Two operational choices could depend on outcomes

**Problem.**

- The coordinator's one resubmission after an infrastructure failure should be decided blind to outputs.
- A failed equivalence check makes a run unusable. Since the 120-probe check is stricter than the 20-probe smoke check, this could make the verdict "not determined" without anything being wrong with the models.

**Fix.** State that resubmission is decided on job state and logs only, without opening any `competence.json`. Consider re-scoring with SI2's scorer, which costs about 3 minutes, instead of discarding the run, or state why that is not done.

---

**On the other specific questions.**

- **Single pre-specified candidate.** It is not outcome-selected on SIcal data. Seeds, files, thresholds and the candidate are all fixed before any SIcal score. The choice is informed by SI2's and SI2c's published AUCs and by the CPU probe analysis, and both are disclosed. That is legitimate for a new question on new data. Section 1 should still say that the published values also motivated choosing RT, not only the sizing of the rule.
- **KL on F1 only.** This is acceptable. The KL ratio has always been 4% to 9% of the baseline against a limit of 50%. Scoring F2 under the object-naming lines would add firewall exposure for no gain.
- **Two fresh files.** This is right for robustness to drawing a different file from the same builder. It does not test the builder's own design choices; point 8's diagnostics do that better.
- **Old data.** Nothing re-reads SI2 or SI2c score files. SI2c is never called confirmatory, and no earlier criterion is relaxed, provided point 2's commitment about the gate file is added.
