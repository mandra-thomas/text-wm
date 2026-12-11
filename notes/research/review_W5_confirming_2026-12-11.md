# Confirming review of W5 (cross-policy generalization, design version 2, commit 758ffaa)

Date: 2026-12-11.

## Verdict: freeze after fixes

Four changes are needed before the tag (points 1 to 4). All are edits to analysis code, a check or text. None needs the query sets rebuilt, a new hash or more GPU time.

- **Point 1** can stop the whole unattended chain on a correct pipeline.
- **Point 2** makes the automatic label on the main question wrong in both directions.
- **Points 3 and 4** correct what E4 and E1 may be said to show.

**What I read and ran.**
- I read the design, the response, both earlier reviews, all W5 code and the B code it imports.
- I recomputed exact references on the frozen query file. Its hash matches `W5_probes.expected.json`.
- I ran the real `heterogeneity` and `compare_check` limits on invented models, and four of the thirteen tests (all pass). The laptop was too loaded for the rest. No GPU code was run.
- I used B's `run_meta.json`, `val.json` and `train_meta.json` for timings. To check the format I printed the first 120 characters of two stored S rows. I computed nothing from stored scores.

## Were the earlier critical points resolved?

| Earlier critical point | Status |
|---|---|
| Method 1: margin as large as the errors, cue control already met | Resolved. No margins or equivalence readings remain, and the cue result is stated as a known limit. The numbers quoted for it are correct. |
| Method 2: history shift confounded with difficulty | Resolved. The six matched sets have mean outcome variance 0.077 to 0.082, all 300 contexts distinct, and at most 8 contexts shared between any two. A wording overstatement remains (point 5). |
| Method 3: heterogeneity comparator and arithmetic | Half resolved. The comparison now involves selection, at a fixed share of privileged episodes. But it varies exploration rather than diversity (point 3), and the new competence rule is faulty (point 2). |
| Method 4: the first test was not a test | Resolved. A reversal needs two opposite simple effects, empty histories are split out, and it is described as a size. |
| Implementation 1: scoring check below bf16 resolution | **Not fully resolved.** Two limits were loosened correctly. The third can still fail correct runs of privileged arms, including one the gate requires (point 1). |

The other earlier majors are resolved in code: probe hash enforced, per-unit failure handling, adapter configs checked, stale gate removed, dependency flag added, metrics saved before the report.

## CRITICAL

**1. The check's KL limit can still fail a correct run, and the gate depends on it.** `wf/research/w5/checks.py:10, 63-66`; `scripts/research/W5_gate.py:59`.

The check requires the mean interventional KL over 96 rows to change by at most 0.005 nats. The derivative of that KL with respect to the log-odds is the model's probability minus the interventional one. For S this is near zero, so rounding cancels. Privileged arms are *supposed* to be far from the interventional probability, so rounding enters at first order.

I simulated this on the 32 real check probes, using each arm's exact reference as the model and Gaussian log-odds noise on the 1/16-nat grid. The table gives the chance that a correct run fails the KL limit. The second number in each cell is when a quarter of the noise variance is common to all rows.

| Arm | Noise SD 0.10 | Noise SD 0.15 | Noise SD 0.20 |
|---|---|---|---|
| S-like | 0% / 0% | 0% / 0% | 0% / 0% |
| M25 | 1% / 15% | 12% / 34% | 20% / 47% |
| P | 6% / 29% | 20% / 44% | 35% / 56% |

`notes/numerical_sensitivity.md` section 4.2 measures mean absolute differences of about 0.10 nats (an SD near 0.125) for three 7B to 9B models under a GPU or software change. OLMo is unmeasured. The risk disappears if the smoke lands on an L40S, as B's seed 0 did, but nothing ensures that.

Consequences:
- P seed 0 is a gate requirement, so one unlucky check cancels all 1.9 GPU-hours with nobody there.
- In the full rescoring, 15 of the 27 runs are exposed. Losing any one M25 seed leaves E4 with two seeds and a t multiplier of 12.7.
- The exclusions would fall selectively on the arms with the largest interventional error, which biases what is reported.

*Fix.* Replace the KL leg with the mean absolute difference in success probability between rescored and stored rows, at most 0.05. Keep the median and 95th-percentile limits. Update section 6, `test_compare_check` and the gate docstring. Model identity is already proved by the hash.

## MAJOR

**2. `diversity_reading` is wrong in both directions, because own-reference error is not a competence measure comparable with the realised difference.** `analysis.py:222-236, 244-246`; design section 5, E4.

Squared error against the interventional reference splits exactly into three parts: the exact selection, the own-reference error, and twice the mean product of the selection and the learning residual. The rule looks only at the second. The third is first-order in the residual and is usually larger.

*It reports "confounded" for equally competent learners.* If two models each learn the same fraction of their own arm's selection, the own-reference error is that arm's exact selection times the squared unlearned fraction. M25 has far more selection than H4 on most sets, so M25 gets the larger own-reference error automatically. I ran the real code with both models learning exactly 80%:

| Set | Exact difference | Realised difference | Own-reference difference | Label from the code |
|---|---|---|---|---|
| hist_rand | −0.037 | −0.024 | −0.0014 | confounded with competence |
| dep_P | −0.114 | −0.073 | −0.0047 | confounded with competence |
| hist_S5 | −0.010 | −0.0065 | −0.0004 | confounded with competence |

Any same-direction own-reference difference that is clear of zero triggers this label, even at 6% of the effect. B's published dose curve puts the fraction learned at 0.65 to 0.83, so this is the *expected* case. Own-reference error on `hist_rand` is also partly coverage, since H4 was trained on such histories. Coverage is one of the ways diversity is supposed to help.

*It reports "competence matched" when learning quality produced the result.* With M25 learning 60% and H4 140% of their selection, `dep_K` is labelled "diverse **worse**, competence matched": realised +0.014 against exact −0.009, own-reference difference −0.0007. On `hist_P` the same shares give "diverse worse, competence matched", and the reverse shares give "diverse better, competence matched" at 3.5 times the exact value. These shares were chosen to show the failure. Overshoot is not excluded by B's seed spread for mixtures.

The design's own reading rows ("realised near exact", "realised smaller than exact") are not computed at all. Only a point value is printed beside the realised one.

*Fix (analysis only).* Add the **learning difference**, the realised minus the exact difference. Compute it per seed and per query, with the same two intervals; the exact part adds no noise. Label from it:
- Realised not clear of zero: "not separated". Add "predicted benefit not realised" if the learning difference is clearly positive.
- Realised clear, learning difference not clear: "diverse better (or worse), about as the data predict, gap not separated".
- Both clear, same direction: "better (or worse), learning differences contribute". If the exact value has the opposite sign: "due to learning, not data".
- Both clear, opposite directions: "better (or worse), only partly realised".

Keep own-reference error as a printed number, not a gate, and print the product term so the split adds up. If the coordinator wants the present rule kept, print it as a secondary label and do not call it competence. Also state row precedence in the design table, since rows 2 and 3 overlap.

**3. H4 against M25 varies how exploratory the non-privileged data are, not how diverse they are.** Design sections 1, 3, 5, 6; `data.py:28-29`.

Both arms take 25% of their *episodes* from P. The rest is S in M25 and rand, S5 and S in H4. I computed exact errors for two mixtures W5 does not train, each 25% P plus a *single* other policy:

| Set | M25 (P + S) | P + S5 only | P + rand only | H4 (P + rand + S5 + S) |
|---|---|---|---|---|
| hist_rand | 0.0392 | 0.0051 | 0.0009 | 0.0024 |
| hist_S5 | 0.0116 | 0.0023 | 0.0035 | 0.0013 |
| hist_S | 0.0069 | 0.0017 | 0.0180 | 0.0011 |
| hist_P | 0.0146 | 0.0089 | 0.0169 | 0.0101 |
| dep_P | 0.2294 | 0.1296 | 0.0668 | 0.1155 |
| dep_P5 | 0.1245 | 0.0656 | 0.0330 | 0.0575 |
| dep_K | 0.0197 | 0.0116 | 0.0078 | 0.0107 |

One more exploratory policy (S5) gives 88% to 93% of H4's exact benefit on `hist_rand`, `dep_P` and `dep_P5`, and more than all of it on `hist_P`. Pure random data gives *more* than H4 on `dep_P`, `dep_P5`, `hist_rand` and `dep_K`. So a label "diverse better" would be read as support for diversity when the exact calculation says exploration does most of the work.

The privileged share is also fixed only for episodes. H4 has far more take outcomes (the earlier review counted 60,207 for rand, 33,146 for S5 and 17,373 for S per 20,000 episodes), so privileged takes are a smaller fraction of what is scored.

*Fix (text and report; no training).* Call the contrast "broader, more exploratory experience at a fixed privileged share of episodes". Add the two exact comparator columns to the E4 table (`take_success_prob_mixture` needs two more mixtures). State that E4 cannot separate diversity from exploration or number of take outcomes. Replace "diverse experience helps" in section 6. Separating them would take a P + S5 arm, a better use of the milestone's compute than more seeds alone.

**4. E1's baseline and sign do not match its readings.** `analysis.py:171-174`; design sections 5 and 6.

Every E1 contrast is error on a policy's histories minus error on *random-tester* histories. For the rand arm that is a move off its training histories. For S, S5, P and the mixtures, the random histories are the foreign ones, so a negative value *is* the cost of shift and a positive one its opposite. The reading table says only "large". The contrast the question calls for, S from its own histories to K's, is never computed. The same 300 `hist_rand` queries also enter all 55 contrasts, so one peculiarity of that set moves them together.

*Fix.* Add the home-referenced contrast (error on each set minus error on the arm's own histories) for rand, S5, S, P and P5, and read E1 from that. State the sign convention. Print the perfect-learner value beside each row, since section 5 says it predicts the privileged arms' change but the E1 table omits it.

## MINOR

**5. "Only the history distribution differs" is too strong (design section 4).** The rule and strata are common, but the sets differ in which object the task line names. Of the 75 queries in the high stratum, the task names the queried object in 10 (`hist_P5`) to 31 (`hist_rand`), and privileged models' errors depend on exactly that. The settled stratum differs too: 42 of 75 are "object already carried" in `hist_P`, against 9 in `hist_rand`. Say so, and add a version of E1 averaged with equal weight over stratum by role.

**6. The matched sets hold few distinct answers.** The mean interventional probability in the "high" stratum is 0.80 in every set: these are queries on a box where a look reported the object. The rest sit near 0, 0.05 and 0.12. This is why surface cues nearly suffice, and it belongs in section 6. `hist_K` is also close to `hist_S` (60 checks in its histories against 40), so it is a weak held-out test. `dep_K` is the stronger one, with 61 of 250 certain successes.

**7. The smoke's 10 minutes is a single point of failure.** I expect 4 to 5 minutes, but B's first run in a job took up to about two minutes extra, and the smoke starts Python twice and hashes 2.5 GB. The limits sum to 1.94, so raise it to 13 minutes (1.98 GPU-h).

**8. Other time limits.** On an L40S I estimate 34 to 36 of 38 minutes for rescoring, about 31 of 38 for trainA and about 23 of 30 for trainB. If rescoring overruns, PR is lost first, as intended. Acceptable.

**9. The submit script omits some preconditions.** It does not test B's `probes/probes.jsonl` (the smoke's training step crashes without it), `olmo_revisions.json` or the base snapshot, `adapter_config.json`, B's score files (if absent, B's matrix is silently empty and "same training data" prints False), or scratch quota. Add `test -s` lines. Also, if a later `sbatch` is refused, `set -e` leaves earlier jobs queued; `scancel` them in a trap.

**10. Wrong own-reference in the metrics file.** `W5_analysis.py:36, 48, 94`: `B_OWN.get(arm, "int")` gives H4 and `M25_w5` the interventional reference, so their stored `sq_own` is just `sq_int`. Map `M25_w5` to `obs_M25` and drop the field for H4.

**11. The report lacks what decides its readings.** Query intervals are not printed for E2 and E3, nor the interval that fixes the E4 label. Scores missing from a run marked DONE drop out without being listed.

**12. "Bound" is the wrong word for the batch effect.** One retrained seed gives one draw of the offset. Call it an indication.

**13. A vacuous assertion.** `test_probe_sets` checks that selection-free arms' own reference equals the interventional one, but `OWN` defines it that way. The claim is correct (the first three are tested elsewhere; PR and Q hold by construction), so either remove it or say so.

**14. Set expectations for E4.** B's published seed spread for mixtures is wide (M25's settled effect has an interval from −0.78 to +3.06), so "not separated" is likely on many sets with three seeds. Say that in section 6 now.

**15. E2 counts.** For four of the six policies the three references coincide, so about 10 of the "18 evaluation contrasts" are distinct.

## Checked and found correct

- **Exact references.** H4's pooled reference, the checker and the take-over reference (history factors kept, the query's dropped). Every exact figure quoted for E2 and E4 reproduces: 0.459 and −0.009 on `dep_P`, 0.0024 against 0.0392, 0.1155 against 0.2294, negative on all twelve sets, 138 distinct `dep_P` contexts.
- **Training data.** Random streams do not collide with B's, H4's pick is independent of the state, M25's retrain matches B's data, and the training loop equals B's apart from the midpoint save.
- **Inputs.** Run lists match the gate and analysis. All 54 adapter files are in the manifest under the expected paths. The check file has 32 probes and 96 rows for each of 27 runs. Only adapters were deleted from ICE, so B's scores and probes should still be there.
- **Cluster logic.** Environment variables, relative paths, resume, gate reading and `afterok`/`afterany` behaviour are right. A failed gate makes later jobs exit at once, and a crashed smoke cancels them while the analysis still exits cleanly. The smoke scores S then P on one base model, so its check would catch an adapter that failed to unload. All scripts pass `bash -n`.

## Required before the tag

1. Replace the KL leg of `compare_check` (point 1).
2. Relabel E4 from the learning difference, demoting own-reference error to a reported number (point 2).
3. Rename the E4 contrast and add the two exact comparators (point 3).
4. Add home-referenced E1 contrasts, the sign convention and the exact column (point 4).

Strongly advised, a few lines each: points 7, 9 and 10. The rest can be done now or logged. With points 1 to 4 done and the test suite passing, I see no reason for another full review; a check of the diff is enough.

---

# Check of the fixes to W5: 758ffaa to 6b365f0

**Verdict: freeze, after one text edit** (item A). It changes no code and no label logic, and needs no test run or further review from me.

I read the whole diff, ran `bash -n` on the submit script, and tested the trap with a five-line dry run. No tests or simulations were run.

## Required before the tag

**A. "Only partly realised" is given the wrong cause (design sections 5 and 6).** My own suggested wording caused this.

Section 6 reads the label as "models do not extract all the benefit that the pooled data contain". But the advantage also shrinks when M25 learns *less* of its own harmful selection. If both models learn 80% of their selection, the gap falls to 64% of exact, and H4 is *better* than its perfect learner. Nothing was left unextracted. B's published fraction learned (0.65 to 0.83) makes this the expected case, so the frozen table would probably print a wrong conclusion. For the same reason, section 5's "$\Delta_{\mathrm{learn}}$ is exactly the second part" is wrong: two models that learn equally well still have a non-zero learning difference.

Edits:
- Section 5: replace that sentence with "$\Delta_{\mathrm{learn}}$ is what the two models' departures from perfect learning contribute. It need not be zero when both learn equally well: if each learns the same fraction of its selection, the advantage shrinks."
- Section 6 row: "H4's realised advantage is smaller than the data predict. Either H4 learned worse, or M25 learned less of its own selection than a perfect learner would; compare each arm's realised and exact error and the shares of selection learned." Both are already printed in the report.

## Your specific questions

- **`gap_reading`: correct.** Every branch matches the section 5 table, including the sign handling and the "incomplete" case. One of its worries resolves itself: the exact value is a constant, so both differences have the same seed spread. "About as the data predict" can therefore only appear by the seed interval when the realised difference is at least about half the exact one. Optional: change "benefit in the data not realised" to "not fully realised" (that string is also in the test and the design).
- **Learning difference in `heterogeneity`: correct.** The exact part is subtracted per query, seed means give the t interval, and the seed-averaged values give the query interval. The `P+S5` and `P+rand` comparators are built correctly.
- **`history_shift`: correct.** Five arms against five foreign sets gives 25 contrasts; the sign, homes and exact column match section 5. Adding P and P5 to `HOME` does not disturb E3.
- **`trap ... ERR` and preconditions: correct.** In the dry run a refused submission inside `VAR=$(...)` fired the trap, cancelled the earlier job and exited 1. A refused analysis job also cancels the GPU jobs, which is the safe choice. The limits sum to 1.98 GPU-h. The new refusal when `gate.json` exists means a deliberate resubmission must delete it first. Two things are still not tested before submission: scratch quota (check by hand) and `adapter_config.json` (the gate catches it).
- **Section 5 against the code:** it matches, apart from item A.

## Status of my points

| Point | Status |
|---|---|
| 1 Scoring check | Fixed. Mean probability difference at most 0.05; no trace of the KL limit remains. |
| 2 E4 label | Fixed in code; wording of item A outstanding. |
| 3 Exploration, not diversity | Fixed in title, limits, report columns and milestone. |
| 4 E1 baseline | Fixed. |
| 7 Smoke time | Fixed. |
| 9 Preconditions | Fixed, with the two small gaps above. |
| 10 Own reference | Fixed. |
| 11 Report | Fixed. |

I found nothing broken by the changes.
