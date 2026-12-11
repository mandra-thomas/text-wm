# Methodological review of W5 (cross-policy generalization in the house environment)

Reviewed: `notes/research/W5_crosspolicy_design.md` at 7cadbf8, `wf/research/w5/{analysis,probes,policies,data,run,checks}.py`, `scripts/research/W5_{analysis,gate,power}.py`, B's world, data and results notes. Date: 2026-12-11.

**What I computed and did not compute.** I used the frozen probe file (exact references only), regenerated training episodes from seeds, and ran simulations. I opened no model score file. Any model error I cite is a number printed in `B_results.md` or in the W5 design.

**Where a number comes from a simulation I say so.** The simulations assume a simple error model (independent log-odds errors per query, with a part shared by all seeds). They show what a test can do, not what the models will do.

**Summary.** The exact references are well built, and I found no leakage. The problem is the four tests.

- The deployment sets are so easy, on the KL scale used, that a lookup table on two surface cues and the task-line role scores about 0.01 nats. That is half the equivalence margin.
- T1's value is already known.
- T2 compares two query sets of different difficulty and will probably read "difference" (negative) with no history-shift effect at all.
- T3's reading does not follow from its estimand.
- T4 can be negative purely from the arithmetic of sample sizes. It cannot address the question of policy-invariant recovery that it is attached to, because none of its arms carries a policy-dependent distortion.

Points 1 to 4 block the freeze.

---

## CRITICAL

### 1. The margin is as large as the quantities it bounds, and the negative control already shows the sets do not measure dynamics

Section 6 defends ±0.02 nats as "about 6% of the error of a history-blind constant on B's probes, and about twice the S model's whole error". The second half is the problem. An equivalence margin of twice the whole error being compared cannot support "transfers" or "no benefit".

The design's own model-free predictors, scored on the frozen probe file, give the following interventional errors in nats. The last two columns refit the same predictors on each set itself (in-sample), with one constant for "blind".

| Set | Blind, fitted on B's probes | Cue-only, fitted on B's probes | Blind, own-set fit | Cue-only, own-set fit |
|---|---|---|---|---|
| dep_rand | 0.126 | 0.011 | 0.049 | 0.008 |
| dep_S5 | 0.212 | 0.012 | 0.211 | 0.011 |
| dep_S | 0.329 | 0.011 | 0.323 | 0.010 |
| dep_P | 0.096 | 0.009 | 0.021 | 0.005 |
| dep_P5 | 0.129 | 0.010 | 0.047 | 0.007 |
| dep_K | 0.424 | 0.064 | 0.428 | 0.016 |

- A lookup on the task-line role plus two binary cues is within 0.012 nats of the truth on five of six sets. `B_results.md` section 6.6 puts B's arms at 0.002 to 0.019 nats on its analogous on-policy privileged set, so the lookup is in the models' own range.
- On dep_P a single constant, with no history and no task, is at 0.021 nats. That is essentially the margin.
- Section 6.4 says that if the cue-only error is close to the models', "the matrix cells say little about dynamics beyond the surface cue". That condition can be evaluated now, and it is met or nearly met. The standing rule is that the control "must show the cue does NOT give the answer away". Deferring this to the results note is not acceptable when it is known before the freeze.
- T4 is a difference of non-negative errors, so it cannot go below minus the components' mean error. If that mean is under 0.02 nats, as B's result suggests for dep_P, a benefit larger than the margin is arithmetically impossible. "No benefit of heterogeneity beyond 0.02 nats" would then be a floor artefact. The same applies to T3 and to the negative side of T2.
- The control is also biased in the models' favour. It is fitted on B's stratified `int` set (a quarter settled, a quarter high-probability) and scored on natural sets, so its error is partly miscalibration. It also omits a relevant cue: a box reported *unlocked*. That omission is why it looks bad on dep_K, and only there.

**Fix (before any score).**
- (a) Change the primary scale to a floor-free one: the seed-paired difference in the log of the mean interventional error. A pre-set ratio margin such as ±log 1.25 asks whether an error is proportionally larger. Keep raw nats beside it.
- (b) Evaluate on queries that can discriminate. Drop the empty history, remove duplicate contexts, and stratify on the exact probability (as B's `int` set did), drawing histories from each policy. Scoring is cheap, so 2,000 queries per set is feasible.
- (c) Fit the cue-only control in-set as well, with the unlocked cue added. Pre-specify the threshold at which a set is declared uninformative.
- (d) Alternatively, or in addition, run the coverage and heterogeneity contrasts at a smaller training size (for example 2,000 episodes), where errors are off the floor. At 20,000 episodes of a small world these arms are probably near asymptote.

### 2. T2 is confounded with query difficulty, and probe sampling error does not cancel in it

T2 subtracts errors on *different* query sets with the model fixed. Section 5 calls this identified "because the model and the reference are the same in both terms". That identifies a number. It does not identify "history shift" as its cause. The two sets differ a great deal on exact quantities:

| Exact property | dep_S | dep_K |
|---|---|---|
| Queries settled by the history | 11% | 33% |
| Interventional probability exactly 1 | 7 of 500 | 117 of 500 |
| Mean outcome variance (probability times one minus probability) | 0.091 | 0.049 |
| Mean outcome entropy, nats | 0.307 | 0.180 |
| Exact prompt seen in the S arm's training data (seed 0) | 42% | 34% |

For a given log-odds error, KL scales approximately with outcome variance, so dep_K is about half as sensitive. I simulated a model with the *same* log-odds error distribution on both sets, that is, with no history-shift effect. T2 came out at −0.003, −0.005 and −0.011 nats for three error sizes, with unadjusted p below 0.05 in 98% to 100% of runs. It was almost always inside ±0.02 as well. So the expected null result is "difference (but inside the margin), negative", which section 6.2 interprets as "better off its own distribution". A real deterioration of similar size would be hidden.

Section 6 also says that probe sampling error "is shared by the arms of a contrast and mostly cancels". That is false for T2. The two sets are independent samples, and the sampling difference between them is a constant common to all three seeds. A t test across seeds therefore treats it as signal. In simulation, two samples of 500 drawn from the *same* dep_S population gave p below 0.05 in 22% to 32% of runs, and p below 0.0167 in 9% to 15%. T3 inherits a smaller version of this.

The wording is wrong too. "Does not carry over" is far too strong for a difference of a few hundredths of a nat.

**Fix.** Use the same queries in both terms. The right estimand is policy-shift cost on dep_K: the S model's error minus that of a model trained on K's own episodes. That needs three short runs, and it makes K an ordinary arm scored only on dep_K. If compute forbids it, use a difference in differences:

$$T_2' = \left[K^{\mathrm{int}}_{K}(S) - K^{\mathrm{int}}_{S}(S)\right] - \left[K^{\mathrm{int}}_{K}(\mathrm{rand}) - K^{\mathrm{int}}_{S}(\mathrm{rand})\right],$$

on the log-error scale, since on the nat scale the composition effect is multiplicative and does not cancel. Failing both, demote T2 to descriptive and report it by stratum. In either case add a bootstrap crossed over queries and seeds, and require it to agree before reading "difference".

### 3. T4 compares H3 with an average, so "heterogeneity helps" follows from arithmetic, and "better than single-policy" is not what it tests

(a) **Comparator.** H3 is compared with the *mean* of rand, S5 and S. If one component is poor and H3 merely equals the good ones, T4 is negative. Section 6.2 would then say "heterogeneous experience recovers the interventional dynamics better than single-policy experience". That is false whenever one of the single policies does as well. The comparison with the best component is only exploratory, and it picks the best component *per seed on the same scores*. Taking the minimum of three noisy values biases it against H3.

(b) **Sample size of the thing being scored.** "At the same sample size" is true of episodes but not of take outcomes, the only thing evaluated. In seed 0's LR9 training data:

| Arm | Take outcomes in 20,000 episodes | Successful takes |
|---|---|---|
| rand | 60,207 | 4,530 |
| S5 | 33,146 | 4,934 |
| S | 17,373 | 5,289 |
| H3 | 36,612 | 4,903 |

H3 sits at the components' mean, but estimation error is convex in sample size. If error were simply inversely proportional to the number of take outcomes, with no effect of coverage or diversity, H3's error would be 21% below the mean of its components' errors. T4 is therefore expected to be negative under a pure sample-size account, which section 6.1 does not list. The same 3.5-fold gap between rand and S confounds T3.

(c) **It does not test the motivating idea.** The owner's question is whether mixing policies helps recover the policy-*invariant* dynamics. That is interesting when each policy alone distorts the conditional. Every T4 arm has zero selection: its exact conditional already *is* the invariant one. There is no policy-dependent shortcut for heterogeneity to remove, so T4 is a data-efficiency comparison among three unbiased sources. The design justifies this as avoiding selection "in the target", but the cost is that the hypothesis is not tested. Section 6.1 concedes that T4 cannot separate coverage from invariance. In fact invariance makes no prediction here at all.

(d) **"Held-out deployments" is a weak label.** About two thirds of dep_P queries have an exact prompt that occurs in *every* arm's training data (rand 69%, S5 69%, S 64%, H3 68%, P itself 70%). On dep_K, H3's exact-prompt coverage (34%) equals S's and S5's. So "the union of three policies covers more" is not borne out, on the only coverage measure the design has.

**Fix.**
- Replace the comparator with one fixed, pre-named single policy. S5 is the natural choice: its random-action rate (0.50) is closest to H3's average rate (0.57), and its take count (33,146) is closest to H3's (36,612). H3 minus S5 then isolates mixing *across* episodes from the amount of randomness.
- Let the reading "better than single-policy" require H3 to beat each component. Otherwise say "better than the average single policy".
- Rename the test "pooling selection-free experience". State in section 5 and in every T4 row that it is uninformative about heterogeneity as a remedy for policy-dependent shortcuts.
- Report the existing S, M25, M50, M75 and P gradient against its exact selection as the analysis that bears, descriptively, on that question.

### 4. T1 is not a test, and it does not measure a reversal

(a) **It is an algebraic restatement of "the P model is more optimistic than the S model on P's queries".** The entropy terms cancel, leaving, up to clipping,

$$T_1 = -\frac{1}{|D_P|}\sum_{x \in D_P}\left(\pi^{P}(x)-\pi^{\mathrm{int}}(x)\right)\left(\operatorname{logit} f_{P}(x) - \operatorname{logit} f_{S}(x)\right).$$

The first factor is exact and model-free. So T1 only says that the P model learned P's conditional on P's kind of query, which B already reported for *these same adapters*.

(b) **It is not fresh.** Of dep_P's 500 queries, 52% have an *empty history*, and 46% are an empty history with the task line naming the queried object, which is at most twelve distinct prompts. Only 262 of the 500 contexts are distinct, and 60% of dep_P's prompts are ones B's `int`, `onpol_P` or `onpol_S` sets already contain (counting all three task lines). Empty-history queries supply 86% of T1's exact value. "New, fresh probe sets" in section 2 is therefore misleading for T1. The authors have also already computed the seed SD of this same interaction from B's scores on `onpol_P`, so T1 was not blind in any useful sense.

(c) **It does not license "reverse the comparison".** T1 is an interaction. It can be large and negative when S wins, or P wins, on *both* references. A reversal needs two simple effects of opposite sign: P better than S against the deployment reference, *and* S better than P against the interventional reference.

**Fix.** Take T1 out of the family and label it a manipulation check or replication. Report the two simple effects, and define "reversal" as both having the predicted sign with intervals excluding zero. State the identity above. Report it separately on empty and non-empty histories. With T1 removed, the honest family is three tests. Section 6.5's "strictest step" power figure (0.46) does not apply anyway, because T1 always occupied that step.

---

## MAJOR

### 5. T3's interaction does not mean "each model is better on its own histories"

A negative T3 is compatible with one model being better on *both* sets. It is an additive interaction on a scale that differs by set (mean outcome variance 0.064 on dep_rand against 0.091 on dep_S). If the rand model has uniformly larger log-odds error everywhere, T3 is negative with no coverage match whatever. If S has the uniformly larger error, which is plausible given that it saw 3.5 times fewer take outcomes, T3 is positive. Section 6.2 reads the first as "training coverage matters".

**Fix.** Read "crossover" only if the two simple effects have opposite signs. Use log errors, so that a uniform multiplicative advantage cancels. Otherwise report "one arm better overall, by different amounts". Add the sample-size account to 6.1.

### 6. The "interventional" reference on privileged histories is not what happens when a planner takes over

Section 1 describes the reference as predicting "what would happen if a planner chose the action". The code's interventional probability treats *every* action in the history as set. But dep_P and dep_P5 histories were generated by a privileged agent. If a planner overrides only the queried take, the earlier actions remain evidence about the layout: an informed agent that looked around instead of taking has revealed that the object is not takeable. The probability relevant to a take-over keeps the history's policy factors and drops only the query's.

I computed this. On dep_P with non-empty histories the mean is 0.047 for take-over against 0.063 for all-actions-set, and the two differ by more than 0.05 on 13% of those queries. The mean KL between them is 0.014 nats (0.007 over all of dep_P, 0.006 over dep_P5). That is comparable to the errors being compared, and two of T4's three sets are affected. For same-information policies the two coincide.

**Fix.** Correct the wording: the reference is for a planner that chose *all* the actions, and it is policy-invariant for that reason. Store the take-over probability as a third reference. Report T4 against it, and split "evaluation selection" into a history part and a queried-action part.

### 7. A near-certain "difference (but inside the margin)" has no interpretation

`analysis.reading` returns "difference (but inside the equivalence margin)", but section 6.2's table has no such row. With seed SDs near 0.001 to 0.005, a 0.005-nat effect could be "significant", and the table would then say "training coverage matters" or "dynamics do not carry over".

**Fix.** Add a row: "detectable but practically negligible; no substantive claim". Make it override the "difference" column.

### 8. Arm is confounded with training batch in T4, and the check is too weak

Every rand and S run is B's, and every S5 and H3 run is new. Hardware, library state and job differ between exactly the groups T4 contrasts. The check retrains one seed of one arm and tolerates 0.01 nats, which is half the margin, at least twice the quoted on-policy seed SD, and possibly 100% of S's error. It can pass with a material offset, and it can fail on ordinary nondeterminism and discard T4. A one-seed check also says nothing about rand.

**Fix.** Replacing the comparator with S5 (point 3) removes this confound entirely, because both arms are new. Otherwise, retrain rand and S at seeds 0 to 2 in W5. If the check stays, set its tolerance relative to the seed SD and report the offset as a bias bound on T4, not a pass/fail.

### 9. The expansion rule is an uncorrected second look

Section 7.5 adds seeds 3 to 5 only when T4 is "not determined" and recomputes it on six seeds that include the first three. That is outcome-dependent continuation, and it inflates the false-positive rate. It is also triggered partly by the observed interval width. The code (`t4["reading"].startswith("not determined")`) would also trigger on "not determined (incomplete)" with two seeds, which the design does not say.

**Fix.** Make the follow-up reading depend on the new seeds alone, or split alpha between the looks in the design. Exclude the incomplete case in code.

### 10. The "other scales" in the code are not the contrasts the design promises, and one printed statement is wrong

- Section 6.3 says the *same* contrasts are reported on other scales. For T1 the code reports P minus S instead. The generated report justifies this by saying that "the evaluation-selection term on these scales is model-free". That holds for signed error but not for squared error, where the term is −2 times the mean of (deployment minus interventional probability) times (P model minus S model probability). It does not hold for decision flips either. `sq_dep` is computed and never used.
- "Log-odds error on unsettled queries" is a *signed* mean, like the bias row, so opposite errors cancel. Two of the scales then measure bias, not error. Add the mean absolute log-odds error.
- The decision-flip scale is nearly degenerate. The share of queries with interventional probability above one half is 0% on dep_P, 1% on dep_P5 and 2% on dep_rand. Pessimistic flips are structurally impossible or near-impossible there, so T4's flip rate on two of its three sets can only show optimism. Say so beside the numbers.

### 11. Heavy tails and effective sample size are not reported

Mean KL at a clip of one in a million allows up to 13.8 nats for one query, so one confidently wrong query in 500 moves a cell by 0.028 nats, more than the margin. Duplicate prompts make the effective size well under 500 (dep_P: 262 unique contexts).

**Fix.** Report the median, the share of each cell's total from its top 1% of queries, the number of distinct contexts, and the contrasts with the clip at 0.001. Pre-specify that a reading driven by a handful of queries is flagged.

---

## MINOR

### 12. Three-seed inference deserves a blunter caveat

With 2 degrees of freedom everything rests on normality of three numbers, and the most extreme exact sign test gives p = 0.25. Equivalence is read four times, each at 5%, with no correction, so the chance of at least one false "no difference" is up to about 20%. Holm protects only "difference". State both.

### 13. "The fitted model's error on realised logs" is only approximately what is computed

Queries are chosen uniformly among the takes of an episode, so a take is weighted by one over the number of takes in its episode, which depends on later events and therefore on the hidden state. The claim that expected log loss on realised outcomes equals entropy plus the deployment-reference error is then not exact. In 4,000 fresh episodes per policy, realised minus exact probability on selected queries was +0.013 for P5 (z = 2.8) and within noise for the other five. The analysis uses exact references, so no number changes. Either query all takes or weaken the sentence in section 5.

### 14. Section 5's identifiability language overreaches

"Training coverage" is defined as everything that differs between two datasets, then read in 6.2 as "training coverage matters". Use "training-data difference at an identical target", and mention take-outcome counts explicitly.

### 15. Ranking analysis

`ranking_agreement` includes the one-seed pipeline retrain (`S_w5`) beside S. That ranks a duplicate arm and changes Kendall's tau. Exclude it. Near-ties among selection-free arms make tau mostly noise on the same-information sets. Moreover, on those sets the two references are identical by construction, so tau is 1 by definition and should not be shown as a finding.

### 16. Set selection disclosure

T4 averages dep_P, dep_P5 and dep_K, but dep_P is the set on which B already reported small errors for rand and S. Section 2 discloses this in prose. The results note should also give T4 per set, since the standing rule forbids a pooled mean hiding opposite per-set results.

### 17. Gates and exclusions

I found no outcome-based selection in the exclusion rules. The scoring check is done on B's probes against B's stored scores, competence is report-only, and missing seeds shrink power and do not change the family. That is sound. The one exception is the pipeline check, which conditions T4's readability on a difference computed on T4's own outcome sets (point 8).

---

## Verdict: **freeze after fixes**

**Must be fixed before the freeze** (all need no model score, and most need no GPU):

1. Replace the ±0.02-nat raw scale with a floor-free one, or change the query sets so the cue-only control is well separated from the truth (point 1).
2. Redefine T2 on common queries, or demote it to descriptive, and add a query-by-seed bootstrap (point 2).
3. Change T4's comparator to a fixed single policy (S5), rename it, and delete the "better than single-policy" and "policy-invariant recovery" readings unless each component is beaten (point 3).
4. Move T1 out of the confirmatory family, and define "reversal" by its two simple effects (point 4).
5. Require a true crossover for T3's reading (point 5).
6. Add the "detectable but negligible" row, and fix the expansion rule and the T1 secondary-scale code and text (points 7, 9, 10).
7. Correct the interventional wording for privileged histories (point 6).

Fixes 1 to 4 change estimands or query sets, so under the standing rules they need the coordinator's agreement, a regenerated probe file and hash, and a confirming review.

If that cannot be done by the submission deadline, the defensible alternative is to **freeze W5 as a descriptive cross-policy matrix with no confirmatory family**. The exact-reference decomposition and the cue-only control would be the headline, and T1 to T4 would be reported as descriptive contrasts without "difference" or "no difference" readings. Running the present four tests as confirmatory would most likely produce one foregone result (T1), one composition artefact (T2) and two results near the floor (T3, T4) that the interpretation table would then overstate.
