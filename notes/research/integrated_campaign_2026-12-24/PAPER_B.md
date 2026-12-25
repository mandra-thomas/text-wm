# Training correction, retention and planner outcomes

24 December 2026. This audit uses historical data, including per-seed records that require separate access. It adds retrospective analyses of native training runs, a power calculation and CPU generator checks. The original frozen decisions stand. None of the new comparisons is confirmatory.

**The signed correction contrast can improve even when the planner becomes worse under both prompts.** On the small symbolic model in an informative world, exact inverse-propensity weighting reduced the cost of showing the task relative to neutral exploration by 4.14 percentage points. Yet expected success fell by 1.95 points with the task shown and by 6.09 points with neutral exploration. The archived runs contain all four cells. The corresponding comparison for Qwen3-8B remains open. On its existing 600 unsighted probes, weighting made predictions much closer to the interventional target while worsening agreement with the logged player's outcomes.

## What already exists

References below are commit prefixes in the local repository. All named notes are under `notes/research`. The December 24 LM publication supersedes the local training branch head `bf444e21`. These checks used the LM publication, the study branches and the program audit at `d058eb5e` including its experiment matrix. The matrix predates the LM release.

| Evidence and owner | Actual comparison and split | Decision for this campaign |
|---|---|---|
| LM scale, released `10a24265`, results `b64f560b`, frozen trainer `865e3772`, `LM_design.md`, `LM_analysis/LM_metrics.json` | Qwen3-8B, six seeds 1401–1406. Informed, exact weighted and uncoupled in the informative world, same 900 unsettled probes. The 90 planning records across sizes include only uninformed-task coupling arms. | Completed. Use the estimate and released scores. Independent 8B retention and informative planner comparison missing. No repeat of scale sweeps. |
| PB-AN `2c2cd64e`, `TG_results.md`, `PB_AN_analysis/TG/TG_metrics.json` | Qwen3-1.7B-Base, 16 seeds. Earlier comparison uses all unsettled probes and 0.16 nats. The 1.7B runs are reused in LM. | Completed. Different backbone, endpoint and margin. No independent 8B evidence. |
| PB-COR `367d890c`, freeze `cd826002`, `PB_COR_design.md` sections 3–5, `PB_COR_analysis/metrics.json` | Symbolic Transformer with 410,000 weights, 26 training seeds, two worlds, 13 arms, 64 evaluation prefixes per seed and world. Both original and neutral predictions drive the planner. | Completed and reused below. Cross-fitted visible-only and hidden-state estimators, exact and clipped weighting, clean replay, same-information, tagged mixing and soft labels already exist here. |
| PB-E3A `58dff249`, `PB_E3A_results.md`, and PB-ST `952c1a77`, `PB_ST_results.md` | OLMo-2-0425-1B episode mixtures, seeds 3–14. Separately 32 scratch seeds on settled failures, their open twins and support manipulations. | Completed. Mixture composition and task redraw address other interventions. |
| B2 `3f2788f9`, B7Bt `cd481a1d`, W5 `f7ea5628`, respective `*_results.md` | OLMo 1B and 7B privileged, replayed and same-information data. W5 compares deployment references. | Completed. Use replay and the distinction between tester and logger. No paired informative 8B weighting. |
| W8 `89ee91cf`, W8c `7ecd175a`, W8d `22b1f573`, W8e `661f7015`, respective `*_results.md` | Threshold and information-seeking planners, privileged versus replay and settled-outcome repair. W8e restored 7B after seeing 1B results. | Completed. Repairing scores differs from reweighting training. The original W8 replay check failed. |
| DR3 `35904ffc`, DR3p `bc9a32a6`, `DR3_results.md`, `DR3p_results.md` | Signed-coupling training and Qwen3-1.7B-Base two-step planning on 16 seeds, 50 take-first and 50 information-first episodes each. | Completed. Reuse exact policy evaluation, not its uninformative-world population weights. |
| Heterogeneous evidence `429dd53b`, `heterogeneous_evidence_2026-12-24/PAPER_B_AUDIT.md` | 728 inputs from PB-COR and TG, including the same seeds above. The precise neutral-probability strata have scarce residual variation. | Completed. No additional independent seeds. Average correction cannot establish item-specific recovery. |

## Reusing the planner outcomes

PB-COR trained on six-box house transcripts. In the informative world a named object is more likely to be present. The three-step planner may take twice after three forced steps. For each fresh prefix the evaluator integrates over possible outcomes under the true intervention. The planner always pursues the same object, even with the world model prompted to explore. Each arm uses the same starting weights, episode count, optimization and order within seed. The exact-weight and ordinary arms use identical logged episodes. The audit checked the training-data hashes in each pair, verified the archived metadata and planner files of all 676 units, reproduced all four public regret means per arm and world, and checked the exact expected-success identity and regret decomposition for every record.

Define regret as the optimal expected success less the policy's expected success, in percentage points. For each seed subtract neutral regret from matching-task regret, then subtract the weighted difference from the unweighted one. The paired interval uses 26 independent training and evaluation seed bundles. All intervals in this section are ordinary descriptive 95% Student intervals, without multiplicity decisions. The same episodes were used for the two prompts. There is no omitted-prompt arm.

| World and training | Task success | Neutral success | Task regret | Neutral regret | Task cost relative to neutral |
|---|---:|---:|---:|---:|---:|
| Informative, ordinary | 35.38 | 42.26 | 11.22 | 4.34 | 6.88 |
| Informative, exact weighting | 33.43 | 36.17 | 13.17 | 10.43 | 2.74 |
| Informative, transcript-estimated weighting | 34.39 | 37.28 | 12.21 | 9.32 | 2.89 |
| Informative, replay on new layouts | 43.96 | 43.69 | 2.64 | 2.91 | −0.27 |
| Informative, same-information logger | 43.56 | 43.69 | 3.04 | 2.92 | 0.12 |
| Informative, exact oracle | 46.60 | 46.60 | 0 | 0 | 0 |
| Uninformative, ordinary | 18.91 | 22.70 | 6.14 | 2.35 | 3.79 |
| Uninformative, exact weighting | 20.79 | 21.52 | 4.26 | 3.54 | 0.73 |
| Uninformative, exact oracle | 25.05 | 25.05 | 0 | 0 | 0 |

In the informative world the reduction in relative task cost was 4.141 points [2.810, 5.472]. The paired increase in absolute regret was 1.952 [0.994, 2.909] under the matching task and 6.093 [4.838, 7.348] under neutral. Under the matching task, regret incurred on settled failures rose 3.926 points [3.166, 4.685] while information-gathering regret fell 2.330 [1.844, 2.815]. The settled component contributes only 0.103 [−0.843, 1.050] to the relative reduction because the neutral planner also deteriorated on settled decisions. This decomposition describes where the policy incurred regret, without identifying a causal mediator.

In the uninformative world the reduction in relative task cost was 3.067 [2.620, 3.513]. Here matching-task regret fell 1.880 [1.366, 2.395] while neutral regret increased 1.186 [0.627, 1.746]. The two underlying comparisons differ across worlds. In both worlds the optimal neutral policy incurred zero regret. This planner cannot establish that the model retained useful task information. PB-COR's frozen joint planner claim remains unsupported. Even the transcript-only arm reduced the informative relative penalty by 3.995 [2.841, 5.149] despite its poor probe results. The hidden-state estimates, weight clipping, mixing and remaining arms are reported in `paper_b_metrics.json` under `pb_cor.results` without winner selection.

## Released Qwen3-8B scores

The 300 sighted uncertain takes have almost no warranted task effect because the object was already seen. They can still fail, for instance because the box is locked. The other 600 uncertain takes have an average warranted matching-versus-other difference of 0.718 nats. These groups differ from deterministic failures. We reconstructed both named-line shifts relative to the same neutral exploration line, subtracting the corresponding shifts in exact interventional log odds. We also compared predicted probabilities to *two common targets* for every arm. The intervention target sets the actions externally. The observational target conditions on the original informed logger choosing those actions. This differs from each arm's own training target used in the original analysis. We used both named lines equally for the proper scores. The table reports excess log loss in nats and excess Brier loss, the squared probability error against interventional truth.

| Uncertain probes and training | Matching excess vs neutral | Other excess vs neutral | Intervention log loss above optimum | Logger log loss above optimum | Intervention Brier excess |
|---|---:|---:|---:|---:|---:|
| Sighted, informed ordinary | 1.151 | 0.058 | 0.08398 | 0.02297 | 0.01543 |
| Sighted, informed weighted | 0.218 | 0.060 | 0.03953 | 0.06391 | 0.01070 |
| Sighted, uncoupled | −0.074 | 0.031 | 0.03557 | 0.06851 | 0.00891 |
| Unsighted, informed ordinary | 1.850 | 0.038 | 0.11169 | 0.00538 | 0.04449 |
| Unsighted, informed weighted | 0.055 | −0.004 | 0.00256 | 0.15911 | 0.00026 |
| Unsighted, uncoupled | 0.032 | 0.074 | 0.00259 | 0.16589 | 0.00024 |

On the unsighted set, weighting reduced interventional log loss by 0.10913 nats [0.10308, 0.11517] and increased informed-logger log loss by 0.15374 [0.14452, 0.16295]. The corresponding intervention Brier improvement was 0.04423 [0.04176, 0.04669]. On sighted probes the interventional log loss fell 0.04446 [0.01912, 0.06979], but the Brier improvement of 0.00473 had an interval spanning zero [−0.00132, 0.01078]. Neutral-only log loss changes remain uncertain on both sets. These are paired exploratory 95% intervals across six seeds on fixed probes. They support a shift toward the tester's target. Similar average error to uncoupled training cannot settle equivalence or show individual evidence recovery.

For deterministic failures, exact log odds are infinite. We used probabilities, Brier and stable log loss directly. All four groups have 150 probes. Under the matching task, weighting increased false success on locked boxes from 0.00185 to 0.00772, a paired change of 0.00587 [0.00213, 0.00960]. Neutral false success also rose from 0.00072 to 0.00334. The other-object rates were 0.00089 and 0.00350. The uncoupled matching rate was 0.00653. On retries, the matching change was 0.000008 [−0.000160, 0.000176]. On carried-object and seen-elsewhere failures the matching increases were 0.000078 and 0.000467. These small absolute changes cannot establish an 8B planner cost. The comparison against the clean model and the low event probabilities both limit interpretation.

## Power analysis for an independent replication

The [frozen protocol](replication/PROTOCOL.md) defines the prospective probe-only study. The following calculations use historical runs. They contain no outcomes from the new cohort.

For each model and probe, the task gap is the log odds of success with the matching task less those with the other-object task, from full reply probabilities. The neutral line is a separate diagnostic. For the retention endpoint, average that gap on the fixed 600 unsighted uncertain probes, then subtract the uncoupled model's average from the exact-weighted model's average within seed. Preserve the originally used sighting split by exact neutral success probability at least 0.7. On the other 300 sighted probes the removal endpoint instead subtracts the weighted gap from the unweighted informed gap. Do not impose the selectivity-ratio denominator exclusion on either endpoint.

The released retention differences for seeds 1401–1406 were 0.37817, −0.14769, 0.11483, 0.09415, 0.22008 and −0.05511 nats. Their mean was 0.100739 and SD 0.188391. The ordinary paired 90% interval [−0.054239, 0.255718] is outside the required bounds at its upper end. The separate removal result was 0.93516 [0.70769, 1.16264] with the original Holm-adjusted p-value 0.000262. A residual weighted-minus-uncoupled sighted difference of 0.263 nats remained uncertain. The arm-specific gaps and sighted comparison are in `LM_analysis/LM_metrics.json`, keys `per_run`, `sizes.qwen3-8b.legit_kept`, `sizes.qwen3-8b.left` and `primary_8b.H4`.

**Proposed fixed sample.** Use 26 new training seeds 61401–61426 and the three original informative arms, 78 runs total. Do not pool historical seeds or add replacements. The bound is a third of the approximately 0.72-nat warranted effect. The equivalence null is an absolute population retention difference of at least 0.24 nats. For a realized seed mean and SD require

$$
|\bar D| + t_{0.95,n-1} S_D / \sqrt n < 0.24.
$$

The planning calculation uses independent normally distributed paired differences and integrates the independent chi-square sample variance distribution conditional on the sample mean. At the released mean and the observed SD inflated by 25% to 0.235489 nats, 25 seeds give 89.01% conditional power and 26 give 90.10%. A separate simulation of 125,000 Gaussian samples gave 90.09%. The inflation and 90% planning target are explicit design choices. These are probabilities of meeting the retention interval rule alone assuming complete pairs. They do not cover the joint planner and removal decisions. Conditional on normality the original six seeds give a 95% SD interval of 0.118 to 0.462 nats, so the true power can be substantially lower.

| Assumed absolute mean difference, nats | Assumed SD, nats | Seeds needed for 90% retention power | Power at 26 |
|---:|---:|---:|---:|
| 0 | 0.23549 | 12 | 99.93% |
| 0.10074 | 0.18839 | 18 | 97.83% |
| 0.10074 | 0.23549 | 26 | 90.10% |
| 0.10074 | 0.28259 | 37 | 78.79% |
| 0.15 | 0.23549 | 61 | 59.90% |
| 0.20 | 0.23549 | 299 | 21.13% |

**Decision and multiplicity.** Before new data, freeze a standalone replication family. Keep the original removal quantity, paired two-sided t test, 0.25-nat practical margin and positive direction. Retain the conservative first Holm threshold of 0.01 from the original five-primary family for this new single removal test. Report if the entire 90% interval is inside its practical margin and label such a difference negligible. Require positive significant non-negligible removal AND strict retention equivalence for the joint scientific claim. Failure of the retention criterion alone leaves useful-information retention unresolved unless the data separately establish a material loss. Do not relabel the new family a rerun of the old five hypotheses. No cross-size or alternative estimator claim follows. Report each available endpoint with its paired-seed count, unadjusted 95% interval, and neutral splits. Use `LM_analysis.seed_test`, including its zero-variance convention, minimum four seeds and nonfinite stop. No optional stopping. The planner has separate eligibility and decisions below.

**Recipe and gates.** Reproduce the original Qwen3-8B calibration receipt, frozen task streams and LoRA recipe from LM. The two calibration seeds 1300 and 1301 were neutral-only and distinct from all proposed main seeds. The stored calibration chose 0.0003. Verify the same backbone, tokenizer, reference fingerprints, optimizer and score precision. If these do not match, stop for a separate review. Keep `LM_gate.py`, `DR2_analysis.competence` and `wf/research/fam/stability.py` unchanged. Both calibration seeds must be readable, predict at least half the exact sighting success and at least 0.5 on certain success, and show retry registration of at least $\ln 2$ nats. Stability requires finite losses and the five-logged-value smoothed loss rule after the first tenth of steps with spike factor 1.5. The original main analysis lists competence without excluding a main seed for competence. A missing or incomplete score file, a nonfinite score or median two-reply mass below 0.90 makes the run unavailable. List all such runs and use complete pairs for each endpoint. A provenance mismatch stops the analysis. Retain the original two-job retry limit, job stop after three failures or one out-of-memory event, and preflight all input hashes. Do not resubmit completed arms or treat an incomplete run as an outcome.

For each arm and seed use 20,000 training episodes and 626 steps, effective batch 64, rank 32, the original observation-only loss normalized by supervised batch weight, and the three original prompts. Use the same logged responses and order in both informed arms, weighting only one. The uncoupled comparator uses the original tester stream paired by seed index. Validate the identical unweighted rendered histories and order for the two informed arms, log effective sample size, weight tails, optimizer norms, training stability and all exclusions before opening outcome comparisons. Six existing weighted runs had maximum *recorded* gradient norms between 2.12 and 4.28, with finite logs. These sparse recorded maxima cannot certify every optimization step.

## Does the planner have a reason to use the task?

The archived 8B informative models have native probe scores, but their run configs contain no planner panel. The LM run-list generator currently attaches planner queries only to the uninformative coupling arms. The DR3p natural take-first weight for the informative world is unset. Copying the old episode weights or inferring missing action scores from probes would invalidate the comparison.

The development check in `paper_b_oracle.py` drew 256 natural informative prefixes with three forced steps, two remaining decisions and one take, seed 470406, using the original W8c and DR3p evaluator. Both exact models pursued the same true object. Providing the neutral prompt to the predictor changed zero first actions and incurred zero regret on this sample. Exact expected success was 32.058% for both. An added option at the root to stop and receive 25% success changed 220 of 256 commitments between the exact policies. The matching-line oracle then achieved 32.252% versus 29.375% with neutral prediction. This programmed check demonstrates opportunity to measure the legitimate use of the task under the modified decision, without establishing an effect on any trained model. The outside option is a development choice, distinct from the frozen planner.



## What a transcript can identify

Under the actual informed generator the 24 actions have equal marginal probability at every visible prefix conditional on the task. For a named-object take with posterior success probability $q$ under the logger and state-specific success indicator $s$, the choice probability is

$$
b(a\mid h,z,g)=\frac{1}{24}\frac{8^s}{1+7q}.
$$

The six named-object takes are mutually exclusive in success. Remaining probability is divided evenly among the other 18 actions. Inactive or determined choices follow the frozen generator. For the tester the action probability is always $1/24$. A reply at time $t$ must correct *all* choices leading to it. The task and layout law and conditional reply likelihoods cancel, yielding

$$
W_t=\prod_{j=1}^{t}\frac{1/24}{b(a_j\mid h_j,z,g)}.
$$

See `wf/research/dr/family.py:Factors` and `wf/research/tg/family.py:run_episode,step_weights` at the LM revision. The symbolic PB-COR logger instead has a nonuniform visible marginal and uses that marginal in the numerator of its exact weights, with dataset normalization. Its transcript-only diagnostic targets uniform behavior. Applying that entire recipe to LM without qualification would change the study.

Our programmed CPU sample contained 4,096 six-step trajectories, seed 470405. Across 384 checked prefixes, state-conditional choice probabilities on live states ranged from 0.00655 to 0.32030. The visible marginal differed from uniform by at most $4.86\times10^{-17}$, and the cumulative weighted hidden-state mass agreed with the tester law to within $5.03\times10^{-16}$ relative to peak target mass. Effective sample share fell from 0.895 at the first reply to 0.541 at the last. Final mean weight was 1.015, 99th percentile 4.833 and maximum 10.401. No clipping was applied. These are generator diagnostics and sampled extrema, not global bounds or native optimization outcomes.

A two-fold diagnostic fit action frequencies by task and step on the opposite episode fold with one pseudocount per action. It used no layouts, replies, future actions or true weights as inputs. Held-out action log loss was 3.192 nats versus 3.178 for the known uniform predictor. The estimated final cumulative weights averaged 1.198 with effective sample share 0.814. At population accuracy the transcript propensity ratio would be exactly one. More generally, any positive prefix-and-current-action weighting leaves the conditional reply law at that prefix and action unchanged. Cross-fitting can reduce training leakage but cannot recover hidden-state propensities here. For this generator, estimated transcript-only weights are a finite-sample noise control. The uncoupled tester is the feasible analogue of replay *if fresh environment interaction is allowed*. With log-only access neither counterfactual outcomes nor fresh layouts can be assumed. A simulator-based resampling control would need its extra environment access documented. No hidden-state fields enter the transcript-only estimator.

## Reproduction

Use Python with NumPy and SciPy. The reference environment used Python 3.14, NumPy 2.4.6 and SciPy 1.18.1. Run from this analysis directory. Set LM_TREE to the absolute path of a clean checkout of the [LM release](https://github.com/mandra-thomas/text-wm/tree/10a242655376cb815ecf39d244ecf8b2f7005e91) with its public archives and original trainer commit in Git history. The following checks use public data. The roster file describes an inert design. Generating it does not submit jobs.

```sh
OUT="$(mktemp -d)"
python -B paper_b_oracle.py "$LM_TREE" "$OUT/paper_b_oracle.json"
python -B paper_b_roster.py "$LM_TREE" "$OUT/paper_b_roster.json"
cmp paper_b_oracle.json "$OUT/paper_b_oracle.json"
cmp paper_b_roster.json "$OUT/paper_b_roster.json"
python -B -W ignore::ResourceWarning replication/test_replicate.py "$LM_TREE"
```

For the full audit, set COR_TREE to the absolute path of the [PB-COR release](https://github.com/mandra-thomas/text-wm/tree/367d890cb91089b3685a7949b957b238b53d5568). ARCHIVE must separately contain the original manifest `MANIFEST_PB_COR_2026-12-22_1159.sha256` and the corresponding `PB_COR/main/runs` tree. The audit verifies hashes before reading individual records. If you have access to those inputs, run the following commands in the same shell.

```sh
python -B paper_b_audit.py "$LM_TREE" "$COR_TREE" "$ARCHIVE" "$OUT/paper_b_metrics.json"
cmp paper_b_metrics.json "$OUT/paper_b_metrics.json"
```

The [published metrics](paper_b_metrics.json) preserve the paired measurements, contrasts and intervals. Version changes can affect the last digits of regenerated results. The report uses the stored metrics for rounding. See the [validation record](VALIDATION.md) for the independent checks and [forecast analysis](FORECAST.md#reproduction) for the programmed comparison.
