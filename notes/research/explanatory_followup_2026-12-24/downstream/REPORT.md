# When does a changed decision matter?

**A menu switch can be predictable while its cost remains difficult to predict.** In the released CED-Craft menus, even among switches, a large fraction preserve the cost. For Qwen3.5-9B the locked event scores often rank harmful versus helpful changes reasonably well once we select menus with a realized cost change. Their ability to separate switches that change cost from switches that tie is much weaker. The additional donor features show no clear advantage over the structure comparison for the direction of change. Gemma-4-31B-IT has few cost changes, limiting what we can infer. These retrospective diagnostics use previously opened games. Reproduction needs the private, already projected current and outcome panels as well as the public forecast locks.

**The proposed objective-aware versus objective-blind intervention is still unmeasured.** The frozen QFL design excludes task-line scoring on development games. All released development verifier scores omit the objective. Simulator reconstruction succeeds. The two goal-blind readouts provide a separate test of cache coverage. In 53 games where those readouts chose different actions at some point, only two had complete cached coverage for four continuations. That count says nothing about the effect of revealing a goal.

## Three questions about a single recorded menu

A forecast could miss whether the selected action switches, whether a switch changes cost at all, or whether a nonzero change helps or hurts. We examine each question with existing event scores. The separately fitted signed-cost regression allows a complementary accounting of its realized loss across these groups. That accounting cannot identify which factor caused its errors.

The CED-Craft sample contains 552 five-action menus from 81 games per model. For each menu we reconstruct the first action above each line's calibrated threshold, defaulting to the first proposal if none pass. The cost is the regret of that action in interactions, assuming optimal continuation. A positive change means the displayed line makes the selected action more expensive relative to its named reference. The neutral instruction asks for exploration. Omission removes the line. A misleading objective names another item.

Let $S$ denote a change of selected action and $D$ the difference in local regret. Every unchanged action has the same successor and reference valuation here, so its cost difference vanishes. On these menus the 2,760 candidate costs comprise 711 zeros and 2,049 ones. Consequently every nonzero cost difference has absolute value one. The conditional mean therefore factors as

$$
E[D\mid x]=P(S\mid x)\,P(D\ne0\mid S,x)\,[2P(D>0\mid D\ne0,x)-1].
$$

Here $x$ denotes information available before revealing the new scores. This is a population identity on supported conditioning sets. For the marginal check we draw a game uniformly and a menu uniformly within it, then condition on the event. Giving every game with a switch equal weight again would generally break the product. The script verifies the product of switch probability and conditional signed cost against the all-menu signed cost. A graded severity model has nothing to estimate among nonzero changes here.

We used the existing prospective forecasts locked before the outcome join. The donor model uses reference values, visible features and changes in scores transferred from separate fitting games. The structure comparator omits the donor information. No model was refit. We evaluated three rankings with the area under the receiver operating characteristic curve (AUC), the probability of ranking a randomly drawn positive above a negative under the stated weights, counting ties halfway. Chance ranking gives 0.5.

All three tables report the method called donor geometry in the original forecast locks. The first ranking uses the switch forecast on all menus. The second uses the sum of the locked worsening and improvement scores to distinguish nonzero changes from ties **among observed switches**. The sum scores unconditional cost change. Restricting evaluation to switches leaves the score unchanged and does not turn it into a probability conditional on switching. Weak ranking by this score leaves the predictability of that conditional event open. The third divides the worsening score by that sum to rank harm versus benefit **among observed nonzero changes**. These last two transformations are retrospective. They use outcome selection for evaluation, so neither conveys an ability to identify the relevant subset in advance. The separately fitted scores need not be coherent probabilities. For instance, the sum exceeds the predicted switch probability on 173 of 552 Qwen actual-goal versus omission menus. We use that sum only as a ranking score. The direction ratio is a diagnostic of the relative scores.

Counts below are unweighted. Intervals throughout are pointwise paired resamples of 81 whole games with fitting held fixed, using 4,000 draws from PCG64 seed 2026122404 and recalculating conditional denominators and pair weights. We suppress intervals for constant results, fewer than five supporting games, or fewer than 95 percent valid draws. For directional scores and AUC we require five supporting games per class. For each stratum mass or contribution to overall loss, every game remains in the denominator, but only games with at least one member of that stratum count toward interval support. Gemma had benefits in one game for misleading versus omission and four games for neutral versus omission. We suppress the corresponding stratum intervals. The comparisons are exploratory and unadjusted for multiplicity.

| Model and comparison | Switches | Tied / worse / better | Switch AUC | Change vs tie AUC | Direction AUC |
|---|---|---|---|---|---|
| Qwen, actual vs omission | 189 | 54 / 72 / 63 | 0.686 [0.631, 0.738] | 0.524 [0.415, 0.630] | 0.786 [0.711, 0.862] |
| Qwen, actual vs neutral | 196 | 55 / 84 / 57 | 0.704 [0.642, 0.759] | 0.548 [0.458, 0.638] | 0.712 [0.617, 0.799] |
| Qwen, misleading vs omission | 252 | 87 / 108 / 57 | 0.785 [0.742, 0.830] | 0.504 [0.425, 0.586] | 0.748 [0.670, 0.830] |
| Qwen, misleading vs neutral | 263 | 88 / 122 / 53 | 0.786 [0.747, 0.824] | 0.556 [0.479, 0.634] | 0.760 [0.681, 0.832] |
| Qwen, neutral vs omission | 67 | 21 / 14 / 32 | 0.815 [0.766, 0.862] | 0.590 [0.445, 0.721] | 0.510 [0.323, 0.712] |
| Gemma, actual vs omission | 27 | 16 / 6 / 5 | 0.868 [0.799, 0.925] | 0.325 [0.107, 0.578] | 1.000 [suppressed] |
| Gemma, actual vs neutral | 29 | 15 / 5 / 9 | 0.836 [0.744, 0.916] | 0.493 [0.264, 0.744] | 1.000 [suppressed] |
| Gemma, misleading vs omission | 21 | 10 / 10 / 1 | 0.750 [0.638, 0.852] | 0.472 [0.187, 0.783] | 1.000 [suppressed] |
| Gemma, misleading vs neutral | 27 | 11 / 10 / 6 | 0.556 [0.433, 0.683] | 0.566 [0.353, 0.788] | 0.711 [0.394, 0.954] |
| Gemma, neutral vs omission | 20 | 7 / 9 / 4 | 0.920 [0.847, 0.976] | 0.613 [0.339, 0.896] | 1.000 [suppressed] |

The Qwen change-versus-tie intervals all include chance. The Qwen direction signal varies with the reference, especially for neutral versus omission. For Gemma, the four perfect direction rankings are based on just 11 to 14 nonzero outcomes each. The structure-only comparator also gives perfect ordering in those four comparisons. The smallest class has just one supporting game for the misleading goal versus omission. A perfect observed ordering in these subsets is weak evidence about generalization.

### Does donor information improve direction prediction?

For the observed nonzero changes, the Brier score is the mean squared error of the normalized direction score against whether cost increased. Negative differences favor the donor method. The training baseline uses the same normalization on the locked training prevalences. Positive differences in AUC favor the donor method.

| Model and comparison | Brier difference from training baseline | Brier difference from structure | AUC difference from structure |
|---|---|---|---|
| Qwen, actual vs omission | -0.062 [-0.099, -0.026] | -0.004 [-0.021, 0.011] | 0.006 [-0.027, 0.042] |
| Qwen, actual vs neutral | -0.016 [-0.063, 0.036] | 0.009 [-0.004, 0.023] | -0.020 [-0.057, 0.012] |
| Qwen, misleading vs omission | -0.045 [-0.079, -0.011] | 0.001 [-0.010, 0.012] | -0.019 [-0.052, 0.014] |
| Qwen, misleading vs neutral | -0.040 [-0.069, -0.011] | -0.003 [-0.013, 0.007] | 0.007 [-0.026, 0.041] |
| Qwen, neutral vs omission | 0.076 [-0.023, 0.182] | 0.008 [-0.034, 0.054] | 0.022 [-0.113, 0.147] |
| Gemma, actual vs omission | -0.162 [-0.344, 0.010] | -0.086 [-0.251, 0.031] | 0.000 [suppressed] |
| Gemma, actual vs neutral | -0.076 [-0.167, 0.043] | 0.028 [-0.009, 0.074] | 0.000 [suppressed] |
| Gemma, misleading vs omission | 0.008 [suppressed] | 0.098 [suppressed] | 0.000 [suppressed] |
| Gemma, misleading vs neutral | -0.061 [-0.182, 0.040] | 0.057 [0.029, 0.091] | -0.145 [-0.381, -0.024] |
| Gemma, neutral vs omission | -0.308 [suppressed] | -0.036 [suppressed] | 0.000 [suppressed] |

Qwen improves on the training baseline for the actual objective versus omission and the misleading objective versus each reference in these pointwise comparisons. None of its directional comparisons with structure clearly favors donor information. For Gemma the misleading objective versus neutral is worse with donors on both direction measures. This leaves insufficient evidence to justify fitting a new severity model.

### Where the signed-cost forecast loses accuracy

The original donor-geometry direct regression predicts signed cost on every menu. Its comparator here always forecasts zero cost change. It is separate from the event forecasts above. For each realized stratum we sum its game-weighted squared-error difference against always predicting zero, assigning zero contribution to other strata. The four contributions add to the overall difference before rounding. Positive contributions increase error. On both unchanged actions and tied switches, the contribution is the squared prediction by construction.

| Model and comparison | Unchanged | Tied switch | Worse | Better | All, with interval |
|---|---|---|---|---|---|
| Qwen, actual vs omission | 0.0516 | 0.0064 | -0.0282 | -0.0009 | 0.029 [0.008, 0.050] |
| Qwen, actual vs neutral | 0.0466 | 0.0093 | -0.0154 | -0.0072 | 0.033 [0.011, 0.056] |
| Qwen, misleading vs omission | 0.0395 | 0.0148 | -0.0619 | 0.0153 | 0.008 [-0.014, 0.029] |
| Qwen, misleading vs neutral | 0.0287 | 0.0127 | -0.0627 | 0.0164 | -0.005 [-0.026, 0.016] |
| Qwen, neutral vs omission | 0.0103 | 0.0005 | 0.0026 | -0.0054 | 0.008 [0.002, 0.014] |
| Gemma, actual vs omission | 0.0101 | 0.0035 | -0.0034 | -0.0051 | 0.005 [-0.001, 0.011] |
| Gemma, actual vs neutral | 0.0065 | 0.0020 | -0.0009 | -0.0068 | 0.001 [-0.004, 0.006] |
| Gemma, misleading vs omission | 0.0077 | 0.0005 | -0.0007 | -0.0015 | 0.006 [0.002, 0.009] |
| Gemma, misleading vs neutral | 0.0025 | 0.0001 | -0.0010 | 0.0007 | 0.002 [0.001, 0.004] |
| Gemma, neutral vs omission | 0.0068 | 0.0006 | -0.0072 | -0.0025 | -0.002 [-0.009, 0.003] |

On Qwen actual versus omission the two zero-change strata add about 0.058 to mean squared error, outweighing savings of about 0.029 on real changes. With a misleading objective, much of the gain on harmful switches is offset by errors on beneficial ones and zero changes. Gemma's unchanged actions dominate the number of menus. A predictor that could recognize zero changes would avoid those errors, but conditioning on that fact after outcome release provides no deployable rule. This partition locates loss and does not causally attribute it to any one forecast component. The [metrics](ced_metrics.json) include all paired contributions versus both zero and structure, observed conditional means, switch Brier losses, class support and sensitivity to the reference.

## A first-divergence intervention in the simulator

The [fork adapter](qfl_forks.py) reconstructs Qwen3.5-9B development games with seed 31221001, the exact per-game seed derivation, and the frozen recipe, inventory and observation-mode generator. It verifies all 240 complete episode records against the released simulator and 2,973 cached scores. A snapshot can be regenerated from the specification and ordered action history. Copy the inventory, complete action and observation history, terminal and win flags, and step index. The fixed proposer uses the true task and each branch's own history, including failures since last success. Recalculate its ordered proposals after every transition. The deterministic proposer and environment use no random draws after game generation. A stochastic extension would require explicit matched random streams, an independently specified coupling for divergent histories and repeated draws to estimate expected cost.

For each readout separately let A be the true-objective verifier and B the omission verifier. Use the frozen first-above-threshold policy with each line's own cutoff. This comparison includes calibration differences. The neutral reference would require its own B policy. At the first different action, copy the full common state four times. In $C_{ij}$ force the action chosen by policy $i$, then use policy $j$ thereafter. Count the forced step and all remaining interactions up to the original absolute horizon of 14, 22 or 32 steps by depth, retaining win status. Both factual branches and both crossed branches use the same remaining budget. A larger value means greater cost.

$$
C_{AA}-C_{BB}
= (C_{AB}-C_{BB})+(C_{AA}-C_{AB})
= (C_{AA}-C_{BA})+(C_{BA}-C_{BB}).
$$

The factual branches plus one crossed continuation suffice for one decomposition. Both crossed continuations are required to estimate the interaction between the forced action and continuation policy. The first parenthesis in the first equality isolates the first action under blind continuation. The first parenthesis in the second equality isolates that action under aware continuation. Their difference measures dependence on the continuation policy. These contrasts do not uniquely distinguish repeated mistakes from a delayed prerequisite. Report later failures, first useful prerequisite timing and censoring separately in a future intervention. Count games without divergence as zero in an all-game policy effect and report the conditional effect separately.

For a whole-episode cost difference $D$ and a switch indicator $S$ at only the initial menu, the general decomposition includes a second term.

$$
E[D\mid x]=P(S\mid x)E[D\mid S,x]+P(\neg S\mid x)E[D\mid\neg S,x].
$$

If actions agree initially the policies may diverge later. In this deterministic setting replacing the indicator with any divergence over the full episode permits dropping the second term. It also vanishes for a forced same action under a shared continuation with matched randomness.

### What could be run with the existing cache

The development arms are first proposal, first feasible proposal, goal-blind outcome prediction and goal-blind yes/no prediction. There are no true-objective or neutral verifier queries. We checked the machinery two ways.

First, with **two goal-blind readouts**, A predicts the next observation and B answers yes/no. They diverged in 53 of 60 games. In 34 the first divergence occurred after the initial step, and 29 of those had different final lengths. Both crossed continuations could be completed from cache in just two of the 53. In the other 51 games each crossed continuation reached an unscored menu. The first missing menus alone contain 196 candidate prompts for yes/no after the outcome choice and 195 for outcome prediction after the yes/no choice. These are cache-coverage diagnostics. Selecting two complete cases cannot identify the population rescue effect.

Second, two **programmed policies** verified the intervention. A takes the first proposal and B takes the first feasible proposal, using privileged feasibility. The four branches completed in all 60 games. The first-proposal action cost one extra interaction under feasible continuation in every game and two to four extra under first-proposal continuation. The script checks both identities and the full factual action sequences. This establishes the implementation can detect amplification in a known comparison. No objective-dependent native effect follows from it.

### Hypothetical workload on archived menus

**Do not score task lines on the 60 QFL development games.** Section 3 of the [frozen QFL design](https://github.com/mandra-thomas/text-wm/blob/d3703a681cdc5ad2318e7688e35b54713ac9ee8f/notes/research/paperA_cpu/designs/QFL_question_free_closed_loop.md#L231-L232) excludes this. We counted candidates on omission trajectories solely to illustrate the possible cost of locating a first divergence under full-menu scoring. The first multi-action menus contain 346 candidates per readout. Across all recorded multi-action menus there are 1,495 candidates over 390 menus for next-observation prediction and 1,478 over 382 for yes/no. These hypothetical counts omit qualification, repeat checks and continuations. They cannot determine the workload on a fresh sample.

A future native intervention requires a separately frozen disjoint roster or authorized analysis of a separately released multi-arm cache under its applicable gates. Qwen3.5-9B passed both development competence checks. Confirmatory competence remains binding. On a fresh roster, generate omission trajectories and score the true-objective policy on their shared prefixes through the first split, skipping singleton menus. A neutral comparison requires its own reference scores and trajectories. Recount work on that roster. If using a released cache, first check which exact histories and prompts are already covered.

Once the reference trajectory is available, the primary comparison needs the continuation under the reference policy after forcing the aware action. Completing the four branches also needs aware continuations from both choices. The actual workload depends on the subsequent decisions. Match model, seed, phase, game, full rendered-history digest, action, readout and line, checking the prompt digest. Equal inventory alone is insufficient. Preserve the frozen precision, score rounding, prompt template, disabled prefix cache, thresholds, menu grouping and fallback. Verify replay of known trajectories before combining score sources.

### Replay limits

The adapter is cache-only. Its loader verifies the released model, phase, seed, readout and input bindings. A replacement score cache would require its own provenance checks. The adapter rejects task-line policies and stops on nonfinite scores. Native A1 treats nonfinite candidates as rejected and applies its usual fallback. All released scores were finite. A cache miss on the common prefix halts the comparison. A miss after a forced action marks that continuation incomplete. A prompt mismatch is fatal in either case. No confirmation outcomes were accessed and no inference was run.

## Reproduction

[CED code](ced_components.py) reads immutable public locks from commit `217ac6eb` and only the previously projected current and outcome panels, verifying their public digest commitments before JSON decoding. It verifies the open roster, ordering, thresholds, local regret identity, and 60 published switch and cost loss anchors. The public locks, pins and summaries alone cannot regenerate these records. Both projected panels are private. No mixed raw panel or reserved game is needed. [QFL code](qfl_forks.py) reads the development release from `d3703a68` and verifies simulator source bytes. [QFL metrics](qfl_metrics.json) retain the branch paths, missing-score locations and input hashes. Define REPO as a Git checkout containing both commits, PANELS as the directory of the already projected CED panels, and QFL_CHECKOUT as a checkout of the QFL release. Run from this directory using the project Python environment.

```sh
python -B ced_components.py "$REPO" "$PANELS" ced_replay.json
PYTHONPATH="$QFL_CHECKOUT" python -B qfl_forks.py qfl_replay.json
QFL_CHECKOUT="$QFL_CHECKOUT" python -B -m pytest -q -p no:cacheprovider test_downstream_components.py
```

The tests cover sparse event support, the QFL development restriction, conditional weighting, tied ranks, missing classes, exact loss accounting, input rejection before decoding, cache and prompt mismatch handling, snapshot isolation, published counts and the complete development replay. The QFL integration test requires the simulator checkout.
