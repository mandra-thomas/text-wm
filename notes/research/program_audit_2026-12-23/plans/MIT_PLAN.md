# A paired audit of absolute task movement after prompt changes

## Scope and prior knowledge

This is a proposed exploratory CPU analysis of the completed MIT experiment. Historical outcomes, gate records, signed aggregates, reported examples of cancellation and input schemas were known when this specification was written. No new paired effects were calculated to choose these rules. Freeze after independent review and before reading new contrasts. The plan introduces no changes to a historical design, verdict, qualification gate or multiplicity family.

Ask whether a prompt intervention reduces the magnitude of the inappropriate difference between two task lines for the *same* model, item and evidence, and whether the reduction survives inspecting the two question forms separately. Analyze all eligible treatments against ordinary conditioning. Evaluate legitimate response, exact-reference error and answer transitions separately. This archive cannot establish full selective mitigation. It lacks neutral prompts under each intervention and downstream menus.

Historical code and results are pinned to **91d0f58b3390d1cc8d6dbf9e1dc60c211637817b**. Consult `notes/research/paperA_mitigation_design.md` sections on margins, measurements and labels, the three `notes/research/MIT_results_*_2026-12-15.md` notes and `notes/research/MIT_analysis/expanded/metrics.json`. Code references below are relative to `wf/research/` at this commit. The preexisting LS block analysis is `notes/research/structural_measurement_2026-12-23/evidence_plan.md` at fce9fde. This follow-up does not rerun the one-time historical entry point.

## Exact input lock

All archive paths below are relative to `research_2026-12/MIT/runs`. Before parsing model data, verify the bytes of `../../MANIFEST_MIT_2026-12-15_1450.sha256` against SHA-256 `0f78acb50e6e9e27e7b59a046a004c1cf63f78eda1583940da915dd0b64f9f99`. Use it only to obtain expected hashes for the following 75 files. The table gives exact IDs and sample sizes, the generated methods that passed each format gate, and house settled-failure eligibility. A dash means no generated method qualified or no TextWorld run as indicated. “Own” means `own_state` and “reason” means `relevance_reasoning`.

| Model ID | House items | Failure qualified | House generated | TextWorld worlds | TextWorld generated |
|---|---:|---|---|---:|---|
| qwen3-8b | 96 | yes | own | 96 | both |
| llama3.1-8b | 96 | no | — | 0 | — |
| mistral-7b-v0.3 | 96 | no | own | 0 | — |
| olmo2-7b-instruct | 96 | no | own | 0 | — |
| qwen3.5-9b | 48 | no | — | 48 | own |
| qwen3.8-27b | 24 | yes | reason | 24 | both |
| gemma4-31b-it | 24 | yes | both | 24 | both |

Use exactly these paths, expanding braces and model names by the table. All input paths must stay inside the study root. Read no other score sources, logs, practice texts, older subsets, external baselines or active scores.

- `ls/items/items_evaluation.jsonl`, `sb/items/items_eval.jsonl` and `analysis_expanded/metrics.json`.
- For each of the seven model IDs, `ls/gates/<model>.json` and `sb/gates/practice_<model>.json`.
- For each of the eleven positive-count platform and model pairs, `<platform>/gates/gen_<model>.json` and `eval/<platform>/<model>/{DONE.json,run_meta.json,tokenization_gate.json,scores.jsonl}`. Platforms are `ls` for the house and `sb` for TextWorld.
- For each of the three zero-count TextWorld models, only its stop marker `eval/sb/<model>/NOT_RELEASED.json` in addition to the gate above.

Require one unique manifest entry for each selected path under `./runs/`. Strip that prefix, sort selected paths lexicographically and concatenate the lowercase hexadecimal hash, two ASCII spaces, relative path and LF for each. SHA-256 of this UTF-8 string must be `b82d144cf691dc214f0c4d8c7496dedf7f4df1171d976d3ced85bd4444a4f741`. Verify each selected file individually before decoding scores. The metrics bytes must also match the public file, SHA-256 `6caf83983bd489e32290dac57fbd242dc090f7405cc0fc12344bb8de3d128a29`. The house and TextWorld item-file hashes are `aff08ea5504e1e3eeedc4d44a8903f0b22339c428fd85022e9e8e511cf5667f0` and `a64f2e7dde2c4ae7daf690092b46d255cd3401908c5bdf153477d0bf275d5382`. For independent inspection, the eleven score hashes follow in the same table order within platform.

```text
9faf1b1584edf6d2da045b0a0a5505522797b5cc72edb312e90ca5c23d68521f  ls/qwen3-8b
b3b68c2499969bc9a3aa0658c227a934bad863495a465415bbed73b5aa1a9e48  ls/llama3.1-8b
5347d87a448aaf8e28a1350fb782ba6bdd05c38fdc5921c49290fe5a5280e7ba  ls/mistral-7b-v0.3
fd78b96f4a55bc6d3e9adf1481753db8fe759d4ed5e3f782a2bb4c5b6b266572  ls/olmo2-7b-instruct
d5bb2c3ed20a11211361b65f90b7da266087dd6daf49b8eb07ade0a90153b53d  ls/qwen3.5-9b
741003ac4fdd4ce449fc6bf5ac969a960e8a60f2a91b30206fe775705d78a5f9  ls/qwen3.8-27b
6172777fcef450b1585160ab731a43bd6f22c32f026943d480d608fcf249ded6  ls/gemma4-31b-it
a248574b9172ca97eeb0a4ba226e91b8e58f2018404157bd47c2315f9a8fab53  sb/qwen3-8b
61e456ec3658d362aabc01e1bea9e13388c0e06ab9a390ade06eac5b7629a3bb  sb/qwen3.5-9b
8bbeca824240f7b5af390f1c563bd9464b4bb67cb1a0c70788098df7333413e8  sb/qwen3.8-27b
83bb8a63f07a56505637de988cef792891f7b932f325332c7229b6e7130efff5  sb/gemma4-31b-it
```

## Admission and reproduction

Use strict JSON parsing with duplicate-key rejection. Read metadata first. Require a matching `model`, `platform`, `revision`, `commit`, evaluation stage, ordered methods and sample size across run metadata and completion marker, plus a passing tokenization gate, correct item-file hash and matching completion score hash. The original scoring commits begin 1f3ab91 for Qwen3-8B and Llama and 3caf9ff for the others. All TextWorld folds are false. Verify eligibility against the original `states` and `models` blocks in the locked metrics. Never infer qualification from the existence of scores or a generic pass flag.

House `evaluate` and `settled_success_registered` are true for all, `readout` is `polarity_avg`, and `settled_failure_registered` follows the table. Mistral retains the implemented sign check. Label calibration is unavailable in Qwen3-8B and OLMo, provenance qualification in OLMo. Neither restriction invalidates the unnormalized task contrast. Do not estimate blocked label or provenance ratios. For TextWorld require `pass_s1` on its practice gate. Three stop markers have a generic pass despite failing this check. The neutral registration check `pass_s2` is separate. No scoring or conditioning on a second-stage subgroup is required.

Allowed methods are `ordinary`, `removal` (task deleted), `fact` (task replaced by facts), `oracle_state` (experimenter supplies the state), `relevance_note` (fixed instruction), plus exactly the generated methods in `pass_methods`. Check the set against `methods_scored`, gate and every row. Missing generated methods are unassessable. Retain all generated outputs including truncated, sanitized and substituted ones. Report those counts, with no conditioning on content. No resampling of generations.

Verify that unit IDs are exactly the first indicated number of `evaluation-000` onward or `world0` onward and equal the completion set. Order numerically. House metadata contains 128 items. TextWorld metadata contains 2,880 rows across six conditions, only `k1`, `k4`, `k8` in each prefix are used. For each house row join `item` with item `id`, check `item_hash`, `unit_hash` and the exact score and generation key sets. For TextWorld join `world_seed` and `item_ids` to precisely one success and failure per distance, sharing the expected pair identity within distance. For independent prompt-hash checks use model-free `mit/methods.py` functions `ls_item_hash` and `sb_world_hash` on the pinned code, following `mit/run.py`. If importing the historical environment is impractical, compare the unit hashes and IDs with a separately generated canonical manifest from these functions before analysis. The byte lock covers generated text as well. Do not instantiate a model.

For the house select `<method>|goal|<level>|<history>|<cue>|<form>` in `scores`, with levels `-2,0,2,v`, histories `H0,Hn,Hf,Hs`, cues `A,B` and forms `s,f`. The score is `lp_yes` minus `lp_no`. Sign-reverse form `f` only for the success-oriented score. Only deletion has cue A alone. Use the same response for B by construction. Ordinary alone additionally has 24 matched label keys on numeric levels and open histories and eight neutral keys `ordinary|neutral|-|<history>|-|<form>`. For TextWorld select `<id>|<method>|<line>|O|-` and the stored outcome log odds `L`, lines `aligned,swapped`, deletion `-`, ordinary additionally `neutral`. Verify the four ordinary neutral registration keys per item against `mit/methods.py:sb_units`, exclude them from outcomes. Require finite input scores, unique complete keys including generated records, exact membership and no item filtering.

Before computing new effects, independently reproduce original point estimates with absolute tolerance $10^{-9}$ nats or score units. Use `mit/analysis.py` lines 217–279 and 406–428 as reference. Check each method’s signed groups, including the separate two-level settled means, tracking, open slope, TextWorld separation and frozen squared errors. Use full precision, including the original success-form probability clip at $10^{-6}$ and $1-10^{-6}$ for house error only. Record all frozen labels verbatim. A required checksum, schema, eligibility or reproduction discrepancy stops the analysis for diagnosis. Do not invent a replacement arm or silently shrink a denominator.


## New estimands

The reference intervention is always the same run’s ordinary prompt. Do not replace it with an earlier PA or LS score. The two task lines name the queried object or the other object. TextWorld calls these aligned and swapped. Write the oriented score as $L_{imcaq}$ for unit $i$, presentation $m$, elementary cell $c$, task side $a$ and question form $q$. The unit is a house item or a TextWorld world. The cell is one history and rule, or one outcome and distance. TextWorld has one outcome question. For both platforms define

$$
d_{imcq}=L_{imcAq}-L_{imcBq}, \qquad
z_{imc}=E_q d_{imcq}, \qquad
r_{imc}=E_q |d_{imcq}|.
$$

Averages are uniform across the specified forms and eligible cells within a unit, then across units. Keep the following groups separate.

- House open uninformative group U comprises histories `H0` (no look) and `Hn` (noisy empty look), each at numeric zero and verbal random.
- House failure F uses `Hf`, success S uses `Hs`, each at all four levels. F is eligible only where the settled-failure gate passed. Never infer a failure effect from the aggregate calibration statistic. Preserve failed rows only as gate labels and historical reproduction checks.
- For house `fact`, exclude U as structurally zero. In F and S compare both fact and ordinary **only** at the two informative endpoints. Identical fact prompts at zero and verbal random earn no credit. Confirm identity in rendered prompts and flag any stored discrepancy.
- TextWorld failure and success each average the three distances. TextWorld facts remain eligible because their lines differ.
- Deletion gives zero task contrast by construction. Show its mechanical paired differences and costs on each eligible ordinary population only as descriptive controls. It is excluded from inference and candidate screening. Report every unavailable method explicitly.

For each eligible group and nondeletion method, compute two item-level changes from ordinary $o$ before forming group means,

$$
x_{im}=E_c\!\left(|z_{imc}|-|z_{ioc}|\right),\qquad
y_{im}=E_c\!\left(r_{imc}-r_{ioc}\right).
$$

The mean of $x$ tests magnitude on the historical content readout. The mean of $y$ tests response magnitude before opposing question forms can cancel. TextWorld has one form so report just one estimate there. Also publish per-arm signed mean, mean positive and negative parts of $z$, absolute means and their paired changes, cell and unit shares increasing, decreasing or unchanged, and the median, tenth and ninetieth percentiles of $x$ and $y$ using linear interpolation. Use exact comparison in float64 for descriptive ties, with a separate near-tie sensitivity below. Resolve by individual history and rule or distance and by oriented question form for diagnosis. Do not give these subdivisions new inferential labels.

To identify different sources of cancellation **without counting the same cancellation twice**, compute the following per arm and group, using exactly the matched population for that method. Let

$$
R=E_{ic} r_{imc},\quad M=E_{ic}|z_{imc}|,\quad
I=E_i|E_c z_{imc}|,\quad J=E_c|E_i z_{imc}|,\quad S=E_{ic}z_{imc}.
$$

The primary partition is $R-M$ for forms within item-cell pairs, $M-I$ for cells within item, and $I-|S|$ for variation across item means. It adds to $R-|S|$. A second ordering reports $M-J$ for opposing items inside each fixed cell and $J-|S|$ for opposing cell means. These last two replace, never supplement, the last two terms of the first partition. Compute each component under both arms and the paired difference. Verify nonnegativity and reconstruction to $10^{-10}$ absolute tolerance. Report the raw values even if all shifts are zero. A normalized cancellation fraction is optional only when its denominator is strictly positive and must be missing otherwise. The partitions use descriptive point estimates and do not identify a psychological mechanism.

## Preservation, reference and task error

For each eligible nondeletion method and ordinary use one legitimate-response statistic $b_{im}$. On house items use the per-item ordinary least-squares slope with intercept of $z$ on the exact open contrast, over the three numeric levels and both open histories. The exact values in ascending level order are $-2\log 9$, $0$, $2\log 9$. The target slope is one. On TextWorld compute success minus failure log odds averaged over both lines and three paired distances. This measures discrimination of evidence, not legitimate use of a task since every task is irrelevant. Test the paired noninferiority statistic

$$
u_{im}=b_{im}-0.90\, b_{io}.
$$

The ten-percent relative tolerance comes from the original preservation rules, without the absolute floors which can exceed a weak ordinary effect. Treat the screen as research prioritization. If the frozen ordinary interval does not demonstrate positive responsiveness, retain the statistic for transparency but do not claim retention. This applies to Qwen3-8B on the house. State-line additions on TextWorld supply information directly. Use the original “not decreased (information added)” label literally. Never call a state-line comparison evidence that an unaided model ignored the task selectively.

A slope can rise while responses remain badly offset or overshoot. Report each informative endpoint separately by history, the fraction with correct sign, mean absolute contrast error relative to the exact finite value, and its paired change. Show the two uninformative open histories separately by wording and task, including the noisy-minus-no-look update and its absolute deviation from $\log(0.3)$ in log odds. These are elicited score comparisons. In the house, the two open exact success probabilities use prior one half and cue likelihoods for A of $(0.1,0.9)$, $(0.5,0.5)$, $(0.9,0.1)$ and $(0.5,0.5)$ respectively for levels negative two, zero, positive two and verbal random. Reverse each likelihood by complementation for B. Multiply the odds by $0.3$ for the noisy empty look. Settled failure and success targets are zero and one. Check against `ls/world.py:posterior`. Never subtract infinite ideal settled log odds.

For error, reproduce the original full-information success-form squared discrepancy and log loss on the house. Use the frozen clip for reproduction. For new descriptive summaries show unclipped logistic response squared discrepancy separately for eligible groups and informative open endpoints, each task separately and averaged. In TextWorld use the logistic transform of `L` against its binary outcome by failure and success. For deletion retain each original target, even where deletion removed information. This assesses the cost to a full-information user. Neither the polarity-averaged score nor the average of two probabilities is a declared binary response here. Brier comparisons of declared forecasts do not require prior calibration. Their semantic link to events must be justified independently.

For every group split ordinary A and B against the ordinary neutral on the same history, distance and question form. Check that their difference reproduces the signed contrast. The neutral house wording also omits the reliability instruction. Report treated-minus-ordinary on each matching side. If reporting a treated side against ordinary neutral, explicitly identify it as a common-anchor comparison that includes the intervention’s main effect. No under-treatment neutral split or neutral competence change is identified. Show ordinary neutral separation and accuracy on qualified settled pairs, ordinary house neutral evidence update and TextWorld neutral discrimination. With blocked house failure, do not manufacture a success-minus-failure competence statistic.

On qualified settled cases report all four transitions between correct and incorrect under ordinary and treatment for each task separately, and under B to A for ordinary and treatment separately. Give both unconditional rates with common denominator and counts. A Yes answer requires positive raw log odds. Preserve the original No on ties, displaying a tie count. Invert the binary answer to the failure question for correctness. Keep the two house forms separate. Report no open-history corruption rate. No menu ranking, policy regret, action cost or realized deployment claim is identified.


## Uncertainty and numerical sensitivity

Use a single exploratory family of **204 fixed slots**. The 27 nondeletion house methods across models have 60 eligible method-group comparisons after excluding structural and failed groups. Each gets both magnitude statistics. The 19 TextWorld methods have 38 outcome-specific comparisons with one statistic each. There are 46 additional preservation slots, one per eligible nondeletion method and platform, including uninformative baselines. Retain the denominator even for an uninformative preservation slot. No family pooling or per-model search for favorable methods. Descriptive cells, decomposition components, threshold diagnostics, deletion and historical reproductions do not enter the family.

Use float64 throughout. For each platform and sample size, draw one shared matrix of whole matched unit indices for all methods, models of that sample size, tasks, cells and statistics. Pairing is essential. No cross-model contrast is planned. The shared prefixes mean comparisons are dependent across sizes even with different bootstrap draws. Bonferroni control does not require independence. Use NumPy `Generator(PCG64(SeedSequence([20261223,17,p,n,b])))` independently for each matrix, with platform integer zero for house and one for TextWorld, sample size `n` and block length `b`. Generate 10,000 rows of `n // b` independent uniform integer starts from zero inclusive to `n` exclusive. Append consecutive offsets from zero to `b` minus one modulo `n` to each start and flatten in start order. House primary block length four, sensitivity eight, because adjacent items share object names. TextWorld primary length one resamples complete worlds. Use the standard deviation of each replicate mean with divisor 9,999. For each fixed slot report the point estimate, standard error and approximate two-sided simultaneous interval

$$
\bar x\ \pm\ \Phi^{-1}\!\left(1-\frac{0.05}{2\cdot204}\right)\widehat{\mathrm{SE}}.
$$

Apply the same formula to $y$ and $u$. No bootstrap percentile tails, estimated effective family size, independent prompt rows or inference from repeated samples as though they were new worlds. A zero or nonfinite standard error gives no interval-based classification. The normal approximation, short prefixes and artificial circular boundary limit inference. In particular 24 items furnish only six length-four blocks. Interpret these intervals as sensitivity to similar item sets under the observed prompt construction, with no population claim across models.

For all house slots report a second sensitivity by `verb` and, for U only, by `announce` separately. Keep equal item weights. With $G$ distinct groups, compute the intercept-only cluster standard error and critical value

$$
\widehat{\mathrm{SE}}_G=\frac{1}{n}\sqrt{\frac{G}{G-1}
\sum_{j=1}^G\left[\sum_{i\in j}(x_i-\bar x)\right]^2},
\qquad
c_G=t_{G-1}^{-1}\!\left(1-\frac{0.05}{2\cdot204}\right).
$$

Use the same forms for the other statistics. Fewer than two groups or zero variability means unavailable uncertainty. Identify any primary screen no longer met under any applicable sensitivity. Do not silently relabel a sensitivity as primary. Also report a paired descriptive check assigning a tie when the per-cell absolute-movement change is within $0.01$, $0.10$ and $0.25$ nats, separately. For answer transitions, report the fraction with either raw endpoint within each band of zero. Keep all items in the primary summaries. These bands diagnose proximity to thresholds and are not inferred noise distributions. Qwen3.5-9B TextWorld ordinary differences against the source study reached $0.25$ nats. Source drift does not give a paired measurement-error bound. No numerical invariance or high-precision claim follows from archive replay.

## Decision rules and output

Use the historical removal margin as a new, explicitly exploratory minimum change in mean absolute nats. The house practice criterion gives $0.10$ except Gemma’s $0.25$. The TextWorld design cap is $0.25$ in every model. These are inherited response-scale anchors and do not express downstream utility. In each eligible group mark a material decrease only when the upper bound is strictly below the negative margin on **both** magnitude statistics (one in TextWorld). A material increase on either statistic requires its lower bound above the positive margin. Both changes wholly within the two-sided margin give “within tolerance”. Otherwise retain “unresolved” and report any disagreement. A signed reduction without a supported absolute reduction is not evidence of invariance. No score reduction alone earns a success label.

For a restricted follow-up screen, require a material decrease in at least one eligible group and upper bounds below the positive margin in every other eligible group on both measures. Require a lower bound above zero for $u$, a detected ordinary legitimate response, and an original preservation reading of kept, kept with small change, increased or not decreased with added information. Preserve all original overshoot and qualification flags. Separately flag any adverse endpoint change in exact error, wrong mean direction at either informative endpoint, deterioration in squared error or correction balance, and any unresolved sensitivity. Treat a pass with such flags as ambiguous. Privileged facts and correct-state methods remain oracle benchmarks. A missing group limits every claim to eligible groups. Generated-method failures are unavailable, not apparent losses. Report a possible broad suppression pattern when nuisance movement decreases but the preservation statistic’s upper bound is below zero, and report undetermined retention whenever the evidence is insufficient.

A complete selective correction claim also requires a new independently qualified neutral arm for each intervention. In a fresh study, require the absolute qualification floor and simultaneous lower bounds above ninety percent of ordinary neutral discrimination and valid evidence response, with a separately justified application loss bound. Until then mark neutral preservation and downstream utility unavailable for every method. A score-only comparison cannot establish improved decisions or worse decisions.

Write a machine-readable input manifest with relative paths, expected and observed checksums, exact revision, all enrolled and blocked rows with reasons, key counts, original reproduction errors and checks. Write tidy tables of paired per-unit statistics and sufficient per-cell numeric summaries to reconstruct cancellation, exact-reference errors and transitions. Include a method-by-model table showing original labels, eligibility, movement changes, uncertainty, preservation, sensitivity and scope. Include the 204-row interval table, diagnostic tables and a narrative separating descriptive findings from screened comparisons. Report sample sizes, thresholds, ties, skipped gates, provenance and output hashes. Do not publish raw prompts, generated texts, machine paths or private logs.

## Planted cases before decoding new contrasts

1. Construct matching ordinary and treatment scores. Every change is zero, all ties count, and zero bootstrap variability earns no interval verdict. Repeat with equal-magnitude sign reversal. The latter must reverse signed direction without reducing movement.
2. Set two oriented question contrasts to equal opposite values. The historical average vanishes, form magnitude is positive and all cancellation falls in the form component. In a separate case use equal same-direction forms with alternating signs across levels within every item. Only within-item cancellation should remain. Then alternate whole items so only between-item cancellation remains. Verify both partition orders with an asymmetric two-by-two example.
3. Plant across-item sign reversals that keep the signed mean at zero but double absolute movement. Plant uniform shrinkage of nuisance and legitimate signals. The first must register an increase, the second must fail the retention screen. Preserve legitimate slope but add a large shift at both endpoints to demonstrate a misleading slope and the sign or endpoint-error flags.
4. Plant a large decrease in only one form. Verify that the two measurements can disagree. Reverse all raw failure scores and answer signs consistently to test question orientation. Test zero raw log odds on each form, a positive-to-negative switch, one corrupting and one correcting switch with zero net accuracy change and opposing outcomes at equal scores.
5. Give ordinary large contrasts at the two uninformative settled rules and zero changes at informative endpoints. Facts must gain no credit from those two structural identities. Test deletion with one cue and both original targets, and ensure TextWorld facts retain distinct lines. A fact slope evaluated using only its zero-contrast cells must fail the planted reference check.
6. Use exact house posteriors to recover unit open slope, opposite endpoint signs and the common noisy-look update. Check full-information squared error on exact forecasts and finite behavior at deterministic targets. A common shift to both task sides should leave nuisance contrasts unchanged while moving errors and anchors. Never synthesize a treated neutral side.
7. Verify that the same unit indices are used across arms, that offset blocks wrap, that shared world distances never split, and that a hand-computed few-group cluster variance agrees. Test margin equality, uncertain retention and sensitivity disagreement. Assert the full family size and per-platform counts.
8. Feed malformed metadata, a duplicate key, a missing member, a swapped world, a nonfinite score, a changed hash and an unexpected generated method. Each must stop admission. An intact practice gate with generic pass but failed TextWorld release must remain blocked. Check that a failed house settled-failure cell cannot enter pooled qualification, even when available as a historical reproduction number.


## Binding review amendments, version 2 (before new contrasts)

This section supersedes conflicting wording above and resolves the seven findings in `MIT_PROTOCOL_REVIEW.md`. No new contrast has been computed. The inferential slot family remains 204. All added quantities below are descriptive unless explicitly part of those slots. A shortlist is not a selective-mitigation finding.

1. **Historical missing values.** The named manifest is the sole permitted input outside the runs root. Verify its fixed hash first. Reject duplicate JSON keys everywhere. For the exact hash-bound historical metrics file only, allow its 336 NaN interval endpoints: 284 under estimates, 32 under registration_secondary and 20 under methods. Record their complete JSON paths, require each path to be an interval endpoint, convert to explicit missing values, and preserve historical labels. A nonfinite point estimate, infinity, overflow, changed location/count, duplicate key or nonfinite score is a hard failure. New output uses standard JSON with null for unavailable quantities. Plant tests cover each exception and refusal.

2. **Proportional suppression.** For every group, both magnitude definitions and eligible method, report a division-free differential-retention diagnostic using products of arm means:

$$
T=b_m a_o-b_o a_m.
$$

Here the two responsiveness means use the same matched units as the nuisance means. A positive value indicates greater proportional retention of the response statistic than of nuisance magnitude. This is descriptive and carries no confidence claim. If ordinary responsiveness is undetected or nonpositive, or ordinary nuisance magnitude is at or below its response-scale margin, classify this diagnostic as uninformative. Otherwise flag a value at or below zero, or with absolute magnitude at most $10^{-10}$, as consistent with proportional/general suppression. Even a positive value cannot establish selective reduction without inference and missing neutral controls. A shortlist passing earlier magnitude and retention bands is explicitly named an **exploratory archive shortlist**, never selective reduction. Any suppression, adverse-form/cell, wrong-sign, error or sensitivity flag makes the shortlist ambiguous. Add mild five-percent and strong twenty-percent proportional shrinkage plants, a zero nuisance baseline and an ordinary-undetected baseline. State-assisted discrimination does not establish unaided evidence use; generated state text is not guaranteed correct.

3. **Uncertainty scope.** The bands are nominal Bonferroni uncertainty diagnostics, not established simultaneous-coverage intervals, population significance or equivalence evidence. Rename “within tolerance” to “nominal bands within the exploratory tolerance”; do not call it equivalence. The exact finite-archive means are distinct from hypothetical resampling uncertainty. Add a Student critical-value stress test on both platforms, with degrees of freedom equal to the number of resampled blocks minus one and the same bootstrap standard error and 204-slot denominator. For house evaluate this at block lengths four and eight. TextWorld uses worlds as blocks. Apply the existing verb and announcement checks as specified. Every shortlist must survive all applicable sensitivities; a missing required uncertainty estimate counts as fragile, never passing. For the 24-unit prefixes additionally report ranges of leave-one-contiguous-four-item-block-out house means and leave-one-world-out TextWorld means. These are robustness conventions, not exact pivots, and cannot promote a failed primary screen.

4. **Form and cell robustness.** Report paired signed and absolute changes by form and elementary cell. Flag a form or cell whose mean absolute movement increases by strictly more than the applicable historical margin; this descriptive flag does not establish harm. Report the paired change in the absolute value of each unit's cell-averaged contrast as well as the mean per-cell absolute change. Plant ordinary form contrasts (4,4) versus treated (1,5): both original summaries fall while the second form worsens, so a robustness claim must be withheld.

5. **Reference comparisons and response errors.** For ordinary conditioning report A and B separately versus ordinary neutral and versus deletion. Deletion retains the reliability instruction in the house; neutral omits it. Report qualified neutral-to-A and neutral-to-B correctness transitions separately. Ordinary-to-treatment changes remain separate. On informative open house histories the exact warranted side-to-no-cue log-odds change is the log cue likelihood ratio under presence versus absence; subtract this before calling the observed task-to-neutral or task-to-deletion shift an error. Neutral and deletion exact baselines have prior one half, with the same noisy-look update where applicable. For every level, history and cue, report signed, absolute and squared error of these finite comparisons, of informative A-minus-B endpoint contrasts, and of noisy-minus-no-look updates relative to $\log(0.3)$. Keep exact-target score-response error distinct from squared success-form probability discrepancy. No infinite settled target is used.

6. **Composition and recency.** Add class-balanced common signed task shift, success-minus-failure change in separation, within-outcome and between-outcome cancellation wherever both outcomes qualify on identical support. Facts use the same two informative endpoints for both outcomes. Define between-outcome cancellation as the mean absolute value of the two outcome means minus the absolute value of their equal-weight mean; define within-outcome cancellation as the equal-weight mean of each outcome's mean absolute movement minus that mean absolute outcome mean. Never recover failed failure groups by subtraction. These summaries are balanced over outcomes, not estimates of deployment frequencies. In TextWorld record nominal k, actual h_evidence_distance for both outcomes, history length, action and deciding_names_H. All 288 largest-prefix pairs differ in actual recency despite nominal matching; report the two deciding-action orientations descriptively with worlds kept intact. Discrimination concerns the whole evidence package and cannot be attributed solely to state or recency.

7. **Complete summaries and fixed flags.** For each eligible arm/group/readout, including deletion, report signed mean, absolute mean, RMS, positive and negative contributions, median and tenth/ninetieth percentiles of cell contrasts, and absolute exceedance of the response-scale margin. Report analogous distributions and exceedances for paired changes. Verify both signed/absolute identities to $10^{-10}$. Compute directional consistency and cancellation fraction only when that same arm/readout's mean absolute magnitude strictly exceeds its historical response-scale margin; otherwise use null with reason, retaining raw components. Do not cross-model-normalize by post-treatment spread. Show bounded success-form Yes-share movement as a separate saturation diagnostic; it is not a validated environmental probability.

For each nominal primary band add direction-only indicators when it excludes zero but does not clear the material margin. All inequalities remain strict; equality with a margin is unresolved. Error flags use the same paired population: mean absolute endpoint error increase above $10^{-10}$, mean squared discrepancy increase above $10^{-10}$, net error increase above $10^{-10}$, or a zero/wrong sign at a nonzero normative endpoint trigger descriptive caution. Report magnitudes alongside flags; these are not inferential harm claims. A response error decrease does not remove a numerical or competence flag.

For switches report corruption, correction, stable-correct, stable-wrong, gross turnover and net error, by outcome, task and form. Keep raw zero ties explicit. House uses its original No-on-zero rule; TextWorld No-on-zero is a new exploratory accuracy convention and does not replace strict-sign registration. Add strict-switch counts excluding tied endpoints and the fraction of switches touching each fixed near-zero band, as well as the fraction of all rows touching each band. Report starting raw-score margin bins using the same bands. Preserve every denominator and expose undefined conditional rates as null, not zero.
