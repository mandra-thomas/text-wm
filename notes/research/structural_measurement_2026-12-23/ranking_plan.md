# Does a different task line change which actions outrank which, and must ordering change for the planner to suffer?

Exploratory reuse of the deterministic crafting workshop, DepDAG. This is a plan for independent review before any new contrasts. No new data, model calls, fitting, intervention search or evaluation on reserved games.

## Why this comparison is new

In the workshop a verifier scores five proposed actions at a time. The policy scans in the proposer’s original order and takes the first candidate above a cutoff. Two different problems can therefore look alike. A fixed cutoff may reject a useful candidate after all five scores decrease equally. Alternatively, the scores may cross one another, yet a preserved mean discrimination score can hide an equal number of newly right and newly wrong comparisons. Test the second possibility directly and count how much realized harm occurs with the entire ordering preserved. Merely finding some reordering alongside a harmful choice cannot assign that choice to the reordering.

The original analysis on `research/paperA-downstream` at `0f208e3`, `wf/research/ds_pa/analyze_dspa.py` lines 304–344 and 400–486, compares the true line with omission for within-state discrimination and already evaluates policies and regret. The explanatory decision report at `research/paperA-explanatory` commit `9e5a59d`, `notes/research/DS/explanatory/decision/report.md`, reproduces those decisions and examines changed selections. The transfer study at `research/paperA-TRANSPLANT` commit `6b5f09e`, `notes/research/DS/transplant/design.md` lines 70–82, analyzes reference discrimination and reassigns score changes. None supplies the paired fate of each comparison under each native task line against explicit neutral exploration jointly with the stopping rule.

The earlier exploratory marker analysis used the change in a menu’s average working-versus-failing win credit, giving a tie half a win, to *rank states by harm* among neutral successes on mixed menus. Its Gemma marker was constant there. This cannot establish pair stability or stability on the other menus. Reuse its decision audit for verification only. Do not repeat its predictor comparison. The present analysis asks about the actions within each menu, including menus where the neutral choice failed.

## Population, evidence and checks before analysis

Use the original target throughout for utility and simulator labels. Compare the true craft task with neutral exploration and the alternative craft task with the same neutral exploration, separately for Mistral-7B-v0.3, Qwen3-8B, Qwen3.5-9B and Gemma-4-31B-IT. The prompted verifier sees different instructions, while the planner’s actual goal, states, proposed actions, order, evidence and decision rule stay fixed. These are verifier Yes versus No log-score differences in nats. They order candidate answers without identifying calibrated probabilities of physical events.

For implementation, reuse the checked loader, game resampling and decision replay from the earlier exploratory marker analysis. Parameterize the DSPA input root and exclusion metadata file. Use logical names in manifests. Keep local paths, reserved identifiers and raw candidate records out of public artifacts. Pin the archived pack, scoring revision, checksum list, shard metadata, qualification summaries and exclusion-file digest exactly as in that loader. The repository source is `0f208e3f2d1fa0f38b5b365188a8e225dc68aa85`, the scoring revision is `68ba106107a245415b3b4e94fee9d0f7776871ce`. Verify completion, revisions, prompts, unique candidate IDs and actions, ranks, Boolean labels and score grid. Require all original gates including craft-only, complete qualification and no fallback calibration. A failed gate is not assessable. Qualification on the omitted line does not certify neutral competence. Qwen3.5 and Mistral were selected in earlier work on prior effects.

Use metadata first. Confirm exclusion of all 60 qualification games and exact equality of the 69 reserved IDs with the complement of the permitted even-hash split, as in `split_games`. Decode only retained pack rows. Authorize score records by partition, game, shard, expected key, model and prompt hash before numerical decoding. Do not decode omitted-line or sealed scores. Require 81 games, 552 five-action menus, 2,760 candidate labels, 11,040 checked keys and 8,280 analyzed scores per model. No subtraction from published full-sample totals. Stop on discrepancies.

## Two primary quantities and their supporting counts

**1. How often does the correctness of a mixed pair change?** For each menu with both labels, form every working–failing pair exactly once, oriented working first. Draw a pair uniformly from the union of these within-menu pairs. A menu contributes in proportion to its mixed-pair count. Never compare candidates from different states. Print counts of menus, games and pairs, plus excluded single-label menus. Arm zero denotes neutral and arm one denotes the specified task line. For pair $p$ let

$$
z_{gp}=\operatorname{sign}\!\left(L_g(a_{\rm work})-L_g(a_{\rm fail})\right),\qquad
d_{gp}=\mathbf{1}\{z_{gp}=+1\},\qquad D_g=\mathbb E_p[d_{gp}].
$$

Record the complete three-by-three table of losses, ties and wins from neutral to task. Exact ties fail the strict win criterion in both arms. Compute

$$
H_{\rm rank}=P_p(d_{0p}=1,d_{1p}=0),\qquad
R_{\rm rank}=P_p(d_{0p}=0,d_{1p}=1),\qquad
T=H_{\rm rank}+R_{\rm rank}.
$$

Gross turnover $T$ is primary. Verify the identity $D_1-D_0=R_{\rm rank}-H_{\rm rank}$ in integer counts per menu and overall. Separate strict wins becoming strict losses and the reverse from created and resolved ties. A loss becoming tied leaves strict correctness unchanged. Show both discrimination levels, neutral wins and nonwins at risk, and both directional rates on the common denominator. Low turnover at either extreme can reflect few opportunities in one direction.

To resolve cancellation *within* menus, count mixed menus with unchanged strict win totals but positive turnover. Separately identify menus where the old half-credit score was unchanged by comparing integer totals of twice the wins plus ties. Within that subset count any mixed sign change, any strict reversal, positive turnover and both corruption and correction. Repeat the counts on the earlier marker’s neutral-success support, including harmful selections there. Distinguish true pair stability from cancellation across menus and from tie bookkeeping.

**2. How often does a working selection become a failure despite identical ordering?** In all menus orient all ten unordered pairs by stored rank. Record a second three-by-three sign table. Report the fraction of equal signs, including retained ties, the fraction strictly reversed and the fraction moving into or out of a tie. These partition the pairs. Also report strict reversals among pairs strictly ordered in both arms with its denominator. Exact sign agreement gives a tie-aware alternative to a rank correlation. A menu has preserved ordering $A$ precisely when all ten signs match, including ties.

Use the published neutral development cutoff targeting ten percent false positives in both arms of each model. Accept only strictly above it. Take the earliest accepted proposal, falling back to the first proposal if none qualify. Preserve fallback flags and verify a separate scalar replay, prefix necessity and historical common-cutoff harm and rescue counts for each arm. With $Y_g$ the feasibility of this selected action, the second primary quantity is the joint rate per logged menu

$$
J=P_{\rm menu}(A, Y_0=1,Y_1=0).
$$

Show counts and contributing games for all four feasibility transitions crossed with preserved versus changed order, including rescues and fallback in either arm. Show how many harmful selections preserve order out of all harmful selections, leaving the fraction undefined if none occur. This conditional share and the joint rate have different denominators. Further divide changed-order harms into menus with and without mixed-pair corruption. This locates observed failures of the rule. It does not demonstrate that any individual reversal caused a failure.

For interpretability, partition all menus into unchanged scores, an exactly common nonzero additive shift, unequal changes preserving all signs, and changed ordering. Cross these categories with harm and rescue. Compare shifts using integer grid units. A common additive change preserves ordering, but equal ordering alone permits highly unequal score changes. Report category shares among changed menus as well as raw counts. Describe a majority only if more than half of the specified observed denominator belongs to the category. Avoid generalizing sample majorities to a population.

On menus with at least two feasible actions, compare the sets of feasible candidates attaining the maximum score. Report equal, overlapping but unequal, and disjoint sets, along with tied-maximum frequencies and the change rate when both maxima are unique. Show single-feasible menus separately as trivially stable and no-feasible menus as undefined. This oracle-restricted comparison diagnoses ranking, independent of what the deployed scan actually selects.

## Secondary one-step decision utility

The original simulator provides exact cost-to-go to the actual craft goal in two disjoint recipe chains. See `0f208e3:wf/research/ds_pa/dep_env.py` lines 162–184, 245–285, 330–373 and 439–451. Each action costs one step. If $C$ is the minimum remaining number of steps, define $U_s(a)=-[1+C(s_a)]$ and

$$
r_g(s)=\max_{a\in M_s} U_s(a)-U_s(a_g)=1+C(s_{a_g})-C(s).
$$

The last equality requires that the menu contain an optimal action. During the permitted-menu load, validate finite nonnegative integer `ctg_before`, `ctg_after` and `regret`, shared `ctg_before` equal to state `ctg`, every candidate’s stored regret equal to one plus after minus before, and menu minimum zero. Failed actions leave cost unchanged. Do not impute a feasibility proxy. Stop for review on inconsistency. Report each arm’s mean regret in steps per menu, the paired change and its two additive contributions from preserved and changed order, both divided by all menus. A working distraction can waste a step too. This is exact one-step regret under optimal continuation on logged states. The verifier does not generate a new trajectory here. Neither the sum of these regrets nor a failure count identifies a closed-loop episode effect.

## Interpretation, numerical sensitivity and uncertainty

Before inspection, use five percentage points as a descriptive materiality reference for each primary rate, corresponding to one in twenty mixed comparisons or one in twenty logged decisions respectively. This is a scale for reading the results, with different units for the two endpoints. For net discrimination changes use a symmetric five-point descriptive band and show whether gross turnover coexists with a net change inside it. No scientific equivalence claim or new gate follows from that band. For regret give units and estimates only. State when uncertainty spans the reference, when support is sparse and when numerical sensitivity matters. A zero observed event count establishes only what happened on the retained menus.

Primary ranks use exact archived scores. As a sensitivity, flag any pair whose absolute gap in either arm is at most $1/64$ nat. Report strict turnover and strict reversals on the remaining mixed pairs with coverage, plus all-pair sign agreement on remaining pairs. Count menus with a clear reversal, menus with every pair clear and unchanged, and unresolved menus where neither holds. Cross those categories with observed harms. Separately flag harms where either examined prefix contains a score at or within one grid step of the common cutoff, reporting exact cutoff ties separately. Do not treat dropping ambiguous pairs as proof of preserved order. The grid measures storage resolution only. Historical repeat omission runs disagreed for Mistral and Qwen3-8B (`9e5a59d:notes/research/DS/explanatory/repro_audit.md` lines 13–22). This is neither an error bound nor an independent replicate of these prompts.

Use 4,000 common game bootstrap draws, seed 2026122307, NumPy default generator and sorted game IDs, drawing 81 games with replacement per draw. Preserve all states, pairs and conditions within each sampled game and keep cutoffs fixed. Recompute ratios from sums with game multiplicities. For the two primary quantities across four models and two task lines retain all 16 family slots. Use approximate simultaneous intervals centered on each estimate with the paired game-bootstrap standard deviation (sample divisor) times $\Phi^{-1}(1-0.05/32)$. Label the normal approximation and do not interpret excursions beyond the probability range. For supporting discrimination levels and changes, corruption, correction, order agreement, top-set stability, conditional harm share and paired regret use pointwise percentile 95 percent intervals only. Other diagnostic tables are counts or descriptive rates. No additional tests, model pooling, model-to-model inference or retrospective choice of cutoffs.

Record valid draws and contributing games. A zero denominator is undefined. Suppress intervals for fewer than 95 percent valid draws, zero spread, or fewer than five supporting games. For binary rates require five games carrying each outcome, for paired changes require five games with a nonzero component and for means require five games with observations. Do not infer equivalence from suppressed or imprecise intervals.

## Checks and reporting

Before decoding retained scores, plant examples covering compensating reversals with unchanged discrimination, tie creation and resolution, identical strict correctness with differing signs, a common shift causing harm with preserved ordering, changed ordering without a policy change, fallback and equality at cutoff, tied feasible maxima, single-label menus, a feasible distraction with positive regret, and unequal pair counts across games. Test metadata filtering using malformed excluded-row payloads, and compare a duplicated-game sample against explicit row replication. Assert exact partitions and both identities for pair counts and regret contributions. Verify historical common-cutoff harm and rescue counts against the prior synthesis before interpreting new results.

For reproducibility export only anonymous per-menu aggregates with a common integer game cluster and menu index, model and line, flattened pair tables, top-set category, shift category, decision outcomes, fallback, grid flags and validated regrets. Omit identifiers, prompts, individual scores and action text. Save a source and exclusion manifest, aggregate metrics with denominators, support and interval suppression reasons, a compact report and checksums. Include every model and both lines. Keep the earlier evidence and the new contrasts distinct. A preserved-order harm rules out the necessity of reordering for that harm. A change in ordering rules out a common shift on those observed scores. Neither finding identifies internal mechanisms, prospective risk, or changes in episode success.
