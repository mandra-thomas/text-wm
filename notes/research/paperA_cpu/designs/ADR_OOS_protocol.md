# Can a belief judgment predict how a task changes a prize-machine forecast?

**Secondary analysis protocol, 24 December 2026.** This study reuses the original ADR scores and requires no new model scoring. The analysis design underwent independent review on 23 December 2026. No confirmation outcomes were used to develop the forecast implementation or the synthetic tests. The original study and its prespecified interpretations remain unchanged. Before execution, independently review the implementation, record dated hashes of the protocol, code and split manifest, and document prior access to ADR outcome summaries. If relevant results informed an analytic choice, label the affected exercise exploratory. Lock the analysis before seeing new confirmatory results even if the original study has priority for reporting.

The reviewed design text has SHA-256 `bc1325d76f7fdf841129a2582578416fc71e45f689abb8d98c361000e20eee35`. This public edition updates the introductory status and links the [implementation and reproduction steps](../../../../wf/research/adr_oos/README.md). The methods and review criteria below are unchanged.

## Scientific question and scope

A task names either the object in a prize machine's rules or another object. Sometimes this is evidence about the compartment's contents. Whether a stocked compartment makes winning *more* or *less* likely depends on the dial. Can responses under positive dynamics predict how the same model will respond to new targets under irrelevant and reversed dynamics? Does knowing the model's separate state judgments and its response to stated states improve that prediction? Is a learned task effect that persists across dynamics useful beyond an overall gain error?

ADR's original H1, H2 and H3 measure a slope, a zero-mode residual and a reversal shortfall using the full design. The new endpoint is **prediction error on withheld family and mode combinations**, with fitted coefficients restricted to positive dynamics. The explanatory target is the model's measured change in probability. Accuracy against the machine's true probabilities is a separate endpoint. Treat these as behavioral relationships among different prompts. They cannot locate an internal state, establish mediation or distinguish an action thought from a response-format effect.

## Source and eligibility contract

The audited checkout is research/paperA-ADR at 23da6056ebcb410cced308881611ffb435bcdca9. The package is unchanged from parameter tag research-ADR-action-dependent-relevance-params-2026-12-23 at 6339ae4, following design tag research-ADR-action-dependent-relevance-design-frozen-2026-12-23 at dd6325f. The older status prose in §12 of notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md predates the tags. Use §§2–5 and 13, wf/research/adr/INTERFACE.md, and the following code in wf/research/adr/.

| Source | Enforced fact |
|---|---|
| items.py lines 15–20, 58–165, 169–209 and 270–276 | The 32 development families have 33 goal-free cells each. The two smoke families reuse development targets. The 418 confirmatory target objects have two families per object, 836 families total. Each has 107 cells and two swapped mappings, 178,904 prompts per complete model. |
| items.py lines 211–260 and analysis.py lines 37–52, 181–191 | For each family and cell, average the two correctly oriented target-minus-alternative code log scores, then take the sigmoid. Compute differences and products within family before averaging. Each pair of mappings gives one probability. This is a normalized two-code readout. |
| analysis.py lines 106–179, 248–325, 410–426, 439–484, 489–580 and 617–708 | Retain the original run binding, gates, sensitivity checks, references, audit cautions and complete-data requirements. Use the pinned load_run for isolated validation. Defer analyse until prediction lock. No loose files, merged revisions, partial partitions, replacement seeds or smoke access. |
| params.py PRIMARY and SCREEN, design §5 | Report Qwen3-8B, Qwen3.5-9B, Gemma-4-31B, Qwen3.8-27B and Mistral-7B-v0.3 individually, including missing, refused and failed models. No selection by observed cue responsiveness. |

Admission requires G-TOK, G-MASS, G-MAP and G-DET. For this joint test, which includes the null mode, require KB, KG-SIGN, KG-MAG and KG-NULL as well. A failed joint gate gives “not assessable” for the extension. Keep the original study's continuous summaries and each individual verdict intact, including its secondary sign tier. No subset rescue. Carry audit warnings and duplicate-prompt determinism flags into the report. Investigate integrity anomalies before interpretation.

Original sensitivity tests constrain any interpretation of negligible effects. Report CS-H1 for propagation, CS-a for zero-mode responsiveness, CS-a8 and CS-Q8 or CS-Q8st as applicable for reversal, and CS-B for the random-task belief check, with the original combinations and cutoffs in analyse_conf. Do not use them to select samples or fit coefficients. This extension has no equivalence verdict. Failure to improve prediction cannot establish an absent process, even with passing screens. Keep original analysis summaries hidden from the forecasting stage until predictions are sealed.

## Fixed partition and data firewall

Use the package's confirmatory manifest. Sort the 418 distinct target names by ascending hexadecimal SHA256 of the UTF-8 bytes of the literal prefix `ADR-OOS-v1|` followed by the exact raw T field, with raw T as tie-break. Assign the first 209 targets to fitting and the remaining 209 to evaluation. Each side has 418 families. Record and hash the private manifest with target index, family ID, T, U, mapping availability and assigned side before accessing scores. Use the same split for every model. Neither partner, mapping, cue line nor mode creates an independent target. Keep both families of each target together. No features use target name, partner, category, code pair or surface mode name.

Partner U comes from the same pool of 418 objects. A test target can appear as a training distractor. Before score access, report cross-side reuse in both directions, flag every family in which T and U belong to the same side and freeze this restricted manifest together with the main one. In the restricted check keep only flagged families, count targets with zero, one and two retained families on each side, and drop zero-family targets only from that check. Its train and test vocabularies are disjoint, though partners can still recur within each side. Avoid a generalization claim about new vocabulary if this check is sparse or contradictory.

In each sample, give each target equal total weight. Denote the reciprocal of a target's surviving family count by $w_i$ for each of its families. Use this weight in **all** summaries, training means, kernel fits, regressions and evaluation, averaging equally across relevant lines and modes within a family. Refit on the restricted training sample for the restricted evaluation. Report only counts and point estimates for that check. An empty side makes it unavailable.

### Order of access

1. Freeze both samples from metadata. Validate full records in isolation with analysis.load_run. This checks record binding and recomputes development gates. Independently reconcile the recorded scoring commits, parameter file and item hashes against the authorized launch manifest. The loader records commits without enforcing equality to the expected tag. Document any verified documentation-only difference with evidence of code identity. Stop on unexplained differences. Store full input digests, audit, integrity logs and original analyses outside prediction tables. Only pass a validated eligibility decision and the allowed views below to forecasting. Never expose full records, outcome-based warnings, sensitivity values or summaries to the analyst at this stage. The pinned analysis.analyse computes confirmatory statistics, so defer it until after both locks.
2. Extract training **goal** and **random-task** belief readings on own, other and neutral, training goal neutral stated-state pairs at p8 and p4, and training goal open responses on own, other and neutral at p8 and p4. Nothing else enters fitting. Random beliefs serve only the random transfer check. No training random outcomes, training nonpositive-mode readings, development estimates, nonneutral stated-state readings or evaluation readings enter a fit.
3. Lock and hash strict numerical predictions from training summaries, metadata and known rules only. Include both samples, both arms, both named lines and all five modes, including the fixed-gain ablation below. Seal coefficients and fit diagnostics separately. No evaluation response enters this step.
4. Only then add evaluation goal and random beliefs on all three lines and evaluation goal neutral stated-state pairs on all five modes. The positive-mode probes feed only the separate same-dynamics check. Lock and hash **all** conditional predictions, including the ablation and the two conditional matching diagnostics below. No evaluation open response enters either lock.
5. After both locks release evaluation open responses for both arms and all three lines at all five modes. Evaluate z0, m4 and m8 together as the primary test. Tabulate p8 and p4 separately as a descriptive check on new targets under familiar dynamics. Retain the frozen ADR analysis and report unchanged. Repeat the restricted point fit after release and require exact reproduction of the sealed numerical predictions before any bootstrap refit. No changes to splits, models, weights or output definitions after release.

Use canonical sorted numerical tables keyed uniquely by source model, sample, regime, arm, family, mode, named line and rule. Include a reason for each unavailable applicable prediction. A complete main sample contains 4,180 differences per arm, regime and applicable rule, including 2,508 primary rows and 1,672 positive-mode rows. Preserve all rule keys even when numerical predictions coincide. Use a separate status record for unavailable models. Keep timestamps, full input digests, run provenance and audit metadata outside the numerical tables.

A mode is withheld from *fitting* even though development qualification tests all modes and the transition table is known. The conditional version receives new readings for those modes. The strict forecast estimates a common response for a cue and mode across new objects. It cannot predict idiosyncratic lexical variation. Score it on individual held-out responses, with the same rows for every account.

## Observables and references

Use prior one half throughout. For each arm use the task naming the target (“own”) and the task naming the other object (“other”) **separately against “to be announced” in that same arm**. Let the line index be $l$, the family $i$, and the mode $m$. Suppress the arm index in formulas. The open probability of an object coming out is $O$, the probability that the compartment is stocked is $B$, and the output probability conditional on the attendant's explicit report is $S$. Subscript $n$ means neutral. Define

$$
y_{iml}=O_{iml}-O_{imn},\qquad b_{il}=B_{il}-B_{in},\qquad
f_{im}=S^{\mathrm{goal}}_{imn,1}-S^{\mathrm{goal}}_{imn,0}.
$$

The informative goal names the target with probability 0.8 when stocked and 0.2 when empty. The exact belief shifts for own and other are respectively 0.3 and −0.3. In the independent coin arm both shifts are zero. The exact success differences between stocked and empty compartments for p8, p4, z0, m4 and m8 are 0.8, 0.4, zero, −0.4 and −0.8. Write these as $k_m$ and the exact belief shifts as $b_l^*$. Confirm each reference by items.exact. In both arms neutral success is one half. The exact open shift is

$$
y^*_{ml}=k_m b_l^*.
$$

Only goal has stated-state probes. Using its neutral readings for the random-task arm is an explicit cross-arm assumption, as in items.family_stats. The indicator and notice arms have no within-arm neutral, and the base-rate arm varies a neutral prior. Exclude those arms from fitting and scoring, preserving their original roles. The two deterministic modes and duplicate base belief are checks only.

## Locked candidate predictions

In the conditional regime use the actual family-level belief shift and stated-state difference. In the strict regime substitute the training mean belief shift for that arm and line, and a through-origin linear approximation to the neutral kernel reading. Estimate this last coefficient only from training stated-state differences at the two positive modes. Let $C$ truncate to the interval from −1 to 1. Use training families $I$ and modes $J$ comprising p8 and p4.

$$
\widetilde b_l=\frac{\sum_{i\in I} w_i b_{il}}{\sum_{i\in I} w_i},\qquad
\widetilde f_m=C\left(k_m\frac{\sum_{i\in I,j\in J} w_i k_j f_{ij}}{\sum_{i\in I,j\in J}w_i k_j^2}\right).
$$

This restriction predicts a flat null and an odd response under reversal. It cannot discover a mode-specific misreading absent from positive modes. Write $u$ and $v$ for the applicable belief and kernel readings. Compare zero change, exact references, measured belief with exact kernel, measured kernel with exact belief, and their measured product, respectively.

$$
N=0,\qquad E=k_m b_l^*,\qquad B'=k_m u,\qquad K'=v b_l^*,\qquad P=v u.
$$

Fit three low-dimensional predictors to informative goal open differences only, separately for each sample and regime. Strict training rows use the same training summaries as at test. Conditional training rows use individual measured factors. The gain-only, direct-only and combined predictions after clipping are

$$
G=C(gP),\qquad D=C(d_l),\qquad M=C(hP+c_l).
$$

Use binary64 weighted least squares on the **unclipped regression outputs**. Multiply each row and response by the square root of its family weight. Use unscaled columns, in order, comprising the product for gain, own then other indicators for direct-only, and product then own then other indicators for combined. No automatic intercept, mode dummy, learned category effect, outcome baseline or transformation search. Solve by singular value decomposition of the weighted design, record singular values and numerical library versions, and flag insufficient column rank, a zero design or a smallest singular value at most one millionth of the largest as unidentifiable. Do not substitute another fit. Apply the displayed clipping after fitting, report clipping shares and use the same procedure in every draw.

The two offsets permit different responses to the two lines. With only two positive training modes they can also approximate curvature or unequal gains across lines. A gain can absorb global errors in either factor. Under strict forecasts the exact, measured-product and gain predictions vanish at the null. In conditional reconstruction the measured kernel need not vanish there. The explicit report in a stated-state prompt can itself change salience, so imperfect transport need not reflect a separate internal computation.

### Two descriptive diagnostics

**Does matching probes to a family help?** In the conditional informative arm, seal two additional predictions per family, line and mode, for each sample. Keep the focal measured kernel and replace the belief shift with the same arm and line's mean belief shift on other evaluation targets. Then keep the focal measured belief and replace the kernel with the same mode's mean kernel on other evaluation targets. Exclude every family of the focal target. Average within remaining targets first and then across targets. Mark unavailable if no other target remains. These estimates use only permitted evaluation probes and never inform fits. Report the mean-factor comparator's squared loss minus matched-product loss by mode and line and pooled within each mode set. Use point estimates only. A positive difference favors focal readings over other-target averages. Shared wording and format can induce such alignment. Uniform shrinkage can help factor substitution while leaving this diagnostic tied.

**Does the fitted offset help at a fixed gain?** In each regime seal an ablation with the combined gain fixed and offsets zero. Define the predicted correction $t$ and the observed residual $r$ relative to this ablation $a$.

$$
a=C(hP),\qquad t=M-a,\qquad r=y-a,\qquad
(y-a)^2-(y-M)^2=2rt-t^2.
$$

Report means of the correction, residual and loss improvement for each line and primary mode separately. Describe persistent correction for a line only when the two means have the same nonzero sign within each mode, the direction is consistent across z0, m4 and m8, and mean improvement is positive in each of the three modes. Otherwise name the exceptions and withhold a persistence claim. This is a descriptive pattern only. Re-estimating gain in the combined fit means a comparison with gain-only alone cannot attribute improvement to an offset.

**Random-task transfer.** Use the coin arm's own belief inputs, the informative arm's neutral kernel and unchanged informative-task coefficients. Show point losses of the combined forecast against unchanged gain-only, direct-only, measured product and zero, with the fixed-gain ablation reported separately. The exact and kernel-only forecasts coincide with zero. No recalibration or random-task open response enters training. State which alternatives beat or lose to the transferred rule by mode and line. Shared success would support predictive portability between these two instructions. Failure challenges it. Policy and wording change together. ADR alone cannot establish a continuous reliability curve or transport across histories.

## Loss, contrasts and uncertainty

For each model score the main informative-task evaluation sample using squared error between predicted and observed open differences. Average equally across named lines and the three primary modes, then families within target and targets. Retain squared losses in probability-squared units. Show signed prediction minus observation, absolute and root mean square errors by mode and line, multiplying by 100 for percentage points. Report own minus other only alongside both neutral splits. Retain coefficients, clipping frequencies and the same-dynamics test error to diagnose whether failed extrapolation reflects a general failure on new objects.

For each of the following seven paired improvements subtract the second rule's loss from the first. Positive values favor the second. These are the only inferential comparisons. Restrict them to the main sample's informative arm and primary modes.

| Regime and ordered pair | Interpretation of improvement and counterevidence |
|---|---|
| Conditional, kernel-only then measured product | Replacing exact belief shifts with elicited ones improves prediction given measured neutral kernels. Deterioration favors exact beliefs in that comparison. |
| Conditional, belief-only then measured product | Replacing exact transition differences with elicited ones improves prediction given measured beliefs. Deterioration favors the known transition in that comparison. |
| Conditional, measured product then gain | A fitted overall scale transports better than unit gain. A loss increase challenges this rescaling. |
| Conditional, gain then combined | The combined rule improves on gain-only. Deterioration challenges fitting separate line offsets alongside gain. |
| Conditional, direct-only then combined | The combined rule improves on a fixed line shift. Deterioration favors direct-only over this combination. |
| Strict, exact then measured product | Training summaries jointly forecast departures from exact behavior on new objects and dynamics. A loss increase challenges joint transport. No attribution to one factor. |
| Strict, gain then combined | The combined rule improves on gain-only without test-model readings. Deterioration challenges that extrapolation. Show direct-only loss alongside this pair. |

The first two comparisons test factor substitution. Mean shifts alone can produce improvements, including the conditional estimate of the average reading for a new mode. Neither comparison isolates family-specific variation. For a conditional claim that the combination is needed among these alternatives require simultaneous improvement over **both** gain-only and direct-only. The strict comparison licenses only a statement relative to gain-only. Conditional-only success supports reconstruction, leaving an unmeasured forecast unestablished. Report raw losses and differences, including all cases where zero change or the exact reference outperforms a candidate. Require numerical improvement over zero change as well before calling a rule useful. No ranking by significant cells, post hoc winner, equivalence from nonrejection or inference of internal mediation.

### Working uncertainty over target clusters

Before score access create and save two arrays with one NumPy Generator using PCG64 seed 20261223. Draw the entire training array first and the entire evaluation array second, each in row-major order with 10,000 rows of 209 independent uniformly sampled int64 indices from 0 through 208 inclusive. Index each side in split-hash order. Hash the arrays and record NumPy version. Use the identical pair for all models and rules. Draws resample whole targets with replacement, retaining both families, mappings, probes, lines and modes together. Repeated targets count once per occurrence. Refit training means, kernel slope and coefficients from the same restricted views for each draw. Keep eligibility fixed.

For each model determine **one** set of paired comparisons estimable at the point and on all 10,000 replicates. List failure counts and reasons by rule and comparison. A failed fit in any draw prevents interval-based claims for the affected comparison. Never discard a draw or vary the comparison set across draws. If the set is empty, issue no simultaneous interval. Otherwise, for each replicate take the maximum absolute deviation of a paired improvement from its original point estimate across this fixed set. Use the 9,500th smallest of the 10,000 maxima as the common half-width around each point estimate. These approximate simultaneous 95% intervals support improvement if wholly positive, degradation if wholly negative and an unresolved comparison otherwise. For individual primary-rule mean losses available in every draw show descriptive percentile intervals using the 250th and 9,750th ordered values. All other diagnostics are point estimates only.

These intervals assume exchangeable target clusters conditional on the split and fixed modes. Repeated partners can induce cross-target dependence even within the vocabulary check. The intervals are working approximations, with no coverage claim across models, alternative splits or arbitrary new modes. No pooling across models.

## Separate exact-reference audit

Use the main evaluation sample. Tabulate the three primary modes separately from the two positive checks. For each arm and line, show open probabilities, oriented log-odds shifts against that arm's neutral from family_L, absolute probability error and binary Brier regret against items.exact. Report changes of both errors against the corresponding neutral. Count each neutral once in pooled summaries. Summarize each belief once per family, arm and line in a separate mode-free table. Summarize each neutral goal stated-state reading once per family, mode and reported state, shared across arms. There is no named-line stated-state contrast here.

The probability $p$ is the sigmoid of the oriented mean logit across mappings. With exact probability $q$, binary Brier regret for the one target event is $(p-q)^2$. This scores the pooled readout only. A typical single-prompt loss would require scoring each mapping first and averaging losses separately, outside this extension.

Let $e_n=O_{imn}-q_{mn}$ denote neutral error and $d=y_{iml}-y^*_{ml}$ the excess response after accounting for the correct update. Then

$$
(O_{iml}-q_{ml})^2-e_n^2=2e_n d+d^2.
$$

Report both terms, their mean sum and shares improved, worsened and tied, using an absolute tolerance of one trillionth on the sum. In the coin arm a decrease is compensation by an objectively uninformative task. In the informative arm the reference preserves neutral error algebraically. Adding the exact shift to the neutral forecast can take it outside the unit interval. Record that fraction by arm, mode and line without clipping this identity or treating the reference as a feasible forecast. ADR has one fixed button and no alternative payoff. No action ranking, expected utility regret or closed-loop harm follows from these data.

## Independent implementation review before access

Use synthetic valid fixtures only during review. Verify split hashes, row uniqueness, coverage and weights, including cases with zero, one or two surviving families. Check both mappings, line reversal, neutral references, exact values, signed and zero kernels, pure gain, constant offsets, clipping, fixed-gain ablation identity and an out-of-range compensation reference. Plant uniform belief or kernel shrinkage with matching open responses. Substitution should improve and the corresponding other-target matching check should tie. Check malformed inputs, gate propagation, singular designs, repeated cluster indices, one failed draw and an empty simultaneous comparison set.

Tampering without updating a manifest must fail validation. For numerical independence tests re-sign valid synthetic fixtures after each change and retain their changed raw digests separately. Compare canonical numerical prediction tables byte for byte. Mutating any evaluation open outcome or training nonpositive-mode or random-task open outcome must change neither table. Mutating evaluation belief or stated-state readings must leave strict forecasts unchanged. Mutating evaluation positive-mode stated-state readings must leave every primary-mode prediction fixed. Mutating evaluation random beliefs must leave every informative prediction fixed. After both locks verify the restricted point refit reproduces both tables. Archive predictions, metrics, hashes, status, split, draw arrays and review separately from all frozen ADR outputs. No analysis or scoring was performed to prepare this revision.
