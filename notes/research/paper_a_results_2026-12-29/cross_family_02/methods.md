# Matched behavioral contrasts

A positive direction means the evidence favors code A. A positive mapping means code A denotes the target. Decode the displayed letter using that presentation's answer assignment before comparing choices. A missing, truncated or malformed response is invalid. Accuracy retains all attempts. Literal scoring accepts only a terminated single X or Y after trimming. Recovery also accepts an exact final line with a single Answer marker. Native reasoning is scored after its validated boundary.

## Comparing evidence and meaning

Hold the scenario, format, listing, answer assignment and dictionary order fixed. Reverse the evidence while holding the mapping fixed. A positive reversal gets both choices right. A negative reversal gets both wrong and selects different codes. Net evidence responsiveness subtracts negative from positive pairs and divides by all attempted pairs. Invalid and unchanged pairs contribute zero to the numerator. Each condition has separate counts. At fixed evidence exchange which code names the target. The analogous signed measure counts following the target positively and consistently avoiding it negatively. The intervals file also gives these measures among complete pairs and the fraction positive among changes.

Unrelated names lack a privileged orientation. Their switching rate uses every complete exchange. Excess switching subtracts this rate from the complete relevant switching rate. The all-attempt versions count an invalid pair as no observed switch. The loss of tracking subtracts relevant from unrelated net evidence responsiveness. In the files, E denotes evidence, N denotes target following, U denotes unrelated changes and balance is N minus E on relevant definitions.

For a complete four-choice square let $r$ be the statistical direction, $d$ the mapping and $Y_{rd}$ the selected code, all coded as positive or negative one. The following is a saturated description.

$$
Y_{rd}=\beta_0+r\beta_E+d\beta_N+rd\beta_{EN}.
$$

The coefficients are the means of the choice, the direction times choice, the mapping times choice, and their product with choice. In particular,

$$
\beta_E=\frac12\sum_{d\in\{-1,1\}}\frac{Y_{+d}-Y_{-d}}2,\qquad
\beta_N=\frac12\sum_{r\in\{-1,1\}}\frac{Y_{r+}-Y_{r-}}2.
$$

Each half-difference is one for a positive change, minus one for a negative change and zero for an unchanged answer. The coefficients are therefore exactly the corresponding signed pair measures on the same complete squares. The replay asserts both identities. They do not supply independent confirmation. The intercept describes fixed code preference, and the interaction is half the difference in evidence response between mappings. Coefficients exclude squares with any invalid choice. The counts file gives coefficient sums and complete square counts. Pairwise and complete-square denominators can differ.

## Sampling and comparisons

The estimates use 10,000 whole-block bootstrap draws with seed 291529. The same block weights are used for comparisons of checkpoints on common materials. Each stored row corresponds to one model, wording, mode, format and subset. In the combined-format rows, qualification requires both formats. The qualified subset requires all eight bare choices per format. Perfect controls additionally require every unrelated choice correct. Empty support remains missing. The intervals file gives empty bootstrap draws, numbers of informative blocks, and minimum and maximum block rates. Intervals are suppressed with fewer than two informative blocks. A zero-width empirical interval says little about new materials. Responses repeat within the same deterministic scenarios. Between-model differences are exploratory and unadjusted.

Immediate baselines use the earlier fixed templates. The two-row display keeps the occupied and empty counts together for each code. The direct posterior diagnostic is separate and is not part of these estimates. New receipts record revisions, tokenizer hashes, precision, generation mode, hardware, framework versions and elapsed time. Conditional tables and per-block records accompany unconditional results. The older hosted explicit controls use the source model's filler, whose token lengths need not match on the hosted tokenizer.
