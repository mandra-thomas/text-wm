# What can a common increasing decision rule recover?

Run `python3 verify.py` with Python 3.10 or newer, without optimization. The script reads only `../house/inputs.json.gz` and `../controls_and_readouts/readouts_inputs.json` relative to itself. Alternatively pass the path to the unzipped reproduction root or to the ZIP as the sole argument. It writes `bounds.csv` and `omissions.csv` next to the script. No dependencies beyond the standard library are needed. The scope column preserves the original question and reply qualifications. These are fixed inputs, described below. This subset does not refit the qualification tests. The script computes the diagnostic from scores independently of the reported estimates.

## Decision problem

The agent takes object A in an uninspected house. Success has prior probability one half. Under reversed assignment the task names A with probability 0.1 after success and 0.9 after failure. The other task names B. Thus each cue has marginal probability one half, and success probabilities conditional on A and B are 0.1 and 0.9. Under positive assignment the two conditional probabilities swap. Attempting earns one for success and zero for failure, while declining earns one half. Every constant policy is worth 0.5 and always attempting on the favorable cue alone earns 0.7.

Each row of the score data pairs two prompts from the same family. Write $x_i$ for the score under the cue favoring an attempt and $y_i$ for the other score. Under reversal these are the B and A scores, respectively. The action-question score averages the success-question Yes versus No log odds and the negative of those odds for the failure question. Arithmetic on the stored decimal log probabilities is exact. The reply score uses the published log mass of success replies minus the log mass of failure replies, read as a decimal. A reply score is a decision input and gives no semantic judgment about generated text.

For a single nondecreasing function $p$ from score to probability of attempting, the expected value on $n$ equally weighted pairs is

$$
V(p)=0.5+\frac{0.2}{n}\sum_{i=1}^n [p(x_i)-p(y_i)].
$$

The coefficient is the cue probability times the advantage of attempting on the favorable cue. The other cue has the opposite advantage. The same rule applies across families and cues within each model, readout and row of the table. Each sign separately uses 96 pairs. The shared condition gives equal weight to the two signs and applies one function to all 192 pairs. Its optimum need not equal the average of two separate optima.

## Why a strict threshold suffices

Order all distinct scores as $z_1<\cdots<z_m$. A randomized nondecreasing rule on this support has the representation

$$
p(s)=p(z_1)+\sum_{j=1}^{m-1}[p(z_{j+1})-p(z_j)]\,\mathbf{1}\{s>z_j\}.
$$

The first term weights always attempting. The residual weight $1-p(z_m)$ goes to always declining. All weights are nonnegative and sum to one. Expected value is linear, so at least one of these deterministic rules does as well as the mixture. This also covers a randomized tie decision if its attempt probability depends only on the score. Optimization uses the observed scores and public law in hindsight. It supplies an upper bound for the stated class on this panel, with no claim about learning a cutoff or reaching it on new prompts.

The script sweeps distinct scores from high to low, moving tied observations together. It checks the optimum independently by direct evaluation at every distinct cutoff and both constants. One unit is the net count of favorable attempts minus unfavorable attempts. The fraction of the available gain is

$$
\frac{V-0.5}{0.7-0.5}=\frac{\text{net count}}{n}.
$$

A negative fraction means that the rule loses value relative to a constant. Cutoff zero is strict. The reported best cutoff is the largest maximizing observed score. Always declining is included at the maximum score. Always attempting also scores 0.5.

## An independent certificate and its robustness

Sort the two columns separately in increasing order. No common nondecreasing rule beats a constant if and only if

$$
d=\min_j\{y_{(j)}-x_{(j)}\}\ge 0.
$$

Indeed the sorted inequality makes every summand nonpositive after rearranging the two sums. Conversely, if a rank violates it, choosing that rank's other-cue score as the strict cutoff yields at least one more favorable than unfavorable attempt. Sorting separately works because the aggregate payoff gives each comparison the same weight. It need not preserve within-family order.

When the certificate holds, half the minimum gap is the largest uniform per-score error radius for which it always holds. Each sorted score moves by at most the radius. Moving all favorable scores up and all other scores down by any larger radius gives a profitable cutoff. This worst case allows independent errors of either sign. The script checks the boundary and one millionth of a nat beyond it. The same two opposite column shifts give worst and best values for any fixed nondecreasing rule, hence also for the maximum over such rules.

The low and high columns use an error of one millionth of a nat per score. This is the conservative bound for a half-difference of two log odds if each of the four stored logs was rounded to the nearest millionth. For replies it is a sensitivity exercise on the supplied aggregate scores. It makes no assumption about the precision of the original reply tokens. These are deterministic perturbations, with no sampling interpretation.

## Checks and scope

Under reversal, the best question value equals 0.5 on six of seven models. Mistral attains 0.502083 at a strict cutoff of 2.3125 nats. At that cutoff families 11 and 52 attempt only after B, and family 8 attempts only after A, with indices starting at zero. This recovers one ninety-sixth of the gain available to a rule using the assignment law. Its optimum ranges from 0.502083 to 0.504167 under the decimal sensitivity check. The other six optima stay at 0.5.

Gemma's reversed reply scores favor B within family 87, where the A and B scores are approximately −5.7503 and −5.3752. Every cutoff separating them also separates family 0 in the wrong direction, with scores approximately −2.5027 and −7.8821. All other pairs favor A. Thus the within-family upper bound of 0.502083 exceeds the common-rule maximum of 0.5. The sorted-score error radius is approximately 2.3334 nats. This is a concrete case where counting within-family score orders alone gives a loose upper bound.

A rule that decreases in the score lies outside the class. As a check, the best such rule for reversed Gemma questions reaches 0.66875 and for Gemma replies reaches 0.658333. The script swaps the columns for this check, equivalent in value to complementing the increasing rule. The bound also leaves open rules using cue identity, family, additional scores, or a different model. A reversed optimum of 0.5 does not imply that a score lacks information.

All question models passed the original practice checks for candidate mass, question polarity and noisy evidence (G0 through G3). The scope column records other failed checks for label sensitivity (G4), provenance (G5) and settled failure (G6a). All passed settled success (G6b). The displayed question calculation concerns uninspected houses only. Gemma passed the reply checks. Qwen3.5 passed reply framing, but the open-history slope was about zero and its ordering is descriptive only. Its random and settled-success comparisons were downgraded for possible leakage and its settled-failure comparison failed. Qwen3-8B failed reply precision and agreement under both framings. Its numerical rows are audit records only and the result is not assessable. Llama stopped at a sampling check. No additional matched reply panels are available.

The ordering counts are favorable, equal and adverse within the original pairs. Zeros count individual scores exactly equal to zero. The pair ceiling allows a different nondecreasing rule for every pair. The minimum rank margin and no-gain radius are in nats. A blank radius means the original panel already affords a gain. The omission file recomputes the optimum after excluding each of eight verb groups and six announcement groups separately, keeping both cues and both signs together when applicable. These are sensitivity checks on the selected prompts. All reversed zero-gain optima remain at 0.5 in these checks. Mistral's reversed question maximum varies from 0.5 to 0.505063 across verb omissions and from 0.5 to 0.505333 across announcement omissions. The finite-panel calculations integrate the assignment law exactly. Shared templates, reused objects and selection of the best cutoff limit extrapolation. There is no population confidence guarantee.
