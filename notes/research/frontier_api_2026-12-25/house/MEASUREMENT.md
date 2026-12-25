# How to verify a house result

Run these offline from a checkout with Python, NumPy and SciPy. Relative paths assume this package is named `house`. Regenerate the frozen request files before analysis if the package was distributed without them. The script checks each digest. It never submits anything.

```sh
python -B house/panels.py
python -B house/test_house.py
python -B house/validate_local.py > replay.json
python -B house/measure.py smoke_score SMOKE.jsonl
python -B house/verify.py smoke_score=SMOKE.jsonl --temperature TEMPERATURE.jsonl
python -B house/measure.py pilot_score NEUTRAL.jsonl
python -B house/measure.py pilot_behavior BEHAVIOR.jsonl
python -B house/measure.py original NEUTRAL.jsonl REMAINING.jsonl
python -B house/verify.py score_core8=CORE.jsonl score_controls=CONTROLS.jsonl
python -B house/analysis.py score_core8=CORE.jsonl score_controls=CONTROLS.jsonl
python -B house/analysis.py decision_core8=DIRECT.jsonl --compare decision_core8=HIGH.jsonl
```

Use the pinned input names followed by the corresponding provider exports. The 24-family review includes `core8`, `controls` and `to24`. The 96-family review adds `to96`. The graded and mitigation reviews use their own panel plus the same first eight families and controls. Single-endpoint behavior uses `decision` or `prediction`, while `behavior` is the union of both. Never include both a union and a member. Suffixes identify additive files. The code reports bounds even on incomplete files. Only a qualified endpoint on a completed planned tier supports interpretation. Running analysis by itself never licenses a claim. Technical and practice rows are excluded from estimation.

The controller's pre-practice cap is 32 output tokens in direct mode and 2,048 including reasoning where enabled. This resolves the higher preferred allowance in the design before any observed outcomes. All online panels are plain text and unforced. The launcher never requests a JSON schema, tool calling, logit bias, prefilling or a grammar. Consequently it cannot certify equivalence to a schema-conditioned answer. Adding such a constraint could change the support of the distribution. The comparison between effort settings holds the generated endpoint fixed. It includes any effect of the different token allowance. Sol and Astra compare low with high effort, so neither is treated as reasoning disabled.

## Scores, probabilities and coverage

A scored observation concerns two exact possible **first content tokens**. They must spell `Yes` or `No` in that case, with no prefixed space or newline. Verify the first emitted token matches the beginning of the visible answer. Validate UTF-8 bytes where provided, and flag reliance on text alone. Count alternate spellings separately, including any leading whitespace. A separate whitespace token does not license moving the scoring position. If an answer would require multiple tokens, this observation cannot determine its sequence probability. On the generated endpoint only, strip outer whitespace from the whole visible answer, then require exactly `Yes` or `No` or a valid option label. Unparsed, incomplete and failed answers remain unresolved.

For returned log probabilities $y$ and $n$, the score, normalized Yes probability and total candidate probability mass are

$$
\ell=y-n,\qquad p_{\rm binary}=\frac{e^y}{e^y+e^n},\qquad M=e^y+e^n.
$$

Use the emitted token as additional evidence only when its log probability is valid. A full list of distinct top candidates supplies an upper log-probability bound equal to the smallest reported log probability for each omitted token. With a short list, unknown cutoff, or sentinel, use the conservative bound of zero in log space. There is no positive lower probability bound. This uses only rank information and is intentionally weaker than residual-mass approaches that assume probabilities sum to one at known rounding precision. Treat API-returned numbers as the measured log probabilities. Inconsistent duplicate observations, impossible mass beyond numerical tolerance, or failed byte alignment invalidate that position. For any interval of scores apply the logistic function at its endpoints to bound the normalized probability. Sum the unconditional probability endpoints to bound the candidate mass, capped at one. DeepSeek documents nullable bytes and a very-low-probability sentinel in the [official Chat Completions reference](https://api-docs.deepseek.com/api/create-chat-completion/).

The paired score uses answer odds on the success question and the reverse direction on the failure question. Let subscripts identify the question and superscripts identify lower and upper bounds.

$$
S\in\left[\frac{\ell_s^- - \ell_f^+}{2},\frac{\ell_s^+ - \ell_f^-}{2}\right].
$$

A score policy attempts only if its score exceeds the threshold strictly. Equality means decline. An omitted candidate may leave the score unbounded on one side while still uniquely identifying this decision. JSON null at a lower or upper endpoint denotes an unbounded side. An absent statistic or a null gate denotes non-assessability. Mean binary Yes and mean candidate mass are separate per-polarity audit fields. A logistic transformation of the paired score is a derived readout, never a directly observed unconditional answer probability.

`verify.py` selects the first fifth of complete scheduled families by SHA-256 ordering of their identities, rounding up. It independently locates candidates by bytes in serialized token records, exponentiates both probabilities at 50 decimal digits, sums, divides and takes the logarithm of the ratio. It reports missing bytes and censored pairs separately. Complete-case agreement checks extraction only. The validator cannot verify hidden serving tokens, unobserved alternatives or a provider's private chat template. Its temperature comparison checks identical messages and model, reports both score and mass intervals, and compares log probabilities of jointly observed candidates. The separate temperature intervention has six requests and no repeated draws. Any observed difference can also reflect backend variation.

## Policy and uncertainty

For each history, use the posterior before seeing the cue and the two documented cue frequencies to form joint probabilities of a present or absent object and a particular message. Let those joint probabilities be $u$ and $v$. Replacing decline by attempt on that message changes expected payoff by $(u-v)/2$. Sum contributions over both messages, starting from a decline payoff of one half. A missing decision uses the full range between attempting and declining. A matched condition without a specified cue distribution has no normative payoff. Generated predictions and decisions use their actual binary responses, including ties between two identical responses. Their signed ranking score is positive one for an attempt and negative one for a decline. Their squared discrepancy from the true posterior describes a hard prediction, distinct from calibration of a continuous probability.

To bound the best monotone recalibration at the given payoff, enumerate strict threshold policies, including both constant decisions. Every monotone transformation followed by a binary threshold on finitely many observed scores induces such a decision boundary. For a fixed cutoff use the least favorable feasible action on each ambiguous contribution for its lower bound, and the most favorable for the upper bound. Maximize the two envelopes separately. The first is a guarantee and the second is a ceiling. No population interval is attached to either. Report both orientations and the shared cutoff on the two assignment laws with equal weights. Report all-pairs discrimination with half credit for ties. The selected training rule maximizes the guarantee, with ties favoring zero, then never, then always, then the smallest finite threshold. Each test family excludes training families sharing either noun or the specified wording group. Folds with no training data are counted separately. Training folds overlap, so fitted-transfer ranges are descriptive.

Each scalar contrast subtracts the paired family outcomes before resampling. The first eight families support graded and mitigation analyses. For nested larger core samples, each contrast uses exactly the common families. The controls separately compare the target and alternative with the omission reference, and report changes in the mean of the two scores. The reversal penalty subtracts reversed from positive payoff. The excess penalty subtracts the comparison arm's penalty. Word-count control and ordinary prompting must each meet every selectivity condition. Report finite-panel and pointwise outer interval decisions separately. No simultaneous confidence guarantee is implied. Within a fixed arm, cue, law and uninspected history, all families have the same posterior. A permutation of their whole response vectors preserves additive value algebraically. Thus the same-class donor baseline and global constant cannot license claims of useful item-specific correction here.

## Historical arithmetic check

`validation.json` was calculated by `validate_local.py` from public Git object `53ed938770a03bed451658777fa12f51c3a43f18`. The local copies of the LS generator and world are from that version. The included gate and statistical functions retain only the original computation and imports needed to run it. The paired behavioral generator reuses the established house messages and 96 family hashes. With that Git object available, run the replay command inside the source checkout.

The replay reproduced the original gate decisions and checked reported numerical gate scalars on 7,728 practice records across all seven checkpoints. On 1,344 separate evaluation records in families 88 through 95, log odds reconstructed from decimal probability ratios differed by at most $3.56\times10^{-15}$ nats. The mass and normalized probability discrepancies were at most $1.12\times10^{-16}$. Hiding the smaller of each pair of recorded candidate probabilities retained the exact score in every one-sided bound and all 672 paired intervals. This deliberately constructed two-candidate check does not estimate coverage of a real provider's top list. No public API performance is inferred from the fixtures. The optional `fixtures.py` generates synthetic aggregate files for publication software tests.
