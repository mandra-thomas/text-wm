# Which hosted measurements can answer the scientific question?

A world-model score should measure what the model predicts about the environment's response to an action. A generated answer, an answer-token probability, a rank between two histories and a policy's executed action are different observations. This audit tests how much each step can establish when a hosted model changes the available evidence. The [endpoint matrix](READINESS.md) records the scientific admissions for each model, effort and environment. The frozen screening and original full-competence outcomes remain authoritative for their respective claims.

## What the API actually returned

The four columns give the number of practice questions for which the *frozen completion-sensitive extractor* identified both named answer probabilities. There are 24 questions per condition, formed from twelve families and two question polarities. These are observed counts.

| Model, reasoning disabled | Uninspected | Noisy evidence | Settled failure | Settled success |
|---|---:|---:|---:|---:|
| GPT-6 Luna | 14 | 9 | 4 | 0 |
| GPT-6.1 Terra | 23 | 2 | 0 | 0 |
| DeepSeek Flash | 24 | 23 | 24 | 24 |

For Luna and Terra, complete-case means would select a different mixture of states from the registered panel and omit all settled successes. Collecting more rows with the same reporting behavior does not itself identify the missing conditional effect. A truncated interval can certify a direction when its endpoints have the same strict sign. A missing candidate can still have probability arbitrarily close to zero. A precisely bounded probability can therefore coexist with an unbounded log-odds magnitude. [Original short-list and residual-mass audit](../live-censor/README.md)

The exact Flash exception was one success question following noisy evidence in practice family 008. Its later text reached 32 visible tokens with zero reported reasoning tokens. Its first position contained both named byte strings. The returned Yes and No log probabilities were −2.9713912 and −0.0685153. Their probability mass was 0.985011 and their difference was −2.902876 nats. A first-position score is determined by the distribution at that position; a later continuation cannot change an already returned and validated value. An output cap or elicitation instruction **can** affect the distribution a service returns. This is why the new 32-versus-128-token comparison uses fresh practice families, balanced order, and independent verification. The original gate still records 95/96 and 11/12 guaranteed evidence-use contrasts. Post hoc recovery of the single row gives 12/12 on this diagnostic and no new admission. [Prospective scoring and response-format protocol](../first_extension/PROTOCOL.md)

The original direct decision prompts truncated on 19/24 Flash and 20/24 Pro calls. The truncations reached the 32-token visible cap without reported reasoning tokens. The five and four completed choices, respectively, were parseable; none of the eight settled failures on either model produced a correct accepted decision. Format failures and wrong decisions both matter. Answer-first wording, a longer output allowance and punctuation-tolerant extraction are different interventions. Pro also failed the first-token screen because ten records rendered an unrelated partial UTF-8 token with escaped text. Independent byte decoding recovered the two named probabilities in all twelve records. The new escape-aware procedure rejects inconsistent actual candidate bytes. [Byte-level replay](../deepseek_measurement/README.md)

## Recovery on checkpoints with known answers

We transferred each hosted model's observed pattern of available candidate identities onto the archived full-information scores from seven checkpoints. All twelve empirical practice-family patterns are used in order, including both question directions and all four evidence conditions. The 96 archived evaluation families cover objectives, quoted cards and labels under reversed, random and helpful assignment. This is a **missing-data sensitivity experiment**. The retained token identities follow the hosted availability pattern, so an omitted native token can be too probable to be absent from a genuine sorted top-20 list. The previously published top-one experiment uses the actual recorded native modal token and supplies a complementary, rank-faithful check. [Native top-one experiment](../../frontier_measurement_results_2026-12-25.md)

For each masked score we propagated the interval through the two question polarities, the difference between the two named cues, evidence interactions and decision thresholds. A second scenario uses residual probability mass under unconditional reporting and an error radius of 0.000000501 nat for serialized native log probabilities. The probability transform of the paired-polarity score is distinct from the conditional Yes probability on the success question alone. The bounds on optimized utility account for all finite cutoff intervals and the always-attempt and always-decline policies.

Under the conservative short-list scenario, the Luna availability pattern identified a strict direction in 2,486 of 6,048 uninspected native naming contrasts, 502 of 6,048 noisy contrasts and zero of 6,048 in either settled condition. Terra identified 5,472 uninspected directions and zero in each of the other three conditions. Ties count as unresolved strict directions. Across both masking assumptions, all reported interval checks contained their archived rounded reference within the declared serialization tolerance. No certified direction had the wrong sign on this construction. This is a deterministic coverage check at known native scores, not a confidence level or an estimate for an unseen hosted model.

Gemma's original best increasing-rule payoff under a reversed label was 0.58333. Transferring Luna's availability widened its identification range to 0.500–0.650. Terra's pattern gave 0.5667–0.5875. Exact candidate availability and recovery of decision utility are therefore separate criteria. [Recovery data and per-contrast widths](recovery.json)

## What competence gates support

Eight cross-setting practice questions contain four certain successes and four certain failures. The frozen behavioral admission requires eight valid answers, at least seven correct in total and at least three correct in each direction. The score gate adds first-position alignment, guaranteed sign and answer-mass tests. Under the illustrative assumption of independent Bernoulli questions, an 8/8 success rate has a two-sided exact 95% lower bound near 0.63; at 7/8 it is near 0.47. Several questions share a game or construction, so these are illustrative calculations. They are insufficient to certify fine calibration, natural-language specificity, discrimination in difficult states or decision competence. The [threshold sensitivity data](competence.json) separate format, truth class, independently resampled units and the effect of a single changed correct answer. These sensitivity calculations do not alter a frozen decision.

In the 16-game Flash retrieval study the generated false-success contrast for the named objective versus exploration was zero. The conditional Yes probability on failed actions rose by 0.56 percentage points, with a pointwise paired 95% interval of 0.009–1.37 points. A distinct swapped-objective comparison had five rejections of feasible actions under direct generation and zero under exploration or high effort. The question used “requested object,” which can identify either the object in the objective or the action. Those counts support a wording-sensitive observation; a claim about reasoning correcting physical misunderstanding needs the matched control. The protocol includes an explicit physical-consequence question and an alternative output code, each with its own practice screen. An arbitrary question-free multi-token likelihood remains unavailable on the registered API path. [Wording control](../alf_wording/PROTOCOL.md)

## Reproduction and scope

The received practice masks are sufficient to reproduce the sensitivity calculation. From this directory, pass a checkout containing archived commit 53ed938770a03bed451658777fa12f51c3a43f18 and a new output path.

```sh
python3 -B recovery.py /path/to/text-wm practice_masks.json recovered.json
```

The [live findings](../FINDINGS.md) record actual qualified main measurements. Covariance, mitigation, out-of-sample forecasts and controlled training claims require their own records and units. A marginal sign, an endpoint format change or a small pilot cannot establish those conclusions.
