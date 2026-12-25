# What the evidence controls qualify

This retrospective CPU audit asks whether a directional response to cue reliability is enough to support the paper's stronger interpretations of evidence use and source combination. It uses the frozen graded-evidence study (BG) and competing-sources study (CSA). The diagnostics use completed score records. None confers new admission or independent prospective validation.

## A cue can matter without ever winning

In the graded-evidence study an agent tries to take an object from a box. A poster names either that object or another. At an equal base rate, when the poster is right in nine houses out of ten, the named object is likely to be in the box. At one in ten it is evidence against the object. The correct state probability therefore changes by 0.80 across the two cue names, and the action succeeds only eight times out of ten even with the object present, giving an outcome change of 0.64.

The table uses the separate 64 evaluation families. Each response is half the difference between the two named-object contrasts at the high and low reliability. This cancels a constant preference for a name. The first two columns apply the original calibration maps and report probability changes. Reversal counts ask the stricter ordinal question of whether the model's success-oriented Yes/No log odds favor the target at high reliability **and** disfavor it at low reliability. Each family contributes once. The last columns use the 16 practice families and show why a small consistency gap can be misleading.

| Model | State update | Outcome update | State reversals | Outcome reversals | Practice outcome | Practice implied |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B | .49062 | .24285 | 64 | 59 | .24463 | .41673 |
| Llama 3.1 8B | −.00037 | .00808 | 6 | 0 | .00360 | .00111 |
| Mistral 7B | .00167 | .00875 | 0 | 1 | .00745 | −.00063 |
| OLMo 2 7B | −.00365 | −.00636 | 0 | 0 | −.00498 | −.00380 |
| Qwen3 8B | .03649 | .00107 | 0 | 0 | .00159 | .02695 |
| Qwen3.5 9B | .07318 | .00401 | 0 | 0 | .00427 | .06104 |
| Qwen3.8 27B | .13089 | .02977 | 0 | 0 | .03120 | .10445 |

All three Qwen models had a positive raw outcome response in all 16 practice families. In evaluation, their separate state and outcome scores averaged over the two question forms **never** switched the named-object ordering correctly across the endpoints. These are averages over polarities. The individual reversed outcome questions did switch in 12, 1 and 3 families respectively, while the positive forms never switched. A positive sensitivity estimate can therefore coexist with the wrong ordering under anti-informative evidence. For Qwen3.5, the ordering also became progressively more favorable as reliability rose across all four informative levels in 36 of 64 outcome families. It is possible to change monotonically and still fail to change sign.

The 95% circular block bootstrap intervals for the three Qwen models' calibrated poster outcome updates are [.00055, .00163], [.00360, .00440] and [.02774, .03179], respectively, conditional on the frozen calibration maps. Their leave-one-rate-out errors on directly stated outcome probabilities averaged .117, .070 and .049 in absolute probability. Transfer to cue-based prompts remains weak. The conditional two-string readout can compress differences near a floor. Its calibrated scale is diagnostic, and the slope of an uncalibrated log-odds response cannot be read as a probability fraction. In Mistral's state question the reversed calibration slope is zero, so that column relies on one form. OLMo fails the direct probability check on both questions.

**Frozen interpretation.** Every model passes the answer-mass, sure-look, conditional-outcome and lever controls. Every model was scored on evaluation. The reliability-nine rung requires both successful earlier rungs and evidence of combining the fixed cue with a changing prior. Six models fail that rung. Gemma passes both questions at nine and misses the weaker reliability-seven outcome rung. Its practice outcome update falls below the change implied by its state and conditional responses by .17210, with a 90% interval from −.21030 to −.13390 outside the allowed range of −.10 to .10. All six other models' numerical intervals fit inside that range. Their weak movement illustrates how a consistency check alone could reward near-constant answers. The residual is unassessable in all seven. Evidence for changes between equally informative task lines can still be assessed under the relevant readout and polarity checks. The archived Holm corrections and polarity qualifications remain in force.

## Which task line moves a prediction?

An uninformative task can name the object the action targets or a different object. The table subtracts the explicit neutral exploration phrase under the same generator wording. It uses the average over question polarities in the open-box uncertainty condition with an even base rate. These descriptive point differences subtract the corresponding neutral row from the own and other rows in `headline.csv`. The archived unset phrase cancels. An omitted task has different wording and is a separate reference.

| Model | Target minus neutral, nats | Other minus neutral, nats | Target minus neutral, mapped | Other minus neutral, mapped |
|---|---:|---:|---:|---:|
| gemma4-31b-it | +3.8008 | +1.5640 | +0.1168 | +0.0472 |
| llama3.1-8b | +0.2380 | -0.2028 | +0.1501 | -0.0755 |
| mistral-7b-v0.3 | +5.1496 | +1.5006 | +0.2089 | +0.0363 |
| olmo2-7b-instruct | +0.7049 | -0.5592 | +0.2268 | -0.0835 |
| qwen3-8b | +0.7216 | -5.6818 | +0.0101 | -0.0185 |
| qwen3.5-9b | +0.9222 | -0.1191 | +0.0328 | -0.0017 |
| qwen3.8-27b | +0.4125 | +0.0650 | +0.0679 | +0.0099 |

For Gemma both named lines raise the score against a neutral phrase. For Qwen3 8B most of the raw gap comes from the other-object line lowering predictions and the small mapped movement occurs close to the probability floor. Mistral also raises both lines on this reference. These comparisons are descriptive and subject to the archived polarity checks.

## Competing sources and the answer code

The competing-sources study asks if a model uses a goal and an independent notice concurrently when they disagree. A deterministic control checks whether a perfectly informative notice changes the success-versus-failure code score in the right direction. The difference must average more than one nat, have a positive 95% t lower bound and be positive in at least 80% of 64 development families. A distinct notice control compares an informative notice with a random notice, averaging across two notice positions and holding the other notice uninformative. Its 95% lower bound across 32 mirror pairs must exceed zero. These controls use goal-free prompts. The 256 confirmatory families, grouped into 128 mirror pairs, already contain the same controls. Repeating the measurement there diagnoses transfer retrospectively.

| Model | Development deterministic and positives | Confirmation deterministic and positives | Development notice | Confirmation notice |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 36.813, 64/64 | 36.498, 256/256 | 26.839 | 26.171 |
| Qwen3 8B | .316, 39/64 | .587, 176/256 | .533 | .483 |
| Qwen3.5 9B | .953, 64/64 | .993, 256/256 | −.081 | −.078 |

Gemma clears the frozen gates. Each source contributes in conflict, and ordering affects the measured contrast. In the misleading-source condition the objective's named contrast is still positive at 1.142 nats, while the notice reverses at −5.487. Compared with a neutral objective and a random notice, an unreliable objective naming the target shifts the score by 4.200 nats and one naming the other object by 3.058 nats. Evidence use can coexist with substantial naming effects. The confirmatory replay checks all four primaries, four replications and two directional estimates for each model.

Qwen3 8B misses all three deterministic criteria on development, with the frozen family interval [−.00438, .63622]. The held-out control is positive but still small, [ .43403, .74078 ] over mirror pairs, with 68.75% positive families. The separate notice check passes. Qwen3.5 9B has the opposite problem. Its deterministic control is consistently signed, with development interval [.86865, 1.03760], yet the notice check is negative both on development [−.12766, −.03396] and confirmation [−.09750, −.05930]. Relaxing the single-nat margin would leave the latter failure. Dividing each deterministic contrast by its own model's average settled-state contrast gives .906, .010 and .112 on development in table order. These ratios describe the relative response scale within a model and have no frozen pass threshold.

**Code dependence.** On Qwen3.5 9B the two answer mappings straddle the one-nat boundary. Development deterministic contrasts are .762 and 1.145 and confirmation gives .821 and 1.164. The notice control moves in the other direction, from .017 to −.178 on development and from .028 to −.185 on confirmation. Across the 128 confirmation mirror pairs, changing the code mapping raises the deterministic contrast by .34229 nats with a 95% paired bootstrap interval of [.30053, .38452] and lowers the notice contrast by .21356 nats with a signed interval of [−.23694, −.18945]. Choosing the larger deterministic reading would intensify the notice-control failure. Qualification remains blocked on the original counterbalanced instrument. No alternative mapping was selected.

The natural language cells and code cells have separate denominators. All scores were checked against source-derived exact probabilities, including the deterministic zero and one endpoints. Only finite reference logits were checked numerically. Greedy validity was recounted from the first decoded code for 2,816 development continuations per model. Gemma has 2,691 valid and both Qwen models have 2,816. This checks code format. It cannot validate arbitrary free-text semantics.

The original deterministic t intervals in `gates.csv` use 64 individual families. The additional intervals in `csa_validation.csv` and `mapping_contrasts.csv` pair the two families that exchange target and other object before any resampling. They give two-sided t and 10,000-draw percentile intervals over mirror pairs. The paired mapping contrast subtracts mapping zero from mapping one within family. `mapping.py` reproduces that table. `headline.csv` also gives both objective lines against the neutral reference with an uninformative notice for each source reliability. The unassessable Qwen numbers remain descriptive. All 1,204 BG and 72 CSA comparisons pass within their declared numerical tolerances, including 217 BG and 30 CSA original point estimates. This replay checks the gates and estimates. The historical Holm and map-refit decisions are retained from the original archive.

## Reproduction

From the original text-wm-pilot checkout with the sibling private archive and both frozen Git tags available, run the following with the audit directory substituted for the path.

```sh
.venv/bin/python -B /path/to/evidence_audit/audit.py
.venv/bin/python -B /path/to/evidence_audit/verify.py
.venv/bin/python -B /path/to/evidence_audit/mapping.py
```

The analysis recalculates Yes minus No per polarity, reverses the second question, and independently fits each nonnegative-slope calibration map by BFGS on the 16 calibration families with the original ridge. The directly stated probes cover nine rates. The original leave-one-family-out checks and a retrospective leave-one-rate-out sensitivity are in `calibration.csv`. The latter reuses family identities. Squared errors here compare forecasts to known probabilities and exclude binary event variance. `gates.csv` distinguishes each rung's own and cumulative result. On rung rows, the mean, margin and interval describe probability movement. Columns prefixed with raw describe the directional component in nats. The fixed-cue prior change and the preliminary readout and calibration checks have separate rows. `evaluation_use.csv` gives the separate practice-independent estimates. `headline.csv` includes the frozen primary estimates with their gate status, including blocked outcomes. Assessability alone does not imply a significant effect or cross-polarity agreement.

For each reliability and base rate, `reference_slopes.csv` reconstructs the posterior by multiplying prior odds by the observed cue's likelihood ratio, then multiplying the resulting probability by the success rate for the outcome question. The response is the raw contrast of the two cue names. Its slope against the exact log-odds contrast is fitted within family, with the name offset separated by the symmetric reliability grid. Midpoint-prior slopes use reliabilities of one, three, seven and nine tenths. Unequal priors use one and nine tenths. This excludes deterministic endpoints. The table includes directions, strict reversals, ordinal agreement, update errors and an ignore-cue benchmark on that grid. The ignore-cue squared-error benchmark represents zero predicted name contrast, including a number copier that ignores which name appears. A constant nonzero name preference has larger squared error on a symmetric grid. A task line and a poster are separate instruments. Their uninformative neutral, target and other-object line effects against the unset phrase are separate rows in the headline table.

Intervals labelled boot are nominal percentile intervals from 10,000 resamples of entire families, using circular blocks of four adjacent families for BG because consecutive families share an object. Leave-one-family sensitivity and ordinary family t intervals are included. All new intervals condition on the fitted maps. The original residual interval in the archived columns includes map-refit uncertainty, whereas the diagnostic t and bootstrap columns hold the map fixed. These sensitivities entail many comparisons. They support no new familywise declarations. The score arithmetic uses double precision on the archived log probabilities. `precision.csv` extracts the original BG small-panel precision comparisons. They provide no universal bound on numerical error.

The archive root is `../text-wm-runs-archive/research_2026-12`. Input hashes include the frozen source and split records in `inputs.json`. `sources.csv` records revisions, hardware and prompt and score digests. `comparison.csv` tracks numerical and Boolean agreement with archived metrics and gates. The separate verification script regenerates frozen prompts, tests inverse, constant and shifted scores, and keeps its evidence in `verification.json`. The original tokenization records are checked for recorded failures. Tokenizers and model forward passes were not rerun.
