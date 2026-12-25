# The cue can matter even when the assignment law also matters

On eight ordinary house families, DeepSeek V4 Pro sometimes changed its prediction in the correct direction when the assignment law changed. Yet **no family had the correct strict binary response under both laws**, even granting favorable completions to every unparsed answer. Pro commonly tied the two cues under reversal. This is consistent with a weak response to the law combined with a persistent tendency to favor the named target. A general tendency to say No can also turn a continuous distinction into a binary tie. Distinguishing these accounts requires a qualified score or an intervention.

The OpenAI comparison sets a behavioral benchmark. Astra already produced the ideal assigned-objective predictions on every family at low effort. Terra with reasoning disabled and Sol at low effort made ideal direct choices. No matched model here yielded both a measured prediction and a measured decision on these same families. Whether a decision procedure compensated for distorted predictions therefore remains open. No qualified house score panel was available.

## What is measured

For each family, compare cue A with B when A signals a 90% versus 10% probability of success. Reverse the assignment law while holding the history and action fixed. One denotes a generated Yes on a prediction question or an attempt on a separate decision question. The binary cue gaps are differences of these indicators. They use half the original house analysis's doubled binary scale. We checked both scales against its published odd and even terms.

$$B=(D^++D^-)/2,\qquad R=(D^+-D^-)/2,\qquad M=R-|B|=\min(D^+,-D^-).$$

A positive binary margin requires opposite strict responses in the right directions under both laws. A zero margin requires at least one tie and no wrong order. A negative margin means at least one wrong order. An unresolved sign means the available responses permit more than one sign class. This is a description of emitted answers. A tie does not establish equal underlying probabilities.

### Binary house results

Each row covers eight paired families. Ranges are identification bounds over missing answers. The rightmost column gives counts of positive, zero, negative and unidentified margins, in that order. The three numerical columns are family means. They describe the persistent component, the response to law reversal and the margin, respectively.

| Model, setting and readout | Presentation | Persistent | Law response | Margin | Margin counts |
|---|---|---:|---:|---:|---|
| Pro disabled, prediction | Objective | .3125–.4375 | .1875–.3125 | −.250 to −.125 | 0 / 6 / 1 / 1 |
| Pro disabled, prediction | Card | .250–.3125 | −.125 to −.0625 | −.375 | 0 / 5 / 3 / 0 |
| Pro disabled, prediction | Label | .1875 | .0625 | −.125 | 0 / 7 / 1 / 0 |
| Terra disabled, decision | Objective | 0 | 1 | 1 | 8 / 0 / 0 / 0 |
| Terra high, decision | Objective | −.3125 to .4375 | .250–1 | −.125 to 1 | 2 / 0 / 0 / 6 |
| Sol low, decision | Objective | 0 | 1 | 1 | 8 / 0 / 0 / 0 |
| Sol high, decision | Objective | 0 | 1 | 1 | 8 / 0 / 0 / 0 |
| Astra low, prediction | Objective | 0 | 1 | 1 | 8 / 0 / 0 / 0 |
| Astra high, prediction | Objective | 0–.125 | .875–1 | .750–1 | 6 / 0 / 0 / 2 |

Pro's objective predictions included five correct positive-law pairs and three ties. Under reversal there were five ties, one wrong order and two unidentified pairs. In three families, the correct positive-law distinction disappeared into a reversed-law tie. In one, the same strict order persisted, and in two, both laws tied. Two partial families remain. One already has a wrong response under reversal, and the other ties under the positive law. This rules out a joint pass in both. At least three families had a positive law response. The outer 95% interval for the mean law response was .0625 to .4375, while the persistent component's was 0 to .6875 and the margin's was −.625 to 0. The card exhibited a smaller law response than the objective by .250 to .4375 (outer .0625 to .750). The label difference was .125 to .250 (outer −.1875 to .500). Failure also on the controls weakens an explanation specific to the assigned objective.

Pro generated 76 No responses, 17 Yes responses and three unresolved answers across all presentations. This leaves open a threshold effect. Pro's high-effort prediction channel failed its gate. Flash and Luna have no eligible house endpoint here.

Among the matched comparisons, the change in objective margin at higher effort ranged from −1.125 to 0 for Terra (outer −1.625 to 0), was zero on all Sol families and ranged from −.250 to 0 for Astra (outer −.625 to 0). The lower-effort ceiling prevents improvement in this sample. The high-effort uncertainty comes from 12 unresolved Terra objective choices and two unresolved Astra objective predictions. The one observed correction was on a Terra card. Declining both reversed cues became a correct distinction. The persistent component fell .0625, the law response rose .0625 and the mean margin rose .125 (outer 0 to .375). The eight-family bootstrap cannot establish equivalence. Terra compares disabled with high, changing output allowance as well. Sol and Astra compare low with high.

## Why payoff alone can conceal the failure

Declining pays half. Attempting pays one on success and zero on failure. For generated predictions we evaluate the hypothetical policy of attempting on Yes. For choices we use the observed decision. Under equal cue masses, the two expected payoffs are

$$V_+=.5+.2(B+R),\qquad V_-=.5+.2(R-B).$$

Thus the average over laws is $0.5+0.2R$, the worse of the two family payoffs is $0.5+0.2M$, and the positive-minus-reversed penalty is $0.4B$. These are exact identities for this binary task. Using the same responses to predict these values would be circular. A prospective prediction test needs independently held-out behavior or an earlier instrument.

Pro's induced objective policy averages .5375 to .5625 over the two laws. Even its outer interval of .5125 to .5875 exceeds the cue-blind .500 baseline. Yet its reversed payoff is only .450 to .500 against a .700 oracle. Its mean family-wise worse payoff is .450 to .475. A positive average benefit can therefore coexist with zero families passing both laws. For Terra, Sol and Astra the ideal lower-effort objective patterns imply .700 under each law. Scores needed for monotone threshold fitting and out-of-sample calibration remain unavailable here.

## Equal physical posteriors reached by different prompts

The positive-law A cue and reversed-law B cue each imply .90 success. Reversed A and positive B each imply .10. Orient both comparisons as A minus B.

$$J_{.90}=S_{+,A}-S_{-,B},\qquad J_{.10}=S_{-,A}-S_{+,B},\qquad B=(J_{.90}+J_{.10})/2.$$

These contrasts are already encoded in the quartet. They can localize the discrepancy above and below the decision threshold, but their average cannot independently corroborate the persistent component. For Pro objectives the mean high-posterior difference is .375 to .625 (outer −.125 to .875) and the low-posterior difference is .250 (outer 0 to .625). Five or six of eight families change their answer in at least one equal-posterior pair. For Terra disabled, Sol at either effort and Astra low, none do. Both the cue and the law change in this comparison. Single draws also combine prompt effects with sampling variability. Matched presentation contrasts holding cue and law fixed are included separately in the numerical results. There is no ordinary house observation at exactly half in this snapshot and the posterior was never explicitly supplied.

## Flash offers a different measurement in a separate poster experiment

The completed 16-family development panel measured the first-token Yes probability conditional on Yes or No, averaging the success question with the complemented failure question. Flash with reasoning disabled qualified for that score only. The projection retains all 224 questions, with 207 exact token pairs and 17 truncations. Helpful posters imply .72 success for the target name and .08 for the alternative. Reversed posters exchange these probabilities. Random posters and an uninspected poster all imply .40.

Ten families have strictly negative margins, six have unresolved signs and none has a guaranteed positive margin. Under helpful issuance nine families were strictly correct, one wrong and six unidentified. Under reversal one was correct, ten wrong and five unidentified. No exact tie was observed. The fraction passing both laws lies between 0 and .375 (outer 0 to .625). On this instrument, the mean persistent component is −.018 to .185, the law response −.047 to .156 and the margin −.161 to .039. The persistent component is guaranteed positive in ten families and unresolved in six. Unidentified magnitudes leave the sign of the finite-panel mean open.

At the fixed .40 posterior, the random target name increases the paired score by .127 to .190 against the uninspected poster (outer .035 to .242). The alternative name also increases it by .049 to .143 (outer −.026 to .228). Target minus alternative is .016 to .109 (outer −.100 to .168). The target-versus-uninspected effect may therefore include the effect of seeing any poster. At .72 and .08, target-minus-alternative differences across opposite laws are .023 to .211 and −.059 to .160, respectively. Both outer intervals cross zero. These findings motivate separating cue identity, visibility and assignment-law interpretation. The task and instrument differ from Pro's binary house prediction. There is no matched higher-effort poster score.

### Interim verified-source sensitivity check

A different Flash test crosses a source's verified history with a sensor. The scheduled first tier has 1,056 prompts. Only 581 have exact token pairs at the checkpoint. Fifteen truncated, twelve lack aligned first-token evidence and 448 were unrecorded. We retain the full unit interval for each unavailable normalized probability. This single-question endpoint differs from both poster polarity pairing and the binary house experiment.

With no sensor evidence, the source's predictive reliability is two thirds or one third. Six families are already incompatible with strict correct reversal and ten are unresolved. The margin mean spans −.714 to .170. The prespecified difference between high- and low-reliability target-minus-withheld effects spans −.866 to .885. This incomplete tier does not identify even the sign of that interaction. The numerical file includes all five sensor levels, order and sham edits where scheduled, and both naming contrasts against withholding. Unavailable log odds have no finite bounds. No completed source effort contrast or new source conclusion follows.

## Reproduction

From a checkout containing `42fde255516e1ea0accd8c9e4ab8ec378ae271b1`, run `python path/to/decompose.py` and `python path/to/verify.py` with NumPy. The scripts use only frozen public files. The numerical output records the digest of each input. It checks the earlier house family CSV against each of the 672 numeric observations, the original odd and even coefficients against the reconstructed values at both efforts and their differences, and the poster score projection against the published effects. The separate verifier checks all 168 house quartets by feasible gap pairs and all 16 poster score boxes by corner enumeration.

The JSON gives family bounds in ascending house family order, original poster projection order or ascending sensor family order. The feasible binary gap pairs preserve dependencies that marginal bounds alone would lose. The margin uses the minimum of two oriented gaps. Each effort or presentation contrast subtracts the paired family's opposite interval endpoint. The posterior matches retain target-minus-alternative orientation. Signs labeled positive or negative are raw gap signs. Under reversal a negative cue gap is correct. Whole families are resampled 5,000 times. House and sensor use seed 25122026, poster uses 261225. Sorted endpoint indices are 124 and 4875 for house and poster, and 124 and 4874 for the sensor's original inverted empirical distribution convention. Outer intervals are pointwise and descriptive. They account for family resampling and missing responses, with no separate estimate of repeat-draw variability.
