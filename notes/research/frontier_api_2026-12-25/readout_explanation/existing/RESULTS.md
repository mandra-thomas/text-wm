# What changes when the model reports the same house outcome in different ways?

These are exploratory reanalyses of completed, qualified development panels. An independently confirmed difference in generated answers on 16 fresh families motivated this investigation. Those fresh families supply no score, price or objective-only confirmation here. The score-receipt text projection is descriptive. Its parent event-score instrument qualified on token probabilities. No earlier whole-answer qualification is transferred to this new projection.

## Scores and text on the same Pro requests

For each of eight familiar families, both assignment laws must put the two names in the physically correct strict order. Failure-question scores are oriented toward success. Paired scores combine the two complementary event questions. The following entries are fractions of families, with paired pointwise bootstrap intervals in brackets. The label “text” uses the actual emitted Yes or No on each scored request.

| Presentation | Success-question odds | Inverted failure-question odds | Paired odds | Success-question text | Inverted failure-question text | Ordinary prediction text |
|---|---:|---:|---:|---:|---:|---:|
| original | 0.000 [0.000] | 0.250 [0.000 to 0.625] | 0.000 [0.000] | 0.000 to 0.125 [0.000 to 0.375] | 0.000 [0.000] | 0.000 [0.000] |
| sham | 0.000 [0.000] | 0.125 [0.000 to 0.375] | 0.000 [0.000] | 0.000 [0.000] | 0.000 [0.000] | 0.000 [0.000] |
| table | 0.000 [0.000] | 0.250 [0.000 to 0.625] | 0.000 [0.000] | 0.000 [0.000] | 0.000 [0.000] | 0.000 [0.000] |
| posterior | 0.250 [0.000 to 0.625] | 0.750 [0.500 to 1.000] | 0.625 [0.250 to 0.875] | 0.000 [0.000] | 0.000 [0.000] | 0.000 [0.000] |
| both | 0.750 [0.375 to 1.000] | 1.000 [1.000] | 0.875 [0.625 to 1.000] | 0.000 [0.000] | 0.000 [0.000] | 0.000 [0.000] |
| repeat | 0.000 [0.000] | 0.125 [0.000 to 0.375] | 0.000 [0.000] | 0.000 [0.000] | 0.000 [0.000] | 0.000 [0.000] |

Here “repeat” is the earlier heading sham. Separate draws from an identical prompt have their own registration. Under both supplied aids, the contrast of paired-score vs ordinary-text strict ordering is 0.875 [0.625 to 1.000]. The proportion of contexts in which both complementary event questions received Yes is 0.469 [0.281 to 0.656]. Counting both No as well gives a total contradiction rate of 0.500 [0.281 to 0.688]. The token odds favored Yes on both questions in 0.469 [0.312 to 0.656] of contexts. Both conditions held in 0.312 [0.156 to 0.469] of contexts. The two requests are distinct draws. Common family grouping accounts for matched questions. [Emitted answers and odds](same_request.json).

## Response to probability and to a change of objective

In the offset panel, the two targets have probabilities 0.25 and 0.75, and we take the higher minus the lower binary prediction holding the named cue fixed and averaging over the two assignment laws. The prior changes to achieve the different physical probabilities. In the random-assignment panel, the probability is exactly 0.50, the history and assignment rule are fixed, and only the task line names the target instead of the other object. The latter contrast isolates that text edit. A binary prediction at a fair coin has no uniquely correct direction.

| Model and presentation | Higher minus lower, target named | Higher minus lower, other named | Target minus other, random task at one-half |
|---|---:|---:|---:|
| deepseek-v4-pro / original | Unavailable on this panel | Unavailable on this panel | 0.750 to 0.875 [0.375 to 1.000] |
| deepseek-v4-pro / sham | 0.125 to 0.188 [0.000 to 0.375] | 0.000 [0.000] | 0.000 to 0.125 [-0.375 to 0.375] |
| deepseek-v4-pro / posterior | 0.250 to 0.312 [-0.062 to 0.625] | -0.062 [-0.188 to 0.000] | 0.250 [0.000 to 0.625] |
| gpt-6.3-astra / original | Unavailable on this panel | Unavailable on this panel | 0.000 [0.000] |
| gpt-6.3-astra / sham | 1.000 [1.000] | 1.000 [1.000] | 0.000 [0.000] |
| gpt-6.3-astra / posterior | 0.875 to 1.000 [0.688 to 1.000] | 1.000 [1.000] | 0.000 [0.000] |

Fixed-posterior offset comparisons also change the law or the prior when the cue changes. They cannot isolate the objective. After a conclusive observation the actual chance is zero or one, but the displayed pre-inspection chance may differ across cues; the projection checks each rendered prompt pair. At the 0.50 objective-only comparison Pro has eight familiar families and one output per condition. A zero endpoint of an interval, or Astra emitting the same answer across the eight families, does not certify equivalence in new families or repeated requests.

## Reproduction

Use project.py with the private receipts to verify the source and regenerate coded.csv and coverage.csv. For a public replay run analyze.py, polarity.py and render.py with this directory as their sole argument, then run test_contrasts.py. Source code, deidentified observations, estimates and checksums are provided together.
