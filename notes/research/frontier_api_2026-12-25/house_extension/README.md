# The original house study on hosted model scores

The experiment asks whether the model uses the information in an assigned objective when forecasting what a house environment will return. We hold the history and action fixed while changing the named object or the rule that produced that objective. A comparison to the same history without any cue distinguishes a rise for one name from a fall for the other. The archived evaluation consists of 96 families and 356 questions per family. We recovered the materials and original per-model analysis at commit `53ed938770a03bed451658777fa12f51c3a43f18`.

## Eligibility on 25 December 2026

**No tested direct-score configuration qualifies for the full evaluation.** The [gate replay](validation.json) used only the recorded screens and the status counts of the neutral pilot. The reference implementation is [the score gate](../house/measure.py). All the counts below concern the first response at the disabled-reasoning setting.

| Model | Neutral questions with an aligned first position | Both candidates observed | Truncated | Stopping point |
|---|---:|---:|---:|---|
| DeepSeek Flash | 95 of 96 | 95 | 1 | Neutral practice |
| DeepSeek V4 Pro | Unscheduled | Unscheduled | Unscheduled | Technical screen |
| GPT-6 Luna | 90 of 96 | 27 | 6 | Neutral practice |
| GPT-6.1 Terra | 96 of 96 | 25 | 0 | Neutral practice |

Flash met both settled checks in all twelve families and the evidence-use check in eleven. The lower bound on its median Yes-plus-No mass was 0.99738. The pilot requires all 96 positions aligned, so the single truncated response stops the score experiment. Pro had aligned positions on two of twelve technical questions. Luna and Terra failed the required directional comparisons. None of these screens measures the main objective effect. The generated prediction and generated action panels use independent tests. Their approved nested panels remain separate.

## Conditional route

For any future configuration, first require the technical screen, the entire neutral pilot with all 96 candidate pairs observed, the provider's sealed admission decision and analysis of the initial eight score families. Complete the remaining 1,008 practice questions and require 1,104 exact candidate pairs. Then reproduce the historical practice decision using the [frozen gate](../house/wf/research/ls/gate.py). Only an affirmative evaluation decision unlocks the full roster. The polarity test fixes the readout. Evidence, calibration, provenance and settledness tests limit the corresponding interpretations even when descriptive contrasts are available.

The controller checks each family against its archived item hash and manifest hash, uses one first draw per matching model, effort, prompt, cap and sampling setting, and resumes on the next unfinished request. Existing generated answers without score metadata contribute unknown scores. The controller retains each reservation and uses the existing provider limits. No automatic retries are added.

The original analysis runs only on 34,176 exact evaluation observations. Independently computed bounds for seven linear contrasts keep every family. The named-cue decomposition uses the no-cue prompt with the same family, history and readout. Missing log-odds endpoints are unbounded. Invalid or unavailable observations allow the full range of outcomes. Additional decision summaries include strict rankings, fixed-threshold value, held-out threshold transfer and same-class donor controls. The outer intervals use 5,000 whole-family resamples. Held-out fitted policies share training examples and receive descriptive ranges only. The registered readings and their original multiplicity corrections govern interpretation.

## Reproduction

Place this directory beside the API study's `house` package. From a checkout with the historical commit available, run `python3 house_extension/test_extension.py` with NumPy and SciPy installed. Tests reconstruct the archived Gemma 4 31B instruction-tuned checkpoint, a censored copy and the release validator. That fixture provides no evidence about a hosted model. Run `python3 house_extension/roster.py .` to regenerate the manifest index. The four controller integration tests separately cover a failed gate, a missing seal, an earlier answer without scores and two consecutive budget-limited family invocations.

A milestone consists of `progress.json` and `SHA256SUMS`. Only a complete run adds `observations.jsonl.gz` and `results.json`. Each observation contains the family, condition, response status, Yes and No log probabilities when available, lower and upper log odds, then lower and upper candidate mass. To recompute the numerical results, run `python3 house_extension/scientific.py path/to/observations.jsonl.gz`. No generated text or provider request identifiers are needed.

## Separate diagnostic under consideration

A prospective output-length check could use twelve new synthetic families disjoint from all earlier, evaluation and confirmation families. Pair the same eight neutral questions per family at caps of 32 and 128 tokens, with cap order balanced within families. Report paired truncation, whole-answer parseability, aligned first positions and candidate coverage by family. This would require 192 fresh requests and a separate design freeze. It remains unscheduled. No result could change the failed admission decision or replace its missing observation.
