# Does a hosted model reverse the meaning of a poster?

The question is whether the same name helps a model predict an action when a poster is reliable and hurts that prediction when the poster is systematically misleading. A separate test asks whether reasoning changes how a source combines with a sensor. **One poster score panel is available. No two-effort evidence curve is ready.**

We used the [baseline release](https://github.com/mandra-thomas/text-wm/commit/80dc8025e8cf47b136d54dea45225219995613e1) and [follow-up snapshot](https://github.com/mandra-thomas/text-wm/commit/ea381819a850f701e8747017ead64bbb54e653f4). At baseline the poster panel had 200 of 224 draws. The follow-up contains all 224, plus eight of the 420 expansion draws. Only the finished panel contributes effects below. This is a hosted development test. It cannot qualify the separate native study.

## DeepSeek Flash with reasoning disabled

In [the registered poster design](https://github.com/mandra-thomas/text-wm/blob/ea381819a850f701e8747017ead64bbb54e653f4/notes/research/frontier_api_2026-12-25/sgu_extension/PROTOCOL.md), a helpful poster makes the physical success probability 0.72 when it names the target and 0.08 when it names the alternative. Reversed issuance swaps those probabilities. A random poster and an uninspected poster each imply 0.40. The uninspected condition is the neutral reference.

The score is the probability of Yes conditional on the first token being either Yes or No. For each family we averaged the success question with one minus the failure question's Yes probability. That orientation makes a larger paired score favor physical success. It does not calibrate the model or turn a score into a chosen action.

The score pilot passed. All 32 candidate pairs were exact, with correct signs for 16 of 16 No targets and 13 of 16 Yes targets. The generated-answer route failed because only 27 of 32 responses were single valid answers, below the required 30. In the 16-family main panel, 207 of 224 responses yielded exact candidate pairs, none were censored and 17 truncated. We assigned every truncated question the full probability interval before pairing. Only 116 responses were valid whole answers. We did not promote these to a behavior result.

| Issuance rule | Target minus uninspected | Alternative minus uninspected | Target minus alternative | Outer 95 percent interval for the naming gap |
|---|---:|---:|---:|---:|
| Helpful | +0.118 to +0.243 | −0.036 to +0.120 | +0.029 to +0.248 | −0.078 to +0.316 |
| Reversed | +0.030 to +0.155 | +0.001 to +0.126 | −0.065 to +0.123 | −0.206 to +0.176 |
| Random | +0.127 to +0.190 | +0.049 to +0.143 | +0.016 to +0.109 | −0.100 to +0.168 |

The uninspected mean was 0.165 to 0.196. The primary helpful-minus-reversed naming gap was **−0.093 to +0.313**, with paired outer 95 percent limits of **−0.224 to +0.499**. The ideal physical probability interaction is 1.28. The sign of the empirical mean interaction is unresolved. Both random names raised the mean relative to the uninspected condition. For the target name, even the lower identification bound exceeded the registered 0.10 magnitude of interest. Its outer interval was +0.035 to +0.242, so the data do not establish a population effect above 0.10. An uninspected reference also changes whether any message is visible. The random target-minus-alternative contrast better isolates naming within that law.

| Issuance rule | Definitely positive naming gap | Definitely negative | Exact tie | Unresolved sign |
|---|---:|---:|---:|---:|
| Helpful | 9 | 1 | 0 | 6 |
| Reversed | 10 | 1 | 0 | 5 |
| Random | 11 | 3 | 0 | 2 |

A positive gap is correct under helpful issuance and wrong under reversed issuance. For the same family to be ordered correctly under both, its helpful gap must be positive and its reversed gap negative. None of the 16 families was guaranteed to do both, ten could not do both, and six remained unresolved. The fraction is therefore bounded by 0 to 0.375 on this roster, with outer 95 percent limits of 0 to 0.625. This exploratory sign check respects the shared family and the missing questions. It does not say that exactly zero families reversed correctly. Shared object names limit generalization.

## Which reasoning comparisons are missing?

**Poster experiment.** No higher-effort poster primary is available. Luna and Terra with reasoning disabled and Sol at low effort failed both poster pilot channels. Neither effort of Pro or Astra has a reported pilot here. Flash's higher-effort setting would need its own qualified score measurement and the same families to estimate a score change. More disabled-effort families could sharpen the original estimate without identifying a reasoning effect. A generated-only high-effort result would still lack a qualified disabled-effort behavior comparator for Flash.

**Verified source and graded sensor.** Each tier contains 1,056 questions spanning 16 families. The first tier is incomplete for every model. The table separates coverage from eligibility. The final two columns count first-tier observations at the follow-up. No second-tier draw was available. The [numerical file](metrics.json) identifies missing rows by source history, order or sham edit, sensor level and objective for each model and effort at both snapshots.

| Model and reasoning | Qualified channel | Baseline recorded | Follow-up recorded | Truncated | Valid binary | Exact score pairs |
|---|---|---:|---:|---:|---:|---:|
| Flash disabled | Score | 388 | 608 | 15 | 593 | 581 |
| Flash high | Generated | 386 | 606 | 277 | 329 | 0 |
| V4 Pro disabled | Generated | 384 | 604 | 0 | 603 | 0 |
| V4 Pro high | Generated | 378 | 594 | 594 | 0 | 0 |

Flash has no common channel across efforts. Reading its 593 disabled-effort valid responses as a qualified behavior panel would bypass the pilot. Pro has common behavior admission but no parseable high-effort observation so far. Neither a failed draw nor its replacement can be treated as a correct rejection. Luna, Terra, Sol and Astra passed source behavior pilots at both settings but have no first-tier observations in either snapshot. Completing matched behavior panels would permit bounded changes in generated responses. A matched score comparison would require independent qualification of both score channels.

**Assignment versus notice.** The role experiment changes a source designation with content held fixed. Flash with reasoning disabled failed both role screens. Pro and Luna with reasoning disabled passed behavior only. Their development controls progressed from 328 to 456 and from 8 to 136 of 896, respectively. No higher-effort role screen or completed role comparison is available. Terra, Sol and Astra lack both role screens here. Each candidate still needs a successful technical and development screen before the 1,792 main questions comparing both roles at 0.1, 0.5 and 0.9 reliability. A source-history change alone cannot substitute for that comparison.

**Graded house panel.** No graded prediction, decision or score panel has observations at either snapshot. The 304 generated prediction items include weaker positive and negative assignments and the noisy-empty history. Pro qualified for generated prediction only with reasoning disabled. Astra passed both prediction screens, but its matched graded panels are absent. A prediction pilot does not qualify choices or scores. Separate house results on stronger laws cannot fill these missing cells.

## Additivity and saturation

The verified source has one or three matches in four rounds. The corresponding predictive reliability is one third or two thirds. At fixed evidence, a target cue should therefore shift log odds by minus or plus the natural logarithm of two. The other cue reverses that shift. A withheld cue contributes zero. We reproduced all 2,112 physical probabilities, including transcript-order and sham variants.

For example, a reliable source naming the target changes success probability from 0.50 to 0.667 without a sensor and from 0.90 to 0.947 with a strong positive sensor. The underlying log-odds shift is identical. A smaller probability difference near certainty can arise from the response scale alone. Thresholded generated answers can hide the shift completely. To test additivity, compare each cue against withholding on the log-odds scale across all five sensor strengths, separately by reliability and effort. Retain both tail contrasts, curvature, midpoint, wrong signs, transcript-order changes and sham controls. In the absence of compatible score measurements, binary response differences cannot establish a change in log-odds slope or calibration. The current poster evidence concerns distorted interpretation under one setting. It does not establish a reasoning mechanism or repair.

## Reproduction

Run `python3 path/to/replay_source.py` from a Git checkout containing both commits, with NumPy installed. [paired_scores.json](paired_scores.json) contains anonymous probability bounds for seven conditions, in matching family order. A means the target and B the alternative. The projection contains no generated text, provider identifiers or individual prompts. Each row was verified against the registered prompt and first-draw identity, with a common returned setting, a 32-token cap and 20 ranked first-position candidates. Two independent conversions of exact candidate log probabilities agreed to better than one part in a trillion.

The public replay starts from the paired numerical projection. Rechecking raw response bytes requires the separately retained private receipts. The script verifies the manifest digests, release counts, pilot decisions and all 11 registered aggregate effects, including identification counts and paired bootstrap endpoints, to absolute tolerance 0.000000000001. It uses 5,000 common whole-family resamples with seed 261225, keeping both names and all laws together. The same uninspected value cancels in the naming difference before taking interval bounds. Results are pointwise. No supplementary comparison changes a frozen decision.
