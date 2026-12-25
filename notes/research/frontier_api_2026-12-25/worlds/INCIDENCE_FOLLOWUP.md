# Formatting in the larger crafting sample

At 2026-12-25T12:11:25Z there were 1,046 settled, distinct opening judgments first recorded against the frozen crafting manifests. All returned a bare Yes or No. These are descriptive counts from an ongoing campaign. A reused request is counted once at its original manifest. Calibration and prerequisite questions are separated in the numerical companion.

| Model | Reasoning | Settled | Strict misses | Upper 95% endpoint for per-answer failure |
|---|---|---:|---:|---:|
| deepseek-flash | Disabled | 364 | 0 | 1.01% |
| deepseek-flash | High | 229 | 0 | 1.60% |
| deepseek-v4-pro | Disabled | 228 | 0 | 1.60% |
| deepseek-v4-pro | High | 225 | 0 | 1.63% |

The upper endpoints use a two-sided exact binomial interval and assume independent answers with a common failure rate within a setting. Zero observed failures still allows appreciable risk somewhere among 1,472 judgments. Under the illustrative independent rate of one miss per thousand, that risk is 77.07 percent. There is no empirical basis for applying one common miss rate across these providers, efforts or tasks. Where the data include no opening calls, no rate is estimated.

Private receipt classification distinguishes bare answers, surrounding whitespace, a single terminal period, case changes, other punctuation, additional text, empty replies, length stops, incomplete replies and unresolved billing. The [prospective bounded analysis](BOUNDS.md) remains applicable to a future missing bit, with the original strict analysis reported separately. [Counts and intervals by stratum](incidence_followup.json)
