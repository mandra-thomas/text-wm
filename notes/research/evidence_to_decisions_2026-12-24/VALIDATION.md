# Validation and resource record

24 December 2026. The completed results below concern software and programmed controls, not native model efficacy.

| Check | Result |
|---|---|
| Combined focused suite | 76 passed: 46 joint, 19 forecast, 7 source, 4 posterior-class tests |
| Exact joint oracle | 625 prior/report combinations, 2,500 state terms, exact agreement |
| Source/document pins | 48 immutable documents verified |
| Dependence counterexample | Identical marginals, exact harmful-reversal probabilities 0, 0.25 and 0.5 |
| Independent joint confirmation | 46 tests plus 13 adversarial receipt mutations rejected |
| Independent forecast review | 11,250 choice/harm/rescue/regret cases independently enumerated; initial and revised implementation reviewed |
| Independent source confirmation | 1,920 detailed cells, 1,920 order contrasts and 360 bootstrap estimates/limits reproduced |
| Native efficacy observations | None acquired or analyzed by this campaign |
| GPU submissions | None |

The combined suite ran in 14.92 seconds in the local project environment. An initial invocation from the main checkout failed collection because that checkout's older `wf` package shadowed the pinned backend. Running from the package directory with the pinned backend on the import path passed. Follow the reproduction instructions' working directory; do not alter the old checkout to make these imports work.

Independent reports are [design](audit/REVIEW.md), [joint initial](reviews/JOINT_REVIEW.md) and [confirmation](reviews/JOINT_CONFIRMATION.md), [forecast initial](reviews/FORECAST_REVIEW.md) and [confirmation](reviews/FORECAST_CONFIRMATION.md), [supplement initial](reviews/SUPPLEMENTS_REVIEW.md) and [confirmation](reviews/SUPPLEMENTS_CONFIRMATION.md), and [assessment](reviews/ASSESSMENT_REVIEW.md). Responses remain alongside the affected modules. Review fixes enforce complete inventories, native precision identity, split grouping, prompt and evaluation digests, supported residual pools, consistent dependence sensitivity and separation of evaluation diagnostics from forecasts.

The assessment review's requested model, endpoint, query, support, attribution and execution clarifications have been incorporated. A technical lock and hashes do not supply a release authority. Native exporter checks have only been exercised with programmed or mocked records. Future use requires original admission, independently verified manifests and scorer records, isolated forecast access and a separate pre-outcome commitment.

## Native tokenizer preflight

A bounded CPU-only check was submitted against the original campaign's configured cache using the reviewed joint instrument commit `d36801aed1bbfff4fbda3875e9e4ff4d0b457205` and native backend `2165a7a3e4bbc18591b03fb06cfee9a9448853be`. The source checksums passed. The job requested two CPUs, eight GB RAM and ten minutes with zero GPUs. It stopped after 108 seconds because the configured cache lacked the pinned Gemma snapshot and the tokenizer was explicitly offline. Peak recorded resident memory was 796,028 KiB. It produced no token audit, loaded no model weights and acquired no scores. Allocated CPU time was at most 216 CPU-seconds; this is allocation, not measured busy CPU time.

This is an operational cache miss, not a token qualification failure, model competence failure or empirical null. Keep the original single-token, code-length and prompt-identity gates. Do not substitute a different model revision or infer token counts from characters. Private logs and the submission receipt are retained in the research archive. The configured cache was not changed. A second bounded job used the already existing exact snapshot in the shared cache and passed both audits in 97 seconds, with peak resident memory 1,486,448 KiB. Total allocated time across both jobs was 410 CPU-seconds, with zero GPUs. No download or weight loading occurred. Both jobs are terminal.

The [token audit summary](tokens/summary.json) records 260 practice prompts with 88,720 input tokens and 1,280 technical prompts with 452,800 input tokens per numerical path. Median and maximum prompt length are both 356 tokens in each stage; shorter prompts explain the smaller mean. The exact answer-token and single-code length-invariance checks passed. Downloaded record hashes and both complete key inventories were independently checked against the frozen instrument. Three paths require 4,620 forwards and 1,624,560 input tokens total if practice passes. Tokenization success is not native scoring qualification. GPU timing, peak memory, caching behavior and numerical agreement remain unmeasured. Full float32 requires approximately 125 GB for model weights alone. No downstream scientific stage is authorized by this count.
