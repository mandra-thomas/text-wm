# Confirmation of the common measurements and crafting replay

**All three findings in the [initial review](MEASUREMENT_REVIEW.md) are resolved for this exploratory analysis.** Every previously reported field within all eight model and task comparisons, including each interval, agrees exactly with the first reviewed metrics file. I compared the preserved original against its original SHA-256 digest before checking the revised results. The original common-support block also matches exactly. The added sensitivity changes the support only for its own diagnostic. No frozen study verdict is affected.

## Near-zero neutral margins

Using the inherited metadata-first loader on the opened 81 games, I independently reconstructed the neutral margins, ties and quantiles, the candidate intersection for each restriction, the digest of the retained identities and each model's raw and normalized shifts on both intersections. Both task comparisons retained 2,753 of 2,760 candidates when all four models needed nonzero margins. Requiring absolute margins greater than one score grid step on every model retained 2,724. No reserved scores were decoded.

The table shows the mean absolute score shift divided item by item by the absolute neutral margin. All models use the same candidates within each column. Both task lines compare with neutral exploration.

| Model | True task, nonzero | True task, above one step | Alternative task, nonzero | Alternative task, above one step |
|---|---:|---:|---:|---:|
| Mistral 7B | 2.9920 | 2.3579 | 3.3553 | 2.6799 |
| Qwen3-8B | 1.3894 | 1.3822 | 1.7740 | 1.7694 |
| Qwen3.5-9B | 1.6055 | 1.2065 | 1.6299 | 1.2405 |
| Gemma-4-31B-IT | 0.3752 | 0.3184 | 0.4907 | 0.4257 |

For the true task the order of the two Qwen ratios reverses under the restriction even with shared support at each step. This is a diagnostic of sensitivity to the denominator and the population. It supplies neither a measurement of model-forward numerical error nor a calibrated comparison of susceptibility. The original selection replay keeps every candidate, including ties.

## Provenance, public reproduction and floating-point stability

The original historical manifest is recovered exactly by merging the separated source-inference metadata with the source manifest. The active procedure now records seed 2026122401, 4,000 paired multinomial game draws and lexicographic ordering of string game identifiers. The [public verifier](../verify_replay.py) reproduced 104 pooled estimates and all their available interval endpoints from the per-game totals. I separately reconstructed 40 further interval pairs from the same totals, covering cancellation, mean absolute margin ratio, cutoff crossings, discrimination change and absolute distortion scaled by neutral separation. These were the nominal pointwise percentile bands reported for all eight comparisons. The report correctly describes pairwise summaries and points to the earlier full transition records.

I repeated the constant 0.1 shift probe with unequal menu counts in ten and 23 families and both weighting choices. Each result now suppresses the spurious interval. The module separately identifies spread unresolved within eight units of floating-point precision at the magnitude of the resampled values. The new tests preserve intervals for heterogeneous shifts at tiny absolute scales. All 29 focused tests passed. The relocated [planted output](../planted/measurement/report.md) and [crafting replay](../crafting_replay/report.md) both passed their checksum checks. The new replay metrics bind the reviewed adapter and module hashes.

## Reviewed SHA-256 digests

| File | SHA-256 |
|---|---|
| Common measurement module | `940b3a00eafd59cab283085cc328c1176d34cf682b88ffbcbde507a641ff2e17` |
| Measurement tests | `ba8c704bd7b2306a681ea1d12c4710f8a1cb5a56f6419be2953f48149aa2a60e` |
| Replay adapter | `957543a9700404695f2e8ddd9276907f1a6e7ad47c12a04d56639f7db4811ac3` |
| Public verifier | `43fe6190a85fc396c0b249aaf36b7940b01d3210b0b17e335b33bc568a202345` |
| Revised replay metrics | `2d267ed58ed639ab74465eef3e6d604720fdbd57dc62b7f95db4665c69fd175d` |
| Planted metrics | `da0929e40168732d1a427c4794ce00225d2009b08c83ff1157786adeff1dccc0` |
