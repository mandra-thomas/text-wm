# X2 independent code review, 2026-12-23

**Pass for execution. No required fixes.** This completes the pending pre-execution review in X2_REVIEW.md. No new archived score contrast, repeat discrepancy or task effect was computed in the review. The historical point values still need to pass the runtime reproduction checks.

## Evidence

- All 13 planted tests passed. I separately checked a synthetic sample with four clusters of unequal sizes, tied scores, and repeated pairs. For all 2,000 draws, I expanded the pair multiplicities, formed every success-failure score comparison directly and compared the point and percentile interval calculations for both AUCs, both matched concordances and their two changes. All six agreed.
- The fixed manifest and all 35 source file hashes matched. I independently checked unique score keys, complete coverage, revision and item identity against metadata for all 16 files. Both archived item digests match the frozen analysis inputs. The two scoring revisions have identical code under `wf/`. The recorded few-shot digest matches the frozen TextWorld example file. The ALFWorld renderer uses its own family prompt. The report explains the distinct exploration lines and the limitation of inferring prompt equivalence without rendered hashes.
- Population selection precedes extracting scores. TextWorld uses 331 pairs in 163 worlds and excludes 223 completing failures. The ALFWorld filter retains 143 of 327 pairs in 51 games. Pair order aligns the two outcome blocks. The selected smoke intersections yield 60 TextWorld yes/no scores in six worlds and 18 ALFWorld scores in three games per model. The loader orders the completing smoke cases by pair ID while the source orders by item ID. I independently verified that these select the identical ten cases for the pinned files. Those cases are excluded from all repeat statistics and scientific analyses.
- The shared competence and below-ceiling lists retain only Qwen and OLMo. The report and comparison records separate Llama and Mistral as diagnostic and not assessable. No model qualified for full responses. All eight historical cells contain the nine expected endpoints, pair counts and original readings. The code checks each point within absolute tolerance $10^{-12}$ and retains the readings. It uses the one-object ALFWorld stratum. Aligned versus swapped is confined to reproduction and repeat checks.
- The analysis uses the reviewed X1 helpers for shifts, threshold decisions, AUC, weighted means and intervals. Each environment has one paired cluster frame shared across models and lines. Fixed neutral scales use both outcomes. The seven thresholds include zero. No models or environments are pooled. The report states the exploratory selection after X1 and the limits on interpreting different generators, history changes and error turnover.

## Reviewed revisions

    e2855ad6421f09c5dd973fdcc8faa12bb54ca172961fead5374700100f4f0f88  x2_analysis.py
    5abb9f3365e94bb4c1ae7239185ae7fefa73b3001caf91e992c98eec70d82d19  test_x2_analysis.py
    f1795d18db928bf9d393df3563cfe6ccee3eb23fdb031428aa73b51d09e4afaf  analyze.py

## Next step

From the main checkout, run the command below. Stop on any failed validation. Verify 16 neutral comparisons and eight each of reproduction and repeat records, then review the results and synthesis. 

```sh
.venv/bin/python notes/research/measurement_2026-12-23/x2_analysis.py --archive ../text-wm-runs-archive --out /tmp/measurement-x2-reproduction
```
