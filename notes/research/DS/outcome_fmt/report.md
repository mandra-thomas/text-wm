# DepDAG outcome format, Qwen3.5-9B

Tag `research-DSPA-deviation-2026-12-17-FMT2`, commit `43efc25`. Readout fixed in `12_format_audit.md` §5.2. Continuation tokens from G0: `You` and `Nothing`.

## Qualification

Blind scores cover all 401 qualification states (2,005 queries, none missing). The gate in `gate.json` passes: pooled AUROC 0.8677, craft-only AUROC 0.9036, out-of-fold TPR at 20% FPR 0.7307, best blind policy minus rank 1 is 0.5661 failing executions per state. Q1, Q1_craft, Q2, and Q4 pass.

Aware, swapped, and neutral on the same 401 states are also complete (6,015 queries). Those scores are what a later confirmatory analysis would use to fit thresholds. They were not used to decide whether to score the confirmatory games. The gate uses blind only.

## Confirmatory

The four scoring jobs exited 3 at their 15-minute limit, at 15:59 EST on 17 December 2026. Saved confirmatory scores cover 942 of 1,031 states and 18,840 of 20,620 queries. Every saved state has all four conditions. The other 89 states have no saved row.

That is not the predeclared sample. `delta_fail_per_ep` for aware minus blind was not computed. The published yes/no comparison number was not used.

Score files are in the local runs archive at `research_2026-12/DSPA/runs/outcome_{qual,dev,conf}/`. This note records the gate and the coverage. It does not replace those files.
