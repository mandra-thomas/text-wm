# DepDAG outcome format, Qwen3.5-9B

Tag `research-DSPA-deviation-2026-12-17-FMT2`, commit `43efc25`. Readout fixed in `12_format_audit.md` §5.2. Continuation tokens from G0: `You` and `Nothing`.

## Qualification

Blind scores cover all 401 qualification states (2,005 queries, none missing). The gate in `gate.json` passes: pooled AUROC 0.8677, craft-only AUROC 0.9036, out-of-fold TPR at 20% FPR 0.7307, best blind policy minus rank 1 is 0.5661 failing executions per state. Q1, Q1_craft, Q2, and Q4 pass.

Aware, swapped, and neutral on the same 401 states are also complete (6,015 queries). Those scores are what a later confirmatory analysis would use to fit thresholds. They were not used to decide whether to score the confirmatory games. The gate uses blind only.

## Confirmatory

The four scoring jobs exited 3 at their 15-minute limit, at 15:59 EST on 17 December 2026. Saved confirmatory scores cover 942 of 1,031 states and 18,840 of 20,620 queries. Every saved state has all four conditions. The other 89 states have no saved row.

That is not the predeclared sample. `delta_fail_per_ep` for aware minus blind was not computed. The published yes/no comparison number was not used.

Score files are in the local runs archive at `research_2026-12/DSPA/runs/outcome_{qual,dev,conf}/`. This note records the gate and the coverage. It does not replace those files.

## Update, 21 December 2026: confirmatory scores complete

The four shards were resumed from their saved progress with the same tag, code, items and submit options as on 17 December (`-t 00:15:00`). The scorer skips every state already in its `done` file, so only the 89 missing states were scored. Jobs 7872263 (s0), 7872264 (s1), 7872305 (s2) and 7872266 (s3) exited 0. A first s2 job, 7872265, stopped with a CUDA uncorrectable ECC error while loading weights, before writing anything, and was rerun on another node.

Confirmatory scores now cover all 1,031 states and 20,620 queries: every state has all four conditions, and each condition has 5 candidates. There are no duplicate rows and no non-finite values. The 17 December rows are byte-identical; the four score files only gained lines. `metrics.json` keeps the 17 December coverage under `confirmatory.history`.

The submit script at this tag writes `-t 00:14`, which Slurm reads as 14 seconds. The 17 December shard jobs were submitted with `-t 00:15:00`, and so were these. A first resubmission from the script, with a one-minute limit, was cancelled before any job started.

Nothing else changed. `delta_fail_per_ep` for aware minus blind has still not been computed.
