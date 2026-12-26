# Reproducing the BabyAI competence decision

The [results note](../PB_OB2_smoke3_results.md) interprets the four final checkpoints. The frozen program calls its metrics file [summary.json](summary.json). Its `continuous` field records the measurements, `limits` retains breakdown failures and `sensitivity` gives the alternate thresholds. The history-only input is called `old` and the extra facts are called `stated`.

Verify this directory with `shasum -a 256 -c SHA256SUMS`. Copy it to a writable scratch directory. From a separate clean checkout at the commit in [COMMIT](COMMIT), run the following with the path of that copy.

```sh
python -m wf.research.ob2.smoke3 summary /path/to/copy
```

Compare the new summary with the published one. This reruns the decision from the full-precision checkpoint measurements in each run's meta.json. The summary reproduced byte for byte. For each of 12 checkpoints, the frozen gate function also reproduced all six decisions and threshold sensitivity decisions using saved scores rounded to five decimal places. The matched differences agreed within 0.000011 nat. The original full-precision measurements govern the decision.

The archive includes the practice and matched sets, generated training pools, all score vectors, checkpoint measurements and completion markers. The generated pools include unused episodes for the conditional second recipe. The per-run metadata give actual training counts. The original compressed files are unchanged. No new training or inference was used for verification.
