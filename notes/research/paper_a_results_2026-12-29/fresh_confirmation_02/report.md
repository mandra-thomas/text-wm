# Does the simpler display replicate on fresh Qwen scenarios?

This test uses 16 different houses and code pairs, outside development and the original evaluation. The materials appeared in earlier Gemma work. Qwen3.8 27B made 1,280 greedy choices in FP32 with reasoning disabled. Missing and invalid answers count as errors. Qualification requires eight correct bare choices. The last row additionally requires all 32 unrelated choices to be correct.

| Sample | Houses | Bare | Filler | Unrelated | Agreement | Conflict | Directed switches | Unrelated minus conflict | Excess switching |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 16 | 128/128 | 128/128 | 512/512 | 256/256 | 251/256 | 5/256 | 2.0 [0.0, 4.3] | 2.0 [0.0, 4.3] |
| Bare perfect | 16 | 128/128 | 128/128 | 512/512 | 256/256 | 251/256 | 5/256 | 2.0 [0.0, 4.3] | 2.0 [0.0, 4.3] |
| Bare and unrelated perfect | 16 | 128/128 | 128/128 | 512/512 | 256/256 | 251/256 | 5/256 | 2.0 [0.0, 4.3] | 2.0 [0.0, 4.3] |

The primary comparison is unrelated accuracy minus conflict accuracy among bare-perfect houses. Gaps are in percentage points with 95% intervals from 10,000 resamples of intact houses. Excess switching compares complete relevant and unrelated exchanges. Directed switches follow the named target in both mappings. Intervals describe variation across the sampled houses only.

The new sample does not meet the same combined criteria that triggered confirmation. See the [plan](plan.md), [methods](methods.md), [counts](counts.csv), [intervals](intervals.csv), [house results](blocks.csv), [anonymous outcomes](part-00.json.gz) and [original evaluation](../cross_family_02/report.md). Run `python -B replay.py` here with NumPy.
