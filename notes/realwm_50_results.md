# Optional natural-world-model check

**Status:** completed 2026-11-30; exploratory, not confirmatory.

**Run:** `realwm_50` on 50 deterministically selected solvable `valid_unseen` games; 900 episodes total. The same pinned Qwen3-8B served as the agent and natural next-observation model. Natural predictions were evaluated with predictions discarded or retained. Injected false-success and yoked false-failure controls reused the three RQ3 schedules on the same games.

## Natural prediction errors

| Retention | Episodes | Parseable true failures | False successes | Parseable true successes | False failures | False-success rate | False-failure rate | A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Discarded | 50 | 172 | 145 | 923 | 4 | 84.3% | 0.4% | 0.839 |
| Retained | 50 | 509 | 346 | 831 | 3 | 68.0% | 0.4% | 0.676 |

Natural errors leaned strongly toward false successes in both retention modes. There were 4 unparseable predictions in the discarded condition and none in the retained condition. The natural-condition success rates were 52% with predictions discarded and 20% retained; these outcomes are descriptive and not a causal comparison of retention.

## Injected controls and interpretation

Injected-control success rates were 52.0% (false success) versus 50.7% (false failure) with predictions discarded, and 26.0% versus 29.3% with predictions retained. Delivered error counts did not match natural exposure: the natural model generated a mean of 2.98 directional errors per discarded episode and 6.98 per retained episode, while injected false successes delivered means of 1.22 and 1.76, and false failures 1.04 and 1.27, respectively. Therefore, differences in outcome rates between natural and injected conditions must not be interpreted as matched causal effects.

The primary injected-error interaction estimate was **0.32 steps** (95% game-bootstrap CI −1.12 to 1.88; 67 game-schedule units in 25 games); the interval includes zero. This exploratory check does not alter the confirmatory RQ3 result.

The combined report and full metrics, including per-cell summaries and provenance, are in the gitignored `runs/realwm_50_analysis/` directory. The four episode-shard SHA-256 hashes and analysis commit are recorded in `runs/realwm_50_analysis/metrics.json`. Preserve/archive both `runs/realwm_50/` and `runs/realwm_50_analysis/` to reproduce the analysis.

A verified archive of both directories was created on ICE storage at [`text-wm-archive/realwm_50_4506faa_2026-11-30.tar.gz`](../../text-wm-archive/realwm_50_4506faa_2026-11-30.tar.gz). Its SHA-256 is `f70d35f237de9731a0d89db1e0e32ca1c254e71ebd3319d1ed9fccbb5a8a5b4a` ([checksum](../../text-wm-archive/realwm_50_4506faa_2026-11-30.tar.gz.sha256)). This is not an independent off-cluster backup; copy it to a separately managed location for long-term protection.
