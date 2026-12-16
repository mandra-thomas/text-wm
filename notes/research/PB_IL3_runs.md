# PB-IL3 run notes

Tag `research-PB-IL3-frozen-2026-12-16`, commit `1991c51`. Six shards, seeds 0–23. Analysis waits until all six
`DONE_shard*` markers exist. These files are the copy taken before the ICE login closed on 16 Dec; the score files
themselves are not in git. Checksums: `PB_IL3_main_SHA256SUMS` (2,715 files).

| Job | Shard | Result |
|---|---|---|
| 7783231 | 0 | completed; `DONE_shard0of6` |
| 7783233 | 2 | completed; `DONE_shard2of6` |
| 7783234 | 3 | completed; `DONE_shard3of6` |
| 7783235 | 4 | completed; `DONE_shard4of6` |
| 7783236 | 5 | completed; `DONE_shard5of6` |
| 7783232 | 1 | out of memory at 02:01 EST, 2 h 47 min; 138 `DONE` files; no shard marker |
| 7789589 | 1 resume | still running at 06:19 EST (log at 138/146 kept). Login closed before it finished, so runs written after the copy are not in these checksums |

The 7-hour limit, against the design's 8 hours, is the deviation already set by the outage deadline.
