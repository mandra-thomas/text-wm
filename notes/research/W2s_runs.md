# W2s run record (post hoc study)

Design: [W2s_shortcut_design.md](W2s_shortcut_design.md). Branch `research/W2-format-acq`. ICE tree `research/W2s/`.

## Before the freeze (no model score exists)

Development CPU checks 7702349 and 7702471 (the second after the review fixes) passed for seeds 7 to 15:
- the matched removals (about 6,200 items per seed in each version);
- the cue broken for takes in the broken version (0.849 to 0.857 success whether listed before or not);
- the original rates kept in the sham (0.93 and 0.004);
- token totals within 0.05%;
- one 169-to-171-step plan per seed.

## Freeze and submission (2026-12-12)

- Tag `research-W2s-design-frozen-2026-12-12` at 2d12fbe; ICE checkout `research/W2s/code`, clean, at the tag.
- CPU check at the tag: job 7702483, 1 min 41 s. W2s and W2 tests (18) and every data invariant passed;
  `gates/data_gate.json` is true (`data/check.json` SHA-256 `3f893e93...`).
- Ledger: 4.75 GPU-h reserved (W2 and W2s together: 11.12 of 11.37).

| Job | What it does | Time limit | After |
|---|---|---|---|
| 7702518 W2s-runs | smoke (3 steps of each version) and its gate, then 26 runs (absent arm seeds 7–15 in both versions, then natural arm seeds 7–10) | 4:45 | – |
| 7702519 W2s-analysis | `analysis/W2s_metrics.json`, `W2s_report.md`, `SHA256SUMS` (CPU) | 0:45 | 7702518, `afterany` |

## Deviation W2s-D1 (2026-12-12, analysis only, before any score was read)

- Tag `research-W2s-deviation-2026-12-12` at b51334f; a separate ICE checkout, `research/W2s/code_d1`, is clean at that
  tag. The training job's checkout `research/W2s/code` was not touched; it is clean at the frozen tag.
- The frozen analysis job 7702519 was cancelled before it started.
- The replacement analysis job is **7702573**: CPU, `afterany:7702518`, run from `code_d1` via
  `W2S_CODE=.../code_d1`. It is the only W2s analysis.
- GPU job 7702518 is unchanged and still running.
