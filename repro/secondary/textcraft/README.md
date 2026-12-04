# TextCraft rounds 1–3: per-item data and CPU recompute

This folder backs the TextCraft results of the report (Section 7 and Table 6): the round 1 goal contrast
(confirmed for Qwen3-8B; negative for Llama-3.1-8B on goal-completing crafts), round 2's five confirmatory contrasts
over five models, and round 3's goal-versus-parent penalty P across the newer models (Gemma-4-31B positive,
Qwen3.8-27B positive but fragile, Ministral-3-8B negative). It recomputes the committed metrics files
`notes/textcraft_metrics.json`, `notes/textcraft_r2_metrics.json` and `notes/textcraft_r3_metrics.json` from
per-item numbers, by rerunning the study's own analysis code, and compares every leaf of each file.

## Command and coverage

```
python repro/secondary/textcraft/recompute.py            # all three rounds (all verified; about 80 min)
python repro/secondary/textcraft/recompute.py r1         # named rounds only (round 1 alone: about 2-4 min)
```

Run from the top level of the extracted ZIP with the environment of `repro/requirements-rq2.txt` (Python 3.11, numpy,
scipy, PyYAML). CPU only, no network. The last line is `textcraft: N compared, M match (max relative difference x); S s`
and the script exits non-zero on any mismatch. Each round can also be run alone: `python repro/secondary/textcraft/r1.py`
(or `r2.py`, `r3.py`).

| Round | Committed file | Status | Measured result | Runtime measured (laptop CPU) |
|---|---|---|---|---|
| 1 | `notes/textcraft_metrics.json` | **covered** (default) | 3,359 compared, 3,359 match (3,285 exact, 74 within relative 1e-9; max relative difference 1.38e-12) | 110 s alone; 6–8 min with other jobs running |
| 2 | `notes/textcraft_r2_metrics.json` | **covered** (default) | 9,182 compared, 9,182 match (9,176 exact, 6 within relative 1e-9; max relative difference 2.84e-16) | 32 min wall (26.5 CPU-min) with another job running |
| 3 | `notes/textcraft_r3_metrics.json` | **covered** (default) | 15,935 compared, 15,935 match (15,910 exact, 25 within relative 1e-9; max relative difference 2.09e-15); 8 provenance keys not compared (below) | 48 min wall (2,887 s) with other jobs running; 41 min alone |

Expected last line of the default command: `textcraft: 28476 compared, 28476 match (max relative difference 1.38e-12); S s`
(with `r1` alone: `textcraft: 3359 compared, 3359 match (max relative difference 1.38e-12); S s`).
The time of rounds 2 and 3 is the code's own pure-Python resampling (20,000 bootstrap draws and 20,000 sign flips
per test, as frozen); it was not sped up, because that would replace the study's code. Run `r1` for a quick check.

## What is compared, and how

Every leaf of each committed metrics file is one compared quantity. Numbers must be equal exactly; a numeric leaf that
differs only in the last bits (relative difference at most 1e-9) is printed as `MATCH_TOL` and counted as a match.
Strings, booleans and nulls (every verdict and reading) must be identical. Bootstrap intervals and permutation p-values
are compared too: the original seeds, resample counts and resample order are reproduced.

- **Round 1** (`r1.py`): `wf.textcraft.analysis.run_textcraft_analysis` from this repository's `wf/`. For this analysis
  `main` is identical to the analysis commit 5a3702a (tag `textcraft-design-frozen-2026-11-20`): the TextCraft modules
  are the same blobs, and `wf/analysis/stats.py` only gained an `n_dropped` key the analysis does not read. The
  `MATCH_TOL` leaves are the least-squares fits of the history-fit sensitivity analysis (`numpy.linalg.lstsq`), whose
  last bits depend on the LAPACK build. Not compared: `/exploratory_variants`. The analysis run found no shard of the two
  exploratory prompt-variant runs (its metrics record "shards missing or from different splits: []" for both), so no
  variant number was computed and none is in the report; the variant scores are not included.
- **Round 2** (`r2.py`): `wf.textcraft.r2_analysis.analyse` from the snapshot `repro/snapshots/textcraft-r2-4ccf84b.tar.gz`
  (tag `textcraft-r2-design-frozen-2026-11-23`, commit 4ccf84b; not on `main`), extracted to a temporary folder. All
  50 family tests, verdicts, interpretations and descriptive readouts are compared; nothing is skipped. The six
  `MATCH_TOL` leaves are equivalence powers computed with `math.erf`, which differ in the last bit between the
  cluster's and the laptop's maths library.
- **Round 3** (`r3.py`): `wf.textcraft.r3_analysis.analyse` and the environment check (`envcheck_block`,
  `golden_tokens_check`, `environment_status`, `b3_source`) from the snapshot `textcraft-r3-f0ac203` (tag
  `textcraft-r3-deviation-g2a-2026-11-26`). Not compared: eight keys that only echo cluster gate records or report
  provenance (job commits, GPUs, git tags): `/gemma_slot`, `/declared_not_run`, `/model_states`,
  `/provenance_problems`, `/round2_analysis_read/status_line`, `/freeze_commit`, `/deviation_t1`, `/deviation_g2`. The
  gate inputs the run read on the cluster are constants in `r3.py` (`GATE_INPUTS`). The `MATCH_TOL` leaves are sums
  and standard deviations the code takes in the iteration order of a Python set, which depends on the string-hash seed.

The data hold no text: no prompts, histories, recipe lines, item names or replies (the TextCraft recipe database is
Minecraft game data and is not included). Where the analysis reads text, the value the study's own function derives
from it was computed at extraction and stored as a label; each script replaces those helpers by lookups (listed in
its docstring) and otherwise runs the study's code unchanged. Records carry their item hash, and the analyses' own
stale-score checks still compare every score's hash with it.

## Data (`data/`)

| File | Contents |
|---|---|
| `r1_items.jsonl.gz` | round 1: 3,200 items: ids, pair and couple ids, population, role, failure class, length bin, history fit, flags, numeric fit measures, item hash |
| `r1_scores.jsonl.gz` | round 1: 51,200 scores (Qwen3-8B, Llama-3.1-8B-Instruct; run `textcraft_score`): item id, arm, log-odds L and first-token L, item hash |
| `r2_records.jsonl.gz` | round 2: records with labels as above plus kind, arms, parent rule, derived text labels and heuristic predictions |
| `r2_scores.csv.gz` | round 2: 128,715 scores of the five models (runs `textcraft_r2_score_<model>`): log-odds L on every arm; candidate log-probs on `yn_neutral` and first-token log-probs on `neutral`, the only arms where the analysis reads them |
| `r3_*` | round 3 (see `extract_r3.py` and `r3.py`) |
| `SOURCES.json` | every source run folder, its `git_sha` and the SHA-256 of every file read (`SOURCES_r12.json`, `SOURCES_r3.json` are the per-script parts) |

Models included: round 1 Qwen3-8B and Llama-3.1-8B-Instruct; round 2 Qwen3-8B, Llama-3.1-8B-Instruct, gemma-2-9b-it,
Mistral-7B-Instruct-v0.3, Llama-3.2-3B-Instruct; round 3 Gemma-4-12B-it, Ministral-3-8B, Qwen3.5-9B, Qwen3.8-27B,
Gemma-4-31B-it, Olmo-3-7B-Instruct, Gemma-4-E4B-it (exploratory), and the round-2 models Qwen3-8B, Mistral-7B and
gemma-2-9b-it in the environment check. No model is excluded; no Word2World checkpoint is part of these studies.

`extract_r12.py` and `extract_r3.py` built `data/` from the run archive (run by the authors, kept for transparency).
