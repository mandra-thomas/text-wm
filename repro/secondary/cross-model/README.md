# Model families, waves A and B: per-item scores and CPU recompute

Backs the cross-model results: report Figure 4, lower half (item share toward Yes, `primary_metrics.item_share_toward_yes`,
and the standardized two-candidate effect, `standardised_effect.two_candidate`, for Ministral-3-8B, Qwen3.5-9B in chat
and plain format, Qwen3.5-9B-Base, Gemma-4-E4B, Gemma-4-31B and Qwen3.8-27B, and the serve2 rescorings of Qwen3-8B,
Llama-3.1-8B, Mistral-7B, Gemma-2-9B and Qwen3-32B), the wave B primary family of 16 Holm-corrected tests and
predictions B1 to B3 (`notes/families_waveb_results.md`), and wave A (Gemma-2-9B, Mistral-7B, Llama-3.2-1B/3B
against Qwen3-8B and Llama-3.1-8B; `notes/families_results.md`, `notes/cross_model_summary.md`). Figure 4's
Qwen3-4B/14B points come from the size series and are not covered here.

## Command

From the top level of the extracted ZIP:

    python repro/secondary/cross-model/recompute.py

It prints one line per compared quantity (`MATCH ...` or `MISMATCH ...: committed x / recomputed y`), a summary per
metrics file, and finally

    cross-model wave B, snapshot families-waveb-0ef4672: 6432 compared, 6432 match (6364 exactly; max relative difference 6.3e-16)
    cross-model wave A, main wf/: 2763 compared, 2763 match (2763 exactly; max relative difference 0.0e+00)
    cross-model: 9195 compared, 9195 match (max relative difference 6.3e-16; <seconds> s)

and exits 1 on any mismatch. CPU only, no network; uses numpy and the
repository's own code. **Runtime: 10 to 13.5 minutes** on a 16-core Apple laptop shared with other jobs (593 s and
809 s in two runs; about 6,300 CPU-seconds spread over up to 16 processes, so expect longer on fewer cores; the
original wave B analysis took 36 minutes in one process on the cluster). Nearly all of it is the
game-clustered bootstraps and permutations of wave B, which are recomputed in full (2,000 resamples each).

## What it reruns

| Committed file | Code run | What is reproduced |
|---|---|---|
| `notes/families_waveb_metrics_2026-11-26.json` | snapshot `repro/snapshots/families-waveb-0ef4672.tar.gz` (analysis tag `families-waveb-deviation-attn-float32-2026-11-25`, commit 0ef4672) | the numeric steps of `wf.families.run_families_analysis` (wave B) |
| `notes/families_metrics.json` | this repository's `wf/` (`wf/families.py` is unchanged since the wave A analysis commit ca76bb9) | the same function, wave A |

Each wave runs in its own subprocess, so snapshot and main code never share a process. The worker calls the
study's own functions (`family_block`, `reference_scores`, `same_population`, `compare_models`, `primary_family`,
`environment_sensitivity`, `apply_environment_gate`, `environment_dependent_pairs`, `placement_block`,
`one_fifth_rule`, `b3_fallback`, `waveb_predictions`, `prediction_check`) in the order `run_families_analysis` calls
them; only file reading is replaced (`complete_shards` and `read_jsonl` serve `data/`, and `sizes.size_jobs`, which
needs the prompt text, returns the stored list of scored arms per item). The independent blocks run in parallel
processes; each bootstrap and permutation seeds its own generator, so this gives the same numbers as one process.
Bootstrap intervals and permutation p-values use the original seed (20260924), 2,000 resamples, 1,000 permutations
and the original record order.

**Comparison rule.** Numbers match when equal, both NaN, or within a relative 1e-9. All wave A quantities and 6,364
of wave B's 6,432 match exactly; the other 68 differ by at most 6.3e-16 (relative). They are standard deviations
(`sd_L`, `sd_p`, `sd_L_first`, the standardized effect's denominator and the quantities built on it) and Δp
intervals: `statistics.stdev` and `math.exp` can differ in the last bit between Python versions and C libraries
(the wave B analysis ran on the cluster's newer stack; `first_mass` and `p_success`, rebuilt here with `math.exp`,
differ from the recorded values in the last bit on a few dozen records per run, counted in `data/SOURCES.json`).
Strings, booleans and nulls must be equal.

**Not compared** (they read files that are not per-item scores): `provenance`, every `tokenization_gate`, wave B's
`environment_check` record and the `serve2_rescoring` gate block (token-comparison dumps, GPU records, weight
hashes). The gate's verdict (`serve2_rescoring.pass`, true) is taken from the committed file, as the analysis used
it. The first-token pairs (`first_token_coverage.*.first_tokens`) are compared through a salted hash of each
pair, since `data/` stores no token text.

## Data (no text)

- `data/items.csv.gz`: the 4,666 primary failing actions and 292 determined successes in the analysis's order
  (`rq1x.rq1x_sets`), as opaque item id, game (`valid_unseen/k`), role, history length, derived flags
  (`contents_or_open`, `context_determined`, `history_goal_agnostic`, `failure`) and the arms scored.
- `data/scores/<run>.csv.gz`, one per scoring run, records in file order: shard index, model id, item id,
  condition, L, the two first-token log-probs and a 12-hex salted hash of the first-token pair. L is empty for
  the yes/no format, where it equals the first-token difference exactly. L_first and c_hat are rebuilt exactly
  (checked bit for bit against every record); first_mass and p_success are rebuilt with `math.exp` (see above).
  Floats that are exactly float32 values are written as shortest float32 text with an `f` suffix; every value was
  checked to round-trip exactly.
- `data/analysis_config_{A,B}.json`: the analyses' own `config.json` (run names and model ids).
- `data/SOURCES.json`: for every data file, the source run folders, their `git_sha` and the SHA-256 of each file
  read. Every `scoring.jsonl` read matches the SHA-256 the analysis itself recorded in its provenance block.
- `extract.py` builds `data/` from the run folders (authors only).

## Models and runs

Included (licences checked): Ministral-3-8B, Qwen3.5-9B (chat and plain), Qwen3.5-9B-Base, Gemma-4-E4B (and its
first-turn placement check), Qwen3.8-27B (and its preserve_thinking=False check), Gemma-4-31B; serve2 rescorings of
Qwen3-8B, Llama-3.1-8B, Mistral-7B-v0.3, Gemma-2-9B, Qwen3-32B; the original-environment scores of the same five
(`family_score_gemma2-9b-it`, `family_score_mistral-7b-v0.3`, `rq1_score`/`rq1v_score`/`rq1x_score` for
Llama-3.1-8B, `size_score_qwen3-8b`, `size_score_qwen3-32b`); wave A's Llama-3.2-1B/3B and the Mistral placement
check. The Word2World checkpoints scored in `rq1_score` are dropped; no families quantity uses them, so nothing
committed is lost. Scoring commits (`git_sha` of every shard): de8312f (wave B scoring and
rescorings; design snapshot `families-waveb-de8312f`), 0ef4672 (both Gemma 4 runs and the Gemma 4 placement check,
under deviation D-B1), 65eb591 (wave A scoring), 9e3afd9 (Mistral placement check), and the earlier reference runs
de40795 (`rq1_score`), 2155b8d (`rq1v_score`), 39722d6 (`rq1x_score`), 8bfd84c (`size_score_qwen3-8b/32b`).
None is at d01e8cd. Only the analysis code is run here, not the scoring code.

Size: `data/` is 10.1 MB (24 score files, 0.02 to 0.56 MB each, about 600,000 records). Most of it is L at full
float64 precision for the two-candidate format, which cannot be shortened without rounding.
