# late-controls: per-item data and CPU recompute for three late control studies

This folder recomputes, from per-item numbers, the committed metrics of three studies that the report otherwise
quotes from aggregate files:

1. **Post-training pilot** (report Section 7; `notes/posttraining_results.md`): `notes/posttraining_metrics.json`
   (Qwen3-8B-Base against Qwen3-8B, the Llama-3.1-8B / Tülu 3 / Meta Instruct checkpoints in plain text, in their
   own templates and in the Word2World message format, gates, floors, Holm readings) and
   `notes/posttraining_gate_llama_base_plain7.json` (the seven-example base gate, deviation D-PT3).
   The Qwen3.5-9B base/released pair quoted in the report is **not** in these files: it comes from the families
   wave-B runs and is not covered here.
2. **Controlled Bayesian environment** (report Section 6; `notes/bayesenv_results.md`):
   `notes/bayesenv_metrics.json` for Qwen3-8B and Llama-3.1-8B (gates, every estimand and reading, specificity,
   ALFWorld-surface estimands, the cross-GPU subset).
3. **Natural ALFWorld bridge** (`notes/bridge_results.md`): `notes/bridge_metrics.json` (comprehension gates,
   removal estimands, permutation p-values, Holm, categories, the Qwen format link, the cross-GPU rescore).

## Command

From the extracted ZIP's top level, with `repro/requirements-rq2.txt` installed:

    python repro/secondary/late-controls/recompute.py            # all three
    python repro/secondary/late-controls/recompute.py posttrain  # or bayesenv, bridge

It prints one line per compared quantity (`MATCH`, `MISMATCH` with both values, or `NOT-COMPARED` with both values;
see below), one line per metrics file, and ends with the summary line, expected:

    late-controls: 35509 compared, 35509 match (max relative difference 1.02e-12) [...]

and exits 0 (non-zero on any mismatch). Runtime on a laptop CPU (Apple M-series, numpy 2.2.6): about 4 minutes
(measured 242 s: post-training about 20 s, Bayesian environment about 2-3 minutes, bridge about 30 s).

## Which code runs

Each study's own analysis code from this repository's `wf/` (main); every analysis file is byte-identical to the
commit that produced the committed metrics:

- Post-training: `wf.posttrain_analysis.analyse` and `arm_gates` (analysis commit 26d5ac1, tag
  `posttraining-deviation-dpt2-2026-11-26`). The per-cell values in `data/` are that module's own `readout()` and
  `mass()` outputs (first-token decision, full two-candidate score, yes/no, and the neutral-task masses), computed by
  `extract.py` from the run records after the analysis's own lexsem merge (`load_arm`); `recompute.py` substitutes
  `readout`/`mass` with functions that read them back (the continuation is `full - first`, as in the original).
  Object names used for the described-goal recognition are salted hashes.
- Bayesian environment: `wf.bayesenv.analysis.analyse` (commit 0cb04d4, tags `bayesenv-design-frozen-2026-11-25` /
  `bayesenv-deviation-be1-2026-11-26`), fed the scoring records rebuilt from `data/` and the numeric part of the
  smoke checks (sample counts and the description check; the sampled texts are dropped).
- Bridge: `wf.bridge_analysis` (`Boot`, `load_values`, `comprehension`, `model_block`, `apply_holm`, `reading`,
  `rescore_comparison`; tag `bridge-design-frozen-2026-11-25`, 298f282). `_bridge.py` repeats the few glue lines of
  `run_bridge_analysis` without its run-folder, git and provenance checks. `names_object` (a regular expression on the
  history text) is replaced by the stored boolean it produced; the A1' index is read from
  `notes/a1prime_items.jsonl` as in the original.

## Comparison rule

Floats are compared with a relative tolerance of 1e-9; strings, booleans and integers exactly. In the post-training
file every point estimate (`estimate`) is bit-identical (checked with exact comparison while building this). The
largest relative difference in each file is printed: about 1e-12 (post-training), 5e-13 (Bayesian environment),
4e-15 (bridge). These come from floating-point summation order (BLAS matrix products in the bootstraps), not from
the data.

**Post-training, NOT-COMPARED (3,212 values).** In that study the bootstrap is a matrix product
(`counts @ per`). For a statistic whose resampled values are undefined (0/0 ratios, e.g. rank shares) or are exactly
zero in exact arithmetic (e.g. differences of rank gains), the machine's summation order decides whether a draw is
+tiny, -tiny or 0, and therefore its p-value (which counts draws on each side of zero), its count of undefined draws
and sometimes a quantile. Such results are marked tie-sensitive from the recomputed draws alone (any non-finite draw,
or any draw within 1e-12 of zero relative to the largest), before any comparison, and their `ci`, `ci90`,
`p_two_sided` and `n_draws_undefined` are printed as NOT-COMPARED with both values. Their estimates are compared.
Of the 3,212, 2,143 happen to be identical here and 1,069 differ; the p-values differ by at most 0.001 (10 of 10,000
draws). Every Holm-adjusted p-value, every reading and every gate in the file still matches.

## Not covered

- **Word2World** (`X1AOX1A/WorldModel-Alfworld-Llama3.1-8B`, licence "other"): its outputs are not included. The
  committed entries `arms/w2w-llama_w2w`, `bridge/w2w-llama_w2w` and `reuse/w2w-llama_w2w` of
  `posttraining_metrics.json` (516 values, including the report's Word2World bridge numbers: first-token
  standardized effect -0.19, full -0.17, AUC 0.99) cannot be recomputed and are skipped. Nothing else depends on that
  arm (it is in no comparison and does not fix the shared bootstrap's items).
- Run records that are not computed: `analysis_commit` and `environment_problems` (post-training), `environment`,
  `cross_gpu_environment`, `provenance` (Bayesian environment), `provenance` (bridge).
- The run-level checks of the original drivers (clean checkout, commits, GPU types, prompt and item hashes, lexsem
  bit-identity) are not rerun; `extract.py` ran the post-training loader's lexsem check and the bridge's item-hash
  check while building `data/`.
- `notes/posttraining_provenance_lexsem.json` (the bit-identity comparison of 40,768 cells with lexsem) is not
  recomputed: it needs the raw cells of both studies.
- The Qwen3.5-9B base/released numbers in report Section 7 (families wave B) are not in this group.

## Data (`data/`, about 8.1 MB)

| File | Content |
|---|---|
| `posttrain_cells.csv.gz` | arm, item id, condition, first-token decision, full score, yes/no, neutral masses (34 arms + the D-PT3 arm, neutral task only) |
| `posttrain_items.csv.gz` | item id, item set, stratum, game, few-shot-object flag, hashed goal object |
| `posttrain_recognition.csv.gz` | arm, hashed object, recognised flag |
| `posttrain_arms.json` | arm order, lexsem-reuse status, run commit |
| `bayesenv_scores.csv.gz` | model, run (main / cross-GPU), space, generator, history, item index, prompt key, log p of each candidate, their logits |
| `bayesenv_inputs.json` | analysis config, designs, numeric smoke checks |
| `bridge_scores.csv.gz` | model, run (score / rescore), format, task, arm, readout, item id, L, first-token L, masses |
| `bridge_items.csv.gz` | item id, game, history length, failure reason label, history-names-object flag, subset position |
| `bridge_config.json` | run names |
| `SOURCES.json` | source run folders, their `git_sha`, and the SHA-256 of every file read |

`extract.py` (run by the authors) rebuilds `data/` byte for byte from the run folders.
