# prereg-secondary: audit analyses, RQ3 injected-error study, RQ1 written-prediction lean

    python repro/secondary/prereg-secondary/recompute.py            # one line per compared value
    python repro/secondary/prereg-secondary/recompute.py --quiet    # mismatches and summaries only

Run from the top of the extracted ZIP, in the environment of `repro/requirements-rq2.txt` (Python 3.11, numpy, scipy,
PyYAML); CPU only, no network. Expected last line:

    prereg-secondary: N compared, N match (max relative difference 0.0e+00)

with N = 1421 (audit 655, RQ1 final parser 127, RQ1 first parser 127, RQ3 512). Runtime on a laptop CPU (Intel, macOS; not
Apple silicon): about 2 minutes alone. Exits 1 on any
mismatch. Floats must be equal; up to a relative 1e-9 would be printed as MATCH with the difference (none occurs).

## What it backs

1. `notes/audit_metrics.json`, the 2026-11-20 audit analyses (run `audit_analysis`, commit 28b4d30). Report Table 2
   (full starting layout removes about two thirds of the goal effect, 66% Qwen / 71% Llama; the "the task does not
   change what happens" instruction 9% / none; the object-free description keeps 61% / 92%), the thinking-mode
   ratio, Section 5's 788 items where the receptacle was already seen without the object (4.49 and 2.81 nats), the
   size yes-shares, the exclusion flow, items per game, the twin-plan count, the RQ2 first-token report and the
   top-candidate tie counts.
2. `notes/rq1_v2_metrics.json` (final parser, run `rq1_analysis_v2`, commit 28b4d30) and `notes/rq1_metrics.json`
   (first analysis, run `rq1_analysis`, commit de40795, parser version 8639849027611cd2; identical for every score,
   superseded for numbers from written predictions, see `notes/rq1_results.md`): the written-prediction lean A
   (appendix: history-only and full-state A per model, example sets 1-3, history vs full state +0.10 Llama / -0.09
   Qwen, Llama minus Qwen +0.57) and the item counts. `per_model.<model>.rq2_secondary` (scores only, including
   `extra_mention`) is recomputed by the `alfworld-readouts` group and not repeated here.
3. `notes/rq3_metrics.json`, the injected-error study (run `rq3` and `rq3_analysis`, commit ddeabc2): the
   interaction I = +0.94 steps [-0.20, 2.14] (H3 not supported) and every other block of that file.

## Code it runs

This repository's own analysis code on main; nothing is reimplemented.
- Audit: the body of `wf.audit.run_audit_analysis` without file I/O (`exclusion_flow`, `items_per_game`,
  `twin_plan_wins_report`, `seen_without_split`, `headline_ratios`, `size_yes_shares`, `first_token_report`,
  `top_candidate_ties`). `wf/audit.py` and the modules it uses are unchanged in effect since 28b4d30.
- RQ1: the body of `wf.rq1.run_rq1_analysis` (`_rq1_block`, `asymmetry_A`, `a_difference`) for the two few-shot
  models, without `_secondary`. Its `items.missing_predictions` / `missing_scores` are counted here over the two
  few-shot models only (the run counted all four configured models); both are 0 either way. The written predictions' classes were computed by `extract.py` with `parse_prediction` at
  each analysis's own commit (28b4d30 and de40795, each in its own subprocess from `git archive`) and stored as
  labels; 112 of 54,672 differ between the two parsers. `parser_version` for the v2 file is recomputed from main's
  parser (it matches the final 3c25d40cc71529e2); for the old file it is the de40795 parser's version, recorded by
  `extract.py` in `data/SOURCES.json`.
- RQ3: the design check of `wf.rq3.run_rq3_analysis` and `wf.analysis.rq3_stats.rq3_summary(episodes, step_cap=30,
  seed=C.RNG_SEED)`; `rq3_stats.py` is unchanged since ddeabc2. Main's `cluster_bootstrap` has since gained an
  `n_dropped` key (resamples with an undefined statistic, commit 8bb87cf); it is absent from the committed RQ3
  file, is 0 everywhere, and is left out of the comparison (the script prints how many and their values).

## Data (`data/`, numbers and opaque ids only; sources and SHA-256 in `data/SOURCES.json`)

Items (`rq12_transitions_s0..s2`) and the RQ2 scores (`rq2_score`) are not copied: they ship in
`repro/rq2-headline-inputs.tar.gz` and are read from there.

| file | contents |
|---|---|
| `rq1_score.jsonl.gz` | `rq1_score`, Qwen3-8B and Llama-3.1-8B few-shot, every condition (including full-state and ignore-the-goal arms): L only (the audit's ratios and ties; RQ1's missing-score count) |
| `rq1_prediction_labels.jsonl.gz` | class of each written prediction under the 28b4d30 and the de40795 parser (labels only, no text) |
| `rq1x_score.jsonl.gz`, `rq1x_checks.jsonl.gz` | object-free description scores (L); the object-naming check as (model, 12-hex salted hash of the object type, correct) |
| `rq1v_score.jsonl.gz` | yes/no arms (L) used by the tie count |
| `thinking_probe.jsonl.gz` | L after reasoning, aligned and swapped (no reasoning text) |
| `size_scores.jsonl.gz` | Qwen3 0.6B to 32B yes/no arms: L and p_success |
| `rq3_episodes.jsonl.gz` | 2,144 RQ3 episodes: design labels, success, steps, error accounting; per step the two format-error flags and the executed action as an integer code (order of first appearance within the game), which keeps only the step-for-step equality the determinism check tests |

## Coverage

Not compared:
- `per_model.<model>.rq2_secondary` in both RQ1 files (alfworld-readouts group).
- `provenance` blocks (paths, hosts, times of the original runs).
- Audit `first_token.by_source` for `rq1_score`, `rq1v_score`, `rq1x_score` and the six `size_score_*` runs: these
  need first-token strings and masses for every condition, not shipped (size). The `rq2_score` part is compared.
- `per_model.w2w-qwen2.5-7b` and `per_model.w2w-llama3.1-8b` in both RQ1 files (Word2World checkpoints
  `X1AOX1A/WorldModel-*`, licence "other": their 18,664 score rows and their written predictions are not
  shipped). Those blocks are the as-trained full-state lean (`rq1_full_state_as_trained`) and the full-state goal
  effect (`delta_L_full_state`) of the two checkpoints. The audit's `first_token.by_source.rq1_score` also holds
  Word2World entries (not compared, above). No number for the two few-shot models depends on Word2World records.
