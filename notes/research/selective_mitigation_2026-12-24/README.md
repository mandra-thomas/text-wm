# Selective mitigation campaign, 24 December 2026

Start with [SCIENTIFIC_ASSESSMENT.md](SCIENTIFIC_ASSESSMENT.md). These are exploratory historical-score analyses with independent implementation, source validation, controls and review. No new model inference, reserved outcomes, original study edits or manuscript edits occurred. This publication contains scientific code, metrics, cell-level predictions and reviews. Private task packets, operational logs and machine-specific records are excluded. See PUBLICATION.md for provenance and input availability.

| Deliverable | Location |
|---|---|
| Scientific verdict, seven-model comparisons, implications | SCIENTIFIC_ASSESSMENT.md |
| Reproduction and source/prompt/gate audit | REPRODUCTION.md; independent_outputs/source_audit.json |
| Independent source and tests, frozen before reference access | independent_replay.py; test_independent_replay.py; independent_outputs/SHA256SUMS |
| Original script comparison, all 105 rows and cell checks | compare_reference.py; reference_comparison.json; reference_output.csv; reference_sources/ |
| Falsification controls, refit uncertainty, transfers within LS | extensions.py; EXTENSION_PROTOCOL.md; extension_outputs/metrics.json; test_extensions.py |
| Numerical, polarity, verb, wording-placebo and planted checks | placebo.py; test_placebo.py; placebo_outputs/report.md and metrics.json |
| Per-history tradeoffs and post hoc verb-cluster sensitivity | supplement.py; supplement_outputs/metrics.json; REVIEW_RESPONSE.md |
| Existing-study overlap, resource estimates and missing work | AUDIT_TRANSFER.md |
| Frozen BG/CSA/EXP1b and carrier transfer | TRANSFER_PROTOCOL.md; transfer.py; report_transfer.py; transfer_outputs/ |
| FACT adapter and held asymmetric technical prototype | transfer_bridge.py; test_transfer.py |
| Design, implementation and scientific reviews | DESIGN_REVIEW.md; reviews/ |
| Environment and final file integrity | environment.json; SHA256SUMS_FINAL |

The 105-row independent replay includes uncalibrated, uncertain-history fitting and all-history fitting; five methods in every model. Extension outputs include 19 controls per model, five payoff thresholds, gross loss tradeoffs, paired bootstrap refits, magnitude/history transfer, purged object splits, cap checks, mean substitution and exact all-donor expectations. Seven model NPZ files under independent_outputs retain original features and all original-method predictions. Each extension-method NPZ retains aligned keys, truth, neutral and named predictions. Transfer and placebo NPZ files retain their own family keys. JSON metrics are authoritative over prose.

| Requested work | Completion and limitation |
|---|---|
| Independent reproduction before reference access | Complete; original SHA lock preserved and reference matches |
| Existing work and overlap audit | Complete against recorded published heads and archives; active pipelines left intact |
| Algebraic, model-free, calibrated and item-replacement controls | Complete; lookup is in-support only, public-rule parser uses known controlled generator |
| Numerical precision and polarity checks | Complete on stored scores; native higher-precision inference remains unavailable |
| Family uncertainty and grouping | 400 paired item refits per model; eight-verb holdout; object-boundary purge; 200 post hoc verb-cluster refits. Common templates remain shared |
| Probability, movement, legitimate update, regret and cost | Complete on supplied panels; no interactive policy evaluation |
| Generalization using existing predictions | Seven-model graded house; three-model competing sources; two-model action-free state; LS carriers and split transfers. Gates preserved |
| FACT integration | Existing belief panel analyzed; adapter and measured BG analogue complete. Native admitted FACT transitions absent |
| Structured evidence and action-dependent relevance | Existing active studies mapped; signed exact-transition tests complete. No released generated-record or admitted native signed-kernel panel |
| New inference infrastructure | CPU-tested asymmetric technical prototype with explicit workload/costs; CUDA path unvalidated. Development/confirmation disabled pending evidence and review |
| Independent confirmation | Not established; historical data, failed preservation/wording checks and stronger controls prevent a general-selectivity claim |

## Commands

Run from the original repository or another clone containing the pinned commits, using the package's Python dependencies. `campaign_dir` is this directory. Run source validation first; downstream scripts assume the verified input package. For a clean replay copy the package to a new output location, preserving the independent freeze rather than overwriting it.

```sh
campaign_dir=notes/research/selective_mitigation_2026-12-24
mkdir -p "$campaign_dir/source"
git archive a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7 notes/research/LS_analysis | tar -x -C "$campaign_dir/source"
.venv/bin/python "$campaign_dir/independent_replay.py" --source "$campaign_dir/source/notes/research/LS_analysis" --out "$campaign_dir/recomputed"
.venv/bin/python -m pytest -q "$campaign_dir/test_independent_replay.py" "$campaign_dir/test_extensions.py" "$campaign_dir/test_placebo.py" "$campaign_dir/test_transfer.py"
.venv/bin/python "$campaign_dir/compare_reference.py"
.venv/bin/python "$campaign_dir/extensions.py" --bootstrap 400
.venv/bin/python "$campaign_dir/placebo.py"
.venv/bin/python "$campaign_dir/transfer.py"
.venv/bin/python "$campaign_dir/report_transfer.py"
.venv/bin/python "$campaign_dir/supplement.py"
.venv/bin/python "$campaign_dir/transfer_bridge.py"
```

The BG raw panel is in the separate original private archive; use transfer.py's `--bg` option when relocating it. Its source digests and completion records are checked. CSA and EXP1b raw records come from pinned local Git objects. No internet fetch occurs. The supplied exploratory script is retained for provenance and compared only after the independent manifest was created. Other controls never import it.

`SHA256SUMS_FINAL` uses paths relative to this directory. The independent manifest is also relative to this directory, while method-specific manifests use their documented output roots. Final verification should retain the separate original manifest, whose digest is recorded in reference_comparison.json. Operational logs and process IDs are not included.
