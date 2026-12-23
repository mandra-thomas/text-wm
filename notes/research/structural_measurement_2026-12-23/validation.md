# Validation and reproduction

The methods were independently reviewed before computing the new contrasts. The evidence plan then explicitly added unsigned item-interaction summaries to expose cancellation. The stored-data analyses remain exploratory because the source results were already known. No gate, margin or source split was changed after viewing these contrasts.

## Source and arithmetic checks

Evidence analysis verified all 15 score/gate/reference files against the pinned source manifest, regenerated 672 item and prompt hashes across seven models, and reproduced 21 historical means. The largest arithmetic discrepancy was approximately 1.78 times ten to the minus fifteen nats. Eleven planted tests cover score orientation, identities, observation responses, blocks, clusters, intervals and failure cases. The source revision is recorded in `evidence_inputs.json`.

Ranking analysis retains only 81 authorized games before decoding numerical score payloads. It verifies the pack, exclusion metadata, qualification gates, score metadata, prompts, unique keys and score grid. All 16 historical harm/rescue counts match. Nine planted tests cover compensating reversals, ties, cutoff scans, fallback, regret, excluded-row filtering and clustered resampling. A full rebuild and replay from the indexed per-menu aggregates reproduced the output byte for byte. The manifest and aggregates in `ranking_inputs.json` contain no prompt text or original game identifiers. Their integer indices remain linkable to the public pack. Public replay checks transcribed historical counts; independent review separately checked the original reference file and its digest.

The rule pilot checks 192 transitions in 48 generated worlds against independent ingredient-count arithmetic and eight planted scenarios. Independent review reproduced its output and verified the contrast algebra on 625 additional vectors. Optimized Python is rejected because it disables the pilot's assertions. This pilot has no model calls and does not validate model competence or prompt elicitation.

## Independent verification

A separate evidence reviewer independently matched all 42 primary estimates, 147 intervals, 21 historical means, and all gate and polarity decisions; the metrics and report reproduced byte for byte. A separate ranking reviewer independently recalculated 4,416 menu comparisons, 136 estimates, all 16 historical counts and 31 manifest digests. The ranking review shared the audited authorization loader, then used independent downstream calculations. Neither review found a blocking issue. Reporting fixes clarify interval coverage, question asymmetry, neutral references, index linkability and the public replay's provenance check; they do not change estimates. A separate synthesis review checked every table, robustness label, regret change and stated Gemma subgroup result.

## Reproduce the analyses

Use a full clone containing the pinned source commits, with Python, NumPy, SciPy and pytest installed. Run the following from this artifact directory. Versions used are recorded in the input manifests. Fetch the `research/bayes-graded` and `research/paperA-downstream` branches if the pinned objects are absent.

```sh
python -B -m unittest test_evidence
python -B evidence.py
python -B -m pytest -q -p no:cacheprovider test_ranking.py
python -B ranking.py --output /tmp/structural-ranking-replay
python -B rule_pilot.py --repo ../../../.. --out /tmp/structural-rule-pilot.json
```

The evidence script reads source scores directly from pinned Git objects and rewrites its three generated artifacts beside the script. The ranking command replays the published indexed per-menu aggregates; it does not require access to archived raw scores. Compare its metrics and report with the committed versions. A fresh source rebuild additionally requires the original DSPA archive and the previously fixed exclusion metadata:

```sh
python -B ranking.py --repo /path/to/clone \
  --dspa /path/to/DSPA \
  --excluded /path/to/exclusion-metadata.txt \
  --output /tmp/structural-ranking-rebuild
```

Checksums and exclusion membership are mandatory; an arbitrary substitute file is rejected. The metadata filter validates eligibility before decoding retained numerical scores. Do not expand the retained split or infer excluded results by subtraction. `SHA256SUMS` covers the final public artifacts, including the synthesis in the parent directory.

## Interpretation limits retained

The evidence family has 42 slots and the ranking family 16. Bands are approximate, with declared dependence assumptions and sparse-support suppression. Supporting summaries are descriptive or pointwise; they are not additional confirmatory claims. No model is pooled with another. All task references are named, and both tasks are separately compared with neutral. Storage precision is not a bound on numerical forward error. The reports make no equivalence, latent-mechanism, calibrated-probability or closed-loop-effect claim from these new contrasts.
