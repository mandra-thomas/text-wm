# Independent pre-access review of CED-Craft

**24 December 2026. Cleared for an exploratory CPU run after freezing the reviewed package and arranging external custody of the releases.** I used source code and synthetic fixtures only. I did not access the empirical pack, model scores, qualification values, or exclusion list. The live projector must still verify those inputs, all roster checks and every historical cutoff before prediction.

## Scientific interpretation

The [protocol](protocol.md) asks two separate questions. Can we forecast the change in regret caused by changing the verifier's task line on a recorded menu? Can a learned combination of two scores select a lower-regret action than either score alone? The first question separates forecasts made before viewing the target score from estimates using both scores. In the latter case a switch can be reconstructed exactly. It is a check on the implementation. It cannot count as prospective forecasting success.

Regret is the cost of the selected action plus the change in optimal remaining cost for the original physical objective. A positive change between selections is worse. An unchanged selection always gives zero change. Two different feasible actions can have different costs. I checked that selection failures, switches, gross changes in feasibility and signed regret have separate definitions. The logged candidate menus used privileged information during construction. Both analyses describe local decisions on these menus and visits. They cannot establish whole-episode cost, natural exposure, preservation of informative goals or performance on untouched games.

## Information boundaries and revisions

The trusted projector validates the input digests, the full split against the exclusions, and score provenance. It filters item and score records by byte-level metadata before JSON decoding. In a separate probe I constructed 69 synthetic odd-hash game IDs with valid metadata and deliberately invalid JSON tails. All were skipped in the item stream and both models' score streams. Altering hidden inventory, chain and candidate annotations and query reference probabilities left the projected visible record, outcome and prompt digests unchanged. I checked source digests including the renderer and original policy reference. These tests supply no evidence about the actual archive contents.

Two gaps found in the initial review were fixed before clearance. An allowed game ID with a different game's state prefix now fails before decoding. A correctly rehashed but incomplete prediction payload now fails a phase-specific schema check before outcome access. The revised checks cover both models, required directed comparisons, fitted transforms, forecast lengths, optimizer diagnostics and a replay of corrected choices. Tests intercept the first attempted outcome read for six malformed payloads. Four additional malformed-input probes also failed closed under optimized Python.

The trusted projector can prepare all views in advance. The operator must independently preserve and release their digests in order. Each prediction process should receive only its fit panel, permitted evaluation view and required previous commitments. Record the omission predictions for both models before releasing the neutral view, then record the neutral predictions before releasing the current scores. Record all current outputs before providing outcomes to the evaluator. A checksum detects alterations relative to an authentic external pin. It cannot establish chronology or prevent an operator from granting premature file access.

## Independent numerical checks

Running `python -m pytest -q tests/test_ced_craft.py tests/test_ced_craft_locks.py` gave **10 passes**. I also ran a separate synthetic replay of the complete three-stage prediction chain and outcome join. These checks use deterministic synthetic scores for both model slots. The counts below describe software validation only.

- I reconstructed the stratified 18-game calibration and 42-game learner split and the strict failure cutoffs. Calibration games set probability maps and cutoffs. Learner games determine predictor scaling, donor distributions and correction weights. The full qualification cutoff reproduction in the projector is an integrity check.
- I independently calculated 484 menu-level donor summaries, including every evaluation contrast and a learner leave-one-game-out comparison for both models. At each rank I averaged matching candidates within each supported game and then averaged equally over supported games. Exact, verb-only and full-pool support counts agreed. Whole donor vectors used equal game weights and equal menu weights within game. Scalar rank probabilities, switches, crossings, strict reversals and ties agreed.
- Across 90 combinations of model, contrast and signed-cost method I recalculated game-balanced squared error, absolute error, signed bias and the differences against zero, learner mean and the structure baseline where applicable. I checked that the constrained contemporaneous prediction is zero whenever the chosen action is unchanged.
- I replayed 1,344 policy selections with strict thresholding and first-rank fallback. I reconstructed learned and ablated mixture weights from the saved transforms and recomputed mixed probabilities. Frozen application on misleading goals uses the displayed object's mention and the true-line operating point. The native misleading-line benchmark has its own cutoff. The fixed blend, disagreement gate, union, neutral, raw components and monotone calibrations stay separate. Selection regret, failures summed per game and tie-adjusted ranking on supported menus agreed.
- On an unequal-size synthetic game sample I compared all 4,000 pooled detector ranking draws to explicit repeated-game pair enumeration with ties, and independently reproduced the game-mean interval. Repeated menus remain grouped. Intervals condition on fitted models and are pointwise exploratory summaries. The classifier ranking and outcome costs answer different questions.

No model or method is selected by this review. If either component outperforms the correction on local regret, report the comparison intact even if ranking or error detection improves. An unavailable model, fit, class or contrast must retain its own disposition.

## Reviewed bytes

SHA-256 digests identify the reviewed versions.

```text
b5ac3a9a5db3d441bdd8976d1bd6553e74b1de19cc074c42757a1108cef33a3a  wf/research/ced_craft/__init__.py
7b95ccc88244fe8a3ed2f9b42a0131c2a7f8322b8255f0fcb4dcf7301e351c1b  wf/research/ced_craft/__main__.py
0a8cf19878e4701edad646a3ad104e77d5a40f94c161ab685503f1c9a2058bb8  wf/research/ced_craft/common.py
c86f8fcd9b9c3a2e7718d6b1f7c687a9c3072228632718cf2be27b0f7dd366d0  wf/research/ced_craft/correction.py
97bc15ffcfa9aef772a9e9befc415eb42ba7d2e57dbe7ede423d97478def20c5  wf/research/ced_craft/evaluate.py
a3e02334cf9ef6c18118a3a1fda6e6c168a9939acfd0f5625e207769d0e9e358  wf/research/ced_craft/forecast.py
c951f8b72f5a04b4a8bf4704eb47eddf2ed38b1650e83c56e3b5838784878d5a  wf/research/ced_craft/locks.py
7f5d6560979201789eb5deafba2dc62ceb2baa700654c6cedd6e00b04224d943  wf/research/ced_craft/planted.py
05c709ecef70bc35d6b7a9fb10ac7aafb150750ae52a18350d4faa15abe0510b  wf/research/ced_craft/predict.py
62fb4a83a61b3e1f762c1eec32a31bc0caac538bfa2f53d81f4955affe3e0721  wf/research/ced_craft/project.py
9ea72f2db384d4731ab1a5bd001fe7764a9a1f14f2c2b5784b68005b0e90c6d5  tests/test_ced_craft.py
0e12025e53827512ef07796abbc2d930883cf65cad144bdffb809f26f2070e23  tests/test_ced_craft_locks.py
541b66a91fc1426922ef919408aa384806fcb6800365f7767b6850ea091f8dbf  notes/research/ced_craft_2026-12-24/protocol.md
```
