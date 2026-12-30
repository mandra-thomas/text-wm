# Current readiness by setting and endpoint

These results use [public snapshot 94a7cefc8443](https://github.com/mandra-thomas/text-wm/tree/94a7cefc8443188cf62923f7b1cedb6b7064eaef/notes/research/frontier_api_2026-12-25). The [historical readiness table](../measurement_audit/READINESS.md) describes its earlier release. The [full grid](readiness.csv) separates practice qualification from funding, measured coverage and completed analyses. The [job table](jobs.csv) prices each shared job once.

## House and environment results

Each cell shows the status of the generated answer and the number of families, games or lock renderings with a strict valid answer on every row out of the first panel’s design total. An empty count means this channel has no assigned main job. Discrimination and policy estimates use all scheduled items with bounds for unresolved answers. The complete-cluster count is a diagnostic only. The grid reports all-row completion separately from valid behavior and exact scores. Blank matching counts indicate unavailable evidence. The lock grid is descriptive. The grid also reports the intersection of strict clusters across qualified efforts on the same panel.

| Model | Effort | House prediction | House choice | Retrieval | Workshop | Source | Lock grid |
|---|---|---|---|---|---|---|---|
| deepseek-flash | high | not assessable (recorded prerequisite failure) | not assessable (recorded prerequisite failure) | released 16/16 | released 16/16 | released 0/16 | released 8/12 |
| deepseek-flash | none | not assessable (recorded prerequisite failure) | not assessable (recorded prerequisite failure) | released 16/16 | released 16/16 | not assessable (recorded prerequisite failure) 4/16 | not assessable (recorded prerequisite failure) |
| deepseek-v4-pro | high | not assessable (recorded prerequisite failure) | not assessable (recorded prerequisite failure) | released 11/16 | released 16/16 | released 0/16 | released 0/12 |
| deepseek-v4-pro | none | released 5/8 | not assessable (recorded prerequisite failure) | released 16/16 | released 16/16 | released 15/16 | released 12/12 |
| gpt-6-luna | high | not assessable (recorded prerequisite failure) | not assessable (recorded prerequisite failure) | released 16/16 | qualified only | qualified only | qualified only |
| gpt-6-luna | none | not assessable (recorded prerequisite failure) | not assessable (recorded prerequisite failure) | released 16/16 | qualified only | qualified only | qualified only |
| gpt-6.1-terra | high | not assessable (recorded prerequisite failure) | released 2/8 | qualified only | qualified only | qualified only | qualified only |
| gpt-6.1-terra | none | not assessable (recorded prerequisite failure) | released 8/8 | qualified only | qualified only | qualified only | qualified only |
| gpt-6.2-sol | high | not assessable (recorded prerequisite failure) | released 8/8 | qualified only | qualified only | qualified only | qualified only |
| gpt-6.2-sol | low | not assessable (recorded prerequisite failure) | released 8/8 | qualified only | qualified only | qualified only | qualified only |
| gpt-6.3-astra | high | released 2/8 | qualified only | qualified only | qualified only | qualified only | qualified only |
| gpt-6.3-astra | low | released 7/8 | qualified only | qualified only | qualified only | qualified only | qualified only |

A practice pass is channel-specific. A generated prediction does not qualify a decision or a score. An exact score requires both first-position candidates. Censored scores retain the registered bounds. A panel may be funded for a different channel. A recorded prerequisite failure and an absent qualification record are separate states. The gate can reflect an upstream requirement. A practice count can be the scheduled size; consult attempted and completed counts in the job record for actual acquisition. One practice gate may govern several endpoints, so table rows cannot be counted as independent failures. See the [practice-gate audit](../practice_gate_forensics/README.md) for checks against individual responses. A released comparison can still be imprecise or have a failing scientific control. For full effects and controls see the [core analyses](../estimates.json) and [extensions](../extensions/RESULTS.md).

The original retrieval question leaves the object referent ambiguous. Flash with reasoning disabled rejected five feasible pickups under the alternative task and none under exploration. Specifying the action’s object and explicitly setting the task aside removed those five rejections on the same 16 games. The revision changes two features at once. This cannot isolate a reasoning benefit for physical prediction. The separate observation menu tests constrained selection. The ambiguous repair expansion has 226 pairs nested in 80 games. Its review status is separate from the original retrieval study. See the [wording verification](../diagnostic_verification/README.md).

## First-position checks

Flash originally aligned 95 of 96 pilot requests. Pro aligned two of 12 technical probes. Both original failures stand. The following fresh checks pair 96 questions across two output caps on 12 families. Another four families supply 120 behavioral calls. The 312-call progress field covers both parts. A first-position measurement can survive a length stop. Two successful cap screens cannot certify completed choices, equivalence between caps or the 1,104-question original practice requirement.

**deepseek-flash, reasoning disabled** — verified full diagnostic, cap screen pass, 312 of 312 attempted. 32 tokens 96 of 96 exact / 128 tokens 96 of 96 exact. Paired sign disagreements occurred on 1 of 96 questions. The original gate remains closed.

**deepseek-v4-pro, reasoning disabled** — verified full diagnostic, cap screen pass, 312 of 312 attempted. 32 tokens 96 of 96 exact / 128 tokens 96 of 96 exact. Paired sign disagreements occurred on 0 of 96 questions. The original gate remains closed.

## Evidence available before dispatch and observed expenditure

A read-only check matched each provider’s admission digest to its stored review, checked the review time against the earliest recorded main request, and compared the pre-dispatch practice evidence with the current matrix. The aggregate attestation in [snapshot.json](snapshot.json) supplies that chronology, per-job forecasts and cost checks. The source files and admission digests are pinned. The provider’s first public practice release can also contain work from the other provider. External replay verifies the public evidence and arithmetic. Private chronology and expenditure attribution remain attestations. The extension checks occurred separately and do not inherit the original seal.

| Provider | Practice release | Sealed jobs | Main forecast USD | All stages estimated USD | All stages liability USD |
|---|---|---:|---:|---:|---:|
| deepseek | [bbe56454075c](https://github.com/mandra-thomas/text-wm/blob/bbe56454075c5f284145ed038c66b056b8a8d032/notes/research/frontier_api_2026-12-25/matrix.json) | 37 | 27.704096 | 13.983621 | 35.077616 |
| openai | [4662c7a6303d](https://github.com/mandra-thomas/text-wm/blob/4662c7a6303da5da2c9b18572c3a605ea7380bc7/notes/research/frontier_api_2026-12-25/matrix.json) | 10 | 3.699684 | 41.376925 | 97.049541 |

Forecasts use the same setting’s observed pilot input rate scaled up for larger messages and its 90th percentile output length, with a 30 percent allowance capped at the per-call reservation. Adaptive workshop play uses its full ceiling for eight paired games. A sealed projection does not imply completed dispatch. The full reservation column is the sum of individual ceilings, subject to the controller’s cumulative spending limits. A later extension check covers the requests still outstanding at that check, including the next slice. It can predate the current progress and is neither a lifetime budget nor a current balance. A review hold overrides earlier funding. No funding evidence means no documented approval here.

Observed estimates use recorded usage. Liability retains conservative guard amounts. These columns overlap and must never be added. Panel-level amounts in the endpoint grid repeat for each readout on that job. Sum only distinct jobs in the job table. Its extension forecast column uses the last check instead of a sealed lifetime amount. They are separate from the prospective amounts. Job attribution is shown only where the grouped ledger and published counts reconcile. Empty costs are unavailable. The provider totals include earlier practice, technical checks and other work and can have a different publication cutoff from extensions. The [accounting release](../accounting.json) separates stages by setting.

## Expected precision and coverage

The planned denominator counts games or families, including unresolved draws. A conditional coverage column multiplies the practice valid or exact fraction by the panel size for comparable passed channels. This is a sensitivity calculation, including for panels outside the funded plan. It assumes identical rates across practice and evaluation. It gives no assurance of whole-family coverage, especially across many prompts. A blank means no such projection was made. Within a panel the same cluster contributes all prompts, laws, controls or effort comparisons. Additional tiers report only their increments. Do not add clusters across wording, controls, menus, caps or repeated roles. The lock grid is a finite set of 12 renderings and 48 histories. The repair study uses game resampling with pair weighting. The downstream forecasting split has 32 fitting and 32 evaluation games only at full coverage. Its row gives the second panel’s coverage and uses the 32 held-out games for the precision illustration.

For scale, a paired probability difference with standard deviation 0.25 across independent equally weighted units has an approximate 95 percent half-width of 0.173 at eight units, 0.123 at 16 and 0.087 at 32. The grid gives this illustration at the design size for bounded outcomes only. It does not account for missing responses, selection, multiple tests or unequal weights. It is neither observed uncertainty nor a forecast of usable answers. For scores, pilot coverage cannot guarantee exact candidates on new prompts. For interventions, small or zero differences leave equivalence unresolved.

## Replay

From this directory in a full Git checkout run `python3 -B build.py` and `python3 -B -m unittest test_build`. The first command verifies the checksums and regenerates both tables and this guide in memory using the pinned commits. No network or model access is needed. Compact numeric aggregates are included for the independent cap check while the full diagnostic is pending. Once released, the [independent replay](../diagnostic_verification/README.md) must agree with that check.
