# Response to the forecast review

The [review](FORECAST_REVIEW.md) identified three changes to the CPU baseline. They affect the new implementation only. The original CED reserve and its parent studies are unchanged. Validation used synthetic menus throughout.

1. The contemporaneous writer now derives selection changes from the ordered primary and contextual score vectors before fitting. An unchanged selection requires zero corruption, correction and local cost change, including both directional cost events. The sealed prediction file carries the evaluation switch flags. The evaluator validates them before reading outcomes, then checks each local outcome against the corresponding flag. The constraint does not extend to episode cost or candidate acceptance. Regressions check both sides of the release boundary for all six local targets, and an episode change after the same initial action remains admissible. The prospective path has no current target scores and therefore requires separate identity checks by its eventual outcome adapter.
2. Separate binary targets now capture strictly higher and strictly lower local cost. A tie counts toward neither event. Each receives Brier and log loss. A regression compares both labels against the signed local difference. The unsigned changed-cost event remains available.
3. The size baseline conditions the original row weights on menu size, with the global mean retained for an unseen size. A regression with unequal family sizes checks both an event and signed cost. A family contributing one size-two menu out of one total and a family contributing one out of three receive relative weights of three to one in that stratum.

For a negative event outcome, the log loss now uses `log1p` to avoid cancellation. Impossible predictions retain their explicit count and no finite log loss is reported for that method.

All 30 tests passed. The ten planted panels reproduced byte for byte in a separate destination, including the sealed metrics and report. The digest of each frozen forecast binds the source code, inputs, fitted parameters, current selection flags when available, and predictions. The following digests identify the reviewed implementation and regenerated artifacts.

| File | SHA-256 |
|---|---|
| `wf/conditional_forecast.py` | `18d1d803e8f0deb3b0542ce117cb769ad2c72829112be1e05d5dbf90099e2c42` |
| `tests/test_conditional_forecast.py` | `e86400bb0a064baffcf6967f13c36f685770ce8a834b92288df66dd8a226432a` |
| `notes/research/conditional_campaign_2026-12-23/forecast_contract.md` | `ea3eb75a23b5438ef8f03dae54f9b8e2ad9de65002d138f61cff984867765dcd` |
| `notes/research/conditional_campaign_2026-12-23/planted/forecast/metrics.json` | `53def171a34522fec5acb1efa472b5f0779464c2cadce78064f0d0b47139b604` |
| `notes/research/conditional_campaign_2026-12-23/planted/forecast/report.md` | `bd3875b0f4c3178c5924ae860bf88a308a5748438344f14e4c3fa8687811a7bd` |
| `notes/research/conditional_campaign_2026-12-23/planted/forecast/SHA256SUMS` | `dcb6e7312e2eb94748b72c3beb92dcbda1c487e1a82af4a90bc5c07be8991c30` |
