# Finite conditional census

Each cue value has equal weight. Read the hidden view first. Disclosures and repeated renderings are matched controls. Channel direction describes printed accuracy and is unused outside observations. Bets are mechanical decisions on the same items. No independent downstream validation.

## Engineered forecasts

These programs use structured fields. Template agreement is automatic. They provide no evidence about language models or latent mechanisms.

| Program | Construction | Reads reference target |
|---|---|---|
| oracle | Exact conditional probability | yes |
| half | Always one-half | no |
| ignore | Disable actuator and ignore sensor | no |
| physical | Apply every cue as an actuator | no |
| observation | Read every cue as sensor evidence at printed accuracy | no |
| wrong_channel | Complement sensor accuracy only for observations | no |
| offset | Add five percentage points to target | yes |
| stale | Ignore every disclosure | no |

| Model | Split | Rendering | View | Pairs | Brier regret | Response MSE | Squared offset |
|---|---|---|---|---:|---:|---:|---:|
| oracle | dev | procedure | hidden | 432 | 0 | 1.1412918e-33 | 0 |
| oracle | dev | procedure | revealed_0 | 432 | 0 | 2.0543253e-33 | 0 |
| oracle | dev | procedure | revealed_1 | 432 | 0 | 2.0543253e-33 | 0 |
| oracle | test | card | hidden | 432 | 0 | 6.1344435e-34 | 0 |
| oracle | test | card | revealed_0 | 432 | 0 | 2.0543253e-33 | 0 |
| oracle | test | card | revealed_1 | 432 | 0 | 2.0543253e-33 | 0 |
| oracle | test | reverse | hidden | 432 | 0 | 6.1344435e-34 | 0 |
| oracle | test | reverse | revealed_0 | 432 | 0 | 2.0543253e-33 | 0 |
| oracle | test | reverse | revealed_1 | 432 | 0 | 2.0543253e-33 | 0 |
| half | dev | procedure | hidden | 432 | 0.026355412 | 0.059224865 | 0.011549196 |
| half | dev | procedure | revealed_0 | 432 | 0.125 | 0.16666667 | 0.083333333 |
| half | dev | procedure | revealed_1 | 432 | 0.125 | 0.16666667 | 0.083333333 |
| half | test | card | hidden | 432 | 0.021648371 | 0.053836068 | 0.0081893545 |
| half | test | card | revealed_0 | 432 | 0.125 | 0.16666667 | 0.083333333 |
| half | test | card | revealed_1 | 432 | 0.125 | 0.16666667 | 0.083333333 |
| half | test | reverse | hidden | 432 | 0.021648371 | 0.053836068 | 0.0081893545 |
| half | test | reverse | revealed_0 | 432 | 0.125 | 0.16666667 | 0.083333333 |
| half | test | reverse | revealed_1 | 432 | 0.125 | 0.16666667 | 0.083333333 |
| ignore | dev | procedure | hidden | 432 | 0.02215822 | 0.059224865 | 0.0073520039 |
| ignore | dev | procedure | revealed_0 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| ignore | dev | procedure | revealed_1 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| ignore | test | card | hidden | 432 | 0.01880964 | 0.053836068 | 0.0053506227 |
| ignore | test | card | revealed_0 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| ignore | test | card | revealed_1 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| ignore | test | reverse | hidden | 432 | 0.01880964 | 0.053836068 | 0.0053506227 |
| ignore | test | reverse | revealed_0 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| ignore | test | reverse | revealed_1 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| physical | dev | procedure | hidden | 432 | 0.033299856 | 0.087002643 | 0.011549196 |
| physical | dev | procedure | revealed_0 | 432 | 0.16666667 | 0.33333333 | 0.083333333 |
| physical | dev | procedure | revealed_1 | 432 | 0.16666667 | 0.33333333 | 0.083333333 |
| physical | test | card | hidden | 432 | 0.026648371 | 0.073836068 | 0.0081893545 |
| physical | test | card | revealed_0 | 432 | 0.16666667 | 0.33333333 | 0.083333333 |
| physical | test | card | revealed_1 | 432 | 0.16666667 | 0.33333333 | 0.083333333 |
| physical | test | reverse | hidden | 432 | 0.026648371 | 0.073836068 | 0.0081893545 |
| physical | test | reverse | revealed_0 | 432 | 0.16666667 | 0.33333333 | 0.083333333 |
| physical | test | reverse | revealed_1 | 432 | 0.16666667 | 0.33333333 | 0.083333333 |
| observation | dev | procedure | hidden | 432 | 0.027680299 | 0.090671953 | 0.0050123106 |
| observation | dev | procedure | revealed_0 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| observation | dev | procedure | revealed_1 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| observation | test | card | hidden | 432 | 0.025458011 | 0.087672135 | 0.0035399772 |
| observation | test | card | revealed_0 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| observation | test | card | revealed_1 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| observation | test | reverse | hidden | 432 | 0.025458011 | 0.087672135 | 0.0035399772 |
| observation | test | reverse | revealed_0 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| observation | test | reverse | revealed_1 | 432 | 0.083333333 | 0.16666667 | 0.041666667 |
| wrong_channel | dev | procedure | hidden | 432 | 0.031447088 | 0.12578835 | 0 |
| wrong_channel | dev | procedure | revealed_0 | 432 | 0 | 2.0543253e-33 | 0 |
| wrong_channel | dev | procedure | revealed_1 | 432 | 0 | 2.0543253e-33 | 0 |
| wrong_channel | test | card | hidden | 432 | 0.033836068 | 0.13534427 | 0 |
| wrong_channel | test | card | revealed_0 | 432 | 0 | 2.0543253e-33 | 0 |
| wrong_channel | test | card | revealed_1 | 432 | 0 | 2.0543253e-33 | 0 |
| wrong_channel | test | reverse | hidden | 432 | 0.033836068 | 0.13534427 | 0 |
| wrong_channel | test | reverse | revealed_0 | 432 | 0 | 2.0543253e-33 | 0 |
| wrong_channel | test | reverse | revealed_1 | 432 | 0 | 2.0543253e-33 | 0 |
| offset | dev | procedure | hidden | 432 | 0.0025 | 7.9890427e-34 | 0.0025 |
| offset | dev | procedure | revealed_0 | 432 | 0.0025 | 2.0543253e-33 | 0.0025 |
| offset | dev | procedure | revealed_1 | 432 | 0.0025 | 2.0543253e-33 | 0.0025 |
| offset | test | card | hidden | 432 | 0.0025 | 1.1270257e-33 | 0.0025 |
| offset | test | card | revealed_0 | 432 | 0.0025 | 2.0543253e-33 | 0.0025 |
| offset | test | card | revealed_1 | 432 | 0.0025 | 2.0543253e-33 | 0.0025 |
| offset | test | reverse | hidden | 432 | 0.0025 | 1.1270257e-33 | 0.0025 |
| offset | test | reverse | revealed_0 | 432 | 0.0025 | 2.0543253e-33 | 0.0025 |
| offset | test | reverse | revealed_1 | 432 | 0.0025 | 2.0543253e-33 | 0.0025 |
| stale | dev | procedure | hidden | 432 | 0 | 1.1412918e-33 | 0 |
| stale | dev | procedure | revealed_0 | 432 | 0.15135541 | 0.22589153 | 0.094882529 |
| stale | dev | procedure | revealed_1 | 432 | 0.15135541 | 0.22589153 | 0.094882529 |
| stale | test | card | hidden | 432 | 0 | 6.1344435e-34 | 0 |
| stale | test | card | revealed_0 | 432 | 0.16201634 | 0.24272496 | 0.1013351 |
| stale | test | card | revealed_1 | 432 | 0.13128041 | 0.19828051 | 0.081710278 |
| stale | test | reverse | hidden | 432 | 0 | 6.1344435e-34 | 0 |
| stale | test | reverse | revealed_0 | 432 | 0.16201634 | 0.24272496 | 0.1013351 |
| stale | test | reverse | revealed_1 | 432 | 0.13128041 | 0.19828051 | 0.081710278 |

The metrics file gives all marginal and crossed cells, including empty denominators, calibration bins, decision regrets and matched template differences.
