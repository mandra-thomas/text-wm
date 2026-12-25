# Independent verification of the order comparison

The scalar verifier passed on both models for the actual objective versus omission. It used the Python standard library to reconstruct the 18 calibration games and both line-specific 10% cutoffs. For each of the 552 menus in 81 games per model it enumerated all 120 proposal orders. It used each order for both conditions, taking the first score strictly above the cutoff or applying the specified fallback. Tied maximum scores went to the earliest maximum in the current order.

All 132,480 paired menu and order combinations preserved each condition's all-rejected event. Native and uniform replay agreed with the released per-game sums and denominators, including gross harms, rescues and harmful new fallback. The verifier also checked both uniform cost formulas and the identity allowing for changing maximum-score ties. Synthetic cases covered equality at the cutoff, tied maxima, all-pass and all-fail menus, unchanged choices and reversal of the interaction. Numerical agreement was within $10^{-12}$.

The two policy columns give the objective-associated change in local regret for first-proposal fallback and for best-score fallback. Each rate averages menus within games and then weights games equally.

| Model | Order | First-proposal penalty | Best-score penalty | Difference | All rejected with objective | Harmful new fallback |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | Native | 0.02201156 | 0.03089359 | −0.00888203 | 0.11052812 | 0.03236821 |
| Qwen3.5-9B | Uniform | 0.00029868 | −0.01160020 | 0.01189888 | 0.11052812 | 0.03607943 |
| Gemma-4-31B-it | Native | 0.00386047 | 0.00386047 | 0 | 0 | 0 |
| Gemma-4-31B-it | Uniform | −0.00022797 | −0.00022797 | 0 | 0 | 0 |

The interaction subtracts the uniform-order difference from the native-order difference. The verifier recomputed squared error for the interaction and the Brier score for native harmful new fallback from both locked Gaussian forecasts. It also checked per-policy cost errors, committed means, paired gains and rejection probabilities against the parent lock.

| Model | Observed interaction | Independent MSE | Covariance MSE | Independent harm Brier | Covariance harm Brier |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | −0.02078091 | 0.02256912 | 0.02262369 | 0.02497841 | 0.02496986 |
| Gemma-4-31B-it | 0 | 0 | 0 | 0 | 0 |

The seven frozen files, five published CED input pins, previous forecast and independently supplied current forecast receipt matched. No discrepancies surfaced in the audited measures.

| Artifact | SHA-256 |
|---|---|
| freeze.sha256 | fca4203b09ecaa12a2e01450501bfade21a2b5147e6e426564eaa1d20c8615f7 |
| Parent forecast | dc4cd8f39de51f5e95cc89c6d84affdc56e43421db397b2dcc89c4305cc7c9b4 |
| run-v1/forecast.json | 583f3c03e283cbc5ac96f16919fb16ffbd97324c4c363e4d526a508f6881930c |
| run-v1/analysis/metrics.json | 09cb4df1191facf3e1699c165eb4cb3284b3143e66203a2c29396171af0616f6 |
| run-v1/analysis/per_game.json | 89a9e7bdf9a5c2e210788ebbfce74fd91c4237fe617b114f74da654b6595531b |
| verify_order.py | 93c5090dffb1fadade564e3cbf3356e85399cf836eb12c4ce878d9d0d3714852 |

Use the release and previous-forecast variables from the order run.

```sh
python3 -B verify_order.py --self-test
python3 -B verify_order.py --release "$CED_RELEASE" --previous "$FALLBACK_PREVIOUS" --run run-v1 --forecast-sha256 583f3c03e283cbc5ac96f16919fb16ffbd97324c4c363e4d526a508f6881930c
```
