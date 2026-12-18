# Corrected development screen

development screen after the first-acceptable correction; not a closed-loop mitigation.

Model `qwen3.5-9b`, partition `qual`.
Fit states 233, selection states 168.
earliest rank with L strictly greater than tau; nonfinite scores are not acceptances.
no separate utility estimator is stored; blind_gate uses the blind feasibility score only.

## condition_specific

Thresholds: `{'blind': 0.375, 'aware': 1.4375, 'neutral': 0.421875, 'swapped': 1.59375}`.
Selected: `blind_gate`. selected on absolute development performance, not on the contrast.

| Policy | Condition | Works | Useful | Infeasible | Fallback | Abstain |
|---|---|---|---|---|---|---|
| first_acceptable | aware | 0.7559523809523809 | 0.625 | 0.24404761904761904 | 0.125 | 0.0 |
| first_acceptable | blind | 0.8333333333333334 | 0.6845238095238095 | 0.16666666666666666 | 0.011904761904761904 | 0.0 |
| first_acceptable | neutral | 0.8392857142857143 | 0.6785714285714286 | 0.16071428571428573 | 0.017857142857142856 | 0.0 |
| blind_gate | aware | 0.8333333333333334 | 0.6845238095238095 | 0.16666666666666666 | 0.011904761904761904 | 0.0 |
| blind_gate | blind | 0.8333333333333334 | 0.6845238095238095 | 0.16666666666666666 | 0.011904761904761904 | 0.0 |
| blind_gate | neutral | 0.8333333333333334 | 0.6845238095238095 | 0.16666666666666666 | 0.011904761904761904 | 0.0 |
| abstain | aware | 0.7083333333333334 | 0.5773809523809523 | 0.16666666666666666 | 0.0 | 0.125 |
| abstain | blind | 0.8273809523809523 | 0.6785714285714286 | 0.16071428571428573 | 0.0 | 0.011904761904761904 |
| abstain | neutral | 0.8392857142857143 | 0.6785714285714286 | 0.14285714285714285 | 0.0 | 0.017857142857142856 |

## common_blind

Thresholds: `{'blind': 0.375, 'aware': 0.375, 'neutral': 0.375, 'swapped': 0.375}`.
Selected: `blind_gate`. selected on absolute development performance, not on the contrast.

| Policy | Condition | Works | Useful | Infeasible | Fallback | Abstain |
|---|---|---|---|---|---|---|
| first_acceptable | aware | 0.7797619047619048 | 0.6190476190476191 | 0.22023809523809523 | 0.005952380952380952 | 0.0 |
| first_acceptable | blind | 0.8333333333333334 | 0.6845238095238095 | 0.16666666666666666 | 0.011904761904761904 | 0.0 |
| first_acceptable | neutral | 0.8392857142857143 | 0.6785714285714286 | 0.16071428571428573 | 0.011904761904761904 | 0.0 |
| blind_gate | aware | 0.8333333333333334 | 0.6845238095238095 | 0.16666666666666666 | 0.011904761904761904 | 0.0 |
| blind_gate | blind | 0.8333333333333334 | 0.6845238095238095 | 0.16666666666666666 | 0.011904761904761904 | 0.0 |
| blind_gate | neutral | 0.8333333333333334 | 0.6845238095238095 | 0.16666666666666666 | 0.011904761904761904 | 0.0 |
| abstain | aware | 0.7797619047619048 | 0.6190476190476191 | 0.21428571428571427 | 0.0 | 0.005952380952380952 |
| abstain | blind | 0.8273809523809523 | 0.6785714285714286 | 0.16071428571428573 | 0.0 | 0.011904761904761904 |
| abstain | neutral | 0.8392857142857143 | 0.6785714285714286 | 0.1488095238095238 | 0.0 | 0.011904761904761904 |
