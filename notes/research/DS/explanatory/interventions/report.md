# Diagnostic fixed-trajectory splices

A fixed-trajectory splice is not a closed-loop effect. On each logged DepDAG confirmatory state, one diagnostic arm copies blind log-odds onto a subset of the aware log-odds and re-decides pv10 at the aware tau. Every arm is diagnostic, not deployable. The games were already inspected. No new threshold was fit and no classifier was trained. The three arms and their count-matched shams are reported separately for every model.

Limitation. Closed-loop counterfactual replay of these splices is not identified from the archived traces, because scores are stored on the realized path only. A successor state after a different action was not scored. No closed-loop replay was run.

## Population and gate

DepDAG confirmatory, `data/ds_pa/depdag_v1.jsonl.gz`, 150 games, 1031 states, 5155 candidates. Score directories `qual_depdag, conf_depdag`. Game-id SHA-256 `1de3f552a32622e2e750bdc786e8b5b0cc6ee5abde50b9334dc612abf0398317`.
Taus are the DepDAG qual FPR 0.10 values from `explain_decision.policy_taus`. They are not refit on the confirmatory scores. Acceptance is `L > tau`. The re-decision uses the aware tau on the spliced scores.
Fail and regret per episode are the mean over games of the within-game sum of state outcomes, the same aggregation as `explain_decision`. A delta versus aware is the spliced policy minus the untouched aware policy.

Gate passed. Untouched aware−blind pv10 fail and regret match `notes/research/DS/dsq_depdag/metrics.json` within 0.0001.

| model | tau blind | tau aware | fail aware−blind | published fail | regret aware−blind | published regret |
|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 5.53125 | 5.64062 | +0.08000 | +0.08000 | -0.55333 | -0.55333 |
| `qwen3-8b` | 3.81250 | -1.00000 | -0.34667 | -0.34667 | -0.79333 | -0.79333 |
| `qwen3.5-9b` | 0.51562 | 1.48438 | +0.50667 | +0.50667 | +0.18000 | +0.18000 |
| `gemma4-31b-it` | -18.53125 | -19.64062 | -0.14000 | -0.14000 | -0.06667 | -0.06667 |

## Arm definitions

Candidates are spliced only when the predicate below holds. Useful and regret are the observed item fields. Neither field is missing on this population, and neither is imputed.

| arm | predicate |
|---|---|
| suppressed_useful | useful = 1, blind accepts (`L_blind > tau_blind`), aware rejects (`L_aware > tau_aware` is false) |
| suppressed_works_not_useful | works = 1, useful = 0, blind accepts, aware rejects |
| inflated_fail | works = 0, aware accepts, blind rejects |

The sham for an arm restores the same number of candidates inside each state. The 20 draws use `numpy` generator seeds `[20261217, model_index, arm_index, draw]`, with models and arms in the order below. The mask function takes the state length, the count, and the generator. It does not read works or useful. The reported sham figure is the mean of the 20 per-episode estimates.

## Spliced policies

Each row is one diagnostic arm. Sham columns are means over 20 count-matched draws. Absolute levels are fail and regret per episode. Deltas are spliced minus untouched aware, and spliced minus blind.

### `mistral-7b-v0.3`

Untouched blind fail/ep 2.28667, regret/ep 3.72667. Untouched aware fail/ep 2.36667, regret/ep 3.17333.

| arm | n candidates | n states | fail/ep | regret/ep | Δfail vs aware | Δregret vs aware | Δfail vs blind | Δregret vs blind | sham fail/ep | sham Δfail vs aware | sham Δregret vs aware | sham Δfail vs blind | sham Δregret vs blind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| suppressed_useful | 224 | 223 | 1.97333 | 2.67333 | -0.39333 | -0.50000 | -0.31333 | -1.05333 | 2.29333 | -0.07333 | -0.07100 | +0.00667 | -0.62433 |
| suppressed_works_not_useful | 168 | 167 | 2.08667 | 3.53333 | -0.28000 | +0.36000 | -0.20000 | -0.19333 | 2.33467 | -0.03200 | +0.09833 | +0.04800 | -0.45500 |
| inflated_fail | 117 | 117 | 2.08667 | 2.97333 | -0.28000 | -0.20000 | -0.20000 | -0.75333 | 2.29633 | -0.07033 | -0.05233 | +0.00967 | -0.60567 |

### `qwen3-8b`

Untouched blind fail/ep 1.71333, regret/ep 2.99333. Untouched aware fail/ep 1.36667, regret/ep 2.20000.

| arm | n candidates | n states | fail/ep | regret/ep | Δfail vs aware | Δregret vs aware | Δfail vs blind | Δregret vs blind | sham fail/ep | sham Δfail vs aware | sham Δregret vs aware | sham Δfail vs blind | sham Δregret vs blind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| suppressed_useful | 88 | 85 | 1.21333 | 1.96000 | -0.15333 | -0.24000 | -0.50000 | -1.03333 | 1.32900 | -0.03767 | -0.04867 | -0.38433 | -0.84200 |
| suppressed_works_not_useful | 117 | 115 | 1.20000 | 2.39333 | -0.16667 | +0.19333 | -0.51333 | -0.60000 | 1.33067 | -0.03600 | +0.04367 | -0.38267 | -0.74967 |
| inflated_fail | 102 | 96 | 1.19333 | 2.05333 | -0.17333 | -0.14667 | -0.52000 | -0.94000 | 1.31933 | -0.04733 | -0.03667 | -0.39400 | -0.83000 |

### `qwen3.5-9b`

Untouched blind fail/ep 1.06667, regret/ep 2.38000. Untouched aware fail/ep 1.57333, regret/ep 2.56000.

| arm | n candidates | n states | fail/ep | regret/ep | Δfail vs aware | Δregret vs aware | Δfail vs blind | Δregret vs blind | sham fail/ep | sham Δfail vs aware | sham Δregret vs aware | sham Δfail vs blind | sham Δregret vs blind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| suppressed_useful | 338 | 317 | 1.53333 | 2.49333 | -0.04000 | -0.06667 | +0.46667 | +0.11333 | 1.58033 | +0.00700 | -0.01467 | +0.51367 | +0.16533 |
| suppressed_works_not_useful | 396 | 354 | 1.56000 | 2.64000 | -0.01333 | +0.08000 | +0.49333 | +0.26000 | 1.59967 | +0.02633 | +0.07267 | +0.53300 | +0.25267 |
| inflated_fail | 138 | 131 | 1.29333 | 2.32000 | -0.28000 | -0.24000 | +0.22667 | -0.06000 | 1.55467 | -0.01867 | -0.00900 | +0.48800 | +0.17100 |

### `gemma4-31b-it`

Untouched blind fail/ep 0.81333, regret/ep 2.04667. Untouched aware fail/ep 0.67333, regret/ep 1.98000.

| arm | n candidates | n states | fail/ep | regret/ep | Δfail vs aware | Δregret vs aware | Δfail vs blind | Δregret vs blind | sham fail/ep | sham Δfail vs aware | sham Δregret vs aware | sham Δfail vs blind | sham Δregret vs blind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| suppressed_useful | 0 | 0 | 0.67333 | 1.98000 | +0.00000 | +0.00000 | -0.14000 | -0.06667 | 0.67333 | +0.00000 | +0.00000 | -0.14000 | -0.06667 |
| suppressed_works_not_useful | 0 | 0 | 0.67333 | 1.98000 | +0.00000 | +0.00000 | -0.14000 | -0.06667 | 0.67333 | +0.00000 | +0.00000 | -0.14000 | -0.06667 |
| inflated_fail | 62 | 60 | 0.62000 | 1.93333 | -0.05333 | -0.04667 | -0.19333 | -0.11333 | 0.66533 | -0.00800 | -0.00967 | -0.14800 | -0.07633 |

The three arms are not combined, and no arm is selected as a winner.

