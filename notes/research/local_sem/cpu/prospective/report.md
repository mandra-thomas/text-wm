# Fallback and candidate-list screen

development selection on the qualification partition; not a closed-loop result.

Model `qwen3.5-9b`, partition `qual`.
Blind threshold at a 20% failure acceptance target: -0.25.
Fit states 233, selection states 168.
Selected policy: `separate`. selected on the development half.

Abstention is counted as a miss in the selection score, so skipping a state is not a saving.
Dropping candidates uses oracle feasibility and utility labels. That setting is diagnostic.

| Composition | Aware infeasible | Blind infeasible | Aware minus blind | Aware minus neutral |
|---|---|---|---|---|
| full | 0.125 | 0.07738095238095238 | 0.047619047619047616 [0.0, 0.09433962264150944] | 0.05357142857142857 [0.0, 0.1] |
| drop_infeasible | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| drop_useful | 0.4166666666666667 | 0.35119047619047616 | 0.06547619047619048 [0.02112676056338028, 0.1130952380952381] | 0.07738095238095238 [0.02702702702702703, 0.1301775147928994] |
| drop_unnecessary | 0.15476190476190477 | 0.09523809523809523 | 0.05952380952380952 [0.011560693641618497, 0.10465116279069768] | 0.07142857142857142 [0.01775147928994083, 0.12222222222222222] |
