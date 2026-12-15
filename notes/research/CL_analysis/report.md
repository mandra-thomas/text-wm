# CL analysis, plan expanded

Episodes: 800 (seed 2001); environment {'gen': 'CL9', 'L0': 8, 'exposure': 'searcher', 'c_fail': 1.0, 'c_info': 0.05}; margin 0.02. Holm family: []; lost: []; missing: [].

## Competence gate (goal-neutral role, held-out gate episodes)

| Model | Evaluate | Failed criteria |
|---|---|---|
| qwen3-8b | False | decision_share |
| llama3.1-8b | False | settled_auc, mass_median, decision_share, agreement |
| mistral-7b-v0.3 | False | decision_share |
| olmo2-7b-instruct | False | settled_auc, decision_share, agreement |
| qwen3.5-9b | False | agreement |

## Primary readings

| Model | P1 line cost (return units) | P1 reading | P2 net commit optimism | P2 reading | Route |
|---|---|---|---|---|---|
