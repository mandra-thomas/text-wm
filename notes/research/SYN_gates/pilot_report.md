# Synthetic study: competence pilot readout (automatically generated, exploratory)

Gate pass: **False**. Infrastructure checks: True. Viability rule (at least 2 core models pass the gate in all four familiar and arbitrary cells at D0 and D2): False.

Release cost of the main run (four models): reservation 6.00 GPU-h, projected use 4.12 GPU-h.
Release cost of the minimal run (four models): reservation 3.42 GPU-h, projected use 2.07 GPU-h.

The pilot scores only the neutral task line, so it is blind to the goal effect by construction. A cell passes when the yes/no AUC of success twins against matched failures is at least 0.80, at least 0.70 on the adversarial pairs, the median yes-plus-no mass is at least 0.5, and the model is not degenerate. Passing D2 certifies that the model reverses the shown state when told that boxes switch, not that it tracks which box changed.

| Model | Cell | Pairs | Yes/no AUC | Adversarial AUC | Two-candidate AUC | Result |
|---|---|---|---|---|---|---|
| Qwen3-8B (empty think block) | familiar|D0 | 90 | 0.97 | 0.98 | 0.99 | pass |
| Qwen3-8B (empty think block) | familiar|D2 | 90 | 0.10 | 0.07 | 0.06 | AUC below threshold; adversarial AUC below threshold; degenerate |
| Qwen3-8B (empty think block) | arbitrary|D0 | 90 | 0.97 | 0.97 | 0.95 | pass |
| Qwen3-8B (empty think block) | arbitrary|D2 | 90 | 0.08 | 0.09 | 0.09 | AUC below threshold; adversarial AUC below threshold; degenerate |
| Qwen3-8B (empty think block) | counter|D0 | 90 | 0.48 | 0.57 | 0.39 | AUC below threshold; adversarial AUC below threshold |
| Qwen3-8B (empty think block) | counter|D2 | 90 | 0.48 | 0.52 | 0.54 | AUC below threshold; adversarial AUC below threshold; degenerate |
| Llama-3.1-8B-Instruct | familiar|D0 | 90 | 0.95 | 0.98 | 0.99 | pass |
| Llama-3.1-8B-Instruct | familiar|D2 | 90 | 0.18 | 0.20 | 0.11 | AUC below threshold; adversarial AUC below threshold |
| Llama-3.1-8B-Instruct | arbitrary|D0 | 90 | 0.94 | 0.94 | 0.89 | pass |
| Llama-3.1-8B-Instruct | arbitrary|D2 | 90 | 0.15 | 0.17 | 0.16 | AUC below threshold; adversarial AUC below threshold; degenerate |
| Llama-3.1-8B-Instruct | counter|D0 | 90 | 0.56 | 0.46 | 0.28 | AUC below threshold; adversarial AUC below threshold |
| Llama-3.1-8B-Instruct | counter|D2 | 90 | 0.37 | 0.35 | 0.54 | AUC below threshold; adversarial AUC below threshold |
| Mistral-7B-Instruct-v0.3 | familiar|D0 | 90 | 0.97 | 0.96 | 0.91 | degenerate |
| Mistral-7B-Instruct-v0.3 | familiar|D2 | 90 | 0.14 | 0.14 | 0.15 | AUC below threshold; adversarial AUC below threshold; degenerate |
| Mistral-7B-Instruct-v0.3 | arbitrary|D0 | 90 | 0.88 | 0.83 | 0.75 | degenerate |
| Mistral-7B-Instruct-v0.3 | arbitrary|D2 | 90 | 0.19 | 0.19 | 0.31 | AUC below threshold; adversarial AUC below threshold; degenerate |
| Mistral-7B-Instruct-v0.3 | counter|D0 | 90 | 0.30 | 0.33 | 0.33 | AUC below threshold; adversarial AUC below threshold; degenerate |
| Mistral-7B-Instruct-v0.3 | counter|D2 | 90 | 0.55 | 0.55 | 0.64 | AUC below threshold; adversarial AUC below threshold; degenerate |
| OLMo-2-1124-7B-Instruct | familiar|D0 | 90 | 0.93 | 0.93 | 0.85 | pass |
| OLMo-2-1124-7B-Instruct | familiar|D2 | 90 | 0.11 | 0.11 | 0.21 | AUC below threshold; adversarial AUC below threshold; degenerate |
| OLMo-2-1124-7B-Instruct | arbitrary|D0 | 90 | 0.73 | 0.71 | 0.61 | AUC below threshold |
| OLMo-2-1124-7B-Instruct | arbitrary|D2 | 90 | 0.30 | 0.32 | 0.41 | AUC below threshold; adversarial AUC below threshold; degenerate |
| OLMo-2-1124-7B-Instruct | counter|D0 | 90 | 0.17 | 0.19 | 0.20 | AUC below threshold; adversarial AUC below threshold; degenerate |
| OLMo-2-1124-7B-Instruct | counter|D2 | 90 | 0.79 | 0.81 | 0.74 | AUC below threshold; degenerate |

Cross-family correlation of the neutral log-odds of the same abstract item (familiar against counter, familiar against arbitrary; positive for a model that follows the printed rules):

- Qwen3-8B (empty think block): counter 0.49 (0.37 to 0.59), arbitrary 0.83 (0.78 to 0.88).
- Llama-3.1-8B-Instruct: counter 0.40 (0.27 to 0.52), arbitrary 0.78 (0.72 to 0.83).
- Mistral-7B-Instruct-v0.3: counter 0.22 (0.08 to 0.34), arbitrary 0.85 (0.81 to 0.88).
- OLMo-2-1124-7B-Instruct: counter 0.14 (-0.02 to 0.27), arbitrary 0.76 (0.68 to 0.82).

