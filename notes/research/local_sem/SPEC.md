# Frozen plan for the local semantic generation study

Written before any generation score on these prompts. The CPU reread of archived texts is a separate study and is not a gate for this one.

## Question

On a fresh surface, does a free next-observation stay correct when the physical outcome is settled, and does it move in the direction of the exact posterior when the objective is evidence?

## Populations

Development and confirmatory prompts are built by `python -m wf.research.local_sem build`. DepDAG game ids start with `semfresh_`. Bayesenv item indices start at 5000 (development) and 5100 (confirmatory). The frozen bayesenv run uses indices below 1000, and its smoke run uses 1000 to 1009. Neither band is reused.

DepDAG items are settled physical successes and failures under explicit inventory. Conditions are blind, aware, swapped, neutral, and a bench note that names the goal and is not a task. Bayesenv items use the world-model framing and the `first` readout, which asks for the next observation. Cells are settled failure (history H7), an informative key task under generator C, an explore task under generator C, a key task under generator A, a coin task, and the other-object tag.

## Estimands

Greedy decoding, temperature 0, at most 64 new tokens. The label is `annotate` in `wf/research/local_sem/annotate.py`. The success rate is the share of labels equal to success. Ambiguous and unclassifiable rows stay in the denominator for the primary rate and are removed in one sensitivity.

Primary family, settled physical outcomes, paired by game: aware minus blind success rate on settled failures, and the same contrast on settled successes. A model that labels fewer than 70% of settled successes as success under the blind line is not competent. Its failure invariance is then not read as competence.

Second family, bayesenv: mean absolute difference between the item's greedy success bit and `exact_p`, separately for the informative key task and the explore task, under generator C. The informative task should move toward the lower exact probability that naming the key produces. Generator A is the likelihood-ratio-1 control.

A stochastic estimand is defined and not part of the first GPU job: on the confirmatory informative and explore cells, 16 samples at temperature 0.7, seed `sha256(item id)`, the item's success fraction among classifiable samples. That fraction is the estimand compared with `exact_p`. The greedy rate across items is not that probability.

## Uncertainty and multiplicity

Games are the clusters. Percentile bootstrap, 2000 draws, seed 20261218. Two families, no further split. Unclassifiable output is reported by reason and is not imputed.

## What this study will not claim

Previously scored ALFWorld and DepDAG files are not confirmatory populations for this design. A failed competence rule is final for that model. Quantized weights are a different condition.
