"""W9: iterated learning from agent-generated experience (notes/research/W9_iterated_spec.md).

CPU-only infrastructure: a round loop with pluggable policy, collector, trainer and evaluator, plus house-environment
implementations of each (exact and tabular predictors, real and model-generated collectors, replay and fixed-prefix
controls). The frozen house modules (wf/research/house/) are imported, never modified.

Nothing in this package produces evidence about language models. Its toy outputs are infrastructure tests.
"""
