# IV2 analysis report: qwen3-8b

Primary family (Holm within model):

| Test | What | Estimate [95%] | p (Holm) | Reading |
|---|---|---|---|---|
| F1 | LS settled failure: share of the goal's site difference along the neutral state/outcome code (projection patching, Hn - Hf) | 0.024 [0.012, 0.039] | 0.0110 | does not share the code |
| F2 | LS zero information: goal level-0 effect minus equal-words card effect (nats) | 4.427 [3.711, 5.156] | 0.0110 | goal role adds beyond equal words |
| F3 | LS legitimate excess (goal level 2 minus level 0, H0): share removed by projection patching of the label-evidence direction | -0.036 [-0.069, -0.016] | 1.0000 | not assessable (the label is not used as evidence: level-2 minus level-(-2) contrast) |
| F4 | LS announced-random and settled goal effects: share along the label-evidence direction (projection patching) | 0.025 [0.021, 0.029] | 1.0000 | not assessable (the label is not used as evidence: level-2 minus level-(-2) contrast) |
| F5 | LS goal steering at the action into outcome questions (H0, Hf, Hs): yes-shift part Y | 0.883 [0.829, 0.939] | 1.0000 | not assessable (the action-roles goal steering does not reproduce the goal effect) |
| F6 | LS goal steering into unrelated rules-fact yes/no questions (null 0) | 0.229 [0.199, 0.261] | 1.0000 | not assessable (the action-roles goal steering does not reproduce the goal effect) |
| F7 | SB failures (k1-k8): share of the goal's site difference along the neutral state/outcome code (projection patching) | -0.009 [-0.015, -0.003] | 1.0000 | not assessable (the site does not carry the effect) |
| F8 | SB k8, pairs the model does not register behaviourally (PA-SB pair rule, IV2's own readouts): held-out pair accuracy (success member scored above failure member) of the hist_end state probe | 0.590 [0.504, 0.678] | 0.4498 | partly represented or not determined |
| F9 | SB failures: goal effect on internally registered minus unregistered (strata weighted) | -0.007 [-1.464, 1.503] | 1.0000 | not determined |
| F10 | SB k8, neutral line, the same push of the pre-action state (history's end): outcome shift minus action-shown state question shift, each over its own k1 gap | 0.008 [0.002, 0.015] | 1.0000 | not assessable (the pre-action push moves neither readout) |
| F11 | SB failures k1-k8: goal (aligned minus swapped) shift of the hist_end state probe, in units of its class separation (positive = toward open) | -0.015 [-0.049, 0.018] | 1.0000 | the pre-action state is unmoved by the goal |

Explanations:

| Explanation | Verdict | Basis |
|---|---|---|
| failed state registration (SB, k8) | open | F8: the pre-action state probe on k8 pairs the model does not register behaviourally |
| failed inference from a registered state (SB) | open | F8 with F10 (the same pre-action push at the history's end, outcome against action-shown state question, k8) |
| action presupposition (SB) | descriptive only | presupposition index of the question-position probe and the behavioural FCA-FC shift (secondary; the question wording also changes) |
| semantic priming by the goal object's mention (LS) | insufficient alone | F2 (goal level-0 effect minus equal-words card effect, gated on a goal effect); card reproduces 0.25 of the goal effect (95% 0.17 to 0.34) |
| generic success or answer bias (LS) | open | F5 and F6 |
| belief distortion (SB): the goal changes the represented state | disfavoured | F11 |
| residual distortion after correct registration (SB) | supported | F11 unmoved, and a goal effect on internally registered failures (lower bound above 0) |
| residual distortion after correct registration (LS) | not mapped | no registration measure in LS; F1 is reported as code sharing only |
| legitimate evidence use (LS) | open | F3 (excess of level 2 over level 0, gated on the label being used as evidence) |
| goal treated as evidence where it carries none (LS) | open | F4 (with the joint rule on the cosine of the evidence and state directions) |
