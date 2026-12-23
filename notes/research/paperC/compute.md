# Resource estimates and inference boundary

The current feasibility study uses local CPU arithmetic only. It calls no model API, downloads no weights and submits no GPU jobs. Literature review and source inspection are not model experiment compute.

The prototype creates 144 base worlds per split. Three cue roles, three state-information views and two cue values yield 2,592 requests per rendering. Development uses one rendering; test uses two, for 5,184 test requests. These are repeated views of 144 base worlds, not 5,184 independent examples. A proposed first model collection should start with the predefined 24-request interface smoke and stop for inspection. Those requests count toward the same total if collection continues. A full test collection requires an explicit larger request limit and separate approval.

The subprocess collector is a runnable transport and accounting contract. A real inference backend must supply the documented JSON response and be tested on its actual hardware. The included fixture is a test provider, not a language model. No throughput or cost estimate below has been measured for this new workload.

| Mean elapsed time per request | One model, 5,184 requests | Three models |
|---|---:|---:|
| 0.25 seconds | 0.36 GPU-hours | 1.08 GPU-hours |
| 1 second | 1.44 GPU-hours | 4.32 GPU-hours |
| 5 seconds | 7.20 GPU-hours | 21.60 GPU-hours |

These scenarios assume one GPU per model process and include neither model loading nor queue time. Batched inference may reduce time; long reasoning, larger models, low batch occupancy or CPU offloading can increase it. Multiply elapsed time by the actual number of allocated GPUs for accounting. Measure the smoke on the selected accelerator, include startup time, and budget an explicit margin rather than treating this table as a quote. Repeated interfaces or extra model checkpoints multiply requests.

For API collection, cost is input tokens times the provider's input rate plus output tokens times its output rate, with any reasoning/caching charges accounted for separately. At an illustrative 400 input and 32 output tokens per request, one test model consumes about 2.07 million input and 0.166 million output tokens. These are assumptions, not tokenizer measurements or current prices. Pin provider, model version and actual rates before authorizing use. A token-count pass should precede any paid run; generated text may be longer than the illustrative assumption.

CPU generation and reference evaluation scale linearly with these small finite grids. The baseline scoring census took 12.46 seconds locally, recorded in the [pilot manifest](pilot/manifest.json); that runtime is not predictive of model inference cost. A later publication-scale estimate cannot be responsible until the question, model set, graph families and downstream protocol are fixed. The limited three-model pilot is intended to reject weak directions early, not estimate the cost of a large leaderboard.
