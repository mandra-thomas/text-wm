# Frontier API studies of objective-dependent world predictions

The campaign asks whether the same model uses a genuinely informative cue, ignores an irrelevant objective, and makes better decisions after an intervention. A shared model and reasoning setting across the house, workshop and ALFWorld enables a within-model comparison. Close or null contrasts are informative when competence is established and the interval is narrow enough to exclude a consequential change. [Live experiment matrix](MATRIX.md)

| Scientific question | Prespecified comparison | Independent unit and scope |
|---|---|---|
| Does cue presentation change house decisions? | Compare objectives, quoted instructions and box labels across informative, random and reversed assignments. Evaluate strict decisions, rankings and held-out increasing and decreasing rules. | Nested panels of 8, 24 and 96 house families, with 16 separate families reserved. |
| Does reasoning change the result? | Compare the same generated prediction and action on the same prompts at two reasoning settings. Report completion, format compliance and truncation. | Paired family or game. Low versus high for Sol and Astra. Disabled versus high where available for the remaining models. |
| Do objectives change sensitivity to evidence? | Vary the reliability of an objective source and the direction and strength of independent sensor evidence. Compare each objective separately with the withheld line. Include shams and transcript-order controls. | Up to 32 source families and five evidence strengths. |
| Can a frontier model use settled facts in two real tasks? | Evaluate matched successful and failed actions under different objectives. Vary whether the final prerequisite is present in the workshop. | Up to 24 ALFWorld games and 64 workshop games. The selected ALFWorld contrast concerns settled object retrieval. |
| Do early predictions explain held-out downstream harm? | Compare per-position marginal forecasts, rejection-adjusted forecasts and joint proposal-error forecasts. Track fallback, proposal ordering and executed outcomes. | Train on 32 workshop games and evaluate on 32 disjoint games when funded. Single-step simulator replay and optional multi-step execution are separate endpoints. |
| Does selective mitigation preserve informative use? | Compare evidence-first instructions with length and sham controls. Check held-out correction and donor or class controls, and preserve useful positive-law value. | Paired house families. Small panels give descriptive bounds and can leave selectivity unresolved. |
| Do matched histories support the Paper B prediction? | Cross shared and separate locks with event order and each objective against neutral. Physical success probability is fixed at 0.8. | 48 matched five-step histories, 144 objective-conditioned queries, 12 renderings of one construction. Inference is limited to these renderings. |

Each model, effort and measurement channel must qualify on its own practice set. The original competence gate and the shorter API feasibility gate are separately reported. Invalid answers and missing alternatives stay in denominators. A missing alternative yields an interval whenever the provider supplies enough information to bound it. The financial feasibility rule admits whole panels before viewing their outcomes. A capability failure, insufficient coverage, an inconclusive interval and a measured null have distinct meanings. [House protocol](house/PROTOCOL.md) · [Measurement and scoring](house/MEASUREMENT.md) · [Cross-setting and downstream protocol](worlds/PROTOCOL.md)

[How to find, reproduce and cite each API result](RESULTS_GUIDE.md)

## Reproduction

The files below generate approved scientific inputs and analyze local experimental exports. All scripts can be run offline. The two validation JSON files describe historical-score checks and artificial offline test fixtures. The main-panel results file acquires entries only after actual provider responses are collected and analyzed. The synthetic validators can produce nonzero effects by construction.

From this directory, use a Python environment with NumPy and SciPy.

```sh
python -B house/panels.py
python -B worlds/panels.py
python -B -m unittest discover -s house -p test_house.py
python -B worlds/verify.py
```

A house export is scored with `python -B house/analysis.py score_core8=EXPORT.jsonl` and can be independently checked using `house/verify.py`. For a workshop pilot and first main wave use `python -B worlds/analysis.py craft PILOT.jsonl TIER1.jsonl`. Each JSONL line carries its frozen manifest fields and the provider result. Public panel digests allow readers to detect changed prompts. The compressed observations file contains one row per attempted manifest item, including its synthetic or benchmark identifier, generated answer category, available candidate log probabilities and score bounds. Join on model, effort, panel and item. Repeated items in different panels can represent a single paid request. Free-text answers outside the named categories appear as null. The estimates file reports numerical outcomes per model, effort and panel with finite-panel identification bounds and clustered intervals where defined. In the house output, a null lower or upper interval endpoint denotes an unbounded value on that side.

## Endpoint and checkpoint identification

The selected OpenAI models use the official Responses API, and the selected DeepSeek models use the official Chat Completions API. Documentation checks and public weights establish which probes are reasonable. The live cost, token coverage, competence and model identity recorded for a request come from that request’s own receipt. Conservative whole-manifest cost estimates use the actual prompt byte lengths and maximum output envelopes. They are upper bounds for planning. The controller uses observed pilot usage for admission once available. [Cost envelopes](budget_estimates.json) · [OpenAI model catalog](https://developers.openai.com/api/docs/models) · [OpenAI prices](https://developers.openai.com/api/docs/pricing) · [DeepSeek models and prices](https://api-docs.deepseek.com/quick_start/pricing/)

The advertised served versions have separately released weights. The public Flash revision is `1589ebaad349c28fa53ee02584ff0b48c1728522` and the Pro revision is `72e1d3230f6c080a530b0a1d46f8eb4602340597`. Future local replication must pin the encoder, prompt template, precision and inference backend and compare actual API score intervals on matched prompts. Provider-side quantization and serialization details remain unresolved. [Flash checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) · [Pro checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/tree/72e1d3230f6c080a530b0a1d46f8eb4602340597)

For the measurement behind this design, see the [seven-checkpoint masking experiment](../frontier_measurement_results_2026-12-25.md) and [full-information house analysis](../linguistic_presentation_results_2026-12-25.md).

The separate [public DeepSeek tokenizer experiment](tokenizer/README.md) measured all 11,658 distinct prompt lists at both pinned releases. For each checkpoint the exact Yes and No spellings are single tokens. A leading newline changes the first token to the same newline token for both answers. All 84 model-by-panel direct token totals passed an independent reconstruction.

[First live OpenAI measurement and accounting checks](LIVE_PREFLIGHT.md)

[Complete 120-request OpenAI capability audit](CAPABILITY_AUDIT.md) · [Independent live censoring audit and reproduction](live-censor/README.md)

[First DeepSeek scoring screens and independent byte-level audit](deepseek_measurement/README.md)

[Flash-first workload matrix and cost forecasts](planning/README.md)

[Measurement audit, conditional censoring and readiness by endpoint](measurement_audit/README.md)

[Measured throughput and workload timing](throughput/README.md)

[Recovery of qualification, selective corrections and downstream forecasts under missing scores](measurement_recovery/README.md)

[Independent audit register with evidence, corrections and remaining risks](AUDIT.md)

[House payoffs and matched pickup wording figures](figures/README.md)

[Current readiness, unit coverage and sealed job forecasts](current_readiness/README.md)

[Updated crafting answer-format incidence](worlds/INCIDENCE_FOLLOWUP.md)

[Does inference-time reasoning restore selective use of objectives?](selective_reasoning/selective_reasoning_results.md)

[Reliability, fixed posteriors and decision value across models](reliability_interventions/reliability_interventions_results.md)

[What scores, generated replies and decisions establish about objective use](measurement_scope/measurement_scope_results.md)

[Direct choices when the guaranteed payoff changes](variable_thresholds/README.md)

[Forecasting strong-law ordering, thresholds and regret from weaker observations](reliability_interventions/predictive/README.md)

[Does changing the route matter more than asking again?](prediction_repeats/README.md)

[Preregistered independent paired prediction comparison](first_confirmation/README.md)

[Probability reports and direct choices at matched prices](matched_readouts/README.md)
