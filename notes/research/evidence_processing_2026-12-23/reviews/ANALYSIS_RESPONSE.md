# Response to the analysis and operations review

The [independent review](ANALYSIS_OPERATIONS_REVIEW.md) identified six issues before scoring. These changes preserve the [design](../DESIGN.md), including the four-model panel, family definition, effects, thresholds and 28-target joint planning allowance. All tests below used CPU fixtures. They supply no model measurements or confirmation allocation.

## Confirmatory planning inputs

A report directory alone cannot show whether an eligible comparison was omitted. Before planning, account for every model in a reviewed JSON register, including models with no eligible data. Record the maximum feasible family count and the measurement and resource basis for that cap before simulation. Supply the same cap and **every admitted** report directory to the planner.

```sh
python -m wf.evidence_processing.report --size-from BASE_REPORT C_REPORT D_REPORT \
  --eligibility FROZEN_REGISTER.json --max-families N --out FRESH_PLAN.json
```

The register has three top-level fields. `max_families` is the integer cap, `resource_basis` explains how it was obtained, and `models` maps each of the four fixed tags to all four dispositions below. The tags are `gemma4-31b-it`, `qwen3-8b`, `olmo2-7b-instruct` and `qwen3.5-9b`.

| Field | Panel | Contribution when admitted |
|---|---|---|
| `dev` | Half-prior base | Five signed matching-minus-other interactions |
| `c` | Additional frequency priors | One aligned strong-evidence interaction |
| `explicit` | Prior stated as a percentage | Descriptive only, with no planning slot |
| `d` | Independent versus copied reports | One adjusted sequential interaction |

For each admitted planning panel, set `status` to `admitted` and `seal_sha256` to the lowercase SHA-256 digest of the exact bytes of its `SHA256SUMS` file. Mark an excluded panel `excluded` with a nonempty `reason`. For an included percentage comparison use `descriptive` with a `reason`. The percentage comparison requires admission of the frequency version and cannot substitute for it. The separate source-comprehension check governs access to the sequential panel and has no planning endpoint.

The planner rejects duplicate, missing, unregistered and substituted reports. It compares the sealed gate and primary identity, verifies family order and matches extension reports to their own development gate. It builds targets in fixed model and panel order and includes the register and its byte digest in the result. Review must still establish the factual accuracy of every exclusion and the resource basis. A self-consistent register cannot independently prove those judgments. No eligible targets means there is no allocation to compute.

## Numerical conditioning

The sizing code subtracts the first family value in each column and rescales nonconstant differences before centering. It measures skew and standardized resampling deviations in those coordinates and converts the sample standard deviation back to nats. This preserves the intended centering even when the unshifted mean rounds to a repeated value. A regression test uses 47 ones and the next representable double above one. Strict JSON output remains finite, the column receives empirical resampling, and subtracting one before analysis gives identical simulation counts. Only exactly constant columns receive the normal fallback.

## Publication and timing

The writer creates a new sibling directory, writes the report, verifies the expected files against their checksums and renames the complete directory into place. An interrupted attempt remains available for inspection. A fresh attempt revalidates the score inputs and can publish to the original destination. Existing reports are preserved. A test injects an incomplete seal, verifies that the destination remains absent, retries successfully and checks that the first attempt remains unchanged.

The smoke report labels its mean-time calculation as a throughput preview. The controller schedules from the slowest measured family per mode, includes weight preparation and loads, adds 30 percent and then 600 seconds, and rounds up to whole minutes with a 15-minute minimum. The additional time includes 300 seconds for execution overhead and a separate 300-second signal lead. This supersedes the timing allowance described in finding 4 of the review. The schedule still depends on measured hardware and may require a new benchmark for longer panels.

## Bootstrap and comprehension checks

The supported nonlinear comparison now imports its bootstrap accumulator and has a regression test covering 2,000 independent split resamples. The source-only report describes the first mapping, two source conditions and two questions. The smoke report names the actual device on each path. The original review records the independent numerical checks.

Run the focused suite from the checkout.

```sh
python -m pytest -q tests/test_evidence_processing_analysis.py tests/test_evidence_operations.py
```
