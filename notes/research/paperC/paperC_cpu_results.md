# Paper C CPU feasibility results — 23 December 2026

The experiment checks whether an exact-probability evaluator separates deliberately programmed errors in forecast level, cue response and state disclosure. It does not test a language model. The broader diagnostic benchmark remains a proposed direction under feasibility evaluation; the current recommendation is to revise its scientific scope before model inference.

## What was run

The pre-run snapshot is `9fc301b4722277b59965f899a177842db9d13bae`. Independent design, scientific and code reviews preceded the run; all 27 targeted tests passed after interface fixes. The generator constructs a binary initial state, two known toggle actions, an explicit rule flag and independent output noise. The same cue is either an externally set physical input, a noisy observation, or independent metadata. Every base world appears with its initial state hidden, exactly revealed as zero, and exactly revealed as one. Positive, fair and reversed observation channels have exact references.

There are 144 base parameter settings in development and 144 in test. Development has 2,592 requests; test has two renderings of 2,592 contexts, giving 5,184 requests. These are **7,776 requests, not independent worlds**. Both exact rational solvers agree on every request. Eight engineered predictors produce 62,208 forecasts and 31,104 paired records. Per rendering, development has 816 true-null and 480 non-null pairs; test has 768 true-null and 528 non-null pairs. Development has 224 reference ties; test has none. Views and renderings remain separate in the metrics.

Scoring took 12.46 seconds locally; no GPU, model API or model inference was used. Generation and scoring manifests pin the specification and source hashes. The two archived packages include the complete prompts, references, engineered forecasts, paired errors and internal checksums. The separately exposed metrics and report are byte copies of the scoring output.

## Hidden-state diagnostic check

The following table uses one test rendering, all three cue roles, and the hidden-state view: 432 pairs and 864 forecasts per program. The second rendering gives identical values by construction because these programs read structured fields, not language. Majority agreement compares the thresholded forecast with the exact majority label. Brier regret measures endpoint probability error. Response error measures error in the change between paired probabilities. Squared offset measures the shared endpoint bias within each pair.

| Program | Majority agreement | Brier regret | Response MSE | Squared offset |
|---|---:|---:|---:|---:|
| Exact reference | 1.0000 | 0.000000 | 0.000000 | 0.000000 |
| Always one-half | 0.5000 | 0.021648 | 0.053836 | 0.008189 |
| Ignore cue | 0.7222 | 0.018810 | 0.053836 | 0.005351 |
| Treat every cue as physical | 0.6667 | 0.026648 | 0.073836 | 0.008189 |
| Treat every cue as observation | 0.7222 | 0.025458 | 0.087672 | 0.003540 |
| Reverse the observation channel | 0.7778 | 0.033836 | 0.135344 | 0.000000 |
| Add five percentage points to reference | 1.0000 | 0.002500 | 0.000000 | 0.002500 |
| Ignore state disclosure | 1.0000 | 0.000000 | 0.000000 | 0.000000 |

The exact predictor has zero endpoint error. Its response error is numerically below one trillionth; the tiny nonzero residual comes from float subtraction after exact reference generation. Every complete pair satisfies the stated loss decomposition within numerical tolerance.

The five-percentage-point offset preserves every test majority decision and every paired response, yet its Brier regret is 0.0025. This validates the need to retain forecast levels; a perfect response score does not imply accurate probabilities. The offset program reads the reference and is deliberately constructed, not a deployable correction. Its unchanged classification decisions are specific to this test grid; some development decisions change.

The always-one-half predictor has zero pooled ten-bin calibration error while its hidden-state Brier regret is about 0.021648 and its response error is about 0.053836. Balanced parity creates the pooled calibration result. This is an intentional counterexample to treating pooled calibration as conditional correctness, not a new empirical discovery. It is perfectly invariant but does not react to informative inputs.

The reversed-channel predictor gets observation updates backwards. Its hidden-state Brier regret is about 0.033836, entirely represented by the response component rather than the common offset. Its signed average error cancels across the balanced design, so unsigned and direction-stratified summaries remain necessary. Physical and metadata predictions are unaffected by changing the unused channel parameter.

## State-revelation check

The wrong-channel predictor becomes exact under either truthful state disclosure: sensor evidence is redundant once the initial state is known. In contrast, the program that deliberately ignores disclosure has Brier regret about 0.162016 when zero is disclosed and 0.131280 when one is disclosed. These different values follow from the unequal prior grid and must be reported separately. Physical cue effects remain under revelation; observation and metadata contrasts become exact nulls. This establishes that the reference calculations and reporting detect the planted mistake.

Same-item betting regrets are in the metrics for three fixed costs. They are mechanical consequences of these forecasts, not independently executed planning and not evidence for predictive downstream validity. No confidence intervals or significance tests are reported for this finite census of programmed behavior.

## What remains unestablished

No result here supports H1–H5 about language models. The main baselines consume the structured world, and the exact and offset programs additionally read the target. Template agreement is automatic. The test changes priors and wording but retains the same graph family. All released items are exploratory material, not a sealed future holdout.

Most importantly, the physical and observational roles share no exact nonzero effect magnitude within either split. Some values are close, and the development ranges overlap; the missing feature is exact common support, not a gap between their entire ranges. Model differences on this grid could therefore reflect magnitude, difficulty or initial uncertainty. A matched-role experiment needs fresh common-support cases and explicit competing predictions. State revelation alone does not remove these confounds or identify an internal mechanism.

The literature audit rejects broad novelty for multidimensional benchmarking, relevance/invariance contrasts or exact probabilistic scoring. Retain this instrument as reusable measurement code. Before pursuing a separate benchmark, establish a narrower gap, a reproducible non-goal model finding and incremental diagnostic value over fair proper-loss and difficulty baselines on independent worlds or decisions.

## Reproduction and artifacts

From this branch, use new output directories:

```sh
python -m pytest -q tests/test_paperc.py
python -m wf.research.paperc generate DATA
python -m wf.research.paperc baselines DATA SCORED
```

No model dependencies are needed for these commands. The code refuses baseline scoring from modified source or specification files. The scorer compares current source and specification hashes against the input generation manifest; a later results-only commit does not change those hashes. Timings and timed-manifest hashes change between runs; substantive data, predictions and metrics are deterministic.

- [Metrics](pilot/metrics.json), [generated report](pilot/report.md), [run manifest](pilot/manifest.json), [release checksums](pilot/SHA256SUMS).
- [Complete generated corpus](pilot/data.tar.gz) and [complete baseline outputs](pilot/baselines.tar.gz). Both use relative archive paths and omit host/user metadata.
- [Methodology](framework.md), [design](experimental_design.md), [implementation contract](../../../wf/research/paperc/README.md), [validation record](validation.md).

Verify release checksums before extracting. Each extracted directory contains its own checksum list. Numeric results in the metrics take precedence over rounded prose.
