# ADR development results for Mistral-7B-Instruct-v0.3

24 December 2026

The action-dependent relevance study asks whether a model changes how it uses a task line when the rules of a machine change. A stocked compartment can make the machine more likely to dispense an object, make no difference, or make it less likely. To interpret a task effect, the study first checks whether the model can use the response codes and follow simple rules without a task.

**Mistral failed two development checks.** It assigned too little probability to the permitted codes in two kinds of prompt, and it failed the rule in which the machine dispenses a spare object only when the compartment is empty. The scorer stopped before confirmation. The registered task-effect hypotheses are **not assessable** for this model. The development results cannot tell us whether a task line would have changed its forecasts.

## How the model qualified or failed

The [frozen design, section 5](designs/ADR_action_dependent_relevance.md) requires all four admission checks to pass. The [frozen analysis](ADR_Mistral_results_2026-12-24/analysis/metrics.json) validated 2,112 goal-free prompts from 32 development families and reproduced the [scorer’s decisions](ADR_Mistral_results_2026-12-24/source/mistral-7b-v0.3/gates.json).

| Admission check | Mistral development result |
|---|---|
| Stable single-token response codes (G-TOK) | Passed |
| Probability assigned to the two permitted codes (G-MASS) | Failed for both types of output forecast |
| Following each of the two letter assignments under the usual rule (G-MAP) | Passed both assignments |
| Following the usual and reversed deterministic rules (G-DET) | Passed the usual rule and failed the reversed rule |

The two-code check adds the probabilities of the two allowed letters at the answer position. The median must reach 0.5 for **each** kind of prompt. The [recorded medians](ADR_Mistral_results_2026-12-24/analysis/metrics.json) were 0.695134 when predicting the compartment contents, 0.499359 when forecasting the output with the contents hidden, and 0.377871 when forecasting it with the contents stated. Even the closer of the two output medians fell below the threshold.

For the deterministic checks, the model was told whether the compartment was stocked. The analysis measured the log odds of the code for dispensing the object against the code for dispensing nothing, averaging over the two letter assignments. It then compared the state that guarantees the object with the state that guarantees nothing. A positive difference favors the correct direction under either rule. Each rule requires a positive difference in at least 27 of 32 families, a mean above one nat and a 95% confidence interval with a lower bound above zero.

| Rule and order of comparison | Families with a positive difference | Mean difference in nats | 95% interval across families in nats |
|---|---:|---:|---:|
| Usual, stocked minus empty | 32 of 32 | 20.108 | 19.372 to 20.845 |
| Reversed, empty minus stocked | 0 of 32 | −4.145 | −4.907 to −3.384 |

The [format audit](ADR_Mistral_results_2026-12-24/source/mistral-7b-v0.3/audit.json) separately checked what the model generated when free to answer. Only 31 of 64 continuations began with a permitted letter, triggering the descriptive “format caution” label. This audit did not determine admission. Additional checks of belief sensitivity to a stated base rate and of the direction, magnitude and zero point of the machine’s probability rules also failed. These checks govern which hypotheses an admitted model could test. None supplies a task-effect estimate here.

## Reproduction

The [source package](ADR_Mistral_results_2026-12-24/source/mistral-7b-v0.3/) contains all 44 original development, audit, gate and smoke files, verified byte for byte against the scoring machine’s SHA-256 hashes. The earlier [smoke check](ADR_Mistral_results_2026-12-24/source/mistral-7b-v0.3/smoke/smoke.json) passed. Its files are included only for provenance. The frozen analysis excludes smoke records. The [run metadata](ADR_Mistral_results_2026-12-24/source/mistral-7b-v0.3/dev/run_meta.json) identifies the model revision and scoring environment.

Scoring and analysis used commit `6339ae42b9e8f0d7f143747e0a6b6128503e9b18`, tagged `research-ADR-action-dependent-relevance-params-2026-12-23`. To reproduce the analysis from the repository root on this results branch, run the [registered command](designs/ADR_parameters.md) and verify the package.

```sh
package=notes/research/paperA_cpu/ADR_Mistral_results_2026-12-24
python -m wf.research.adr.analysis --model mistral-7b-v0.3 \
  --root "$package/source" --out /tmp/ADR_mistral_dev_metrics.json
cmp /tmp/ADR_mistral_dev_metrics.json "$package/analysis/metrics.json"
(cd "$package" && shasum -a 256 -c SHA256SUMS)
```

The analysis exits successfully with `not admitted (not assessable)`. The [analysis report](ADR_Mistral_results_2026-12-24/analysis/report.md) documents the checks and environment. The [manifest](ADR_Mistral_results_2026-12-24/SHA256SUMS) covers the source records, metrics and report.
