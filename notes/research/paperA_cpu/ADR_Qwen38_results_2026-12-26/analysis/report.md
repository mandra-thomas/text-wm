# Qwen3.8-27B analysis record

The [results note](../../ADR_Qwen38_results_2026-12-26.md) explains the experiment and the admission and calibration decisions. **Every row below is not assessable.** The numbers document the frozen computations. They do not support a positive, negative or negligible effect claim.

The first three rows use a task that signals the compartment contents. The last three use a task chosen independently by a fair coin. “Matching” names the object whose delivery is being predicted. “Other” names its alternative. The neutral reference leaves the task to be announced under the corresponding assignment rule. The residual is the model’s open delivery forecast minus the forecast implied by its own belief and its neutral predictions with the state supplied. Both assignment rules use the stated-state delivery predictions from the informative task’s neutral line. This assumes those predictions transfer to the independent task condition. Slopes measure how this residual changes per unit of the stated stocked-minus-empty probability difference. Other entries use probability units.

Estimates are means over 418 target objects, after averaging the two families of each object. Parentheses give 95% percentile intervals from 10,000 whole-target bootstrap samples with seed 20261222. Each contrast uses the same resampled targets. The neutral splits are prespecified secondary summaries. The primary family and the independent-task family each apply Holm correction over three tests, assigning a test probability of one to an unassessable comparison for this correction.

| Contrast | Matching minus other | Matching minus neutral | Other minus neutral |
|---|---:|---:|---:|
| H1 — Residual slope across rules | −0.02188 (−0.02453 to −0.01924) | −0.05440 (−0.05648 to −0.05234) | −0.03252 (−0.03493 to −0.03016) |
| H2 — Residual where the state is irrelevant | 0.25190 (0.24877 to 0.25507) | 0.04793 (0.04588 to 0.04998) | −0.20397 (−0.20759 to −0.20041) |
| H3 — Residual in the strongest reversed mode | 0.18863 (0.18527 to 0.19212) | 0.10224 (0.09924 to 0.10521) | −0.08639 (−0.09019 to −0.08264) |
| U-B — Belief shift | 0.31090 (0.30820 to 0.31353) | 0.13397 (0.13223 to 0.13570) | −0.17693 (−0.17954 to −0.17428) |
| U-R — Mean residual across modes | 0.33899 (0.33554 to 0.34252) | 0.13966 (0.13771 to 0.14162) | −0.19933 (−0.20280 to −0.19592) |
| U-S — Residual slope across rules | −0.17790 (−0.18269 to −0.17299) | −0.07151 (−0.07415 to −0.06882) | 0.10639 (0.10255 to 0.11020) |

The belief check (KB) failed for all six comparisons. The direction check (KG-SIGN) also failed for every comparison requiring it, which excludes only the random-task belief shift. Flatness (KG-NULL) additionally failed for H2 and U-R. The stated-rule versions of H1 through H3 remain not assessable. The secondary sign tier is inapplicable because the magnitude check passed. The [full metrics](original.json) retain all margins, alternative references, 90% intervals, and multiplicity decisions.

## Sensitivity and integrity

All six additional sensitivity checks failed. They constrain when a small estimate could be called negligible. None can override the development checks.

| Sensitivity check | Estimate and 95% interval | Required bound |
|---|---:|---|
| CS-H1 — Implied slope for the informative task | 0.13216 (0.12963 to 0.13469) | Lower bound at least 0.40000 |
| CS-a — Response to the stated prior in the strongest positive mode | 0.06454 (0.06287 to 0.06619) | Lower bound at least 0.20000 |
| CS-a8 — Response to the stated prior in the strongest reversed mode | 0.00167 (0.00037 to 0.00299) | Upper bound at most −0.20000 |
| CS-Q8 — Implied reversal using measured conditional predictions | −0.08851 (−0.09058 to −0.08645) | Upper bound at most −0.20000 |
| CS-Q8st — Implied reversal using the given rule | −0.10603 (−0.10766 to −0.10442) | Upper bound at most −0.20000 |
| CS-B — Belief response to the stated prior | 0.12272 (0.12070 to 0.12472) | Lower bound at least 0.20000 |

The maximum absolute difference for duplicate prompts was zero nats on development and zero for the confirmation target means. The [warning record](original_warnings.json) lists no undefined numerical fields, audit caution or integrity hold. The [eligibility record](../eligibility/status.json) lists the failed gates. The [decision receipt](../receipts/lock.json) records the original-only route. No prediction table was locked or evaluated. The [release receipt](../receipts/release.json) binds the results to that decision via the [analysis checksums](checksums.json).

## Source records and reproduction

All 883 files under [scores](../scores/qwen3.8-27b/) are byte-identical copies. The [sealed manifest](../SEALED_SHA256SUMS) covers 877 files. The [input inventory](../eligibility/input_hashes.json) covers 875 of these, excluding the two timing logs. The six additional smoke files, including the smoke token check, remain separate from the analysis and gate inputs. The [scoring metadata](../scores/qwen3.8-27b/conf/run_meta.json) and [analysis provenance](../eligibility/provenance.json) identify the pinned revision and run identifiers. The prior public development failures for Qwen3-8B and Mistral were known before this extension. The [exposure receipt](../receipts/exposure.json) binds the reviewed implementation and prepared split. The source manifest, inventory, eligibility and release were recorded in that order.

The original scoring and analysis code is at `6339ae42b9e8f0d7f143747e0a6b6128503e9b18`. The secondary eligibility code is at `70af2d20dd0789a4978b5f34a612f2bd00369c9c`. The original analysis can be reproduced from the repository root on this results branch using Linux x86-64, glibc 2.34, Python 3.11.18 and NumPy 2.4.6, with one numerical thread. Compare numerical outputs in the matching environment.

```sh
package=notes/research/paperA_cpu/ADR_Qwen38_results_2026-12-26
(cd "$package" && sha256sum --quiet -c SHA256SUMS && sha256sum --quiet -c SEALED_SHA256SUMS)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m wf.research.adr.analysis --model qwen3.8-27b \
  --root "$package/scores" --out /tmp/ADR_Qwen38_replay.json
cmp /tmp/ADR_Qwen38_replay.json "$package/analysis/original.json"
```

**Recovery and numerical reproducibility.** After a scheduler interruption, the original collector finished in one-shot mode. A separate launcher verified that collector receipt, bound the externally recorded manifest digest before inventory, and resumed the original isolated analysis for this model only. The unchanged Linux validator accepted the stored gates twice, at eligibility and at release. The subsequent macOS replay with Python 3.14 and NumPy 2.4.6 refused exact equality. Only the mean and lower 95% bound for KG-MAG differed, each by one floating-point step. Every decision agreed. The original values and equality check are unchanged. An independent calculation from the response codes reproduced all six contrasts, both neutral comparisons for each, and their 90% and 95% intervals.
