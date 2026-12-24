# Qwen3.5-9B analysis record

The [results note](../../ADR_Qwen35_results_2026-12-24.md) explains the experiment and the admission and calibration decisions. **Every row below is not assessable.** The numbers document the frozen computations. They do not support a positive, negative or negligible effect claim.

The first three rows use a task that signals the compartment contents. The last three use a task chosen independently by a fair coin. “Matching” names the object whose delivery is being predicted. “Other” names its alternative. The neutral reference leaves the task to be announced under the corresponding assignment rule. The residual is the model’s open delivery forecast minus the forecast implied by its own belief and its neutral predictions with the state supplied. Slopes measure how this residual changes per unit of the stated stocked-minus-empty probability difference. Other entries use probability units.

Estimates are means over 418 target objects, after averaging the two families of each object. Parentheses give 95% percentile intervals from 10,000 whole-target bootstrap samples with seed 20261222. Each contrast uses the same resampled targets. The neutral splits are prespecified secondary summaries. The primary family and the independent-task family each apply Holm correction over three tests, assigning a test probability of one to an unassessable comparison for this correction.

| Contrast | Matching minus other | Matching minus neutral | Other minus neutral |
|---|---:|---:|---:|
| H1 — Residual slope across rules | −0.02131 (−0.02367 to −0.01904) | −0.02630 (−0.02907 to −0.02355) | −0.00499 (−0.00736 to −0.00269) |
| H2 — Residual where the state is irrelevant | 0.09915 (0.09484 to 0.10365) | 0.05073 (0.04684 to 0.05475) | −0.04841 (−0.05312 to −0.04378) |
| H3 — Residual in the strongest reversed mode | 0.11659 (0.11318 to 0.12010) | 0.07197 (0.06948 to 0.07455) | −0.04462 (−0.04786 to −0.04143) |
| U-B — Belief shift | 0.35900 (0.35299 to 0.36521) | 0.27149 (0.26834 to 0.27471) | −0.08752 (−0.09277 to −0.08220) |
| U-R — Mean residual across modes | 0.23652 (0.23087 to 0.24210) | 0.09598 (0.09252 to 0.09944) | −0.14054 (−0.14521 to −0.13587) |
| U-S — Residual slope across rules | 0.02230 (0.01903 to 0.02562) | 0.00850 (0.00572 to 0.01119) | −0.01380 (−0.01633 to −0.01128) |

KB failed for all six rows. KG-SIGN and KG-MAG also failed for every row except U-B. KG-NULL additionally failed for H2 and U-R. The stated-rule versions of H1 to H3 and the secondary sign tier remain not assessable. [Full metrics](original.json) include the alternative references, 90% intervals, qualifiers, secondary cue comparisons, and exact decisions.

## Sensitivity and integrity

All six additional sensitivity checks failed. They constrain when a small estimate could be called negligible. None can override the development checks.

| Sensitivity check | Estimate and 95% interval | Required bound |
|---|---:|---|
| CS-H1 — Implied slope for the informative task | 0.03283 (0.03169 to 0.03399) | Lower bound at least 0.40000 |
| CS-a — Response to the stated prior in the strongest positive mode | 0.08013 (0.07765 to 0.08265) | Lower bound at least 0.20000 |
| CS-a8 — Response to the stated prior in the strongest reversed mode | 0.01947 (0.01793 to 0.02098) | Upper bound at most −0.20000 |
| CS-Q8 — Implied reversal using measured conditional predictions | 0.01818 (0.01701 to 0.01936) | Upper bound at most −0.20000 |
| CS-Q8st — Implied reversal using the given rule | −0.08637 (−0.08859 to −0.08410) | Upper bound at most −0.20000 |
| CS-B — Belief response to the stated prior | 0.05673 (0.05494 to 0.05850) | Lower bound at least 0.20000 |

The maximum absolute difference for duplicate prompts was zero nats on development and zero for the confirmation target means. The [warning record](original_warnings.json) lists no undefined numerical fields, audit caution or integrity hold. The [eligibility record](../eligibility/status.json) lists the failed gates. The [decision receipt](../receipts/lock.json) records the original-only route. No prediction table was locked or evaluated. The [release receipt](../receipts/release.json) binds the results to that decision via the [analysis checksums](checksums.json).

## Source records and reproduction

All 883 files under [scores](../scores/qwen3.5-9b/) are byte-identical copies. The [sealed manifest](../SEALED_SHA256SUMS) covers 877 files. The [input inventory](../eligibility/input_hashes.json) covers 875 of these, excluding the two timing logs. The six additional smoke files, including the smoke token check, remain separate from the analysis and gate inputs. The [scoring metadata](../scores/qwen3.5-9b/conf/run_meta.json) and [analysis provenance](../eligibility/provenance.json) identify the pinned revision and run identifiers. The prior public development failures for Qwen3-8B and Mistral were known before this extension. The [exposure receipt](../receipts/exposure.json) binds the reviewed implementation and prepared split. The source manifest, inventory, eligibility and release were recorded in that order.

The original scoring and analysis code is at `6339ae42b9e8f0d7f143747e0a6b6128503e9b18`. The secondary eligibility code is at `70af2d20dd0789a4978b5f34a612f2bd00369c9c`. The original analysis can be reproduced from the repository root on this results branch using Linux x86-64, glibc 2.34, Python 3.11.18 and NumPy 2.4.6, with one numerical thread. Compare numerical outputs in the matching environment.

```sh
package=notes/research/paperA_cpu/ADR_Qwen35_results_2026-12-24
(cd "$package" && sha256sum --quiet -c SHA256SUMS && sha256sum --quiet -c SEALED_SHA256SUMS)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m wf.research.adr.analysis --model qwen3.5-9b \
  --root "$package/scores" --out /tmp/ADR_Qwen35_replay.json
cmp /tmp/ADR_Qwen35_replay.json "$package/analysis/original.json"
```

**Portability limitation.** The frozen loader checks exact equality of the recomputed development gates. It passed again on the original Linux environment. In a separate macOS check with Python 3.14.3 and NumPy 2.4.6, the KG-MAG mean and its two interval bounds each differed by one floating-point step. All other fields, including every decision, agreed. The loader refused that replay as designed. No stored value or equality check was changed.
