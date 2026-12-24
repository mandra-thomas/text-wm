# CED-Craft local-cost prediction and correction

Synthetic validation only. No empirical model evidence.

The forecast comparison is the change in mean squared prediction error for signed one-step regret. Negative values favor the named predictor. The contemporaneous model sees both scores. The donor model sees the reference only at evaluation.

Correction differences use a frozen true-task policy, also applied to misleading task lines. The component called context uses that transfer rule. Its own recalibrated swapped comparator is reported separately in the metrics. Lower regret and higher within-menu AUROC favor the correction. Intervals are pointwise game resamples conditional on fits. Full loss comparisons, gross selection events, detector results, supports and control methods are in the metrics file.

## qwen3.5-9b

16 games with 32 logged menus.

| Directed comparison | Donor minus structure | Donor minus zero | Current minus donor |
|---|---:|---:|---:|
| aware-blind | +0.08798 [-0.07839, +0.28004] | +0.06503 [-0.25486, +0.38269] | -0.02252 [-0.25381, +0.22282] |
| swapped-blind | +0.04394 [-0.07269, +0.16003] | +0.47870 [+0.12594, +0.90122] | +0.20494 [-0.20288, +0.54728] |
| neutral-blind | +0.04384 [-0.10081, +0.17294] | +0.17022 [-0.00830, +0.37615] | -0.02914 [-0.24099, +0.21292] |
| aware-neutral | +0.00821 [-0.13881, +0.15894] | +0.09792 [-0.12677, +0.33968] | +0.28145 [+0.04305, +0.56682] |
| swapped-neutral | +0.17163 [+0.00695, +0.34776] | +0.31154 [+0.00129, +0.72231] | +0.34604 [-0.21731, +1.02939] |

For aware, learned-minus-omitted regret was +0.00000 [-0.14583, +0.17708] and learned-minus-context regret was -0.22917 [-0.45833, -0.01042]. The corresponding ranking changes were +0.03993 [-0.00000, +0.09028] and +0.22917 [+0.10417, +0.36806].

For swapped, learned-minus-omitted regret was -0.15625 [-0.39583, +0.07292] and learned-minus-context regret was -0.37500 [-0.59375, -0.14583]. The corresponding ranking changes were +0.05382 [+0.01736, +0.08859] and +0.04514 [-0.01562, +0.10590].

## gemma4-31b-it

16 games with 32 logged menus.

| Directed comparison | Donor minus structure | Donor minus zero | Current minus donor |
|---|---:|---:|---:|
| aware-blind | +0.06073 [-0.01037, +0.12413] | +0.09505 [-0.04866, +0.22808] | +0.29699 [+0.04689, +0.58395] |
| swapped-blind | +0.08147 [-0.06327, +0.26987] | +0.10708 [-0.09378, +0.32358] | -0.02730 [-0.22531, +0.17670] |
| neutral-blind | +0.00856 [-0.03178, +0.04790] | +0.07988 [-0.12275, +0.28983] | +0.05754 [-0.06006, +0.16878] |
| aware-neutral | +0.05509 [-0.10585, +0.22723] | +0.50388 [+0.20543, +0.83411] | -0.06087 [-0.28853, +0.16140] |
| swapped-neutral | +0.05449 [-0.08743, +0.19117] | +0.19726 [-0.05820, +0.47565] | +0.38287 [+0.04408, +0.72741] |

For aware, learned-minus-omitted regret was -0.08333 [-0.22917, +0.04167] and learned-minus-context regret was -0.18750 [-0.38542, +0.02083]. The corresponding ranking changes were +0.06250 [+0.01042, +0.13542] and +0.07813 [+0.02604, +0.13368].

For swapped, learned-minus-omitted regret was -0.13542 [-0.31250, +0.03125] and learned-minus-context regret was -0.09375 [-0.35417, +0.17708]. The corresponding ranking changes were +0.10069 [+0.02083, +0.18576] and +0.07812 [+0.02778, +0.13194].
