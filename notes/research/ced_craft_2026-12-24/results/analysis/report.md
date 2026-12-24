# CED-Craft local-cost prediction and correction

Exploratory reuse of previously opened menus. No executed episode or confirmation claim.

The forecast comparison is the change in mean squared prediction error for signed one-step regret. Negative values favor the named predictor. The contemporaneous model sees both scores. The donor model sees the reference only at evaluation.

Correction differences use a frozen true-task policy, also applied to misleading task lines. The component called context uses that transfer rule. Its own recalibrated swapped comparator is reported separately in the metrics. Lower regret and higher within-menu AUROC favor the correction. Intervals are pointwise game resamples conditional on fits. Full loss comparisons, gross selection events, detector results, supports and control methods are in the metrics file.

## qwen3.5-9b

81 games with 552 logged menus.

| Directed comparison | Donor minus structure | Donor minus zero | Current minus donor |
|---|---:|---:|---:|
| aware-blind | +0.00953 [+0.00070, +0.01791] | +0.02883 [+0.00752, +0.04980] | +0.00339 [-0.01077, +0.01711] |
| swapped-blind | +0.00785 [+0.00170, +0.01381] | +0.00776 [-0.01430, +0.02888] | +0.00142 [-0.02003, +0.02418] |
| neutral-blind | +0.00055 [-0.00253, +0.00319] | +0.00796 [+0.00190, +0.01445] | +0.01235 [+0.00118, +0.02419] |
| aware-neutral | +0.01364 [+0.00534, +0.02175] | +0.03329 [+0.01092, +0.05597] | +0.00829 [-0.01264, +0.02951] |
| swapped-neutral | +0.00554 [-0.00036, +0.01137] | -0.00484 [-0.02635, +0.01566] | +0.01105 [-0.01114, +0.03309] |

For aware, learned-minus-omitted regret was -0.02827 [-0.05036, -0.00593] and learned-minus-context regret was -0.05028 [-0.08737, -0.01373]. The corresponding ranking changes were +0.01286 [+0.00671, +0.01963] and +0.08236 [+0.06691, +0.09871].

For swapped, learned-minus-omitted regret was -0.00030 [-0.01802, +0.01814] and learned-minus-context regret was -0.07459 [-0.11067, -0.03949]. The corresponding ranking changes were -0.00243 [-0.00487, -0.00031] and +0.09753 [+0.07780, +0.11810].

## gemma4-31b-it

81 games with 552 logged menus.

| Directed comparison | Donor minus structure | Donor minus zero | Current minus donor |
|---|---:|---:|---:|
| aware-blind | -0.00055 [-0.00266, +0.00127] | +0.00507 [-0.00125, +0.01088] | +0.00902 [-0.00253, +0.02296] |
| swapped-blind | +0.00356 [+0.00112, +0.00604] | +0.00607 [+0.00196, +0.00938] | -0.01228 [-0.02271, -0.00333] |
| neutral-blind | -0.00316 [-0.00675, -0.00027] | -0.00228 [-0.00870, +0.00301] | -0.00402 [-0.01082, +0.00305] |
| aware-neutral | +0.00106 [-0.00032, +0.00248] | +0.00080 [-0.00438, +0.00556] | -0.00343 [-0.01448, +0.00859] |
| swapped-neutral | +0.00137 [+0.00040, +0.00250] | +0.00233 [+0.00057, +0.00382] | -0.00896 [-0.02039, +0.00098] |

For aware, learned-minus-omitted regret was +0.00000 (interval suppressed) and learned-minus-context regret was -0.00386 [-0.01840, +0.00939]. The corresponding ranking changes were +0.00000 (interval suppressed) and -0.00011 [-0.00103, +0.00069].

For swapped, learned-minus-omitted regret was +0.00000 (interval suppressed) and learned-minus-context regret was -0.02504 [-0.04137, -0.01010]. The corresponding ranking changes were +0.00000 (interval suppressed) and +0.00023 [-0.00080, +0.00126].
