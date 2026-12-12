# DK deviations (dated, append-only; written before the affected output is read)

## DK-D1, 2026-12-12 07:40 EST: post hoc descriptive of per-item dissociation counts

**What was seen first.** The frozen report (job 7702965) shows, for P on retry probes, high split-half reliability of
the item dissociation rate (0.92 LR1, 0.85 LR9) and a permutation p of 0.0005, but no item passing the per-item
binomial test with Benjamini-Hochberg (a lone item needs 12 of 12 seeds). The frozen output does not show how many
seeds each item is dissociated in, so it cannot say whether some items come close.

**What is added (descriptive, post hoc, no reading).** `scripts/research/DK_posthoc_itemcounts.py`, using the frozen
library unchanged: for each arm, world and type, the number of distinct items dissociated in exactly k of the n seeds
(k = 0..n), the largest k, the number of items with k at least n - 2 (10 of 12), and, for P on retry probes, the items
with the largest k with their histories and their mean registration, goal effect and aligned probability. Also the
mean history length of items dissociated in at least half of the seeds against the rest. No test, no wording; it
changes no frozen output. Run on ICE CPU; output `DK/out/posthoc/itemcounts.json`, copied to
`notes/research/DK_analysis/DK_posthoc_itemcounts.json`.
