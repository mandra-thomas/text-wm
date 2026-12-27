# Supplying the fault posterior on Qwen

This supplementary study used the frozen singleton BF16 scorer on 32 family contexts. Strict directional ties count as incorrect. The metrics include all family values and paired family bootstrap intervals.

| Sensitivity and false-positive rate | Both laws correct without posterior | Both laws correct with posterior | Paired change in fraction |
|---|---:|---:|---:|
| 90% / 10% | 1/32 | 6/32 | 0.156 (0.031 to 0.281) |
| 10% / 90% | 2/32 | 0/32 | -0.062 (-0.156 to 0.000) |

Families correct on both dispatch laws and both diagnostic mechanisms: 0/32 without the posterior and 0/32 with it. Ordinary-diagnostic unsupplied controls were reused after exact input and checkpoint verification.
