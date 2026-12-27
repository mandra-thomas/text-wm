# Supplying the fault posterior on Gemma

This supplementary study used the frozen singleton BF16 scorer on 32 family contexts. Strict directional ties count as incorrect. The metrics include all family values and paired family bootstrap intervals.

| Sensitivity and false-positive rate | Both laws correct without posterior | Both laws correct with posterior | Paired change in fraction |
|---|---:|---:|---:|
| 90% / 10% | 6/32 | 20/32 | 0.438 (0.219 to 0.656) |
| 10% / 90% | 12/32 | 5/32 | -0.219 (-0.406 to -0.062) |

Families correct on both dispatch laws and both diagnostic mechanisms: 0/32 without the posterior and 2/32 with it. Ordinary-diagnostic unsupplied controls were reused after exact input and checkpoint verification.
