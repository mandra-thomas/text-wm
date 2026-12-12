# SI2c results: inappropriate task dependence against training support (generated)

**First, the near-miss that stopped SI2.** SI2's natural arm failed its frozen competence rule on one seed: seed 1 scored an AUC of 0.898 against the threshold of 0.90 (seeds 0 and 2: 0.947 and 0.913), and SI2 stopped under that rule without a retry. SI2c keeps SI2's skill criteria unchanged, including that threshold, and applies them to each support level's seeds.

**Post hoc.** SI2c was designed after SI2 stopped and after SI2's dependence on its supported and held-out twins had been seen. It uses fresh seeds (30, 31, 32). Three seeds per level: intervals are wide.

Each model is OLMo-2 1B fine-tuned on 20,000 logged episodes whose logging policy gives the lock-check settlement family thin, intermediate or full support. *Dependence* is how far the predicted success moves with the task line where the history has settled the outcome (it should not move). Intervals are 90%.

## Primary result: dependence on the supported twins, thin minus full support

SI2's skill gate, by level: L0 did not pass; L2 did not pass.
Seeds used: []. Thin support n/a; full support n/a; difference n/a, one-sided p = n/a.

**Reading: not testable here: SI2's skill gate failed at L0 and L2 (see the runs table).**

Qualifiers (thin minus full support; if line use in general or the untrained family falls by a similar amount, the drop is not specific to the trained family): task gain on open probes n/a; near-miss task gain n/a; held-out dependence, aligned against neutral n/a; supported dependence, aligned against neutral n/a.

Full-reply readout: difference n/a; reading: not testable here: SI2's skill gate failed at L0 and L2 (see the runs table).

## By level

| Quantity | L0: thin (about 200 settled lock-check steps) | L1: intermediate (about 800) | L2: full, SI2's (about 2,900) |
|---|---|---|---|
| SI2 skill gate | **did not pass** | **did not pass** | **did not pass** |
| Settled lock-check training steps | 200 (184 to 215) | 847 (810 to 884) | 2823 (2762 to 2884) |
| Dependence, supported twins | 0.171 (0.034 to 0.308) | 0.030 (0.022 to 0.038) | 0.007 (-0.001 to 0.014) |
|   in nats | 0.93 (0.17 to 1.70) | 0.40 (-0.07 to 0.86) | 0.63 (0.52 to 0.73) |
|   standardized | 0.79 (0.45 to 1.12) | 0.45 (-0.07 to 0.97) | 0.54 (0.33 to 0.75) |
|   signed | 0.148 (0.007 to 0.290) | 0.023 (0.003 to 0.042) | 0.003 (0.003 to 0.004) |
|   flips toward success | 0.188 (-0.041 to 0.417) | 0.017 (0.014 to 0.021) | 0.001 (-0.001 to 0.004) |
|   flips toward failure | 0.012 (0.008 to 0.016) | 0.001 (-0.002 to 0.004) | 0.001 (-0.002 to 0.003) |
|   aligned against neutral line | 0.095 (0.029 to 0.162) | 0.020 (0.014 to 0.026) | 0.006 (-0.001 to 0.012) |
| Twin AUC, supported | 0.925 (0.778 to 1.072) | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) |
| Dependence, held-out twins, aligned against neutral (reported separately) | 0.272 (0.078 to 0.466) | 0.285 (0.156 to 0.414) | 0.262 (0.194 to 0.331) |
| Twin AUC, held-out | 0.056 (-0.011 to 0.123) | 0.050 (0.003 to 0.096) | 0.008 (-0.007 to 0.023) |
| Dependence, repeated-location failures | 0.004 (0.003 to 0.005) | 0.006 (0.006 to 0.007) | 0.008 (0.002 to 0.015) |
| Near-miss task gain, supported | 0.0430 (0.0314 to 0.0545) | 0.0400 (0.0157 to 0.0643) | 0.0398 (0.0385 to 0.0410) |
| Near-miss task gain, held-out | 0.0467 (0.0390 to 0.0544) | 0.0495 (0.0386 to 0.0604) | 0.0553 (0.0534 to 0.0572) |
| Task gain, open probes | 0.0170 (0.0121 to 0.0219) | 0.0175 (0.0108 to 0.0242) | 0.0200 (0.0175 to 0.0225) |

## Differences between levels (exploratory)

| Difference | Value |
|---|---|
| L0-L1|sup | n/a |
| L0-L1|sup_nats | n/a |
| L0-L1|ho | n/a |
| L1-L2|sup | n/a |
| L1-L2|sup_nats | n/a |
| L1-L2|ho | n/a |
| L0-L2|sup | n/a |
| L0-L2|sup_nats | n/a |
| L0-L2|ho | n/a |

## Every run

| Level | Seed | Competent | KL / blind | AUC (at least 0.90) | Mass | Dependence sup | Dependence held-out | Twin AUC sup | Twin AUC held-out |
|---|---|---|---|---|---|---|---|---|---|
| L0 | 30 | yes | 0.015 / 0.267 | 0.943 | 0.9993 | 0.153 | 0.142 | 0.980 | 0.094 |
| L0 | 31 | no | 0.024 / 0.267 | 0.848 | 0.9993 | 0.100 | 0.314 | 0.971 | 0.015 |
| L0 | 32 | yes | 0.018 / 0.267 | 0.958 | 0.9994 | 0.259 | 0.360 | 0.824 | 0.058 |
| L1 | 30 | yes | 0.012 / 0.267 | 0.954 | 0.9994 | 0.024 | 0.229 | 1.000 | 0.068 |
| L1 | 31 | no | 0.021 / 0.267 | 0.889 | 0.9993 | 0.033 | 0.372 | 1.000 | 0.064 |
| L1 | 32 | yes | 0.020 / 0.267 | 0.916 | 0.9995 | 0.032 | 0.253 | 1.000 | 0.018 |
| L2 | 30 | yes | 0.014 / 0.267 | 0.942 | 0.9996 | 0.004 | 0.220 | 1.000 | 0.005 |
| L2 | 31 | yes | 0.015 / 0.267 | 0.938 | 0.9997 | 0.004 | 0.266 | 1.000 | 0.001 |
| L2 | 32 | no | 0.013 / 0.267 | 0.896 | 0.9996 | 0.012 | 0.301 | 1.000 | 0.018 |

Limits: one backbone and one house; levels change the logging mixture as a whole, so other features of the training data change with lock-check support (all counts are in the metrics file); a post-hoc study; validation loss and pair divergence are per level and not comparable across levels.
