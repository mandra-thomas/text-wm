# Identical-question score and generation comparison for gemma

All 384 original messages across 32 houses passed historical score replay. Generation used the same input token IDs as scoring. Greedy first tokens matched the archived highest-probability token on all items. There were 364 strict binary replies and 20 length cutoffs. The two readouts share the question, checkpoint and immediate configuration. See the aggregate tables in metrics.json for all three rules, ties, unresolved items, sensitivity analysis and payoffs.

| Readout | Correct joint rankings | Reversed-rule expected payoff |
|---|---:|---:|
| likelihood | 0/32 | 0.4938 |
| generation | 0/32 | 0.5000 |
