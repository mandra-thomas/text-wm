# Programmed checks of fixed-state measurements

All inputs are invented. These checks supply no model estimates or sampling intervals. The first action is infeasible, the second succeeds and the third is infeasible. The planner takes the first score strictly above zero and defaults to the first action if none exceed the cutoff. The reference chooses the second action.

| Change | Mean shift | Mean absolute shift | Corruption | Additional cost |
|---|---:|---:|---:|---:|
| early | 0.167 | 0.167 | 100% | 4.0 |
| late | 0.167 | 0.167 | 0% | 0.0 |
| cancel | 0.000 | 0.333 | 100% | 4.0 |
| zero | 0.000 | 0.000 | 0% | 0.0 |
| cutoff_only | 0.000 | 0.000 | 100% | 4.0 |

A half-unit increase on the first candidate causes four units of regret. The same increase on the third candidate has no effect. In the cancellation case the first and second scores move in opposite directions. The mean is zero even though the selected action becomes infeasible. In the cutoff-only case all scores are unchanged and the cutoff rises to 0.25. Equality fails the strict test and the planner falls back to the first proposal.

The programmed neutral response is twice as steep below zero as above it. An increase of 0.5 score units corresponds to 0.25 evidence units from an initial evidence value of −0.5 and 0.5 units from +0.5. A larger request that would exceed the observed range is left undefined. These are properties of the constructed map.
