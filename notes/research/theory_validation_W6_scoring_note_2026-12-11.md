# Scoring note for W7's tagged predictions about W6

**Written 2026-12-11 07:14 EST, before any W6 result was read.** W6 was already submitted. We read W6's frozen design and its
scoring code (`research/W6-scratch` at cb230cd, tag `research-W6-design-frozen-2026-12-11`) and opened none of its outputs. The
design itself reports competence figures from its sizing runs (same-information, random-tester and goal-free models only);
those were seen. The predictions (tag `research-W7-W6-predictions-2026-12-11`) and the addendum in
`theory_hypotheses_program.md`, section 4.1, are unchanged.

## 1. W6's scoring code follows the rules

- **W6-2 is one-sided, and W6 has it right.** The tagged text predicts no mean shift *above* 0.05, so only an interval wholly
  above +0.05 contradicts it. An interval wholly below −0.05 is "not determined", as coded, and should be reported beside it.
- **W6-1, W6-3 and W6-4** match the addendum.
- **Combining cells.** The code scores W6-2 per arm and type, and W6-3 in two parts, with no overall reading. Per generator,
  the prediction holds only if every cell or part holds, and is contradicted if any is. Otherwise, or if a cell has no data, it is not determined.

## 2. What the goal-free start changes

We made the predictions after reading W6's first version, in which every model was trained from random weights. Version 3 first trains
each model on goal-free data rich in retries, reported locks and carried objects. The tag names "W6's primary condition", so scoring
the goal-free start is right, but it is a different learner from the one we had in mind.

| Prediction | Still scored as written? | What it can now show |
|---|---|---|
| W6-1 (locks above retries above carried) | yes | Its reason is gone: the order was expected because the privileged data hold few locks and retries, and the goal-free data now supply many. If it fails, that is not evidence against kind-specific misreading. |
| W6-2 (no shift without an excess) | yes | Easier to meet, so weaker support, above all at the uninformative generator. At the informative one it can still fail, if the justified use of the task spills over. |
| W6-3 (carried: no shift, negative nats) | yes | The shift part is easier to meet. The negative sign is unaffected and is the most informative of the four. |
| W6-4 (more exploration: smaller retry shift) | yes, if the expansion runs | As W6-1: both shifts may be near zero, so "not determined" is likely and says little. |

**The random start** is a sensitivity check only. It lacks the arms W6-4 needs and all but the replayed arm for W6-2. W6's
sizing runs also found that models trained from random weights on same-information or random-tester data read settled histories poorly, so a match there would not count as support.
