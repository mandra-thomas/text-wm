# X34 v2 in plain words (DRAFT, 2026-12-13)

**Status: NOT frozen. NOT approved. Nothing has been run on a GPU.** No score of any kind was opened to write this,
and the X34 practice competence readings remain sealed. The design is incomplete; `X34v2_HANDOFF.md` lists what
remains. The two independent reviews (method, implementation) have **not** been done yet.

## What it tests

Language models used as world models raise their predicted success for an action when the stated goal names the
action's object, even when the goal carries no information about the outcome. The program's working explanation is
that the model treats the goal as a hint of success, and leans on it most when the history has not already settled
the outcome. X34 v2 asks whether that explanation predicts **where** the effect appears.

The main new test is in BabyAI, a grid world run by a simulator unrelated to the text-game engines used so far. It
compares two kinds of item:

- **Settled items.** The last observation shows that the object is not directly in front of the agent, so "pick up
  the X" must fail.
- **Uncertain items.** The agent faces a cell it has never seen, so whether X is there is a matter of chance. The
  exact chance can be computed from the world generator, and it does not depend on the goal.

The explanation predicts a larger goal effect on uncertain items than on settled ones, and no reversal anywhere.

## What it can conclude

- Whether, for models that pass the competence and calibration gates, the goal effect on uncertain items exceeds the
  effect on settled failures in BabyAI. The comparison is against exact references.
- Whether the effect on settled failures appears in an engine unrelated to TextWorld's.

## What it cannot conclude

- Why environments differ. They differ in many ways at once.
- Anything about the training-data explanation (coupling) for off-the-shelf models. Their training data are unknown;
  only the house-world studies test that.
- That the interaction is absent. The power simulation shows that an "about zero" reading of it is mostly
  unreachable at the planned sizes, so the test can support the explanation, or count against it through a negative
  reading, but rarely show "no difference".

## Gates (computed under the neutral goal line only)

- **Competence.** Successes are separated from failures with an AUC of at least 0.70, as in v1.
- **Calibration on uncertain items.** Predictions beat a constant guess in log score.
- **v1's remaining gates, unchanged.** The yes/no validity gate, non-degeneracy and completeness.

No gate is relaxed after data.

## Power and cost (draft)

**Power.** At 300 worlds per class, a 0.3-nat difference between uncertain and settled items is detected 31% to 88%
of the time for models with per-item spread near 1 nat. For Qwen3-8B, whose spread is about 4.9 nats in X2's
committed metrics, it is detected rarely. The test's scale must therefore be decided before any freeze (open
decision), and 600 worlds per class look necessary.

**Cost.** The only committed throughput record is the X34 practice job: 28 minutes on one L40S for four models, 0.47
GPU-h. From it, a minimal BabyAI v2 for four models is at most about 2.1 GPU-h, and a full version about 6 to 8 GPU-h.
These figures are upper-bound estimates, to be recomputed from exact item counts.

## What needs the owner

- Whether to run anything. Cluster access ends on 17 December, and no later compute is authorized.
- The scale for the uncertain-item tests (standardized, or nats with per-model margins).
- Whether the uncertain-item tests are confirmatory or exploratory.
- The v1 choice between designed and cue-balanced constructions, which is still open.
