# Task cues, decision thresholds and prerequisite order

How much can a change in task wording move an outcome prediction? When does this movement affect an action? These retrospective checks separate the score, the rule for acting on it and the order in which the agent considers proposals. The analyses reuse previously examined records. They provide no new model inference or independent confirmation.

## Naming the action object

In [300 later-step failures](decision_supplements_2026-12-25/readouts/README.md), listing the action object as a word increased the success score relative to listing an absent control object. On Qwen3-8B in plain text this shift was 94.7% of the matching versus other-object task difference for the first reply token and 99.8% for yes/no. For Llama-3.1-8B in chat it was 44.0% for yes/no. This subset has no neutral reference. The ratios compare prompt changes and cannot allocate a causal share to naming.

## A task cue that changes meaning

In [96 matched household families](decision_supplements_2026-12-25/house/README.md), the rule for assigning tasks sometimes made a matching objective evidence that the object was absent. Before inspection, Gemma-4-31B-it and Qwen3.8-27B earned 0.700 under positive 90/10 assignment, 0.49583 and 0.32083 respectively under reversal, and 0.500 under neutral exploration. Both passed the full practice checks. The report gives all seven checkpoints separately and identifies failed checks. The release covers 84 primary reward cells, alternative payoffs, fitted cutoffs and the effect of rounding. The [additional reply and state checks](decision_supplements_2026-12-25/readouts/README.md) show where conclusions depend on the scoring method.

## Proposal order in crafting

In [60 simulator games](decision_supplements_2026-12-25/order/README.md), trying prerequisites first saved 11.22 interactions on average and always attained the shortest path. Both orders finished every game without a verifier. A separate replay of 552 scored menus across 81 games measured one action followed by optimal continuation. Prerequisite-first reduced Qwen3.5-9B’s estimated cost under both omission and display of the objective. Its additional benefit under display was uncertain when the cutoffs were refitted. Gemma-4-31B-it showed no clear benefit under either prompt. This replay cannot establish the whole-game effect of a scored policy.

## Reproduce the public checks

From the repository root with Python 3.10 or later, NumPy and SciPy installed, run

```sh
python -B notes/research/decision_supplements_2026-12-25/verify.py
```

The [manifest](decision_supplements_2026-12-25/SHA256SUMS) covers the report, code, de-identified inputs and results. The reference environment used Python 3.14.3, NumPy 2.4.6 and SciPy 1.18.1. The order check reconstructs paths from recorded chain shapes and verifies the released aggregate estimates. Refitting from raw menu scores requires separate access to the original inputs. The simulator and the household score checks can run offline.

The [decision verification](decision_verification_results_2026-12-25.md) and [calibration analyses](calibration_decisions_results_2026-12-25.md) share some source observations. The [cross-model comparison](https://github.com/mandra-thomas/text-wm/blob/4f5e835af02b14b08baa7d3b876806a32e1c498f/notes/research/cross_model_results_2026-12-25.md) reports additional episode bounds. Treat these overlapping analyses as complementary checks.
