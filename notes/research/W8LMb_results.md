# W8LMb results: without the stated rules, Qwen3-8B does not pass the competence gate

**Status and label.** Post hoc and exploratory: one model (Qwen3-8B) and one format (X2's, with thinking off, so the
template writes an empty think block). The design was frozen at `research-W8LMb-design-frozen-2026-12-12` (3958202)
before any rules-free score existed. Every number below is read from the automatic report and metrics in
`run_b/analysis/`, written by job 7703351 at 3958202. Their SHA-256 hashes begin `606ad824` (`metrics_b.json`) and
`bbde0198` (`report_b.md`). Design: [W8LMb_design.md](W8LMb_design.md). Reference study:
[W8LM_results.md](W8LM_results.md).

## 1. What was asked

In W8LM, Qwen3-8B's planner paid no cost for seeing the task line: +0.1 points, with a 90% interval of −0.3 to +0.4. That
prompt stated every rule of the house. W8LMb asks whether that zero was due to the stated rules. It repeats W8LM with one
change: the system message keeps its two role sentences and drops "Rules of the house:" and the seven rule lines (the diff
is in the design, section 2). Everything else is W8LM's, unchanged:

- the planner and the house;
- the same 1,000 paired episodes;
- the exact-probability oracle and the goal-free control;
- the scorer, the readout and the competence criteria.

The design pre-specified that Qwen is first re-gated on the rules-free prompt. Its calibration map is fitted on its own
rules-free probes asked without the task line, and it is judged by W8LM's criteria. If it fails, that is the result and
the study stops.

## 2. Result: not competent, by a narrow margin

The pre-specified outcome, as the report printed it: **"not competent: without stated rules Qwen3-8B is not a competent
world model here (failed: settled)".**

The competence criteria were judged on the held-out half of B's 1,200 LR9 probes, asked without the task line:

| Criterion | Rules stated (W8LM) | Rules free (W8LMb) | Threshold |
|---|---|---|---|
| Settled-failure AUC: takes that could work ranked above settled failures | 0.844 | **0.742** | at least 0.75 |
| Ranking AUC: likely takes ranked above unlikely ones | 1.000 | 0.991 | at least 0.75 |
| Median answer mass, p(Yes) + p(No) | 0.56 | 1.00 | at least 0.5 |
| Calibration map fitted, positive slope | yes (slope 0.35) | yes (slope 0.14) | required |
| Spearman correlation with the exact probability, live takes | 0.75 | 0.82 | (reported only) |

Without the rules, Qwen answers cleanly in the yes/no format: its answer mass rises from 0.56 to 1.00. It still ranks
seen-box takes far above unseen ones. But it separates settled failures (a retried failed take, a take from a box
reported locked, or the goal seen in another box) less well from takes that could still work: an AUC of 0.742 against
0.844. That falls 0.008 below the gate's threshold. So stating the rules mainly helped Qwen apply them to settled
failures, at a cost in answer format. Without them it falls just short on the criterion that matters most for a planner
facing settled failures.

**The study stops here, as pre-specified.** The gate did not pass. The main stage started, found no passing gate, and did
no work, so no closed-loop episode with the rules-free prompt exists. The planner question asked whether the zero cost
was due to the stated rules. The pre-specified outcome table has no row "cost appears" or "no cost" here, so that
question is **not answered**.

## 3. A second failed criterion, and how near the threshold is

The gate's pipeline check, which compares the fast cached scorer with whole-prompt scoring, also failed for the rules-free
prompt. The median difference was 0.31 nats against W8's tolerance of 0.25, with a correlation of 0.9996. This is the same
bf16 rounding noise diagnosed in W8LM's deviation D1: there an fp32 run showed the two scorers agree to 0.00024 nats.

This check does not change the outcome, which is read from competence first. Even if the check had passed, the competence
failure would still have stopped the gate.

It does bear on how firmly the 0.742 should be read. Competence is computed from the bf16 cached scores, the same
scores the planner would have used. The two bf16 scoring paths differ by about 0.3 nats per probe, and 0.742 is 0.008
below the threshold, so a recomputation in fp32 could land on either side of 0.75. The pre-specified rule reads the number
as measured, and this note does too. Whether to check its robustness (for example, the 1,200 probes rescored in fp32, a
few GPU-minutes) is a post hoc decision for the coordinator or owner, made knowing the outcome. Its result could not change
this study's pre-specified reading.

## 4. Checks

- Both runs' job metadata carry the expected prompt hashes: rules free here, rules stated in W8LM run1.
- The oracle records are byte-identical to W8LM's.
- Exposure and the lockstep check passed.
- The smoke ran every stage: readout, probes, calibration, competence and smoke loops (0.42 s per episode pair, about the
  rules-stated speed).

## 5. What it means, and what it does not

- **What it shows:** without the stated rules, Qwen3-8B, in this format and with this readout, falls just short of W8LM's
  bar for a usable world model in this house. Of the four models W8LM tried, Qwen was the only one to pass with the rules
  stated (settled AUC 0.84), and the stated rules account for its margin.
- **What it does not show:** whether the stated rules protected Qwen's planner from a task-line cost. That question needed
  a competent rules-free model, so it remains open. A rules-free prompt also changes the prompt's length (about 300 to 30
  system tokens) and the task line's position, so even the competence difference cannot be attributed to the rules'
  content alone.

**Compute.** The GPU job ran for 1 min 23 s on an L40S, about 0.03 GPU-h. Of the 0.5 GPU-h reserved, 0.47 has been
released. Runs and job IDs are in [W8LM_runs.md](W8LM_runs.md).
