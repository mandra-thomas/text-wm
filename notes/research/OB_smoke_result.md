# Origin bridge (OB): stopped at the smoke's competence gate (2026-12-15)

**Outcome.** The study stopped before any treatment arm was trained. The frozen rule (design, section 8) is that if
neither smoke run is competent, nothing else runs and the result is reported as a platform limitation of recipe D3 on
this format. Neither run was competent. No goal-line prompt was ever scored, so **OB says nothing about whether the
information structure of the training data produces a goal effect in BabyAI**. It is not a null result on that question.

## What was run

Two copies of Qwen3-1.7B-Base were trained (LoRA, recipe D3: learning rate 3e-4, 2 epochs, 20,000 episodes) on BabyAI
episodes from the same-information player, the arm in which the training data carry no privileged information. They were
scored on 750 practice items with the neutral task line only, so no treatment contrast was seen.

A run is competent if it passes four checks: it separates settled successes from settled failures (AUC); it gives
settled failures a low success probability; it gives settled successes a high one; and it rates "pick up X" at least
1 nat more likely when the cell in front was never shown than when it was shown not to hold X.

| Check | Needed | Seed 1698 | Seed 1699 |
|---|---|---|---|
| Separation of settled successes and failures (AUC) | at least 0.80 | 0.927 | 0.930 |
| Median success probability, settled failures | at most 0.20 | 0.037 | 0.047 |
| Median success probability, settled successes | at least 0.50 | 0.679 | 0.679 |
| Never-shown cell minus settled failure, mean log-odds (nats) | at least 1 | **0.196** | **-0.136** |
| Competent | | no | no |

Both runs finished with no truncation and no token straddling the prefix boundary. Only the last check fails, and it
fails in both runs by a wide margin.

## What it means, and what it does not

The models learned which pickups the transcript shows to succeed or fail, but at this readout they do not treat "this
cell was never shown" differently from "this cell was shown without the object". OB's main test is about exactly those
never-shown cells. A goal effect measured there could not be read as a belief about hidden state, so the gate protects
the interpretation.

Descriptively (not gated), the mean predicted probability on never-shown cells was 0.046 and 0.057 against an exact
reference of 0.067. The level is thus not far off; what is missing is the contrast with settled failures, which are
predicted at a similar level when an exact reader would put them near zero. The gap was also below 1 nat at both
intermediate checkpoints (25% and 50% of training) in both runs: -0.28, -0.19 and then 0.20 for seed 1698; -0.16, -0.21
and then -0.14 for seed 1699. Two seeds cannot show whether longer training would close it.

The result is limited to this backbone, recipe, amount of data and text format. A lower-rate fallback was not tried: the
design reserves that to the owner. Any successor is a new study with its own design and its own frozen gate.

## Record

- Jobs: 7755658 (seed 1699 finished; seed 1698 out of memory), 7757604 (trained nothing), 7761193 (seed 1698 finished).
  Deviations D1 and D2 are in the design. Total about 0.6 GPU-hours.
- `OB_analysis/smoke_gate_both_runs.json`: the frozen gate over both runs, and the same readings at each checkpoint.
- Archive: 8,265 of 8,265 files identical to the cluster by SHA-256.
