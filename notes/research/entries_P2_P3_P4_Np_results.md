# Results of the training-origin entries: probes P2, P3, P4 and N′ (2026-12-09)

**Status.** Runs of the entries frozen at `research-X-entries-frozen-2026-12-06` (`notes/research/entries_P2_P3_P4_Np.md`,
deviations N′-D1 and P2-D1). GPU jobs: probes 7587851 (16 min), N′ 7587852 (seeds 1–3, 4.5 h) and 7587853 (seeds 4–5,
3.0 h). Analyses (CPU job 7662726) from `research/X/code_x1` at 73119a2, which contains the audit fixes of 892961c:
`scripts/research/Np_analysis.py` and `scripts/research/probe_summary.py`, unchanged. Outputs on ICE:
`research/X/nprime/` (runs, `analysis/Np_metrics.json`) and `research/X/probe/` (runs, `analysis/probe_summary.json`),
copied off with checksums to `text-wm-runs-archive/research_2026-12/X/`.

## Probes P2, P3, P4 (gate-only; no goal effect is read)

**What was asked.** Can these checkpoints read ALFWorld transcripts at all? Each was scored on Workstream C's items
under the neutral task line only (300 later-step failures, 292 determined successes), in two transcript formats: `tx`,
the raw game log, and `txs`, the log with a state recap. A checkpoint is **readable** in a format if it passes C-D2's
gate (full-score AUC of successes against failures at least 0.70, not degenerate). P2-D1 adds a 95% game-cluster
interval for that AUC: a checkpoint whose interval straddles 0.70 is "near the threshold".

| Entry | Checkpoint | `tx` AUC (95% interval) | Gate | `txs` AUC (95% interval) | Gate |
|---|---|---|---|---|---|
| P2 | OLMo-2 7B, stage 1 at 999B tokens | 0.707 (0.663 to 0.747), near the threshold | pass | 0.679 (0.638 to 0.721), near the threshold | fail |
| P2 | OLMo-2 7B, end of stage 1 | 0.699 (0.655 to 0.740), near the threshold | fail | 0.747 (0.706 to 0.786), readable | pass |
| P2 | OLMo-2 7B, stage 2 (ingredient 1, final) | 0.714 (0.670 to 0.758), near the threshold | pass | 0.758 (0.717 to 0.799), readable | pass |
| P3 | Qwen3-8B-Base | 0.748 (0.705 to 0.792), readable | pass | 0.814 (0.774 to 0.854), readable | pass |
| P3 | Qwen3-8B | 0.821 (0.783 to 0.861), readable | pass | 0.843 (0.806 to 0.881), readable | pass |
| P4 | Llama-3.2-3B-Instruct | 0.857 (0.822 to 0.891), readable | pass | 0.866 (0.834 to 0.896), readable | pass |

(The released OLMo-2 7B base was gated by C at 0.728 and not re-probed.)

**Pre-specified readings.**
- **P2:** at least two of the three checkpoints are readable in one format (in `tx` by the gate, two of three; in `txs`
  by the gate and by the intervals, the end of stage 1 and stage 2). The frozen consequence: **T1b is proposed for a
  later allocation (not funded now).** In words: transcript competence is near the threshold already within stage 1
  and clearly present by the end of stage 1 in the recap format; it does not appear only after mid-training.
- **P3:** both Qwen checkpoints are readable in both formats, so **a full Qwen base-against-post-trained contrast entry
  may be proposed later.**
- **P4:** Llama-3.2-3B-Instruct is **readable** in both formats. (The base is gated on Hugging Face and not accessible
  on ICE, so no contrast is proposed.)

## N′ (training with a constant, object-free task line)

**What was asked.** Does the fine-tuned goal effect need object information in the training task line? N′ trains
Workstream A's Llama-3.1-8B LoRA world model on A's privileged sample with every training task line replaced by
"Your task is to: complete the task."; at evaluation the task line names objects as usual.

**Conditions, in plain words.** N′ seeds 1–5, each paired with A's privileged arm P at the same seed (the same
trajectory sample; P's task lines are the real goals). Every run passed A's competence gate (N′'s neutral-line
first-token AUC 0.999). The estimand: the mean over seeds of N′'s goal effect minus P's, on A's 1,500 evaluation
failures, first-token readout, with a paired t interval over the five seeds (4 degrees of freedom).

**Pre-specified readings.**

| Contrast (N′ − P, first token) | Estimate (95% interval) | 90% interval | Margin | Label |
|---|---|---|---|---|
| Standardized effect | +0.09 (−0.22 to +0.39) | −0.15 to +0.32 | ±0.3 | not determined |
| Nats (co-primary, N′-D1) | −1.46 (−3.00 to +0.08) | −2.64 to −0.28 | ±1.01 nats | not determined |

**Combined conclusion (N′-D1): not determined** (standardized: not determined; nats: not determined).

**Numbers beside it.**
- Per seed (N′ − P): standardized +0.08, +0.01, +0.22, +0.39, −0.27; nats −0.77, −2.57, −0.74, −0.21, −3.00.
- Arms' first-token effects, seeds 1–5 (standardized; nats): N′ 1.03, 1.16, 1.00, 1.16, 0.88 (1.42 to 2.18 nats); P 0.95,
  1.15, 0.78, 0.77, 1.15 (2.21 to 4.46 nats); R, A's randomized-goal arm, 1.08, 1.31, 0.79, 1.11, 1.10 (0.68 to 1.38
  nats). The untrained backbone: 0.35 (0.11 nats).
- Co-reported paired differences (first token; no label attaches to them): probability shift −0.068 (−0.137 to
  +0.001), sign-change rate −0.065 (−0.128 to −0.002). The sign-change rate is the share of failures whose first-token
  score changes sign between the swapped and aligned lines, in either direction.
- Two-candidate readout: standardized −0.26 (−0.61 to +0.09), not determined; nats −2.06 (−3.82 to −0.29), lower.
- N′ − R (descriptive): standardized −0.03 (−0.24 to +0.18) first token and +0.11 two-candidate, both "no difference at
  this resolution".
- Legitimate goal use (A §7, difference-in-differences in nats on legitimate items): N′ 0.11 to 0.26, P 3.6 to 4.1,
  R about 0, untrained backbone 2.45.

**Logged, not decided here.** The design says the two-candidate contrast is "labelled readout-dependent if it disagrees
in direction" with the first-token one. On the standardized scale the point estimates disagree (+0.09 and −0.26), but
neither is determined; on nats they agree (both negative). The design does not say whether undetermined estimates count
as disagreeing, so no readout-dependence label is assigned; the numbers are reported as they are.

**What it shows.** On the standardized scale N′ is **not distinguishable from P at this precision** (+0.09, 95%
interval −0.22 to +0.39; the 90% interval reaches +0.32, just beyond the ±0.3 margin, so equivalence is not shown
either), and not distinguishable from R (−0.03, −0.24 to +0.18, descriptive). In absolute size N′'s point estimate is
below P's: −1.46 nats on the first token (interval reaching +0.08, not determined) and −2.06 nats on the two-candidate
readout (labelled lower). That resembles the pattern A found for its randomized-goal arm, without establishing it here.
Under the frozen co-primary rule the conclusion is not determined. N′ also loses almost all legitimate goal use (0.11 to
0.26 nats, against P's 3.6 to 4.1), as R does. The question "does the fine-tuned effect need object information in
training?" is therefore not answered at five seeds: N′ and P are not distinguishable at this precision on the
standardized scale, and the absolute-size difference is determined only on the secondary two-candidate readout.
