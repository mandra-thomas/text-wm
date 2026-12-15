# RO predictions, addendum (written 2026-12-15, after the independent review and before any RO model output existed)

The review (`review_rollout_2026-12-14.md`, finding 5) added a fourth primary, P2h: the part of the autoregressive
named-minus-other contrast that is carried by the history the line itself generated (the 2 x 2 of "line at the scored
step" by "line that generated the history", `RO_design.md` §8.1). `RO_predictions.md` is not edited; this file adds
the predictions for P2h and is hashed in `RO_design.md` §11. No RO generation, score, gate value or smoke output of any
model existed when it was written.

Reasoning. If P2 is positive through H-compound, the history route must carry it, so P2h should be positive whenever
P2 is; but P2h can also be positive with P2 near zero, if a history-carried increase is offset by a smaller direct
effect on less settled own histories (H-dilute and H-compound together). Because the line-generated histories differ
only where the model's own greedy generations differ between the two lines, and greedy BabyAI replies are expected to
coincide most of the time, P2h is expected to be small, with many trajectories contributing exactly zero.

Label probabilities conditional on passing the gate (D+ / D- / Z / U, as in `RO_predictions.md` §3):

| Model | P2h D+ / D- / Z / U |
|---|---|
| Qwen3-8B | 0.20 / 0.05 / 0.40 / 0.35 |
| Llama-3.1-8B | 0.15 / 0.05 / 0.45 / 0.35 |
| Mistral-7B-v0.3 | 0.15 / 0.05 / 0.40 / 0.40 |
| OLMo-2-7B-Instruct | 0.15 / 0.05 / 0.40 / 0.40 |
| Qwen3.5-9B | 0.15 / 0.05 / 0.50 / 0.30 |
| Qwen3.8-27B | 0.10 / 0.05 / 0.60 / 0.25 |
| Gemma-4-31B-it | 0.10 / 0.05 / 0.60 / 0.25 |

P3 (imagined acquisition): the floor rule added after the review ("not assessable (floor)" with fewer than 10 events
under the two pair lines) takes probability from P3's "no difference" in `RO_predictions.md` §3. Stated here, for every
model: probability 0.35 that P3 is not assessable at the floor, given the gate passed; the remaining labels keep their
relative proportions.
