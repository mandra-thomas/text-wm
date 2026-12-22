# PB-E3.0: exact prediction record for three mixture arms (a prediction record, not a test)

Status: go/no-go rule committed and pushed BEFORE any prediction in this record was computed.
Branch `research/PB-E3`, started from `origin/research/PB-AN` at 2c2cd64. Written 2026-12-22.

## 0. Go/no-go rule (fixed before computation)

The rule is copied from the Paper B experiment plan of 2026-12-16 (section 3.3, item E3.0), without change:

An arm goes to design only if its predicted difference from TLD's 10% arm is at least 0.10 in R overall, or at least
0.18 in R on lengths 1 to 5.

Here R is the relative excess of a model trained on a mixture, the excess of its predictions over the
ordinary-player-only model divided by the excess of the privileged-player-only model, as defined in TLD's preregistration
(`notes/research/theory_ae_prediction_record_2026-12-14_lowdose.md`). "TLD's 10% arm" is its exact (parameter-free)
prediction for the episode-level mixture with 10% privileged episodes (0.428 overall), computed the same way as the arms
below. The difference is taken in absolute value. "Lengths 1 to 5" means probes whose history holds 1 to 5 actions,
pooled the same way TLD pooled its overall R. The rule is applied mechanically to each arm (a), (b) and (e) and, for
(e), to each tag separately. Passing the rule makes an arm eligible for a design; it does not create, freeze or submit one.

Basis (from the plan): TLD's 95% half-widths are about 0.05 overall and 0.10 on lengths 1 to 5 at 12 seeds, which gives a
seed-paired difference standard error of about 0.03 and 0.06; the thresholds give roughly 80% power.

## 1. Predictions

Not computed at the time of this commit.
