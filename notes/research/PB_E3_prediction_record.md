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

## 1. Arms and quantities (fixed before computation; second commit, still before any prediction was computed)

The plan names its arm (a) only "for example". To remove that freedom, the arms are fixed here before anything is computed.

- **TLD's 10% arm (the reference).** Training transcripts are whole episodes; each episode comes from the privileged
  player with probability 0.1 and from the same-information player otherwise. Both players act at random on 20% of steps
  (B2's players, `wf/research/house/data.py` REF_POLICIES "P" and "S").
- **Arm (a), a less distinctive privileged player at 10%.** The same episode mixture, but the privileged player acts at
  random on 50% of steps instead of 20% (the logger of PB-COR, and the stored reference "P5" of B2's probe file). The
  same-information player is unchanged (20%). Its relative excess is taken against its own pure arm: the denominator is
  the excess of a model trained only on this weaker privileged player. The rule is applied to this arm only. Shares of
  random action 0.3, 0.4, 0.6 and 0.8 are reported as a descriptive curve, and so is the ratio against the strong
  player's denominator; neither enters the rule.
- **Arm (b), a step-level mixture at 10%.** Every step of every episode is chosen by the privileged player (20% random)
  with probability 0.1 and by the same-information player (20% random) otherwise, independently across steps, so a
  transcript carries no persistent source. Denominator: the strong privileged player, as for TLD. The 5% step mixture is
  reported descriptively.
- **Arm (e), a source-tagged model at 10%.** TLD's 10% episode mixture with each episode's source written into the
  transcript, scored once under the tag of the same-information player and once under the tag of the privileged player.
  Each tag is one arm under the rule. Denominator: the strong privileged player.

**Quantities.** For each probe the exact excess of a data source is the log-odds of success under the task line that
names the queried object minus that under the task line naming the other object, minus the same difference for the
interventional probabilities (B's definition, probabilities clipped to $[10^{-9}, 1-10^{-9}]$). The probes are B2's
uncertain (not settled) probes of the set "int", 900 per world. For a world, with $\bar x$ the mean exact excess over the
probes in a stratum,

$$
R_{\text{arm}} = \frac{\bar x_{\text{arm}} - \bar x_{S}}{\bar x_{\text{ref}} - \bar x_{S}},
$$

where ref is the arm's pure privileged source. Overall R and R on lengths 1 to 5 are the means of the two worlds' values,
as in TLD's frozen statistic and post hoc section 5.3. The difference in the rule is the arm's value minus TLD's
exact value in the same stratum (overall 0.428; lengths 1 to 5, about 0.391 in TLD's results note), in absolute value.
By-length values for lengths 0 to 4 are descriptive; length 5 is reported in nats only, because the privileged
denominator is about zero there.

**Unit tests fixed in advance.** Direct enumeration of the episode mixture must reproduce TLD's predicted 0.308 (5%) and
0.428 (10%); the episode and step mixtures must give identical conditionals on every probe with an empty history;
recomputed pure-source references must equal the probe file's stored ones.

## 2. Predictions

Not computed at the time of this commit.
