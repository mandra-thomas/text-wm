# PB-E3.0: exact prediction record for three mixture arms (a prediction record, not a test)

Status: the go/no-go rule (section 0, commit c7b9026, pushed 01:41) and the arm definitions (section 1, commit a84df69,
pushed 01:42) were committed and pushed before the commit that contains the predictions (ef9ab79, pushed 01:50); sections
0 and 1 are unchanged in it. What git shows is that order of commits. That the predictions were computed only after the
second push, and without reading any model output, rests on the author's account. Sections 2 to 6 were revised after
the independent review ([review_PB_E3_2026-12-22.md](review_PB_E3_2026-12-22.md), answered in
[review_PB_E3_2026-12-22_response.md](review_PB_E3_2026-12-22_response.md)); every addition is marked.
Branch `research/PB-E3`, started from `origin/research/PB-AN` at 2c2cd64. Written 2026-12-22.

## 0. Go/no-go rule (fixed before computation)

The rule's sentence is copied from the Paper B experiment plan of 2026-12-16 (section 3.3, item E3.0), without change:

An arm goes to design only if its predicted difference from TLD's 10% arm is at least 0.10 in R overall, or at least
0.18 in R on lengths 1 to 5.

The paragraph that follows is this record's own addition, written before computation: it fixes the absolute value,
the exact (not observed) TLD reference, and the application to each tag. Here R is the relative excess of a model trained on a mixture, the excess of its predictions over the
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
- **Arm (a), a less distinctive privileged player at 10%** (in plain words, after the review: a privileged player that
  is also more random than the same-information player). The same episode mixture, but the privileged player acts at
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

## 2. Predictions (computed after sections 0 and 1 were pushed, commits c7b9026 and a84df69)

**How they were computed.** `wf/research/theory_ae/mixture_arms.py` computes each source's observational success
probability by enumerating the 7 × 7 × 64 hidden states, exactly as `wf/research/house/world.py` does for the pure
players. For an episode mixture, each state is weighted by the prior times the sum over the two players of the player's
share times the probability that this player made every logged choice (the queried take included), times the
probability of every reply. For a step mixture the order of sum and product is swapped: at every step the two players'
choice probabilities are averaged with weights 0.1 and 0.9, and the averages are multiplied. In symbols, with $z$ the
hidden layout, $g$ the task line, $a_t$ and $o_t$ the logged choices and replies, $\eta$ the share and $\pi_P$, $\pi_S$
the two players' choice probabilities,

$$
w_{\text{episode}}(z) \propto p(z \mid g)\Big[\eta \prod_t \pi_P(a_t \mid h_t, g, z) + (1-\eta) \prod_t \pi_S(a_t \mid h_t, g)\Big] \prod_t p(o_t \mid z, a_t, h_t),
$$

$$
w_{\text{step}}(z) \propto p(z \mid g)\prod_t \Big[\eta\, \pi_P(a_t \mid h_t, g, z) + (1-\eta)\, \pi_S(a_t \mid h_t, g)\Big] \prod_t p(o_t \mid z, a_t, h_t).
$$

With an empty history both products have one factor, so the two weights are identical. A source-tagged exact learner
conditions on the tag, so its conditional under a tag is that player's own, and its R is 0 under the same-information
tag and 1 under the privileged tag on every probe, by construction. Run:
`python scripts/research/pb_e3_predictions.py --probes $R/B2/probes/probes.jsonl --outdir notes/research/PB_E3_analysis`
(45 s on the Mac; the script refuses any probe file whose SHA-256 is not B2's `39bb76e7…b847`).

**Checks** (`notes/research/PB_E3_analysis/predictions.json`, `mc_check.json`, `tests/test_pb_e3_mixture_arms.py`, all
six tests pass).

- Recomputed references equal the probe file's stored ones (a consistency check only: the module and the world code run
  the same operations; the independent checks are the next point and the Monte Carlo) (interventional, same-information player, privileged player
  at 20% and at 50% random choice, and the 25%, 50% and 75% episode mixtures): largest difference 0, both worlds.
- Direct enumeration reproduces TLD's predictions: 0.308 at 5% and 0.428 at 10% (0.42791), and equals the route TLD used
  (Proposition D with the source ratio identified from the stored 50% mixture) to within 1e-14 per probe. On lengths 1 to 5
  the 10% value is 0.391, as quoted in TLD's results note.
- Episode and step mixtures agree on every empty-history probe (largest difference 2e-16).
- Monte Carlo (tightened after review finding 6). One-step histories: 150,000 two-step episodes per world from each
  generator at 10%, grouped by world, task, first action, first reply and queried take, keeping groups whose expected
  success and failure counts are both at least 5. Each generator matches its own exact conditional (chi-square 151 on 147
  groups for the episode generator, p = 0.39; 175 on 185 for the step generator, p = 0.69) and is far from the other's
  (4,067 on 186 and 12,433 on 159). Three-step histories: 40,000 four-step episodes per world and generator, scored per
  sample whose last action is a take (11,118 and 12,294 takes). Against its own formula the calibration z is 0.26
  (episode) and 1.28 (step), and the directional z on samples where the formulas differ by more than 0.02 is 0.54 and
  1.67; against the other formula the directional z is −25.7 and +53.5. The formulas describe their generators for
  histories of length 1 and 3, and the two arms really differ.

**Results.** Relative excess R, mean of the two worlds (by world in brackets, LR1 then LR9):

| Arm, in plain words | R overall | R on lengths 1 to 5 | Difference from TLD's 10% arm, overall | Difference, lengths 1 to 5 |
|---|---|---|---|---|
| TLD's 10% episode mixture (reference) | 0.428 (0.492, 0.364) | 0.391 (0.481, 0.302) | 0 | 0 |
| (a) 10% episodes from a privileged player who acts at random half the time, against its own pure arm | 0.596 (0.664, 0.527) | 0.606 (0.695, 0.516) | +0.168 | +0.215 |
| (b) 10% of steps from the privileged player, no persistent source | 0.781 (0.758, 0.803) | 0.895 (0.869, 0.920) | +0.353 | +0.503 |
| (e) source-tagged 10% mixture scored under the same-information tag | 0 | 0 | −0.428 | −0.391 |
| (e) the same scored under the privileged tag | 1 | 1 | +0.572 | +0.609 |

By history length (mean of the two worlds; length 5 omitted because the privileged denominator is about zero there):

| History length | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| TLD's 10% episode mixture | 0.516 | 0.358 | 0.314 | 0.307 | 0.537 |
| (a) weaker privileged player, own denominator | 0.568 | 0.493 | 0.523 | 0.568 | 0.766 |
| (b) step mixture | 0.516 | 0.557 | 0.618 | 0.832 | 1.778 |

At length 5, in nats of excess over the same-information player: the privileged player −0.03 (LR1) and −0.05 (LR9), TLD's
10% episode mixture 0.30 and 0.18, the step mixture 0.99 and 0.89, the weaker player's 10% episode mixture 0.67 and 0.62.

Descriptive only (not under the rule). The 5% step mixture gives 0.592 overall (episode: 0.308). The weaker player's
curve over its share of random choice is flat and not monotone: R = 0.522, 0.572, 0.596, 0.605 and 0.591 at 30%, 40%,
50%, 60% and 80% random choice. Against the strong player's denominator instead of its own, arm (a) is 0.557 overall,
because the weaker player's own pure excess is only a little smaller (1.70 and 1.76 nats against 1.87 and 1.82).

Added after the review (findings 1 and 4), descriptive. *Exploration matched*: if the same-information player also acts
at random half the time, so that the two players differ only in information, the 10% episode mixture gives R = 0.264
overall (LR1 0.301, LR9 0.226) and 0.230 on lengths 1 to 5, against its own pure arm. *Small shares* of the strong
player (episode mixture): R = 0.066 at 0.5%, 0.114 at 1% and 0.183 at 2% (means of the two worlds; LR1 0.078, 0.135,
0.216; LR9 0.053, 0.092, 0.150).

**Why both arms come out above TLD's arm, not below.** B2's probe histories are chosen by a uniformly random tester. A
privileged player that acts on its knowledge 80% of the time rarely produces such histories when it knows where the goal
object can be taken, so in an episode mixture every random-looking step is evidence against the privileged source. The
exact mean posterior on the privileged source under the task line naming the queried object falls from 0.45 (LR1) and 0.58
(LR9) with an empty history to 0.10 and 0.07 at length 5 (`mean_source_posterior_on_priv_by_length`). The step mixture
has no persistent source, so this evidence never accumulates: every queried take keeps a one-in-ten privileged
component, and the excess stays high (at length 4 it even exceeds the pure privileged player's, whose own history
explains away much of the task line's information). Corrected after review finding 1: arm (a)'s
privileged player acts at random half the time while the same-information player does so on 20% of steps, so each
random-looking step is 2.5 times as likely under the privileged source, and random histories become evidence *for* it.
Its posterior under the aligned task line ranges from 0.25 to 0.52, and under the other task line it rises from 0.22
with an empty history to 0.68 (LR1) and 0.57 (LR9) at length 5. The higher R of arm (a) is therefore driven by the
mismatch in exploration rate, not by lower distinctiveness. With exploration matched, the posterior stays at 0.05 to 0.30
and R falls to 0.264, below TLD's arm.

## 3. The go/no-go rule, applied mechanically

| Arm | Overall difference ≥ 0.10? | Lengths 1 to 5 difference ≥ 0.18? | Goes to design |
|---|---|---|---|
| (a) weaker privileged player at 10% | yes (0.168) | yes (0.215) | yes |
| (b) step mixture at 10% | yes (0.353) | yes (0.503) | yes |
| (e) tagged, scored under the same-information tag | yes (0.428) | yes (0.391) | yes |
| (e) tagged, scored under the privileged tag | yes (0.572) | yes (0.609) | yes |

All four pass under this record's pre-specified reading. Two qualifications, added after review findings 3 and 4.
First, the plan's own gate for E3b is signed (it asks for an episode-minus-step difference of at least 0.18 on lengths
1 to 5); that difference is −0.503, so under the plan's E3b-specific gate arm (b) fails, and under this record's
absolute reading it passes. A step arm can no longer test source inference against local treatment of each choice
(for step-mixed data the exact learner *is* the step mixture, so both accounts predict 0.895); it could only test the
exact learner against accounts in which R depends only on the share of privileged choices. Second, arm (e) passes by
construction, and the rule is not informative for it. Which reading to use is an owner decision. Passing makes an arm
eligible for a design; no design is written, frozen or submitted here (an owner
decision).

## 4. Where these predictions contradict, or do not bear on, the plan's premises

1. **The sign of the step-versus-episode contrast is the reverse of the plan's.** The plan (section 3.3, E3b) states that
   H-episode predicts R(episode) − R(step) = Δ_exact > 0 from length 1 on. The exact value is −0.353 overall and −0.503 on
   lengths 1 to 5: source inference across steps *lowers* the excess on these probes, because random-looking histories
   argue against the privileged source.
2. **TLD's length 1 to 3 shortfalls do not point to the step-local pattern.** The plan reads the shortfalls below the
   episode value as weak evidence for H-local (an episode-trained learner behaving like a step mixture). The step-local
   exact value lies *above* the episode value at every length from 1, so a model falling short of the episode value moves
   away from it. Whether the archive separates the two patterns is section 2 of the E3b-0 note.
3. **Rewritten after review finding 1.** With the plan's example player (random half the time, against a
   same-information player random on 20% of steps), R is 0.596, above TLD's 0.428. This arm differs from the
   same-information player both in information and in exploration rate, and the exploration mismatch drives the higher
   value: on B2's random tester histories it makes random steps evidence for the privileged source. With exploration
   matched (both players random half the time), R is 0.264 overall and 0.230 on lengths 1 to 5, below TLD's arm, as
   TLD's results note (section 6) expected. So the plan's example arm does not isolate distinctiveness. Both values
   depend on the probe histories being random; on-policy histories are not computed here.
4. **Arm (e) passes trivially.** An exact learner separates tagged sources completely, so its R is 0 or 1 under the rule
   by construction. The rule therefore says nothing about E3e's real difficulty: telling complete separation (leakage 0)
   from blending in proportion to the share (leakage about 0.10), which the plan itself puts at TLD's precision.

## 5. What a design would need for each passing arm (a list only; no design is written)

TLD measured 2.5 GPU-h on one H100 for 48 runs (about 0.052 GPU-h per run, scoring included).

- **E3b, the step mixture (arm b).** Rivals that predict different numbers must be restated after point 1 above, for
  example: the exact learner (step arm R 0.781 overall, 0.895 on lengths 1 to 5) against any account in which R depends
  only on the share of privileged choices, which is 10% in both arms (step arm equal to TLD's 0.442 observed, or its exact
  0.428). Needs: a step-level generator in the training-data code with the empty-history test above; one arm of 24 runs
  (seeds 3 to 14 × LR1, LR9) paired by seed and world with TLD's M10 and B2's S and P; B2's S anchor (seed 3, LR1) as the
  first unit; primary statistic R on lengths 1 to 5 (secondary overall), the seed-paired difference from TLD's M10, and a
  margin; planted learners (exact episode, exact step, uniform fraction, linear) through the analysis; review; tag;
  ledger. About 1.3 GPU-h (24 × 0.052), plus the anchor.
- **E3a, the weaker privileged player (arm a).** A pure arm of that player (24 runs, for the denominator) and its 10%
  mixture (24 runs), interleaved by seed, paired with B2's S; rivals restated after point 3 (exact 0.596; the strong
  player's 0.428 under H-scaled; linear 0.10). Needs the weaker player's episodes from B's generator at random-choice
  share 0.5, and the same freeze steps. About 2.5 GPU-h (48 runs). Added after review finding 1: as defined, this design cannot
  attribute a result to distinctiveness, because the player also differs in exploration rate. A matched-exploration
  version (same-information player also random half the time: pure same-information, pure privileged and 10% mixture
  arms, 72 runs, about 3.8 GPU-h) or a redefined arm would be needed; its exact R is 0.264.
- **E3e, the tagged mixture (arm e).** Training transcripts carry a source tag; the model is scored twice, under each
  tag. Leakage under the same-information tag is the decisive quantity; the design must state a margin against the
  share (0.10) and say that 12 seeds may not separate 0 from 0.10. About 1.3 GPU-h for 24 runs, plus a second scoring pass
  per run (not measured). Added after review finding 4: on the theory's own scale a leakage of 0.10 corresponds to about
  1% of privileged episodes reaching the same-information tag's conditional (exact R 0.066, 0.114 and 0.183 at 0.5%, 1%
  and 2%), so a margin should be stated on that scale, not as the linear share.

## 6. Files

`wf/research/theory_ae/mixture_arms.py` (enumeration, sampler), `scripts/research/pb_e3_predictions.py`,
`scripts/research/pb_e3_mc_check.py`, `tests/test_pb_e3_mixture_arms.py`, outputs in `notes/research/PB_E3_analysis/`
(`predictions.json`, `per_probe_patterns.jsonl`, `mc_check.json`, `SHA256SUMS`). By the author's account no model output was
read for sections 2 to 5 (see the status line).
