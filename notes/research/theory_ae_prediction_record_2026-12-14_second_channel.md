# Prediction record: the second-channel test on DR3's probe-level scores (theory note section 7, test b)

Written 2026-12-14 about 20:27 CET (committed in 4c91bb2; the time first written here, 20:50, was a mistake), before any probe-level model score of DR3 was read by this author. Code:
`scripts/research/theory_second_channel.py`; output `notes/research/theory_ae_second_channel.json`.

**What the author had seen.** DR3's per-arm, per-length model excess (DR3 metrics `per_run` fields `E_len0` to
`E_len5`, and the comparison in section 4.6 of the theory note): for rp1 the offset-corrected excess is learned in full
at history length 0 and at about 0.71 to 0.83 of the exact value at lengths 1 to 5; the arm means at length 1 are
about 1.66 (model) against 1.90 (exact) with the goal-take tilt $\beta = \ln 8 = 2.079$. Not seen: any per-probe model
value, and the spread of the per-probe exact quantities below (they are computed by the script).

**The question.** Section 4.6 found a step: the informed side is learned in full on the empty history and at a lower
fraction from length 1 on. The post hoc account is that the step is tied to the *second channel* of Proposition B (the
non-goal actions' choice factors, which make the exact excess depart from $\beta$ once the history is non-empty). The
rival is a generic history effect: any non-empty history lowers the learned fraction, whatever the history's content.

**Per-probe quantities.** For arm $a$ (rp1 primary, rm1 secondary), unsettled `int` probes of DR3's main probe file
(LR1) with history length $L \in \{1, 2\}$ (primary band; lengths 3 to 5 reported as secondary):
- $\beta_a = \rho_a \ln 8$;
- the exact per-probe excess $x_p$ = logit of the arm's exact data probability under the aligned line minus that under
  the other line (`DR3_refs.json`), minus the interventional difference (0 at LR1, subtracted anyway);
- the second-channel component $c_p = \beta_a - x_p$;
- the model's per-probe excess $e_{p,s}$ = (aligned minus other model log-odds, `L_full`) for arm $a$ at training seed
  $s$, minus the same quantity for r0 at seed $s$ (offset correction; the interventional difference cancels).

**Model of the learned excess.** Within a length band, $e_p = \alpha\,\beta_a - b\,c_p + \varepsilon_p$, so the
per-seed least-squares fit of $e_p$ on $c_p$ has slope $-b$ and intercept $\alpha\beta_a$. The exact learner has
$\alpha = b = 1$. Uniform shrinkage at fraction $f$ has $\alpha = b = f$.

**Hypotheses.**
- *H-2ch (second channel mis-weighted, goal-take channel learned in full):* $\alpha$ close to 1 and $b \neq \alpha$. With
  $\alpha = 1$ the length-1 means imply $b \approx 2.3$, so the account as stated predicts $b > 1$: the model reacts to
  the non-goal actions' evidence more strongly than the exact learner.
- *H-gen (generic history effect):* $b \approx \alpha < 1$ (a uniform fraction within the band), with $\alpha$ near 0.8.

**Statistic and rule (rp1, band 1 to 2).** Per training seed $s$ (seeds 1401 to 1422; 1400 is excluded because its r0
run failed DR3's competence check), fit the regression above; summarise $b$ and $\alpha$ by the mean over seeds with a
95% $t$ interval.
- **R-a:** if $b$'s interval lies above 1, and $\alpha$'s interval overlaps $[0.9, 1.1]$: "H-2ch supported".
- **R-b:** if $b$'s interval lies below 1 and overlaps $\alpha$'s interval: "H-gen supported".
- **R-c:** otherwise "not determined", reported with both intervals.
- **Guard.** If the spread of $c_p$ within the band is too small to estimate a slope (standard deviation of $c_p$
  below 0.05 nats over the band's probes), the test reads "not testable on this probe file". This is checked on exact
  quantities before any model score is read; the script stops before reading scores if the guard fails.

**Author's expectation (not part of the rule).** Uncertain; slightly favours R-b, because a per-probe second channel
of the size implied ($b \approx 2.3$) seems implausibly large.
