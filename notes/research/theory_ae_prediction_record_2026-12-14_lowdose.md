# Prediction record: the low-dose privileged-share test (theory note section 7, test LD; GPU, not run)

Written 2026-12-14 before any low-dose run exists (none has been submitted). Job: `pace/research/theory_lowdose.sbatch`;
launcher `scripts/research/theory_lowdose_run.py`; analysis `scripts/research/theory_lowdose_analysis.py`; predicted
curve `notes/research/theory_ae_lowdose_curve.json` (exact, from `scripts/research/theory_mixture_curve.py` on B2's
frozen probe file; no model output read).

**Question.** Proposition D says a learner of episode-mixed data uses the privileged agent's conditional with the
posterior probability that the transcript came from that agent. Because privileged transcripts are far more probable
under the privileged agent wherever it acts on hidden information, a small share of privileged episodes should already
carry a large part of the full excess (the exact curve is steep near 0). The rival is linear dilution: the learned excess
grows in proportion to the privileged share.

**Design.** B2's recipe and probe file (OLMo 2 1B, LoRA, lr 1e-3), new arms M05 and M10 (5% and 10% of the seed's own
P episodes mixed into its own S episodes, B's mixing code), worlds LR1 and LR9, B2's seeds 3 to 14, compared with B2's
own P and S runs of the same seed and world (48 new runs).

**Statistic.** Per run, B's excess $E$ (unsettled `int` probes). Per seed and world, the relative excess
$R = (E_M - E_S)/(E_P - E_S)$. Per seed, the mean of the two worlds; then the mean over seeds with a 95% $t$ interval.
A shrinkage factor common to the mixture and P arms cancels in $R$, so both predictions below have no free parameter.

**Predictions.** Proposition D (with any shrinkage common to the mixture and P arms) predicts that the relative excess
equals the exact relative curve of a perfect learner,

$$
\rho_D(\eta) = \frac{x(\eta) - x(0)}{x(1) - x(0)},
$$

where $x(\eta)$ is the exact excess on B2's probe file at privileged share $\eta$. Its values, as the mean of the two
worlds, are 0.308 at a share of 5% and 0.428 at 10% (LR1: 0.359 and 0.492; LR9: 0.257 and 0.364). Linear dilution
predicts that the relative excess equals the share itself, 0.05 and 0.10.

**Rule (primary: M10; M05 secondary).** "Proposition D supported" if the interval contains Proposition D's value and
excludes the share; "linear dilution supported" if it contains the share and excludes Proposition D's value; "neither prediction" if it excludes
both; "not determined" if it contains both.

**Already known (disclosed).** B's own three-seed mixtures at 25 to 75% (`B_results.md` section 6.3) lie at or above the
exact relative curve (for example M25 at LR1: observed 1.31 against P's 1.57, relative 0.80 by the raw ratio, against the
exact 0.68). Those arms are not repeated here; M05 and M10 have never been trained.

**Amendment before any data (2026-12-14b, after review finding 9 of `review_theory_agent_experience_2026-12-14b.md`;
no low-dose run exists).** (i) The pooled reading needs at least 8 seeds with both worlds; with fewer it reads "not
computed" and the intervals are reported. (ii) The job first retrains B2's own S run (seed 3, LR1) and the analysis
reports its validation loss and excess beside B2's stored run, as a check that the environment reproduces B2's (not a
gate). (iii) GPUs restricted to H100 and H200, B2's hardware. (iv) No competence gate is added: B2's competence rule
("learned the dynamics") is not applied to the low-dose arms, because the relative excess is defined against B2's own
P and S runs whatever their competence; B2's competent-seed sensitivity may be reported descriptively. The rule
wording in the analysis is now the record's ("Proposition D supported"). The record's only earlier edit (abf747d) moved
the formula out of a bullet list; its values did not change.
