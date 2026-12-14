# Independent adversarial review of the agent-experience theory notes (2026-12-13), verbatim

One fresh reviewer, given only the file paths and the data sources (not the author's conclusions), read-only, about
4 minutes. Reviewed state: commit bf69f0b. The author's responses and fixes are in the table at the end, after the
verbatim text.

---

Adversarial review of the theory notes on branch research/theory-agent-experience (worktree agent-a7d892f421b626c84). I worked read-only.

**What I checked.** I read both notes, the three modules and the tests. The 9 tests pass. I regenerated the scenarios and they match `notes/research/theory_ae_scenarios.json` exactly. I recomputed every quoted number against `DR3_results.md` and `DR_results.md` on origin/research/DR3x, `family.py` and `DR_design.md` on origin/research/DR3, and the first section of the claims register on origin/research/post-course-2026-12.

**What holds.** These numbers check out:
- The channel slope, about 1.16 on both probe files (1.1608 and 1.1623).
- The shrinkage weights, 0.104 and 0.141.
- The held-out LR9 check: 0.430 predicted against 0.410 observed, with interval 0.370 to 0.449.
- The leak predictions, −0.477 and −0.757. The settled slopes recompute from the per-arm means as 0.246 and 0.389.
- The ratios: about 15, and under-prediction by about a third.
- Every DR3, DR and DR3p value in the tables.
- Every iterated-learning figure: 0.474 and 0.947, 36 and 55 generations, 0.509 and 0.591, 0.774, 0.158, 0.867, the period-2 cycle at replay weight 500 and the period-3 cycle at 2000.

The following also hold: the selection identity, the bistability inequality, the convex-hull argument against amplification, and the cycle analysis.

## Findings

**Finding 1 (BLOCKING). Proposition B is false as stated for non-empty histories.**
Location: `theory_agent_experience.md` section 1.3, lines 118 to 131.

The note defines $q = T(\text{success} \mid h, g, a)$, the interventional posterior. It then claims

$$
\operatorname{logit} P_\mu = \operatorname{logit} q + \beta .
$$

The proof reweights $b_g(s \mid h)$ by $\theta$. That step is valid only if the logged posterior over states, given the history, equals $b_g$. That requires the policy factor of the past actions to be constant in the hidden state.

In DR's family it is not. The other actions' factor $v(z)$ depends on the hidden state (the "second channel"). `family.py` therefore defines $q$ as "the arm's own posterior", not as $T$. The note's own next sentence says the exact excess is smaller than $\beta$ because of that channel, which contradicts the proposition as written.

Fix: state Proposition B with $q_\mu$, the logged success probability before the current choice. Then add that $q_\mu = T$ only when the history's policy factor does not depend on the state, for example on the empty history or under a same-information past. In `iterated.py` each cell is a single step, so its use of the proposition is unaffected.

**Finding 2 (non-blocking). Proposition A overstates its proof.**
Location: section 1.3, lines 106 to 112.

The proof says the selection part "vanishes exactly when the policy factor is constant over the support". Constancy is sufficient, not necessary: the covariance is also zero when the outcome probability is constant over the support, or simply uncorrelated with the policy factor. The "if and only if" is also a tautology given the decomposition.

The sufficient condition needs one more qualification. The choice factors must agree up to a constant for both goals, and separately for each goal.

Fix: replace "exactly when" with "when", and call the result a remark or corollary.

**Finding 3 (non-blocking, substantive). The leak model's symmetry is assumed, not derived, and its weight is said to be uncomputable when section 1.5 implies it is computable.**
Location: section 4.1, P-leak (line 239); section 4.4 (lines 296 to 299).

Section 1.5 derives the coarse learner's weight as a share weighted by logged frequencies. Under that model, the weight differs by arm whenever the arms log different frequencies of the pooled histories. DR3 measured exactly such differences as retry exposure. So the note's contrast ("exposure is a data-frequency effect … not leakage") conflicts with its own model, in which exposure is how leakage gets its weight. The claim that the weight "is not computable from the house world" is also wrong once a coarse statistic is specified, because the logged frequencies are exact there.

Fix: either compute an arm-specific weight from the house world's logged frequencies under a named coarse statistic, which would give a genuinely parameter-free prediction, or state explicitly that a common weight across arms is an extra assumption.

**Finding 4 (non-blocking). The DR3 settled-retry pattern is described incompletely.**
Location: section 4.4, line 296.

The note says DR3 shows "positive slope, no reversal". DR3's settled-retry table (`DR3_results.md` section 7) gives −0.55 nats (−0.73 to −0.36) in the mild anti-informed arm, rmh: a clear reversal at half dose. Only the strongly anti-informed arm rm1 is near 0, at −0.05. The leak model predicts −0.24 for rmh, so it under-predicts rmh while over-predicting rm1 fifteenfold. That non-monotone pattern is a further failure worth stating.

DR3 also does not "attribute" the slope to exposure. Its reading is "not separated from exposure".

Fix: add the rmh value and soften "attributes" to "does not separate from".

**Finding 5 (non-blocking, important omission). Large settled-outcome effects are left out, and "no decision changed" is too broad.**
Location: Summary (lines 40 to 42), section 3 (line 214), section 4.4 (lines 299 to 301).

The note treats settled outcomes only through failed retries. DR3 also reports certain-success probes (`DR3_results.md` section 6), whose exact goal effect is 0. There, rm1's line shifts the goal effect by −1.31 nats, or −0.257 in probability. It flips 46% of decisions toward failure. DR3 also reports large settled effects on locked probes (rm1 −1.70) and carried-object probes (rp1 −3.32).

The note's statement "at most about 0.02 in probability, with no decision changed" is true for retries only. The summary's "the settled outcomes" reads as general.

There is a nuance. DR3 itself reads the certain-success effect as the coupling acting on outcomes the model does not treat as settled (neutral prediction 0.77 where the truth is 1). That is precisely the coarse-learner case of section 1.5, so the theory has something to say about it.

Fix: restrict the wording to settled retries, and add the certain-success, locked and carried results in a sentence or a row.

**Finding 6 (non-blocking). The asymmetry "failure" omits that it depends on the scale and that the pre-specified rule read "not separated".**
Location: Summary (lines 39 to 41), section 4.3 (lines 279 to 284).

DR3 section 8 reports that on the probability scale the order reverses: 0.75 of the exact excess is learned for rm1 against 0.86 for rp1. Both platforms' pre-specified two-sides rule printed "not separated by the two references".

The log-odds comparison is the right one for the shrinkage model, since that model is linear in log-odds. The offset-corrected difference in DR3 (−0.157, −0.207 to −0.107) does support the claim.

Fix: say "in nats (the shrinkage model's scale); the order reverses in probability; the pre-specified rule read 'not separated'".

**Finding 7 (non-blocking). The planning comparison overstates agreement on the pessimistic side.**
Location: Summary (lines 42 to 44), section 4.5 (lines 307 to 309).

The threshold-planner model (P-plan) predicts that a pessimistic line makes the planner decline takes just above its threshold. In other words, it predicts more deferral, at zero cost. DR3p's deferral contrast H2 was −0.027 (−0.077 to +0.023), read as "seeds disagree in sign; not determined". The note writes "rm1's line shows no deferral beyond r0's" and counts this as agreeing with the model. That is both stronger than the source and not what the model predicts.

The cost reading H4 is "no difference within ±1.0 point", which is 40% of the informed cost, and the register adds that smaller costs are not excluded. That is weaker than "costs nothing".

Fix: report the deferral prediction as not confirmed (not determined), and the cost as "no difference within ±1.0 point".

**Finding 8 (non-blocking). The held-out LR9 check is weaker than its framing suggests.**
Location: section 4.3, lines 276 to 279.

The legitimate LR9 effect is positive, and its learned fraction (0.85) sits next to rp1's (0.83) as much as next to the pooled slope (0.90). Any shrinkage weight between about 0.065 and 0.23 lands inside the observed interval. The same section shows the uniform-shrinkage assumption failing on the two sides, so a side-specific account predicts the LR9 number about as well.

The note is honest that the fit is post hoc. It should also state that the check does not discriminate between uniform and side-specific shrinkage, and that the exact learner (0.480) lies outside the interval.

**Finding 9 (non-blocking). The prediction/fit labelling is mostly honest; three small items.**
Location: line 268 and lines 192 to 193.

Overall, the timing block, the "post hoc" tags and the "derived after reading DR3p" heading are appropriate. Three things should change:

- Line 268 says DR's rp1 excess (+1.09) was "computed for this note". `DR_results.md` reports +1.09 directly, and the computed value would be 0.69 × 1.592 = 1.098. Cite the source instead.
- Section 2 (i) says "the policy tilts only goal takes". DR's family also changes every other action's probability through $v(z)$, which is the very second channel invoked in section 1.3.
- Section 2 (i) calls the task line an "instrument". An instrumental variable has a specific meaning that does not apply here. Use "lever" or "probe".

**Finding 10 (non-blocking). Literature.**
The authors, years, venues and arXiv numbers I can check are right: Ortega et al. 2110.10819 ("auto-suggestive delusions"), Rezende et al. 2002.02836, Levine et al. 2005.01643, Precup, Sutton and Singh (ICML 2000), Dudík, Langford and Li (ICML 2011), Tennenholtz, Shalit and Mannor (AAAI 2020), Namkoong et al. (NeurIPS 2020), Shimodaira (2000), Geirhos et al. (2020), Perdomo et al. (ICML 2020), Ensign et al. (FAT* 2018), Shumailov et al. (Nature 2024), and Harrison, Keskin and Zeevi (Management Science 2012), which does show incomplete learning.

Three corrections:
- The Zhang, Kumor and Bareinboim (NeurIPS 2020) title is "Causal Imitation Learning with Unobserved Confounders". The reference list gives a paraphrase.
- de Haan et al.'s causal confusion is about an imitator that sees nuisance correlates and is misled under distribution shift. It is not about confounding by information hidden from the imitator, so "confounding of imitation by hidden information is studied as causal confusion" misdescribes it.
- The closest prior work on a privileged logger versus a less-informed learner is missing, which makes the "not classical" list look stronger than it is. Candidates: Weihs et al. 2021 (NeurIPS, the imitation gap with privileged experts), Warrington et al. 2021 (ICML, asymmetric learning in POMDPs), Paster, McIlraith and Ba 2022 (NeurIPS, return-conditioned models in stochastic environments), and Yang et al. 2023 (ICLR, Dichotomy of Control).

For the iterated note's "incomplete learning", Rothschild (1974) and McLennan (1984) are the classical sources.

**Finding 11 (non-blocking). The iterated note's correction asymmetry depends on unstated conditions.**
Location: `iterated_learning_dynamics.md`, Summary point 1 and section 2.

With no replay, both errors are corrected in one generation whenever exploration is positive. The scenario output shows 1 to 2 generations for S1 with replay weight 0. So "optimistic errors are corrected much faster" holds only when old data are retained.

Even then, 36 against 55 generations is not "much faster". The difference is the roughly 20 extra generations spent below the threshold, followed by the same fast rate. The counts also depend on the convergence tolerance of 1e-12, which the note does not state.

Fix: state that the asymmetry requires retention, describe it as time spent below the threshold, and give the tolerance.

**Finding 12 (non-blocking). The bistability condition is only half stated.**
Location: section 2, around line 91.

The low fixed point exists when the first inequality below holds. For two fixed points, the high one must also stay above the threshold, which is the second inequality:

$$
A(c - p_0) \ge N\varepsilon(q - c), \qquad N(q - c) > A(c - p_0).
$$

If the second fails, the system has only the lock-in point: it is not bistable but locks in from every start.

Fix: state both inequalities.

**Finding 13 (non-blocking). The S4 scenario with prior weight 10 sits exactly on the boundary and carries a meaningless number.**
Location: `theory_ae_scenarios.json`, entry S4_prior10.0.

At these parameters the low fixed point equals the threshold exactly (both sides of the first inequality are 0.5). The run ends at exactly 0.55 with regret 5 points after 1,021 generations, and its reported Jacobian spectral radius is 259,163. That value is a finite-difference artefact: the one-sided difference step crosses the threshold. The lock-in also depends on floating-point rounding, because the take rule uses a strict inequality.

The note does not cite this case, but the JSON presents it alongside the others. The spectral radius is likewise meaningless for the cycling scenarios (S3 with cue 1.0), whose `p_final` is just the last iterate.

Fix: move that scenario off the boundary (for example, prior weight 12), and suppress the Jacobian when the point is within the difference step of a threshold or the run has not converged.

**Finding 14 (non-blocking). A docstring label is wrong.**
Location: `wf/research/theory_ae/model.py`, `logged_success`.

The docstring says "Proposition A (tilted logging)"; it should say Proposition B. Separately, `test_tilted_logging_adds_beta_in_log_odds` checks only the single-step case, so it cannot catch Finding 1.

**Finding 15 (non-blocking). The no-amplification proof is more general than claimed, and its stated condition is incomplete.**
Location: `iterated_learning_dynamics.md`, Summary line 28 and the "No amplification" paragraph.

The convex-hull argument holds for any assignment of cells to learner classes and any take rates, not only for the fine learner. What it requires is that each cell's logged success is fixed. So amplification needs logged successes that depend on the predictor. That can happen through a coupling that depends on the predictor, as the note says, but also through any channel that makes the collector's privileged information depend on the predictor.

## Overall verdict

The algebra is largely sound, and the notes are unusually honest about the timing of the predictions. All quoted and derived numbers recompute correctly; the only slip is attributing the DR +1.09 to the note's own computation when the source reports it.

One stated result is wrong as written. Proposition B equates the logged success log-odds with the interventional log-odds plus the coupling; that holds only on the empty history or with a same-information past, and this contradicts the note's own second-channel sentence. Fix it before circulating the note (Finding 1).

The remaining problems are selective comparisons rather than errors:
- The settled-outcome discussion leaves out DR3's large certain-success, locked and carried effects, while saying no decision changed.
- The planning comparison counts the "not determined" result on the pessimistic side's deferral as agreement.
- The side-asymmetry failure is reported without noting that it depends on the scale and that the pre-specified rule read "not separated".
- The leak model treats a common weight across arms as given, even though its own coarsening derivation makes the weights arm-specific and computable.
- One literature item misdescribes its source (causal confusion). The closest privileged-expert work is missing, so the novelty list reads stronger than it should.

The iterated-learning note is correct within its model. It needs the conditions stated: correction is asymmetric only with retention, bistability needs both inequalities, and the boundary case in the scenario file should be moved off the boundary.

---

## Responses (author, 2026-12-13)

Every finding was accepted. "Fixed" means the text or code was changed in place; "open" means the remedy is new work
listed in `theory_HANDOFF.md`.

| Finding | Severity | Response |
|---|---|---|
| 1, Proposition B used the interventional success probability | blocking | Fixed: restated with the logged-posterior success probability before the current choice; the condition for equality with the interventional one (empty history or same-information past) stated; the docstring in `model.py` says the same |
| 2, Proposition A's proof overstated | non-blocking | Fixed: "exactly when" replaced; labelled a remark; per-goal qualification added |
| 3, common leak weight is an assumption; weights are computable | non-blocking | Fixed in wording (stated as an extra assumption; exposure and leakage not rival accounts). Open: computing arm-specific weights under a named coarse statistic |
| 4, rmh's settled-retry reversal omitted; "attributes" too strong | non-blocking | Fixed: per-arm values added, the rmh under-prediction stated, DR3's reading quoted |
| 5, certain-success, locked and carried effects omitted; "no decision changed" too broad | non-blocking | Fixed: wording restricted to failed retries; a paragraph adds the other probe types and links certain successes to the coarse-learner case |
| 6, asymmetry depends on scale; pre-specified rule read "not separated" | non-blocking | Fixed in the summary and section 4.3 |
| 7, pessimistic planning side overstated | non-blocking | Fixed: deferral "not determined", cost "no difference within 1 point"; P-plan's deferral prediction reported as not confirmed |
| 8, held-out check weak | non-blocking | Fixed: range of consistent weights, non-discrimination and the exact learner's position stated |
| 9, DR rp1 source; "tilts only goal takes"; "instrument" | non-blocking | Fixed |
| 10, literature | non-blocking | Fixed: Zhang et al. title; de Haan et al. described correctly; the privileged-expert works named as reviewer-suggested and not verified by the author. Rothschild (1974) and McLennan (1984) not added (not verified in this session) |
| 11, correction asymmetry needs retention; tolerance | non-blocking | Fixed in the iterated note |
| 12, bistability needs both inequalities | non-blocking | Fixed: both displayed, with the one-sided cases |
| 13, S4 at prior weight 10 on the boundary; meaningless Jacobians | non-blocking | Fixed: moved to 12; the Jacobian is now reported only for converged points off the thresholds (`converged` field added) |
| 14, docstring label | non-blocking | Fixed |
| 15, no-amplification argument more general | non-blocking | Fixed: stated for any pooling and take rates, with fixed logged successes as the condition |
