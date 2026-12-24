# Prospective supplement for the matched-source development panel

Recorded on 24 December 2026 before matched-source development outcomes. This proposes a supplementary prediction analysis for a future admitted panel. It neither authorizes scoring nor alters the design, controls, assessment, release rules or admission chain at [217ac6eb](https://github.com/mandra-thomas/text-wm/blob/217ac6eb306670eb0e5d4e8e489c64217c906ca2/notes/research/conditional_campaign_2026-12-23/source_and_mitigation.md). Bind this file and a reviewed implementation to immutable hashes before any access to development scores. If the implementation follows score access, describe the implementation and any associated choices as retrospective. Technical records, two-family repeats and future confirmation families never enter estimation.

## Admission and separation

Require the original technical pass, independent review, development admission, complete 32-family records, numerical stability checks and successful original science controls. The record of qualification must cover the scored path, revision, original token and prompt hashes, resolved gate file and run identity. A failure leaves that reading not assessable. Preserve every failure by model. If the coded path qualifies, prioritize the separate full-continuation path under its own original precision, termination, settled, deterministic and greedy requirements. A code pass provides no continuation admission. Use summed complete-string log probabilities, never length-normalized scores. Compare paired exposures only if both pass.

Retain the original saturated paired analysis, all neutral splits, order, style, mapping and direction criteria. Compare each identical quote under objective and notice assignments. Display the two individual changes from withheld focal content next to every target-minus-alternative contrast. Rule order and display order vary independently, giving four order combinations for each of two styles. Fit separately per model, readout, style, rule order, display order and mapping. Give equal-weight summaries of losses after scoring each stratum, plus separate strata. Report paired changes in signed residuals for reversing each order with the other held fixed. Agreement across those conditions is necessary for a portable semantic reading.

## Predictions frozen by design

Index the development families in generator order. Use the first 16 for fitting, the last 16 for evaluation. The original admission uses all 32 and includes an informative-versus-random notice comparison, so evaluation is conditional on admission. For each fit use only focal reliabilities 0.1, 0.5 and 0.9. Hold 0.3 and 0.7 out of every fit. Never use cells where both messages are displayed for fitting. First export predictions and their fitting-input hash before joining to evaluation values. No post-fit model selection. Freeze the implementation, split and prediction archive independently of the exploratory summary tables.

Let $L_s(r,f,c)$ be the training mean success-minus-failure log score for role $s$, focal name $f$ and companion name $c$. Write $T,A,W$ for target, alternative and withheld. The fixed companion reliability is 0.8. Learn the isolated focal contrast and companion contrast from disjoint message conditions.

$$
D_s(r)=L_s(r,T,W)-L_s(r,A,W),\qquad C_s(r)=L_s(r,W,T)-L_s(r,W,A).
$$

Set $a_s=D_s(.5)$ and $u=z(r)/z(.9)$, where $z(r)=2\log(r/(1-r))$. Estimate the signed half-span $b_s$ and midpoint discrepancy $h_s$ on the training endpoints.

$$
b_s=\{D_s(.9)-D_s(.1)\}/2,\qquad h_s=\{D_s(.9)+D_s(.1)\}/2-a_s.
$$

Compare naming alone, common linear, common nonlinear, role-specific linear, role slopes with common curvature, and fully role-specific quadratic response. Bars denote equal role means. Respectively use the six predictions

$$
a_s,\quad a_s+\bar b u,\quad a_s+\bar b u+\bar h u^2,\quad
a_s+b_su,\quad a_s+b_su+\bar h u^2,\quad a_s+b_su+h_su^2.
$$

Also compare piecewise-linear interpolation of the three separate training means on the signed strength scale, and the ideal $z(r)$. The unrestricted training means alone do not specify new-level predictions. Quadratic and piecewise-linear extensions make different assumptions that can be evaluated here. The common quadratic is nonlinear calibration of the response contrast. It places no restriction on every possible shared latent link from beliefs to scores.

Score each forecast of $D_s$ at the two withheld levels with the companion withheld. Also forecast **opposed evidence**, indexed by the focal source naming the target in the first term. For a reliable focal source the two names must differ. For a misleading focal source the two names must agree. Put $t=-1$ for reliable and $t=+1$ for misleading, and let $c_t$ be target for positive sign and alternative otherwise. Then

$$
K_s(r)=L_s(r,T,c_t)-L_s(r,A,c_{-t}),\qquad
\widehat K_s(r)=\widehat D_s(r)+t\,\overline{C_s}.
$$

Average the companion contrast equally over the three training levels within role and stratum. The ideal predictor uses $2\log(4)$ for that contrast. Report each of 0.1, 0.3, 0.7 and 0.9 separately. The middle two nonrandom levels test both level transfer and composition. Endpoints test composition alone. These sources have unequal strengths, so ideal evidence does not generally cancel. Report each component relative to withheld focal content at the corresponding companion name, plus the difference between those two references. The focal withheld control retains the rules and does not create a neutral change in the companion.

Report mean absolute prediction errors by role and their equally weighted average separately for new isolated levels, new levels under conflict and endpoint conflict. Also report forecast and observed means, signed errors and absolute error of the objective-minus-notice difference as a separate outcome. Include paired error differences against role-specific linear and against common nonlinear calibration. Bootstrap 10,000 times with PCG64 seed 241402, drawing 16 whole families with replacement in each half independently, refitting in each draw and using the same draws for all conditions. Use pointwise percentile intervals. Preserve the original 32-family bootstrap for the original estimands. A gain confined to the role difference can reflect cancellation of errors. Show errors of both roles before interpreting the difference.

This development test measures interpolation and composition for the same generator and finite wording set. Failure of the common quadratic does not reject arbitrary shared nonlinear inference. A role gap without both directional readings is insufficient for the original dissociation. A small residual role difference cannot establish disappearance without an independently justified equivalence margin. No confirmatory claim or choice of a winner follows from these pointwise comparisons.
