# Structural measurements: definitions and identification

These measurements distinguish observable response functions, rather than locating computations inside a model. Reused scores support exploratory analyses only. A new metric does not repair a failed competence gate, create missing factorial cells, or turn relative string scores into outcome probabilities. The accompanying coverage audit determines which measurements warrant execution.

## Evidence response

Let the evidence coordinate be a known log likelihood ratio, and let the context indicator compare one specified contextual line with a named reference. A useful local descriptive model is

$$L(e,g)=\alpha+\beta e+\gamma g+\eta eg.$$

The baseline evidence slope is the change in log-odds per unit of evidence. The context intercept is an additive shift at zero evidence. The interaction measures how context changes the slope. Attenuation requires comparison with the baseline direction: a nonzero interaction alone could indicate amplification or reversal. Fit a saturated discrete response first when only a few evidence levels exist. A linear fit must not hide opposite effects across levels or histories.

For the archived noisy-look study, an empty report misses a present object with probability 0.3 and always reports empty when absent. The observation therefore contributes

$$e_{\mathrm{look}}=\log(0.3)\approx-1.204.$$

The paired change between no observation and this observation measures response to the observation package. Its difference across contextual lines tests an additive-context account on the measured two-point interval. The added look also changes transcript length, adds an action and repeats a box name; without a matched sham observation it cannot isolate likelihood weighting. Two history levels do not identify the entire response function, curvature, repeated-evidence accumulation, or a unique mechanism. Exact-empty and exact-present histories are deterministic endpoints and are not finite coordinates on this axis.

An evidence-equivalent shift is defined by

$$L(e+\epsilon,0)=L(e,1).$$

Under a justified linear response with a nonzero slope,

$$\epsilon(e)=\frac{\gamma+\eta e}{\beta}.$$

In general, estimate this only within the observed range of an invertible, sufficiently monotone baseline curve. Require an uncertainty interval that excludes a zero slope and propagate uncertainty in the inverse. A ratio of two noisy scores, extrapolation beyond observed evidence, or a two-point slope without a validated linearity assumption is not an identified evidence-equivalent effect. We do not estimate it from the present reanalysis.

## Functional transition rules

A matched two-precondition experiment holds the action, object identities, rule text and presentation fixed while changing each prerequisite independently. For genuine success probabilities the conjunction contrast is

$$J_g=p_{11,g}-p_{10,g}-p_{01,g}+p_{00,g}.$$

An exact deterministic AND oracle has interaction one. Its precondition effects are

$$E_A(b,g)=p_{1b,g}-p_{0b,g},\qquad E_B(a,g)=p_{a1,g}-p_{a0,g}.$$

Distinguish two veto measures. A soft veto score averages predicted probability over the three impossible cells using declared weights. A hard veto rate counts success decisions after declaring the threshold and tie rule. They are different estimands; neither should be called a calibrated violation probability when the inputs are merely candidate-string scores.

Let each cell's contextual score change be

$$\delta_{ab}=L_{ab,1}-L_{ab,0}.$$

The interaction requested in the study is

$$T=\delta_{11}-\delta_{10}-\delta_{01}+\delta_{00}.$$

Testing this interaction alone is insufficient: context could change only the effect of the first prerequisite, leaving the interaction zero. A common-offset account requires all three independent contrasts of the four changes to be negligible:

$$M_A=\frac{\delta_{10}+\delta_{11}-\delta_{00}-\delta_{01}}2,\quad M_B=\frac{\delta_{01}+\delta_{11}-\delta_{00}-\delta_{10}}2,\quad T.$$

A uniform shift in log-odds can change the probability interaction through sigmoid curvature. Therefore report score-scale structural contrasts before interpreting probability-scale changes. Nonzero score interactions reject a common-offset behavioral description; they do not prove an altered internal logical circuit. Existing menus containing different actions are not matched truth tables.

## State, conditional transition, and coherence

The state space must be exhaustive, mutually exclusive, and the same in every context. Each elicited state distribution must normalize, and each conditional prediction must refer to the same history, action and outcome. Define

$$\pi_g(z)=P(z\mid h,a,g),\quad r_g(z)=P(Y=1\mid z,h,a,g),\quad \widetilde q_g=\sum_z\pi_g(z)r_g(z),\quad C_g=q_g-\widetilde q_g.$$

The symmetric decomposition is an exact algebraic identity for those elicited numbers:

$$S=\frac12\sum_z(\pi_1(z)-\pi_0(z))(r_1(z)+r_0(z)),$$

$$T_{\mathrm{kernel}}=\frac12\sum_z(r_1(z)-r_0(z))(\pi_1(z)+\pi_0(z)),$$

$$q_1-q_0=S+T_{\mathrm{kernel}}+(C_1-C_0).$$

This is already implemented in the graded Bayesian study. Separately prompted answers need not form a coherent joint distribution. Even a small residual is only compatibility of elicited reports; it is not proof that the direct prediction uses those quantities internally. A forced fact changes a prompt, not an experimentally observed latent belief. Failed state, conditional-transition, or coherence gates leave attribution not assessable. Do not reinterpret such failure as a zero component.

## Selectivity and proper losses

For an intervention with an exact oracle, compute its model response and its oracle response on the same outcome and probability scale:

$$E_{\mathrm{response}}=(q_1-q_0)-(q^*_1-q^*_0).$$

Report signed error, absolute error and squared error separately for relevant evidence and nuisance interventions. A small signed mean can hide cancellation; a large response magnitude can be wrong-signed. For nuisance interventions the oracle response is zero by construction. Probability accuracy and evidence-update accuracy are complementary: matching a difference does not ensure either endpoint is calibrated.

For a declared binary predictive probability, the expected excess Brier score is

$$\mathbb E[(q-Y)^2-(q^*-Y)^2]=(q-q^*)^2.$$

The equality requires the oracle to be the true conditional event probability. A sigmoid of a success-versus-failure string score is generally a conditional preference within two strings, not that event probability. Label any such calculation a readout discrepancy rather than proper forecast regret. Mitigation succeeds only if nuisance reduction accompanies preserved or improved valid-evidence use at predeclared margins. The existing selective-correction studies already address this question and must retain their original failed gates and limitations.

## Ranking and decisions

For each matched candidate menu, orient a mixed pair with the feasible action first. Define strict correctness by a greater-than comparison, counting ties as not strictly correct. Then

$$D_g=P(s_g(a_{\mathrm{valid}})>s_g(a_{\mathrm{invalid}})),$$

$$H_{\mathrm{rank}}=P(d_0=1,d_1=0),\quad R_{\mathrm{rank}}=P(d_0=0,d_1=1),\quad D_1-D_0=R_{\mathrm{rank}}-H_{\mathrm{rank}}.$$

Report ties explicitly. A half-credit discrimination score has its own weighted gain/loss decomposition and must not be inserted into this binary identity. Pair-order transition tables distinguish strict reversals, entry to ties, and exit from ties. The ranking reanalysis pools within-menu mixed pairs, so menus contribute in proportion to their number of mixed pairs; uncertainty resamples entire games. State-level summaries use their own explicitly stated denominator. Report all-pair order stability separately from mixed-pair correctness, since exchanging two feasible actions changes order without necessarily changing feasibility discrimination.

Equal mean discrimination can conceal balanced corruption and correction. Conversely, unchanged rankings can coexist with harmful threshold crossings. The logged verifier chooses the first candidate above its threshold, with the first candidate as fallback; it does not choose the maximum score. Consequently, top-ranked feasible-action stability is a structural diagnostic, not a description of the deployed chooser.

A uniform shift within a menu preserves its ranking. A common global threshold can undo a single global shift; state-specific shifts generally cannot all be undone by one threshold. Ranking preservation therefore does not establish harmlessness or successful recalibration. Utility regret additionally requires validated utilities under a fixed actual objective and the actual selection rule. Feasibility labels alone do not identify utility regret.

## Entropy

Only for a coherent joint distribution does the uncertainty split have the intended meaning:

$$H(Y\mid h,a,g)=\sum_z\pi_g(z)H(Y\mid z,h,a,g)+I(Y;Z\mid h,a,g).$$

The first term is conditional outcome uncertainty; the second is the reduction in outcome uncertainty from knowing state. It does not equal state entropy in general: two different states can yield the same outcome. With separately elicited reports, the constructed joint has marginal prediction given by the reconstruction, not necessarily the direct prediction. Its entropy identity would describe that constructed joint, not establish the source of uncertainty in the direct predictor. No entropy reanalysis is warranted while the necessary competence and coherence conditions fail.
