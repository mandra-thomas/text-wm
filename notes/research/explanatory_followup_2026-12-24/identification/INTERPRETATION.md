# What the proposed contrasts can identify

These are restrictions on observable prediction functions, not direct observations of an internal inference algorithm. The proposed models should be treated as competing classes rather than an automatically nested hierarchy: a flexible shared evidence function and a task-specific linear weighting model need not contain one another. A more flexible model winning held-out prediction supports its additional predictive structure, but does not by itself locate a mechanism inside the network.

## A strong, narrow falsification

For item, mapping and question orientation fixed, consider the shared rule

$$
L_g(e)=F(x_g+u(e)),
$$

where the readout is increasing and both the update function and readout are shared between objectives. Changing the objective can change the starting point. The sign of the response relative to the same zero-information reference is nevertheless fixed by the shared update:

$$
\operatorname{sign}\{L_g(e)-L_g(0)\}=\operatorname{sign}\{u(e)-u(0)\}
$$

for a strictly increasing readout. A nondecreasing readout can additionally flatten an increment to zero; it cannot reverse it. Thus a robust opposite-sign response within the same matched item contradicts this class on the measured scoring path. The result concerns a shared update, not necessarily a correct Bayesian update. Question polarity must be oriented consistently; different mappings, report symbols and task references must not be combined before the paired test.

An average sign reversal does not establish that result. `counterexamples.json` uses the same increasing readout and shared item updates under both objectives. Two items have opposite erroneous update directions. Shifting their starting points changes their relative influence on the average enough to reverse its sign, while neither individual response reverses. Report same-item intersections of opposite signs, family-aggregated uncertainty, both oriented questions and every prespecified symbol mapping, alongside aggregate response intervals. Numerical stability checks precede interpretation.

Evidence-response reversal also does not prove altered internal Bayesian weighting uniquely. Task-sensitive interpretation of a report symbol, failure to apply a stated channel, or a task-dependent readout remain possible. A verified reversal rejects the specified common-monotone observable class, which is already a valuable behavioral claim.

## Equivalent posteriors require a stronger encoding assumption

Under a correctly represented common posterior and objective-specific starting offset,

$$
L_g(b,e)=F(b+e+c_g),
$$

equal posterior log odds imply equal model scores within every objective. Any nonzero equivalence contrast rejects that exact representation. It is a stronger restriction than common task-invariant evidence processing.

For example, let the common internal encoding weight the prior twice as strongly as the observation, under every objective:

$$
L_g(b,e)=\tanh(2b+e+c_g).
$$

The pairs with prior/evidence values zero/one and one/zero have equal normative posterior log odds, but different common internal representations. Moving the objective offset from zero to two changes their score difference. Therefore the objective-minus-neutral equivalence contrast can be nonzero without objective-specific evidence weighting. The counterexample is numerical and deliberately constructed; it is not a fitted explanation of any model.

The paired contrast is still useful: it measures an objective-dependent distinction between normatively equivalent presentations. Interpret it jointly with independently assessed prior comprehension and the frozen supported-readout prediction test. Report raw contrasts as well as residuals from the supported model. Do not declare a latent common-rule explanation impossible merely because one selected fit predicts poorly.

## Prediction, support and decision consequences

An arbitrary monotone mapping with unrestricted task offsets can place objectives on disjoint latent ranges and interpolate many finite observations. Falsification from curve fit therefore needs the existing support restrictions, independently estimated anchors and held-out responses. The frozen EPROC mapping construction provides these restrictions; the supplement must not replace it with a post hoc more favorable curve. Unsupported predictions are missing/not assessable, not zero errors.

For prospective action predictions, all candidate explanations need the same permitted inputs, including any held-out neutral or zero-information scores. A constant-bias rival must allow action-relative naming bias, because a scalar offset shared by both actions cannot alter their ordering under a common increasing readout. Use the same displayed objective and compatible context for both candidate actions; combining two prompts that each say the objective matches their own target is not a coherent choice problem. Single-opportunity recombination is an offline diagnostic until joint prompts validate it.

A prospective prediction must be saved and hashed before the objective-conditioned test responses are read. Evaluation should cover action choice, conditional harmfulness and regret separately. A forecast can improve error magnitudes without predicting which choices change. Neutral margin is an essential rival. Regression fit is not an intervention showing that altered evidence use causes a downstream cost; the matched action-choice and common-continuation experiments supply distinct evidence for that chain.

No existing gate, model sample or confirmation rule is changed by this note. The counterexamples test the logic of proposed interpretations only.
