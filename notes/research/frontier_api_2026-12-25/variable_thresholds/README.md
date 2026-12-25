# Direct choices when the guaranteed payoff changes

## Prospective pilot, 25 December 2026

A model that chooses correctly when declining earns one half may still make costly errors at other payoffs. This pilot changes **only the guaranteed payoff within a physical context**. It asks whether choices track that payoff, whether equally probable routes produce the same decisions and whether explicitly stating the posterior reduces disagreement or regret. These are behavioral tests of a particular elicitation. They cannot identify an internal probability representation.

The two models are GPT-6.3 Astra and GPT-6.2 Sol, both at low effort. Both passed the earlier direct decision and formatted decision screens. The original gates stand. Pro did not qualify for the direct decision instrument. This pilot never substitutes a predicted action for an unqualified choice. No model or family is selected by a measured pilot effect.

## Fixed sequence

1. Verify the previous decision qualifications and then ask 16 new, independent practice questions with explicit probabilities, no task and no evaluation nouns. Four practice games each face four guaranteed amounts, 0.15, 0.35, 0.65 and 0.85. At each amount two cases favor each option. Labels and order use all four combinations. Require 16 valid replies, at least 15 correct, seven of eight per optimal action and three of four at each amount. Invalid or truncated replies stop the model. A practice gain at one half cannot admit it.
2. On a pass, ask 88 new questions across four familiar evaluation families. The grid for the main comparison is 0.15, 0.35, 0.50, 0.65 and 0.85. A second instrument already owns the 28 decisions at one half. Import those keys only after its fixed panel is analyzed. Never submit them through this study. A missing join remains unresolved. The attempt pays one if the action succeeds and zero otherwise. The competing option pays the indicated amount for certain.
3. Release practice first, then the grid and subsequent receipt joins by model. No response-dependent retries or extensions. A stopped or partial model remains visible. The controller checks the remaining forecast, pre-existing commitments, a study ceiling and the full worst case of each new slice. A funding stop preserves the fixed roster. There is no automatic expansion. A later expansion would require an additional registration, successful practice, at least 95% valid grid answers, capacity for the whole new roster and a design targeting a 95% interval half-width at most 0.10 for family-average regret independently of the observed effect.

## Fixed-posterior comparison

The [earlier intervention design](../reliability_interventions/) specifies the physical contexts, ordinary wording and matched formats. For a given name with likelihoods $u$ when the object is present and $1-u$ when absent, the required prior $r$ for posterior $p$ is

$$
r=\frac{p(1-u)}{p(1-u)+(1-p)u}.
$$

No inspection of the action box intervenes in the matched routes. The action succeeds exactly in the occupied state. The favorable law assigns the target name with probability 0.90 when occupied and 0.10 when empty. The reversed law interchanges these. The first and fourth families change the law and name, keeping the prior fixed. The middle two keep the name fixed and change the prior with the law. A denotes the queried object, B the alternative.

| Family index | Posterior | Reversed name | Favorable name | Attempt label | Attempt listed |
|---|---:|---|---|---|---|
| 0 | 0.25 | A | B | X | First |
| 1 | 0.50 | A | A | Y | First |
| 2 | 0.50 | B | B | X | Second |
| 3 | 0.75 | B | A | Y | Second |

Each family has both routes twice. The comparison arm keeps the original assignment prose with a matched inert record. The intervention keeps that prose and record layout while supplying the correct posterior instead of the inert entry. Both arms use the existing formatted prompts. These are not unformatted originals. The independent control curves use the unmodified original wording for random assignment, sure failure and sure success, with guaranteed payoffs 0.15, 0.50 and 0.85. These separate control contexts check that the response can move with the payoff under random assignment and remain stable under certainty.

There are 16 main curves and 12 control curves per model. Each curve uses a constant action, history, name, prior, law, option order, label mapping and formatting. Across families, posterior, route type and option mapping are partly confounded. The design supports within-family contrasts and an equally weighted descriptive average. It cannot isolate those between-family factors. The four families have been examined previously. The new payoff observations are prospective and the combined roster is exploratory.

## Outcomes fixed before acquisition

The primary summaries are mean regret on the four new main-grid amounts and observed paired route disagreement at those amounts, with supplied minus format-control differences. Also report the full five-point grid, threshold-specific losses and signed favorable minus reversed attempt differences. Average equally over the two routes and the four families, keeping control types separate. Report every family. There is no pooled model estimate, confirmatory test or confidence interval based on treating the decisions within four familiar families as independent. Ranges bound all possible missing binary replies. Tie decisions are included in disagreement and cost nothing. Scores are not used to define the choices.

For an attempted-action indicator $a$ and guaranteed amount $c$, value and regret are

$$
V=pa+c(1-a),\qquad R=\max(p,c)-V.
$$

A scalar cutoff permits attempts exactly below that cutoff. Count all increasing pairs of responses as violations and give the fraction of curves with any violation. If the observed choices are compatible, report the interval above the largest accepted amount through the smallest declined amount. The lower endpoint is open when an attempt exists. Use the closed endpoint zero when none exists and one as upper limit when there is no decline. Inconsistent curves have no fitted threshold. Leave-one-threshold-out checks use only the other four decisions and abstain if those decisions conflict or fail to determine the omitted action. No decision validates a threshold estimated using itself.

For a coherent deterministic cutoff $t$, with the guaranteed amount uniformly distributed over the unit interval, disagreement with the oracle occurs only between $p$ and $t$. The triangular loss gives

$$
\int_0^1 R(c)\,dc=\frac{(t-p)^2}{2}.
$$

Map every coherent interval to the closure of its possible integrated regrets. Separately, integrate the nearest observed action on each interval bounded by adjacent grid midpoints, carrying the outer responses to zero and one. This stated interpolation also handles nonmonotone curves. On each constant-propensity interval, integrate the positive part of the gap between the success chance and the sure amount for a decline and the opposite gap for an attempt. The same widths give integrated attempt frequency and the integrated absolute difference of the two interpolated binary curves. The test suite independently verifies the deterministic identity by midpoint quadrature and checks a nonmonotone stochastic example.

One draw per context cannot identify the latent propensity or separate route effects from sampling variation. Without shape or interpolation assumptions, isolated grid points impose no informative bound on the continuous integral of propensity or disagreement beyond zero to one. The interpolated integral describes these responses only. Even a pointwise oracle on this grid can incur positive interpolated regret.

For Astra only, if the separate prediction instrument passes and finishes the matching fixed-posterior panel, join the 16 binary predictions as an independent constant-choice benchmark. Report the mismatch and loss from using Yes as attempt at all amounts. This benchmark makes no probability-calibration claim. Sol has no qualified matching prediction endpoint. Continuous decomposition forecasts and links to executed sequential policies require separate verified matching measurements.

## Overlap, inputs and replay

The [decision verification](https://github.com/mandra-thomas/text-wm/tree/30174c3e4c7107b8745f556dd94f7dd009608bc8/notes/research/decision_verification_2026-12-25) and [calibration studies](https://github.com/mandra-thomas/text-wm/tree/a4328251a16c10eef3afc86cd3fcfc098053f5335/notes/research/calibration_decisions_2026-12-25) apply decision rules to previously collected scores. The [joint decision rehearsal](https://github.com/mandra-thomas/text-wm/tree/d670484b810d23f2f120dc29bac1fe2421a8fc2f/notes/research/evidence_to_decisions_2026-12-24) concerns two uncertain actions. The [evidence sequence protocol](https://github.com/mandra-thomas/text-wm/tree/2165a7a3e4bbc18591b03fb06cfee9a9448853be/notes/research/eproc_extension_execution_2026-12-24) varies prior and report sequences. No reviewed predecessor elicited these five direct payoff choices on each matched route. The campaign key audit found no overlap among the new requests with the historical decisions, registered intervention panels or recorded requests. The separate half-payoff anchors are intentional exact matches.

Run `python test_threshold.py` with Python 3.10 or newer. The generator uses the pinned fixed-panel manifests and changes only the exact decline sentence for off-center amounts. The index records ordered panel hashes. Evaluation prompts are excluded. Reproduction from published codes requires only the standard library. Run `python threshold_analysis.py live/*.observations.json` after the first release. Each output line is the corresponding summary. Verify registration files with `shasum -a 256 -c SHA256SUMS`. Completed observations and summaries receive separate checksums under `live/`.

Practice codes follow game then amount. Grid codes follow family, format control then supplied, reversed then favorable, then increasing amount except one half. Original controls follow each family's main curves in random, sure failure and sure success order. Joined anchors follow the same ordering restricted to one half. Prediction codes follow the 16 main curves. One means attempt or Yes and zero decline or No. Minus one denotes malformed text, minus two truncation, minus three an invalid response structure and minus four an unavailable join. No reply text or provider identifiers enter the published observations.
