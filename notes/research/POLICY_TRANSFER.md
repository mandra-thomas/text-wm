# How Agent Policies Shape Learned World Models

**Paper B · Working scope, 28 December 2026** · [Program overview](BIG_PICTURE.md) · [Research agenda](AGENDA.md)

A player who knows the layout rarely reaches into an empty cupboard. A careful player without that knowledge may inspect the cupboard first. A random player may try every door. All three encounter the same physics, yet they give a learner very different examples of what happens after a reach.

**How does the policy that generates training trajectories determine what a world model learns, and how well does that knowledge transfer to another agent?** A policy is the rule an agent uses to choose actions. A trajectory is the sequence of actions and observations it produces. The central evaluation changes the agent using the model, then asks how much of the change in accuracy we can explain.

## Why the model ranking reverses

In an [exploratory six-box study][cross], OLMo 2 1B was trained on 20,000 episodes per run. One player saw the hidden layout. The other saw only the transcript available to the model. Both chose randomly on one fifth of steps. For this comparison, keep the same 250 pickup queries selected by the privileged player and the same model predictions. Change only the exact success probability used to score them.

| Whose trajectories trained the model? | Predict the privileged player’s own outcomes | Keep that player’s history and let a planner set the last action | Let a planner set all actions in the history and the last action |
| --- | ---: | ---: | ---: |
| Player with private layout information | **0.0010** | 0.3711 | 0.3669 |
| Player with only the visible transcript | 0.3710 | **0.0023** | **0.0013** |

Entries are mean squared errors against exact probabilities, averaged over three training seeds. Lower is better. The middle evaluation preserves what earlier choices reveal, but the final pickup no longer tells us what the demonstrator knew. Changing how we interpret that last choice accounts for most of the reversal here. The final column also removes the information conveyed by the earlier choices, while retaining the physical observations. All three evaluations reuse fixed queries. They measure prediction error rather than the cost of executing a plan.

Both models fit their respective training targets closely on these queries. Held-out demonstration accuracy alone would select the model with the larger error for the planner. Prior experiments anticipated this reversal. The informative part is its size for this model, world and query population. See the [metrics][crossmetrics] under `E2_evaluation_selection`, entry `P`.

## What can change when the collector changes?

| Channel | Why it matters | How to distinguish it |
| --- | --- | --- |
| Information in a choice | A player sees a private fact and chooses an action accordingly. | Vary the link to hidden success while fixing action frequencies given the visible context. Compare recorded and deliberately chosen actions. |
| History and action coverage | A careful player avoids errors. Some actions receive little or no direct supervision. | Count visits and supervised successes and failures. Compare on shared queries, report unsupported cases separately and vary supervision at fixed histories. |
| Generalization | A relationship learned under uncertainty may persist after an observation settles the outcome. | Change only uncertain training examples. Keep the exact settled examples and their training schedule identical. |
| Deployment | Different agents encounter different situations and ask different questions. | Use both a common query panel and each agent’s own histories and actions. Measure actual planning cost separately. |

### An accounting identity for supported queries

For a visible history $h$, fixed action $a$ and goal $g$, write $x=(h,a,g)$. Let $\pi$ be the training policy and $\mu$ the deployment policy. For a binary outcome $Y$, define

$$
p_{\pi}^{\mathrm{obs}}(x)=P_{\pi}(Y=1\mid h,a,g),\qquad
p_{\mu}^{\mathrm{int}}(x)=P_{\mu}(Y=1\mid h,\operatorname{do}(a),g).
$$

The first probability conditions on a recorded choice. The second fixes the queried action and uses the deployment process for the preceding history. For a learned probability estimate $q_{\theta,\pi}$, evaluated at the same query throughout,

$$
q_{\theta,\pi}-p_\mu^{\mathrm{int}}
=
\underbrace{q_{\theta,\pi}-p_\pi^{\mathrm{obs}}}_{\text{error fitting the recorded outcomes}}
+
\underbrace{p_\pi^{\mathrm{obs}}-p_\mu^{\mathrm{int}}}_{\text{difference between prediction targets}}.
$$

The second term is where [selection by an informed demonstrator][theory] provides a quantitative explanation. The first can remain even when the two targets agree. For example, if the visible history logically rules out success under shared dynamics, any positive predicted probability is a learning error on a supported query. Absolute error matters here because a large change in log odds can occur near zero probability.

The two signed terms can offset each other. Squaring the total error introduces a cross term, so the two squared components alone do not add up to deployment loss. The average also depends on which queries the deployment policy encounters. If a query has zero probability under the training policy, its observational target is undefined. Account for extrapolation separately. A missing example in a finite sample alone does not prove zero probability.

## What the experiments establish

**Selection and mixtures.** In the [scaling study][b], Qwen3-8B learned 93.8% of the change in the logged association between the informed and anti-informed extremes. This measures a change in a specified task contrast, not the fraction of all dynamics learned. For OLMo 2 1B, [mixing whole episodes][mixture] from a privileged player into one tenth of the training set retained 44.2% of the full excess at 20% exploration and 25.9% at 50% exploration. The forecasts were 42.8% and 26.4%. Excess is task dependence beyond what the physical outcome probabilities justify. The fractions locate the mixture between two training baselines, zero for the public-information player alone and one for the privileged player alone. Accurate averages leave open whether the theory distinguishes individual histories better than history length.

**Composition and exploration.** In the [OLMo 2 1B cross-policy study][cross], both mixtures contained one quarter privileged episodes. Replacing some competent public-information episodes with random and more exploratory ones lowered mean squared error on the privileged player’s pickups from 0.22347 to 0.11702 against the all-actions intervention. All twelve estimates favored the broader mixture. The prespecified exploratory rule favored the broader mixture on ten of the twelve sets and left two unresolved. Exploration and the number of supervised pickup outcomes changed too. Exact pooled predictions explain much of the gain. The comparison cannot isolate a benefit of diversity itself.

The [metrics][crossmetrics] give 0.2234700002 for the narrow mixture under `E4_heterogeneity → dep_P → H4_minus → M25 → second`. The results note reports 0.224. This summary follows the metrics.

**Limits of transfer.** On natural ALFWorld trajectories the primary standardized comparison of privileged and public-information training was unresolved for [Llama 3.1 8B][llama]. For [OLMo 2 7B][olmo] it was unresolved across reported scales. The [BabyAI check][babyai] established that Qwen3-1.7B-Base could distinguish unseen from observed-empty cells using history in that setting. It included no goal. Generality across environments remains open.

**Consequences.** In the controlled two-step planner, [Qwen3-8B][b] incurred an additional 3.245 percentage points of lost expected success from showing the matching task instead of neutral after informed versus uncoupled training. This does not identify which errors caused that loss. In a separate [planner study][retry], the upper confidence limits on harm through already settled predictions in the deployed planner were 0.67 points for OLMo 2 1B and 0.22 for OLMo 2 7B. Keep the route through settled errors distinct from overall cost.

## Proposed order of investigation

1. **Reconstruct transfer across policies.** Start with the existing training-by-deployment matrix. For each model report fit to its own training law, error on matched queries and performance on the deployment policy’s own queries. Separate changes in target from changes in the mix of queries.
2. **Isolate transfer into settled cases.** Extend the [supervision experiment][settled] with identical settled training examples across conditions. Compare positive, absent and reversed associations on uncertain examples. Read retries, locks and carried objects separately.
3. **Test predictions for individual histories.** Use the [matched histories][mixture] to challenge length, recency, object-location and stepwise mixture explanations. Where rival predictions nearly coincide, agreement alone has little power to choose between them.
4. **Separate competence, information and exploration.** At a fixed transition budget, compare policies that vary in use of public evidence, access to private information and random exploration. Match the number of supervised actions where possible. Include an equally exploratory comparison before attributing an advantage to policy diversity.
5. **Test generality selectively.** Derive a prediction in a second environment with a different information structure before training. Repeat at larger scale where the competing explanations predict different outcomes.

The first four questions can be investigated without a successful correction algorithm. Use reweighting and cleaner experience as diagnostic interventions here. The [methods direction](AGENDA.md#what-would-make-correction-useful) asks how to collect better data under a budget. Repeated generations of policy-driven collection introduce a separate feedback problem. These priorities leave all existing study rules and outcomes intact.

[cross]: https://github.com/mandra-thomas/text-wm/blob/f7ea56286c7f735d07ad8a690ddce6cffb83e890/notes/research/W5_results.md
[crossmetrics]: https://github.com/mandra-thomas/text-wm/blob/f7ea56286c7f735d07ad8a690ddce6cffb83e890/notes/research/W5_analysis/W5_metrics.json
[theory]: https://github.com/mandra-thomas/text-wm/blob/9e9c312dfcb24ca048e54e267612478bbba168a8/notes/research/PB_matched_2026-12-25/THEORY.md
[b]: https://github.com/mandra-thomas/text-wm/blob/b64f560bca9eaecb47efa8c9e75035d20652fa3c/notes/research/LM_results_2026-12-24.md
[mixture]: https://github.com/mandra-thomas/text-wm/blob/9e9c312dfcb24ca048e54e267612478bbba168a8/notes/research/PB_matched_results_2026-12-25.md
[llama]: https://github.com/mandra-thomas/text-wm/blob/b54382a1099daa7bf3dac341f5ca5ec27297d1ed/notes/research/A_results.md
[olmo]: https://github.com/mandra-thomas/text-wm/blob/f3460de0b30f4322093264b635356bd83de9e56b/notes/research/A2_results.md
[babyai]: https://github.com/mandra-thomas/text-wm/blob/b40849952ff36ef46da0f641a4608ceba742ad91/notes/research/PB_OB2_smoke3_results.md
[retry]: https://github.com/mandra-thomas/text-wm/blob/661f7015076ec02fd1bb4a20aab3c8692debe317/notes/research/W8e_results.md
[settled]: https://github.com/mandra-thomas/text-wm/blob/952c1a774b39e61d0ccf3b4500f34e9e749b6524/notes/research/PB_ST_results.md
