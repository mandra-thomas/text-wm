# How experience shapes a world model

**Research program overview · 28 December 2026** · [Evidence and open experiments](AGENDA.md) · [Paper B](POLICY_TRANSFER.md)

**How does the experience available to an agent shape its understanding of the world, and which experiences should it acquire to make better decisions?**

A world model predicts what will happen if an agent takes an action. Imagine a household robot deciding whether to reach into a cupboard for a mug. It has three kinds of evidence.

- A resident requests a mug. If the resident has checked the cupboard, the request may tell the robot something about its contents.
- The robot learned from demonstrations. An expert who could see inside may have reached in only when a mug was present. The robot’s own decision to reach carries no such information.
- The robot can inspect the cupboard. Inspection costs time, but it may change the next decision and supply a useful example for later training.

The same pickup connects three research questions. What can the robot infer from a request? Which regularities from an expert’s experience transfer to the robot? When is acquiring an observation worth its cost?

## How the projects fit together

| Scientific question | Main contribution | What would connect it to the next question? |
| --- | --- | --- |
| **Measurement.** What information changes a prediction? | Paper A examines explicit instructions. Paper C provides controls for relevant, redundant and irrelevant cues. | Distinguish a score that moves in the right direction from a correct ranking, probability or choice. |
| **Explanation.** How does experience produce that behavior? | Paper B changes the policy that generates training trajectories. The resident studies change examples in the prompt while keeping model weights fixed. | Predict which effects persist with a different collector, speaker or deployment agent. |
| **Intervention.** What would improve decisions? | Collection and correction studies compare ways to acquire new data or change the use of existing data. | Show an absolute gain for an independently evaluated agent at a fixed cost. |
| **Dynamics.** What happens when predictions shape subsequent experience? | Iterated learning studies how the current model affects the data available to its successors. | Predict when errors disappear, persist or grow, and test that prediction against a fixed collector. |

Interactive experiments connect all four questions. They ask whether a prediction changes an action and what that action costs over a full trajectory. The projects share a way of asking questions. A similar error in a prompted model and a model trained on selected demonstrations does not establish a shared mechanism.

## What the evidence changes

### A useful response can still lead to a poor decision

Paper A holds a physical action fixed and changes how an instruction is assigned. A request can favor something present, something missing or neither. If the model starts with a large preference for the named object, a sensible response to reversal may still leave the wrong object ahead. The [mapping experiments](AGENDA.md#what-would-justify-expanding-each-direction) show why the strength of that preference matters.

A correct ranking also leaves the decision threshold open. Suppose reaching earns one point on success and nothing on failure, while passing earns half a point. A model that assigns success probabilities of 0.8 and 0.6 ranks two pickups correctly when their true probabilities are 0.7 and 0.3. It still tries both, losing 0.2 expected points on the second. This illustrative example distinguishes ranking from choosing well.

### The best predictor of a demonstration can be a poor guide to action

Paper B asks what a model learns from the trajectories of a particular agent. In the [same-query comparison](POLICY_TRANSFER.md#why-the-model-ranking-reverses), changing the reference from an expert’s recorded outcomes to the consequences of the planner’s own actions reversed the ranking of two OLMo 2 1B training conditions.

Private information explains one way this can happen. A cautious agent with no special information may also avoid failures, leaving a learner with few examples of them. Separate what a choice reveals, what the collector rarely tries and how the learner generalizes from the examples it receives. [Cross-policy evaluation](POLICY_TRANSFER.md#what-can-change-when-the-collector-changes) tests each explanation against the situations a new agent encounters.

### What a request history can establish

A model can count how often a resident requested an available object. A stronger test asks why the count was predictive. One resident might inspect the inventory while another always requests the most common object. They may have equal match rates in the original homes. After stocking patterns change, their requests can have different implications. The history must contain enough evidence to distinguish these explanations.

In a [16-family pilot][resident], the model saw eight visits in their original order. Each family used new objects for the test. Joint success required ranking two requests correctly for one fixed pickup under both informative histories. The table gives the number of families meeting that criterion with the paired success and failure questions.

| Model | Request record alone | Same record with counts supplied |
| --- | ---: | ---: |
| [Gemma-4-31B-it][gemma] | 12 of 16 | 16 of 16 |
| [Qwen3.8-27B][qwen] | 0 of 16 | 3 of 16 |

**What changed for the decision?** The pilot tried a pickup when its paired score was positive and passed otherwise. Passing earned half a point. Averaged over both requests and both informative histories, the optimal expected payoff was 0.615. Gemma’s expected payoff stayed at 0.558 when counts were supplied, even though its rankings became perfect on this panel. Qwen3.8’s expected payoff moved from 0.500 to 0.504. These are payoffs computed from the scores and known probabilities. Directly asking the model to choose an action was a separate test.

These descriptive counts motivate separating estimation of a pattern from its application. Adding counts also changes the prompt. The comparison cannot identify the internal calculation or demonstrate transfer after a change in access to information. The [earlier eight-house supplement](AGENDA.md#priorities-and-evidence) used a different model of how requests arise and required correct rankings for both pickup targets. The studies cannot measure improvement over time.

## Which experience is worth collecting?

This is the proposed methods question. Suppose a learner has a fixed budget for collecting transitions, where a transition records an action and its outcome. We can compare ways of spending the budget by asking how well the trained model serves agents it has never encountered.

Let $\pi$ be a collection policy, the rule used to select actions while gathering data. Let $\Pi$ be the set of feasible policies. Training on $N$ transitions from $\pi$ produces a model $q_{\theta(\pi,N)}$. Let $\mu$ index a deployment agent drawn from a specified population $\mathcal M$. Define regret $\mathcal R_\mu(q)$ as expected payoff lost by using model $q$ relative to the best decision rule with the same information and available actions. One possible design objective is

$$
\pi^\star \in \underset{\pi\in\Pi}{\arg\min}
\ \mathbb E_{\mu\sim\mathcal M,\,\mathrm{data},\,\mathrm{training}}
\left[\mathcal R_\mu\!\left(q_{\theta(\pi,N)}\right)\right].
$$

The expectation includes variation in collected experience and training runs. Choose the deployment population, budget and comparison policy before evaluation. If collecting an expert trajectory and collecting a random one have different costs, compare under a common cost budget as well. Report performance separately for each deployment agent so an average gain cannot hide a failure on a particular agent.

| Collection strategy | What it could contribute | Main risk to test |
| --- | --- | --- |
| Expert demonstrations | Efficient examples of useful behavior | Private information and few observed failures |
| Random exploration | Attempts an expert might avoid | Spending most of the budget on situations the planner rarely encounters |
| Exploration using public evidence | Experience close to the intended deployment setting | Gaps around unfamiliar mistakes |
| A mixture of policies | A wider range of histories and actions | Confusing diversity with extra exploration or supervision |
| Sampling uncertain predictions | New labels where estimates are imprecise | Confident errors can escape detection |
| Sampling consequential decisions | Evidence where a mistake could change the best action | A poor estimate of action costs can direct sampling to the wrong places |

Start by asking which predictions the existing logs determine. If several probabilities remain possible but all imply the same decision, another observation may have little immediate value. If they imply different decisions, compare targeted observations with uniform and stratified sampling at equal cost. Include cases where the targeting signal is misleading. The [correction results](AGENDA.md#what-would-make-correction-useful) show why a smaller task effect alone is an unreliable measure of improvement.

## Where to invest next

These are tentative judgments about the value and difficulty of the next comparison. The [research agenda](AGENDA.md) links to the underlying studies and their qualifications. This overview leaves registered designs and outcomes unchanged.

| Direction | Evidence and risk | Recommended commitment |
| --- | --- | --- |
| Paper A | Advanced behavioral evidence. Additional wording variants may leave the same explanations open. | Finish the synthesis. Prioritize checks that could change interpretation or scope. |
| Paper B | Strong controlled results. Natural-trajectory comparisons leave important generalization questions open. | Make transfer across agents the next major analysis. Test quantitative predictions before widening the model set. |
| Collection and correction | A promising methods problem. The useful targeting signal may be unobservable. | Develop the theory and test a small equal-budget comparison using only information available at deployment or collection. |
| Historical learning | Early evidence depends on model and task design. Counting can mimic learning a source’s behavior. | Keep a focused pilot. Test unfamiliar objects, changes in information access and changes in behavior independently. |
| Interactive consequences | Effects vary by model and decision procedure. A change in a local choice can lead to different later states. | Predict a change in full-episode cost before varying a single decision rule on new games. |
| Paper C | A working diagnostic prototype. Its added predictive value is open. | Use it across projects. Expand if it predicts independent failures beyond accuracy and calibration. |
| Iterated learning | The main neural feedback comparisons were not assessable. More rounds alone could repeat the same ambiguity. | Derive a prediction in a simple system first. Specify retained data, model state and exploration before testing feedback. |

The near-term priority is to explain **which experience transfers to which agent**. That answer would tell us which gaps better data might close, which require a different learning method and which have little bearing on decisions.

[resident]: https://github.com/mandra-thomas/text-wm/blob/1cef2e3595931c1745fd996b9712cfa66ad80ce3/notes/research/resident_history_2026-12-28/B/PLAN.md
[gemma]: https://github.com/mandra-thomas/text-wm/blob/1cef2e3595931c1745fd996b9712cfa66ad80ce3/notes/research/resident_history_2026-12-28/B/gemma/README.md
[qwen]: https://github.com/mandra-thomas/text-wm/blob/1cef2e3595931c1745fd996b9712cfa66ad80ce3/notes/research/resident_history_2026-12-28/B/qwen/README.md
