# Learning about the world from other agents

**Tentative research agenda · 28 December 2026**

Read the [program overview](BIG_PICTURE.md) for how the projects fit together, their relative priorities and the proposed objective for collecting experience. This page tracks the evidence and the comparisons that could change those priorities.

A resident looks inside a cupboard and requests a mug. That request can tell us something about the cupboard. A demonstrator who sees inside may also reach for the mug only when it is there. A planner considering the same reach has learned nothing new from its own choice.

**How can an agent use other agents’ behavior to predict what will happen when it acts?** There are two ways experience enters the problem. A model may read an instruction or a history of requests at prediction time. It may also have learned from thousands of trajectories during training. The two routes can produce similar errors for different reasons.

The practical test is transfer. Does the prediction still work when the speaker, the collector of training data or the agent using the model changes? A useful model may need to retain information supplied by a request while discounting information supplied only by a demonstrator’s choice.

This agenda extends the [December research questions][agenda] and the [original settled-outcome study](../../README.md#the-test). It records priorities and possible tests. Existing registrations, results and [claim boundaries][register] stand. This page does not register new experiments, authorize runs or alter any study’s decision rules.

## Priorities and evidence

Finish the behavioral analysis in Paper A. Next, bring together the trajectory studies in [Paper B](POLICY_TRANSFER.md), with transfer across agents as the central evaluation. Develop the theory of experience collection and correction alongside a small pilot on learning from requests. Use the other directions to test specific predictions before expanding their scope.

The paper labels below describe scientific questions. Earlier workstream letters and the letters inside individual experiments have their own meanings.

| Direction | What the evidence supports | What would advance the claim |
| --- | --- | --- |
| **Paper A · When instructions are evidence** | [Assignment reversals and code dictionaries][A] separate a response to evidence from getting both rankings right. The result depends on presentation and model. | Connect the size of the response to the preference it must overcome. Check equivalent orderings, mappings, forecasts and actual decisions separately. |
| **[Paper B · How Agent Policies Shape Learned World Models](POLICY_TRANSFER.md)** | The [cross-policy study][cross] shows how a model can accurately predict a demonstrator yet poorly predict a planner’s outcomes. [Controlled training][b] and [mixture forecasts][mixture] isolate the role of private information. | Separate selection, coverage, exploration and generalization. Predict which training experience transfers to unfamiliar agents at a fixed data budget. |
| **Experience collection and correction · Theory and methods** | [Reweighting][corr] improved Qwen3-8B predictions for the planner on unsighted objects while worsening predictions for the demonstrator. In a separate small Transformer, a smaller task penalty accompanied worse absolute performance. | Determine which decisions are identifiable from logs and where a limited number of new interventions improves absolute performance. |
| **Learning from requests · Parallel pilot** | The [original comparison][practice] remains not assessable for both models. In the eight-house supplement, [Gemma][histg] and [Qwen3.8][histq] each ranked both targets correctly under both rules in zero of 32 families using history alone. A [separate resident pilot](BIG_PICTURE.md#what-a-request-history-can-establish) uses a different task and criterion. | Separate learning a request pattern from applying it. Test transfer when two sources with equal historical match rates encounter different conditions. |
| **Interactive consequences · Targeted validation** | [Executed crafting games][craft] show model-dependent costs. [Changing fallback on fixed menus][fallback] can prevent individual errors without reducing the overall objective penalty. | Predict a policy interaction before running complete trajectories. Compare costs on the paths each policy actually visits. |
| **Paper C · Shared diagnostics** | The [prototype][diag] tests programmed predictors on physical inputs, evidence and irrelevant cues. | Ask whether the diagnostics predict new decision failures beyond ordinary accuracy and calibration before expanding the benchmark. |
| **Repeated learning · Longer term** | The [primary neural feedback comparisons][feedback] were not assessable under their competence requirements. | First derive predictions for when exploration or retaining old experience should erase, preserve or amplify an error. |

## What would justify expanding each direction?

**Paper A asks what a prediction reveals about evidence use.** In the [retrospective dictionary exchange][mapping], both favorable and reversed score gaps moved in the same direction in every one of 32 houses for each model. Gemma switched 21 of 64 rankings with one tie. Qwen3.8 switched all 64 yet got both rules right in zero houses under either dictionary. A large change in preference can coexist with little change in the average response to the rule. These data support a behavioral distinction. They cannot locate an internal cause. Give priority to tests that distinguish explanations or change the decision conclusion.

**Paper B asks which aspects of experience transfer.** Changing the collector can alter what its choices reveal, which situations appear and which failures receive supervision. A model can also mishandle a familiar signal in a new situation. The [training and transfer note](POLICY_TRANSFER.md) separates these possibilities and explains why the order of two models can reverse when the evaluation target changes. Correction and feedback are follow-up questions. Neither has to succeed for an explanation of learning to be useful.

**The historical pilot asks what a model can learn at prediction time.** Inferring a match rate is a first step. A stronger finding would separate sources with the same historical accuracy when information access or object prevalence changes. Compare inferred reliability, its use in a physical forecast and the resulting decision. A resident identity effect alone would not establish reasoning about a resident’s beliefs.

**The methods question is where new experience is worth collecting.** Some uncertainties about hidden information never change the best available action. Identify the ones that do. Compare collection strategies at equal cost, with the same observations available to the learner. Expand to larger models if targeted collection improves absolute performance on independent decisions and preserves useful evidence.

**Interactive experiments test when prediction errors matter.** In [180 executed crafting games per model][craft], showing the actual objective compared with neutral exploration added 2.87 interactions for Qwen3.5-9B, 1.01 for Qwen3-8B and 0.09 for Gemma-4-31B. Mistral-7B used 0.15 fewer, with an interval spanning zero. A useful next result would predict when changing the decision procedure amplifies or suppresses that cost on new games. A controlled pickup forecast alone cannot establish a trajectory cost.

**Paper C and repeated learning have different roles.** Use Paper C to test whether a cue changes the physical outcome, reveals a hidden state or carries no relevant information. Show that the diagnostic predicts failures on independent decisions beyond ordinary competence before building a larger benchmark. For repeated learning, specify what each generation retains, including old data and model state. Compare against a fixed collector to separate feedback from simply receiving more training.

## A proposed experiment linking instructions and demonstrations

Independently vary how a resident selects a request and how a demonstrator selects a pickup. Give the planner the request and the same visible history, then ask about a fixed pickup. Hold physical dynamics constant. In this example an uninformed source makes choices independent of hidden inventory given the public information. An informed source uses private inventory information in a specified way.

| Resident | Demonstrator | Evidence the planner should use beyond the visible history |
| --- | --- | --- |
| Uninformed | Uninformed | Neither selection adds evidence. |
| Informed | Uninformed | Keep the evidence in the request. |
| Uninformed | Informed | Discount the association between attempted pickups and hidden inventory. |
| Informed | Informed | Keep the request evidence while discounting selection of the demonstrated action. |

Vary the direction as well as the strength of each relationship. Include cases where the two sources reinforce, oppose or exactly cancel each other. Compare prediction of a recorded attempt with prediction of a pickup chosen by the planner.

### Why cancellation is informative

Let $S$ indicate whether the mug is present, $H$ be the public history before the request, $G$ the request and $A$ the action. Assume a common prior given the history, a shared request mechanism and positive probabilities for the observations considered. The planner chooses using only public information and the request. For a pickup that succeeds exactly when the mug is present, posterior odds of presence give the odds of success.

Write $O_H$ for the prior odds of presence. Let $L_G$ be the likelihood ratio of the request under presence versus absence given the history. Let $L_A$ be the analogous likelihood ratio of the demonstrator’s action **conditional on the request and history**. The two targets are

$$
O_{\mathrm{log}}(S\mid H,G,A)=O_H L_G L_A,
\qquad
O_{\mathrm{plan}}(S\mid H,G,\operatorname{do}(A))=O_H L_G.
$$

For example, start with even odds. The resident makes this request with probability 0.9 when the mug is present and 0.1 when absent. Given that request, the demonstrator attempts the pickup with probability 0.1 when present and 0.9 when absent. The two factors cancel in the log.

$$
P_{\mathrm{log}}(S=1\mid H,G,A)=0.5,
\qquad
P_{\mathrm{plan}}(S=1\mid H,G,\operatorname{do}(A))=0.9.
$$

An accurate predictor of recorded attempts can therefore miss a strong reason to act. Compare this case with a wholly uninformative pair of sources, which also gives even odds in the log. A correction that only shrinks the observed task effect toward zero cannot distinguish these cases. Specify what extra data tell the learner which mechanism generated the records.

This calculation holds the state distribution given the earlier history fixed. In sequential use, previous choices can themselves reveal private information. [Account for how the history was generated][theory] before attributing the entire discrepancy to the final action. For stochastic transitions, average the physical outcome probabilities over the resulting state distribution.

## Two complementary learning tests

**Training on demonstrations.** Hold the evaluation queries fixed. Compare a forecast that treats one player as the source of a whole episode with alternatives that mix players at every step or rely on length, recency or object locations. The [matched-history panel][mixture] gives theoretical predictions. Agreement with a prediction shared by several accounts cannot distinguish them.

For [outcomes already settled by the transcript][settled], keep the supervised examples, targets, weights and training schedule identical across conditions. Change the association with hidden success only on uncertain examples, from positive through independent to negative. Repeat at different levels of settled supervision. Report failed retries, locks and already carried objects separately. A signed change would identify transfer across training examples. It would leave the internal mechanism open.

**Learning from requests in context.** Keep model weights fixed. The [resident pilot][resident] compares raw records with supplied summaries and tests policy identification separately from physical forecasts. A model can count matches without learning why a resident was reliable.

For a proposed transfer test, give two residents the same historical match rate. One checks inventory and the other always requests the historically common object. Show enough information about inventories, alternatives, access and requests to distinguish the policies. Change prevalence or inspection access independently. Ask about unfamiliar objects, swap resident identities, then test adaptation after a change in behavior. Include cases in which direct observation settles the outcome. Where the available records cannot distinguish the policies, report the ambiguity. Success on one schedule alone cannot establish reasoning about beliefs or intentions.

## What would make correction useful?

In the [small Transformer experiment][corr], weighting reduced the penalty for showing the task by 4.14 percentage points in the informative world. Yet expected success fell by 1.95 points with the task and by 6.09 points with the neutral instruction. The apparent gain came from a larger loss under neutral. This motivates evaluating methods against the planner’s actual objective.

1. **Identify the target.** Specify the deployment population, what each player observes, which actions occur in the log and what can be randomized. Start with [examples where identical records admit different action effects][examples]. Establish which assumptions recover a unique prediction.
2. **Bound the decision.** When several probabilities remain possible, derive their range under explicit limits on selection. For a single known payoff threshold, the decision is settled if the whole range lies strictly on one side. Distinguish uncertainty that persists with unlimited logs from sampling error.
3. **Spend interventions where they matter.** Compare uniform and stratified sampling at equal cost with selection by disagreement, width of the range, proximity to the threshold or expected decision loss. Test misleading targeting signals as well as useful ones. Separate methods using visible information from oracles with access to hidden state.
4. **Evaluate on independent decisions.** Seek finite-sample bounds relating coverage, strength of selection and intervention budget to prediction error and regret, the expected payoff lost relative to the best available action. Check on a second environment with different information or transition rules before claiming generality.

For an interactive test, hold the proposer’s task information fixed. Vary verifier access to the objective and change only the fallback when every candidate is rejected. Record the prediction, the chosen action, the full trajectory and total cost. Report absolute performance under each condition alongside the change in the objective penalty. A better score, a repaired local choice, higher total payoff and a smaller penalty are four different findings.

## How to read future updates

Report each model and elicitation method separately. When comparing two task lines, show each against the same neutral reference. Label omission and random assignment separately. Keep continuous rankings, threshold decisions and generated answers distinct. Preserve failed qualifications and label later analyses of reused examples as supplementary. Link each update to its design and released evidence, and keep predictions separate from trained-model observations.

[A]: https://github.com/mandra-thomas/text-wm/blob/8e6ddd326151a943f0006c8f1c41907fbfb04a1c/notes/research/card_midpoint_2026-12-28/REPORT.md
[practice]: https://github.com/mandra-thomas/text-wm/blob/cec9c14c93239ad905e55c01397ff7fcc5c44a19/notes/research/resident_history_2026-12-28/practice/PRACTICE.md
[b]: https://github.com/mandra-thomas/text-wm/blob/b64f560bca9eaecb47efa8c9e75035d20652fa3c/notes/research/LM_results_2026-12-24.md
[mixture]: https://github.com/mandra-thomas/text-wm/blob/9e9c312dfcb24ca048e54e267612478bbba168a8/notes/research/PB_matched_results_2026-12-25.md
[settled]: https://github.com/mandra-thomas/text-wm/blob/952c1a774b39e61d0ccf3b4500f34e9e749b6524/notes/research/PB_ST_results.md
[corr]: https://github.com/mandra-thomas/text-wm/blob/7e5d8ebb7f1af217cbe86e04b1abba68527ef792/notes/research/integrated_campaign_2026-12-24/PAPER_B.md
[examples]: https://github.com/mandra-thomas/text-wm/blob/9e9c312dfcb24ca048e54e267612478bbba168a8/notes/research/PB_matched_2026-12-25/README.md
[craft]: https://github.com/mandra-thomas/text-wm/blob/0bc050e34d598faad6d3a0c39bbee5b2e44656a2/notes/research/predictive_downstream_results_2026-12-25.md
[fallback]: https://github.com/mandra-thomas/text-wm/blob/fe0ffdccf7a955d72746312ec2ddc657c0586784/notes/research/collective_fallback_2026-12-24/RESULTS.md
[diag]: https://github.com/mandra-thomas/text-wm/blob/4a1d1b997b601e673df2401119e52af13086ace1/notes/research/paperC/README.md
[feedback]: https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/PB_IL3_analysis/main/report.md
[agenda]: https://github.com/mandra-thomas/text-wm/blob/c08f20e34e82e5e1a29fffbbd9ea23be2ea6a28d/notes/research/paperA_cpu/BACKLOG_unrun_designs.md
[register]: https://github.com/mandra-thomas/text-wm/blob/304ffced6c61b7c379b16c13e82c40a7db37547b/notes/research/claims_register_2026-12.md
[resident]: https://github.com/mandra-thomas/text-wm/blob/cec9c14c93239ad905e55c01397ff7fcc5c44a19/notes/research/resident_history_2026-12-28/B/PLAN.md
[theory]: https://github.com/mandra-thomas/text-wm/blob/9e9c312dfcb24ca048e54e267612478bbba168a8/notes/research/PB_matched_2026-12-25/THEORY.md
[histg]: https://github.com/mandra-thomas/text-wm/blob/1cef2e3595931c1745fd996b9712cfa66ad80ce3/notes/research/resident_history_2026-12-28/A/gemma/README.md
[histq]: https://github.com/mandra-thomas/text-wm/blob/1cef2e3595931c1745fd996b9712cfa66ad80ce3/notes/research/resident_history_2026-12-28/A/qwen/README.md
[mapping]: https://github.com/mandra-thomas/text-wm/blob/5bd73549b8841defe1886e70a345e91a38135df9/notes/research/mapping_midpoint_2026-12-28/REPORT.md
[cross]: https://github.com/mandra-thomas/text-wm/blob/f7ea56286c7f735d07ad8a690ddce6cffb83e890/notes/research/W5_results.md
