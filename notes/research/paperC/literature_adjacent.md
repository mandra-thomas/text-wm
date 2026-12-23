# Which parts of diagnostic world-model evaluation already exist?

This targeted review covers three named text-world studies and the closest adjacent evaluations found through 23 December 2026. Model scores below are the authors’ reports. This is a primary-source comparison, with inspection of the named projects’ released interfaces where available. No model results were reproduced. A feature left unverified is an open question. A reported experimental contrast can be distinguished from a benchmark’s possible uses.

## Finding

Almost every proposed dimension, including several combinations, has strong precedent. In particular, tests of correct sensitivity and invariance already exist in executable world models. Forecast benchmarks already measure how much a prediction should change. Even a feature acquiring relevance under a task switch has been demonstrated. A narrower question remains plausible. **Can a predictor follow the same cue when it directly controls a transition, use it as evidence when it only reveals hidden state, and ignore it when uninformative, with the action and event fixed?** A positive or reversed channel should be determined by explicit probabilities. The literal cue pair and the question must stay the same across these roles. The rule or observation mechanism must change visibly enough to identify the target.

I found no documented complete crossing of these roles with both matched forecast changes and a test that distinguishes physical effects from diagnostic information in the sources examined. This is a bounded finding, not evidence of priority. A change from the word “goal” to another noun, a new environment, or a union of familiar metrics would leave the main overlap intact.

## Closest threats to novelty

| Proposed distinction | Already demonstrated | What remains to test |
|---|---|---|
| An intervention sometimes matters and sometimes does nothing | [CTE-Bench](https://arxiv.org/html/2609.36647v2) pairs every program intervention with a no-effect companion. For 114 companions the same edit has consequences on another trajectory. [ScratchWorld](https://arxiv.org/html/2606.31689v2) explicitly reports a cross-model trade-off. | Keep the exact cue contrast fixed, excluding a change in edit type as an explanation. Score quantitative changes including reversals and weak effects. |
| Observing a fact versus changing the world | [CLadder](https://papers.nips.cc/paper_files/paper/2023/file/631bb9434d718ea309af82566347d607-Paper-Conference.pdf) uses formal causal queries. Both [early](https://arxiv.org/html/2606.18686v1) and [later ForecastBench-Sim](https://arxiv.org/html/2611.35160v1) reports treat observation and intervention separately. The later study also measures no-news drift and error in sizing updates. | Cross the roles in one action-conditioned generator. Match support, magnitude and lexical form. Compare equivalent changes from different causes and opposite changes from identical words. |
| Infer hidden state, then predict the consequence | [BayesBench](https://arxiv.org/html/2606.30850v1) compares posterior and predictive distributions. [Same Answer, Different Future](https://arxiv.org/html/2611.07913v3) shows matched predictions can hide different subsequent updating. | Ask about state and outcome separately, vary action mappings, and reveal the state in a matched control to remove the informational path only. |
| Same variable switches relevance | [Not All Errors Matter](https://arxiv.org/html/2609.32322v2) changes whether the same bit determines which goal matters. [CTE-Bench](https://arxiv.org/html/2609.36647v2) measures contingent edits. | Distinguish relevance to utility from relevance to dynamics and evidence. Hold payoffs fixed for the dynamics test. |
| Correct uncertainty, calibration and downstream loss | [Probability Contracts](https://arxiv.org/html/2609.37470v2) combines exact worlds, sensor likelihoods, metadata, readout changes and regret. [From Prompts to Posteriors](https://arxiv.org/html/2610.29331v1) compares belief trajectories and active discovery. | Test whether the response profile predicts new failures on disjoint mechanisms and decisions over stronger baselines than accuracy. |
| Context changes that should and should not move a judgment | [CheckList](https://aclanthology.org/2020.acl-main.442.pdf), [EvidenceFlip](https://arxiv.org/html/2612.06967v1), [Which Changes Matter?](https://arxiv.org/html/2605.26530v1) and [GridWM-Judge](https://arxiv.org/html/2611.13596v1) explicitly target both. [DecisionPivot](https://arxiv.org/html/2610.28522v1) already includes permission and state-goal contrasts. | Eliminate shortcuts from edit form. Graded exact answers must be warranted by the evidence available to the predictor. |
| Prediction fidelity versus practical usefulness | [From Word to World](https://aclanthology.org/2026.acl-long.366.pdf), [Yang et al.](https://arxiv.org/html/2411.08794v2), [WorldModelGym](https://reka.ai/labs/research/worldmodelgym) and [Tang et al.](https://arxiv.org/html/2610.24372v1) test replay, decision regret or marginal prediction value. | Use independent downstream tasks, a direct evaluator without a simulator, and a common policy. Fixed-menu arithmetic alone cannot establish predictive validity. |

## What would distinguish the controlled test?

Use a neutral example such as a panel displaying one of two symbols. In one regime the symbol determines how an actuator behaves. In the second, the same display is a noisy report of the actuator’s hidden mode. In the third, an independent display supplies the same symbols with the same marginal frequencies. Include a display whose labels reliably point to the opposite mode and an intermediate reliability. Keep the query, action, event, nuisance wording, symbol frequencies and baseline probability matched wherever feasible. Counterbalance signs, label assignments and encoding. Hold out whole rule families and paraphrases.

A direct effect and an informational update can produce identical forecasts. No score on those forecasts alone establishes that the model distinguishes their origins. Add a full-state reveal under which an observational cue loses its incremental information but a physical switch still matters. Also compare learning a recorded display value with externally setting the display while the underlying mode stays fixed. Verify all displayed combinations have support, especially after revealing state. For independent metadata, verify independence of the target **conditional on everything else shown**. A harmless-looking feature can explain how another signal was generated.

Score base accuracy, proper losses on individual forecasts, signed and absolute response errors, separate null and non-null errors and both members of each pair. Include always-ignore, always-follow, constant, sign-blind and marginal-frequency heuristics, a supplied-posterior arithmetic control, a no-news repeat, and a reversed label readout. Compare models at matched response propensity before interpreting sensitivity and invariance as separate capabilities. A threshold shift alone can move these two scores in opposite directions. If simple predictors using lexical polarity, base accuracy, proper loss, arithmetic ability or generic confidence account for the profile on fresh mechanisms, the selective-relevance claim is weak. If a decision is a deterministic threshold on the same predictions, report induced regret as a consequence. Reserve predictive validity for separately collected outcomes on unseen tasks or policies.

## Source notes

Dates identify the reviewed version or proceedings. The arXiv records here are preprints unless a proceedings version is cited separately. The 2026 dates on two ForecastBench-Sim records refer to distinct papers. The ACL study titled *From Word to World* is the relevant text-simulation paper. AgentWorldBench is a dataset and protocol within the Qwen-AgentWorld report. BYTE-SIZED32-State-Prediction is the derived transition corpus, distinct from the original 32-game resource.

## Named text-world studies

### [Qwen-AgentWorld: Language World Models for General Agents](https://arxiv.org/html/2606.24597v1)

Yuxin Zuo et al. (2026-06-23, v1). §§3–6, Fig. 6, Table 5.

AgentWorldBench samples 2,170 turns across seven domains. Models predict observations from history and action; judges score format, factuality, consistency, realism and quality. Graphical tasks selectively contribute difficult turns. Deterministic and variable content receive different rubrics. Three judges gave similar rankings but different levels. Separate experiments test simulator-based agent training.

Table 5 reports 56.39 versus 47.73 for the 35B-A3B trained and base models, and 58.71 versus 54.74 for the 397B pair. The latter trained aggregate needs reconciliation: displayed domain scores average to 58.76, while dataset-card weighting yields 57.80; released scoring pools valid totals.

This precedents multidimensional observation evaluation and training effects. Judges may accept plausible hidden details; a recorded observation does not identify a conditional distribution. Repeated turns require trajectory-level clustering. No fixed-cue generative-role test was located.

Additional checks include [project release dated 24 June 2026](https://github.com/QwenLM/Qwen-AgentWorld), [dataset card and schema](https://huggingface.co/datasets/Qwen/AgentWorldBench), [valid-only aggregation in eval.py](https://raw.githubusercontent.com/QwenLM/Qwen-AgentWorld/main/eval/eval.py). These live links are mutable.

### [Can Language Models Serve as Text-Based World Simulators?](https://aclanthology.org/2024.acl-short.1.pdf)

Ruoyao Wang et al. (2024-08). ACL short paper, §§2–4, 6.1, Tables 1–4, Apps. B–D.

BYTE-SIZED32-State-Prediction is the corpus inside this study. One of 32 games provides examples. The other 31 contribute 76,369 executed transitions along gold trajectories and their valid one-step alternatives. The evaluation samples 2,954 tuples, stratifying by action verb and whether the action changes state, up to ten each. Given the true preceding JSON state, evaluate action effects, autonomous environment updates, game progress and combined simulation separately. Controls include full versus changed fields, human, model-generated or omitted rules, and a small human comparison.

Table 2 gives GPT-4 game-average dynamic full-output accuracy of 76.1% for action effects, 44.1% for autonomous updates and 59.0% combined with model-generated rules. Static autonomous accuracy rises from 61.9% to 93.8% with difference output. Different subprocesses need not share a dynamic label.

Changed versus unchanged outcomes, component decomposition, and readout effects were studied directly. An unchanged state following an action differs from an unchanged forecast across two contextual variants. The reported task always supplies a ground-truth previous state and is single-step, with no requirement to infer a posterior over hidden states. Near-gold coverage also limits policy generalization.

Additional checks include [release instructions](https://github.com/cognitiveailab/GPT-simulator), [sampling loop in split_test.py](https://raw.githubusercontent.com/cognitiveailab/GPT-simulator/main/data/split_test.py). These live links are mutable.

### [From Word to World: Can Large Language Models be Implicit Text-based World Models?](https://aclanthology.org/2026.acl-long.366.pdf)

Yixia Li et al. (2026-07). ACL long paper, §§3–7, Tables 1–4, Apps. A.1, A.4, C–E.

The study compares prompted and supervised transition models across ALFWorld, SciWorld, TextWorld, WebShop and StableToolBench. Available initial-state information differs by domain. Metrics include next-state/reward matching, word overlap and semantic checks. Imagined action sequences are replayed in real environments. Controls vary behavior-policy coverage, layouts, grounding and verification budgets.

Supervised Qwen2.5-7B reaches 99.87% exact match in ALFWorld and 79.05% in WebShop. Broader policy coverage raises one SciWorld replay-consistency ratio from 0.49 to 0.81. WebShop success with GPT-4-turbo is 17.73% without checkout verification, 33.33% with two attempts and 29.37% with ten.

Replay ratios mix policy and simulator behavior and can exceed one. Domain comparisons change the available evidence. These direct utility tests already constrain a claim that prediction accuracy alone is insufficient, but do not isolate calibrated responses to a fixed cue. The published ACL version governs; earlier author metadata differ.

Additional checks include [evaluation instructions](https://github.com/X1AOX1A/Word2World), [rollout driver](https://raw.githubusercontent.com/X1AOX1A/Word2World/main/scripts/interact_with_world_model/run.py), [replay entry point](https://raw.githubusercontent.com/X1AOX1A/Word2World/main/scripts/interact_with_world_model/cal_wm2real.sh). These live links are mutable.

## Executable interventions and probabilistic forecasts

### [CTE-Bench: Counterfactual Trace Evaluation for Stateful Software Simulators](https://arxiv.org/html/2609.36647v2)

Xinran Zhang (2026-10-28, v2). §§3–4, Tables 1–2, Apps. O–Q, Tables 17–18.

For 255 scenarios in six deterministic Python services, replay a history, change a rule or stored state, and forecast responses to 40 fixed calls. The unedited execution identifies effect steps. Separate memory protocols vary access to earlier true or predicted replies. Appendix Q adds 255 no-effect companions with the same service, prefix and calls but a different edit. Of those, 162 retain the edit type, 114 use edits that matter on another trajectory, and ten alter hidden state without changing observed responses.

Ignoring the intervention gives 75.7% exact responses overall and zero on changed steps. With earlier answers revealed, DeepSeek V4-Flash has 61.2% changed-step and 78.8% companion accuracy. Kimi K2.5 has 61.7% and 75.0%. Both fare worse on contingent than globally inactive edits. Service composition confounds this comparison. Core and companion runs were collected in different months.

This is direct prior art for paired rule/state sensitivity and invariance and even context-dependent relevance of the same edit. Within a companion pair the edit changes. These are deterministic response matches, without a graded, sign-reversed informational channel for that fixed cue. A wrong companion response can reflect ordinary simulation failure. Measure the model on both branches.

### [ScratchWorld: Evaluating If World Models Compute Executable Consequences](https://arxiv.org/html/2606.31689v2)

Yufeng Lin and Jialu Zhang (2026-10-28, v2). §§5–9, especially §7 RQ3 and Fig. 6.

A pinned Scratch virtual machine verifies outcomes for filtered projects and ten synthetic mechanism families. Paired execution changes an action, variable, sprite position, threshold or event condition. Scores separate correct changed fields and values from empty changes, event attribution, and long-horizon hidden-state tracking. Project splits, copy and action heuristics, a state-only versus state-plus-program comparison, and effort/tool ablations constrain interpretation. The latter ablations belong to the one-step study.

In 33 changed and 127 no-op counterfactual cases, Kimi-K3 reaches 40.4% value-aware changed-field F1 and 37.0% no-op accuracy. DeepSeek-V4-Flash records 19.7% and 100%. The seven-model rank association is negative. The study discloses small diagnostic pools, different pools for some comparisons and partial observability.

A changed-versus-invariant dissociation in world models is already explicit. The axes use different metrics and items. A copied outcome or low propensity to predict any change can produce this trade-off. A program-determined target need not be inferable from the evidence shown. A new study needs a common probability target and controls for generic reluctance to update.

### [ForecastBench-Sim: Forecasting Simulated Worlds](https://arxiv.org/html/2611.35160v1)

Jaeho Lee et al. (2026-11-25, v1). §§2, 4–5, Fig. 11 as discussed in §4.2, App. D.4 Table 42.

Repeated simulation gives empirical probabilities and quantiles scored by excess proper losses. In FreeCiv, eight snapshots each have 1,000 continuations. A first forecast is revisited after a true fact is revealed in 400 cells. A stratified 100-cell control asks again with no news. In a separate simulator the paper compares interventions at three coverage levels against a baseline. It includes base-rate and independence comparators.

Across 24 models the reported mean gain over retaining the first FreeCiv forecast is slightly negative. In 185 cells with a shift above 0.05, update direction is correct 86–94% of the time while magnitude is unreliable. On the repeat subset the mean absolute move is 0.027 with no news and 0.187 with a fact.

Already evaluates conditional and interventional forecasts, response sizing, and zero-information drift. The natural and intervention questions use different systems. Repeating with no new information changes the message differently from supplying the same cue through an independent generator. Replay frequencies have sampling uncertainty and condition on simulator state which may exceed the displayed information.

### [ForecastBench-Sim: A Simulated-World Forecasting Benchmark](https://arxiv.org/html/2606.18686v1)

Jaeho Lee, Nick Merrill and Ezra Karger (2026-06-17, v1). §§2.3, 3, Figs. 10–11 as discussed in §3.

The earlier separate record distinguishes natural conditioning from setting a variable in a Freeciv savegame and includes comprehension checks, binary Brier scores and quantile forecasts. Interventions add treasury funds or change government.

The authors report positive intervention gains in both pilots for nine models and a wording placebo for one model.

Even a placebo contrast and observational versus interventional framing within a game are precedented. These two related papers should not count as independent replications.

## Probabilistic coherence, evidence and task relevance

### [Probability Contracts: Accuracy, Coherence, and Decisions Across LLM Interfaces](https://arxiv.org/html/2609.37470v2)

Han Chen and Yingrui Li (2026-10-05, v2). §§3–7, Tables 1–4, Apps. H and J as referenced in main text.

Four configurations with multiple readouts face 1,000 finite worlds with enumerated posteriors, including sensors with explicit likelihoods and missing rules. The study maps events across equivalent requests, tests complement and coarsening identities, independently assigned metadata, layout, option labels, permutations and repeats. It reports per-case distributional error, grouped calibration, proper losses, failure-triggered deferral and oracle regret over costs.

Accuracy and coherence reorder configurations. At defer cost 0.10, Jev changes binary action between equivalent Event and Choice reports in 32.8% of valid pairs, all act-versus-defer changes. Base always defers there. A post-hoc analysis finds that averaging can improve Brier score yet worsen decision loss at some costs. Those cases require the authors’ baseline and uncertainty qualifications.

A finite posterior plus irrelevant context, readout auditing and decision loss is already a benchmark. Its primary within-root relations preserve information or link events under a common posterior. A missing-rule generator is not itself a matched manipulation of causal role. Fixed-cost regret computed directly from the same probabilities is a consequence calculation, insufficient for independent planning validity.

### [Not All Errors Matter: Decision-Relevant Prediction Error Predicts Planning Quality](https://arxiv.org/html/2609.32322v2)

Linhao Wang et al. (2026-09-30, v2). §§3–5, Figs. 3–5, Tables 1–3.

A factored gridworld measures multi-step state error weighted by the impact of individual state dimensions on optimal value. A common planner is evaluated while moving roughly matched noise between relevant and irrelevant coordinates. A color bit goes from irrelevant to selecting an active goal and hazard. An extra bit remains irrelevant.

At approximately matched total error the controlled models can differ by 60 percentage points in planning success. Task-dependent weighting detects the color intervention. Table 3 also shows a learned model with weighted error 0.011 and success 0.04 versus another with 0.383 and success 0.70.

Even switching relevance of the same feature is established. Here relevance concerns downstream value under a changed task, and controlled errors dominate the reported model grid. Failure on learned models makes independent transfer a substantive hurdle.

### [BayesBench: Evaluating LLM Belief Trajectories Under Multi-Turn Evidence Accumulation](https://arxiv.org/html/2606.30850v1)

Ankur Samanta et al. (2026-06-29, v1). §§2–5, 7, Table 1, Figs. 4, 6, 8.

Seven models answer rotated multiple-choice probes in fresh or continuing contexts. Coin and recommendation tasks provide analytic posterior targets. The latter separates inferred user type and held-out rating, including conditioning on the inferred type. Social and triage tasks manipulate framing or communication style.

A closer user-type posterior does not consistently yield closer predictive distributions. Explicit conditioning helps unevenly. Engaging with a narrator instead of passively observing can shift verdicts.

The state-versus-prediction distinction and role of framing already exist. The language-rich cases have no closed-form posterior. Even an independent communication style can help interpret corrupted reports. Independence from the latent cause alone does not license an invariance test after conditioning on other evidence.

### [Same Answer, Different Future: Dissociating Belief Content and Evidence Weight in Language Models](https://arxiv.org/html/2611.07913v3)

Weihan Li et al. (2026-12-04, v3). §§2–5, Table 1 and Fig. 2.

Six open-weight models receive coin records, counts, stated rates with differing source reliability, instructions or activation interventions. Continuation and estimate probes are followed by common new observations against a Bayesian reference where applicable.

Records and equivalent count summaries yielding similar initial estimates diverge under updating in five of six models. Readout and presentation affect estimated evidence weight.

A matched starting forecast and divergent future responses are already demonstrated. This evidence bears on elicitation and retention. It does not establish discrimination of generative roles in action-conditioned transitions.

### [From Prompts to Posteriors: Can LLM Agents Perform Bayesian Inference in Context?](https://arxiv.org/html/2610.29331v1)

Linus Filbry et al. (2026-10-21, v1). §§4–7, Figs. 5–6.

A passive oracle evaluates the model’s own history. An active oracle follows its own experiments. The authors compare posterior divergence and mass on the true class, with reasoning and tool controls. Twenty Questions uses model-derived likelihoods. A synthetic classification task supplies external likelihoods in tractable and computationally demanding variants.

Reasoning brings selected models close to exact updates in the tractable case. The difficult variant exposes numerical failures, with benefits from computation tools.

A toy posterior task may saturate or measure arithmetic. An identification score on separately generated histories differs from testing whether a fixed diagnostic forecasts performance on unseen planning tasks.

## Paired judgments, causal reasoning and state tracking

### [Towards Reliable VLM Judges: State-Conditional Invariance and Presentation-Aware Diagnostics](https://arxiv.org/html/2611.13596v1)

Qinan Zhang et al. (2026-11-10, v1). §§3–5, Tables 1–3.

GridWM-Judge pairs successful trajectories and counterfactual failures. It changes presentation and framing, compares split and composite evidence, and uses action masking and shuffling in a distinct dynamics task.

Stable answers and acceptance of successful trajectories can coexist with poor discrimination of matched failures. Mean interface comparisons in Table 3 are inconclusive.

This already guards against constant responses and separates dynamics from presentation. Its main target is judgment of trajectory success rather than a graded action-conditioned probability.

### [EvidenceFlip: Counterfactual Evidence Audits for LLM Judges in Digital Forensics](https://arxiv.org/html/2612.06967v1)

Arash Mahboubi et al. (2026-12-04, v1). §§3–5, Tables 1–4.

A judge assesses support for fixed hypotheses. Deletion of decisive evidence and substitution preserving a citation should weaken support. Padding, renaming and style changes should preserve it. The authors retain 629 variants of 160 originals, exclude eleven disputed padding cases, and score direction, flips, invariance and parsing.

For the parse-complete judge, an evidence-first rubric raises directional alignment from 63.1% to 70.0% versus generic prompting while nuisance invariance falls from 95.9% to 85.4%. The generic rubric reaches 100% on deletion but 26.3% on substitution.

A joint sensitivity/invariance test and its trade-off are explicit prior work. These directional expectations come from adjudicated support, with different edit families on each side. Exact probabilistic magnitudes do not follow from such labels.

### [Which Changes Matter? Towards Trustworthy Legal AI via Relevance-Sensitive Evaluation and Solver-Grounded Reasoning](https://arxiv.org/html/2605.26530v1)

Chen Linze et al. (2026-05-26, v1). §§2–4, Tables 1 and 5.

Paired changes are annotated by legal materiality and reasoning component. The experiments compare a solver-assisted system with matched backbone variants on factual changes, irrelevant interference and similar statutes.

The authors report better change alignment for the solver-assisted system. The broad taxonomy includes more perturbations than the demonstrated experiments.

Relevant exceptions and irrelevant references are already evaluated jointly. The outcome is statute selection under encoded rules. This limits novelty for an authorization example alone.

### [DecisionPivot: A Diagnostic Benchmark for Decision Models in LLM Systems](https://arxiv.org/html/2610.28522v1)

Xialie Zhuang et al. (2026-10-20, v1). §§3–5, Table 4, App. A.2–A.3, A.6.

The generated core has 13 families, including permission inheritance and file-state goals. Pivotal edits change outcomes in most families. The study reports correctness of entire contrast groups, calibration, coverage, threshold effects and group bootstrap intervals.

Perplexity Decider and JEV-27B score 57.0% and 54.4% on the separate reference aggregate while scoring 70.1% and 44.2% on core contrast groups. Overall rankings still broadly agree in the selected eight-model comparison.

This directly weakens novelty for permission or file-store pairs with confidence measures. The tracks differ in content and scoring. Those contrasts do not isolate intervention competence at equal underlying difficulty.

### [CLadder: Assessing Causal Reasoning in Language Models](https://papers.nips.cc/paper_files/paper/2023/file/631bb9434d718ea309af82566347d607-Paper-Conference.pdf)

Zhijing Jin et al. (2023). NeurIPS, §§2–5, Tables 1–2, dataset v1.5.

A symbolic inference engine produces questions and answers across association, intervention and counterfactual reasoning. Natural, nonsensical and counter-commonsense stories vary prior plausibility. Stepwise prompting targets formal inference subproblems.

GPT-4 overall accuracy increases from 62.03% to 70.40% with causal prompting.

Grounded causal ladders and reversing intuitive rules are established. Correct binary answers to causal comparisons need not imply well-scaled probabilistic responses to matched contexts.

### [Multi-Constraint State Tracking with Negation: A Diagnostic Benchmark for LLM World Modeling](https://aclanthology.org/2026.acl-srw.119.pdf)

Ayan Sar et al. (2026-07). ACL Student Research Workshop, §§3–4, Tables 3–6.

The benchmark tracks entities, objects, spatial and temporal constraints in 12 domains. It inserts negated actions that should leave state unchanged and compares matched scenarios with and without them.

Table 6 reports GPT-4o accuracy of 72.4% without and 49.3% with negated actions. Difficulty levels also change several other factors simultaneously.

Matched inert operations are established. This comparison also changes language and sequence length, so cannot by itself isolate epistemic relevance.

### [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442.pdf)

Marco Tulio Ribeiro et al. (2020-07). ACL, §§2.2–4, Tables 1–4.

Minimum-functionality, invariance and directional-expectation tests organize behavior by capability. Templates, substitutions and perturbations test sentiment, paraphrase and reading comprehension.

The authors expose errors including negation and comparison failures, and evaluate the test-design process with users.

The general test taxonomy predates these world-model studies. Specifying directional change alone leaves quantitative response open.

### [Large Language Models Can Be Easily Distracted by Irrelevant Context](https://proceedings.mlr.press/v202/shi23a/shi23a.pdf)

Freda Shi et al. (2023). ICML, §§3–5, Tables 2–4.

GSM-IC adds validated answer-preserving sentences to arithmetic problems and varies topic, entity overlap and numbers. It compares per-variant and all-variants correctness and different prompting and decoding strategies.

Both tested models lose accuracy under distraction, especially when every variant must be correct. Instructions can help.

A nuisance benchmark must control lexical overlap and base-task skill. Removing extraneous text here need not preserve useful evidence elsewhere.

## Decision utility and planning controls

### [LLM-Based World Models Can Make Decisions Solely, But Rigorous Evaluations are Needed](https://arxiv.org/html/2411.08794v2)

Chang Yang et al. (2026-03-19, v2). §§3–5, Figs. 5–9 and App. B.

In 31 text-game environments the authors separate policy verification, action proposal and planning. They vary the fraction of a reference trajectory simulated, then execute generated plans in the environment.

Performance generally worsens as more of a plan is delegated to the simulator. The study explicitly evaluates verification on valid policies only and plans with one proposal at a time.

This extends the BYTE-SIZED32 setting to decisions. A verifier that accepts everything can appear strong on positives. Require both false acceptance and false rejection on plausible candidates.

### [Beyond Next-Screen Prediction: The Decision Value of GUI World Models](https://arxiv.org/html/2610.24372v1)

Sizhe Tang et al. (2026-10-17, v1). §§3–6, Tables 6–8 and App. A.

Hold proposed actions and predicted screens fixed while changing presentation to the evaluator. Compare learned direct ranking to a prediction-augmented version with matched supervision. Separate offline reference matching from online task success and app transfer.

The authors find no detectable extra ranking signal from predicted successors over their learned evaluator. Direct ranking improves AndroidWorld success by 5.8–16.4 points across three proposers versus their initial policies.

This is strong negative evidence for presuming simulation helps. Marginal value is conditional on candidates, evaluator and supervision. A new forecasting diagnostic must face a strong direct decision baseline.

### [WorldModelGym: a decision-based fidelity benchmark for world models](https://reka.ai/labs/research/worldmodelgym)

Reka Labs (2026-07-02). Technical article, The protocol and normalized regret discussion.

The protocol evaluates five fixed action sequences from an observation history against their realized returns, with frozen policies, normalized selection regret and separate reward-prediction error.

The design distinguishes getting the best choice by coincidence from estimating returns well. This entry establishes the protocol only. No leaderboard result was independently verified.

Fixed-menu regret is precedented. The article uses baseline in its introductory expression and worst return in the later explicit definition. Pin the denominator, ties and zero-headroom treatment in any comparison. The dedicated documentation URL redirected during review.

## Coverage and limits

Searches included exact benchmark and paper names plus combinations of relevant or irrelevant interventions, action-conditioned state tracking, counterfactual no-ops, evidence strength, Bayesian updating, causal inference, calibrated probabilities, world-model regret and downstream ranking. References in the closest papers prompted additional checks, notably the two ForecastBench-Sim records. Selection prioritized executable or independently labeled controls and counterexamples to novelty. This is a focused narrative review rather than an exhaustive systematic search. The comparison addresses published protocols and reported effects, with no claim that untested variants are impossible. Code checks cover the public files linked above, without a pinned reproduction. Separate coverage of other named world-model benchmarks and mathematical predecessors should be read alongside this analysis.
