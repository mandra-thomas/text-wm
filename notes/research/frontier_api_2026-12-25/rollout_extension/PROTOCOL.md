# Closed-loop crafting with generated feasibility judgments

This prospective API experiment asks how many interactions a verifier saves or costs over whole games. We replay the original crafting environment and proposal rule with a new readout. Every accepted action changes the simulator before any new forecasts. The proposer always knows the goal. The instruction shown to the verifier is the intervention. Later histories can differ once actions diverge.

## Exact historical checks and limits

We recovered the [frozen design](https://github.com/mandra-thomas/text-wm/blob/30174c3e4c7107b8745f556dd94f7dd009608bc8/notes/research/DS/10_dscl_design.md), deterministic simulator, observation-only proposer, seeds and action horizons. The original verifier used log odds on a grid of one sixty-fourth nat. Each condition had its own independently calibrated threshold. The rule selects the first candidate strictly above the threshold, defaulting to the first candidate on total rejection. Calibration uses the 7,160 prior-wave judgments per instruction, including 3,606 failures, and the smallest cutoff meeting the ten percent false-positive limit. The true, omitted and neutral lines thus require 21,480 calibration judgments. Adding the swapped line brings this to 28,640. Earlier cutoffs are specific to the earlier model.

On the Qwen3.5-9B archive, [the numerical replay](native_results.json) matched 540 complete paths. All 15,192 candidate scores agreed with the cache indexed by exact model input. We checked each menu, strict cutoff, fallback, chosen action, physical outcome and episode length. The true task cost 2,066 steps, the omitted line 1,584 and neutral exploration 1,549. These totals describe the original model. No tested hosted model has the required independent calibrated score set. Its original calibrated endpoint remains **not assessable**. Neither the generated choices below nor another model's cutoff can fill that gap.

The [independent utility reconstruction](recovery.json) gives 16.600 mean interactions without verification, 5.661 for the oracle and 8.800 under omission. The omitted verifier saved 7.800 steps with a paired 95 percent interval from 7.122 to 8.495. Relative to neutral exploration, showing the true goal cost 2.872 steps and omitting it cost 0.194. The resulting shown-minus-omitted penalty was 2.678, with an interval from 2.372 to 2.994.

We also independently verified all 720 archived lower and upper path costs under four alternative decisions. We stopped at the first unavailable menu score and enumerated physically possible completions. Only 30 paths with the task shown at the omission cutoff and 58 omitted-task paths at the display cutoff were fully observed. The two common-cutoff effects range from −1.439 to 5.533 and from −3.444 to 2.228 steps. Neither sign is identified. Selecting the highest score when all proposals were rejected was fully replayable on 145 shown and 120 omitted paths. This reduced the gap by 1.439 to 3.850 steps. The remaining gap ranges from −1.172 to 1.239. Those are physical bounds on the finite roster. The new generated fallback below uses proposal rank because a binary answer cannot order rejected scores.

## Stages and admission

1. Require provider admission, the original workshop behavior pilot and successful collection of the registered eight-game continuation on the same model and direct setting. This stage checks collection integrity. The win rate of those eight games does not select candidates.
2. In 18 new development games, three per depth and observation stratum, use the omitted-task verifier alone. The separate seed is 2026122507 and the IDs carry a development prefix. Require complete valid paths and a strictly negative upper endpoint of the 95 percent paired interval for omitted-task steps minus no-verifier steps. This measures useful planning without testing the task effect.
3. After passing development and before the first evaluation judgment, reserve the entire worst-case evaluation cost. If the full 180 cannot be funded after protecting prior commitments, use the prospectively fixed first six games per stratum, 36 in all, only if their entire worst case fits. The two alternatives are mutually exclusive. A funded 36-game result remains exploratory. No effect estimate, direction, significance, accuracy difference between task lines or favorable early pattern governs expansion.
4. Recheck the same goal-independent planning gate on the selected evaluation roster before interpreting its task contrast. An unverifiable menu stops that path. Report each policy's incomplete count and withhold the paired effect unless every required path is observed. A missing answer cannot be interpreted as a rejection, a win or a loss. Budget-exhausted games retain the full horizon. Never condition on winning.

Direct settings are disabled reasoning on DeepSeek Flash, DeepSeek V4 Pro, GPT-6 Luna and GPT-6.1 Terra. Each is evaluated separately. Only scheduled, funded and qualified routes can yield measurements.

## Policies and endpoints

The six generated-answer conditions consist of the true goal, no task and neutral exploration in native order, the true and omitted goal in reverse order, and the true goal with only the all-rejected fallback changed to the last proposal in native order. The reverse conditions also follow the first-in-order fallback. The verifier sees only a single action in each prompt. It accepts only a whole Yes response after surrounding whitespace removal. A whole No rejects. All menu judgments are collected together. Singletons execute without inference. Policies share a first draw only for identical model, settings, history, objective and proposed action.

The unverified first proposal, first feasible proposal and last proposal provide simulator-only controls. The first rule takes 2,988 steps over the historical roster and the last two take 1,019 each. The deliberately adverse native order limits generalization to stronger proposers. The three action horizons are 14, 22 and 32 at depths two, three and four. Each of the six strata crosses depth with either a visible current inventory or history alone.

The primary estimate is the mean paired change in steps when showing the true goal instead of omitting it. Positive values indicate additional work. A quarter of a step per game is the historical materiality benchmark. At a paired standard deviation of two steps, approximate 95 percent half-widths are 0.29 for 180 and 0.65 for 36 games. The roster can detect substantial effects, with limited precision for a quarter-step change. Report both lines separately against neutral exploration. Compare the shown-minus-omitted gap in native and reverse order and compare the fallback change against native order. Also report useful rejections, wrong acceptances, total rejections, harmful fallbacks, failures, win totals and depth-by-observation means. These additional comparisons are descriptive.

For each model the gate and primary estimate use 2,000 whole-game paired bootstrap resamples and a two-sided 10,000-draw paired sign-flip diagnostic with seed 20261218, matching the original calculation. Intervals refer to variation over games conditional on the observed first draws. The model-specific diagnostics are exploratory. No pooled estimate or family-wide claim is authorized.

## Workload and escrow

The [frozen index](index.json) enumerates every physically reachable combination of successful actions and failed actions since the latest success. It checks the dependency graph of every generated episode and separately maximizes the number of judgments and the sum of their time indices. A conservative message bound admits all possible inventory entries and the longest possible history increment at every time index. Every input byte, template allowance and maximum completion is reserved at the provider's maximum applicable tariff. These are funding requirements, not expected bills. The [workload forecast](../planning/README.md) gives the expected-use assumptions.

| Scope | Games | Worst distinct calls | Flash USD | Pro USD | Luna USD | Terra USD |
|---|---:|---:|---:|---:|---:|---:|
| Independent development | 18 | 829 | 0.94 | 4.10 | 0.78 | 7.74 |
| Limited evaluation | 36 | 9,396 | 10.70 | 46.67 | 8.82 | 88.22 |
| Full evaluation | 180 | 47,493 | 54.41 | 237.43 | 44.85 | 448.84 |

Dollar entries round upward to cents. Six separate trajectories require 20,448 to 50,550 judgments before reuse on the full roster. The 1,019 proposal positions at the opening have only three distinct instructions. Reuse there saves exactly 3,057 calls. Subsequent shared histories can only reduce the upper bound. Each scope has separate durable funding under the same provider ledger. Reserving a new draw converts its held allowance to a request reservation in the same transaction. Existing draws incur no second debit. Only the central transport submits requests. The settlement record and prior completed menus determine where an interrupted wave resumes.

## Verification

With this directory beside the `worlds` package and the historical commit available, run these Python commands from the API study root.

```sh
python3 rollout_extension/build_index.py
python3 rollout_extension/native_check.py
python3 rollout_extension/recover.py
python3 rollout_extension/test_rollout.py
python3 -c 'import rollout_extension as r, sys; print(r.verify_public(sys.argv[1]))' rollout_extension/results/deepseek-flash/none
```

Use the final command only for a published completed checkpoint, replacing the model as appropriate. Each release contains a numeric sequence of acceptance vectors and terminal categories per game and policy, the metrics and checksums. The verifier reconstructs every simulator transition, checks shared draws for agreement and recalculates the results. A check of the archived model or a synthetic policy supplies no new hosted inference.
