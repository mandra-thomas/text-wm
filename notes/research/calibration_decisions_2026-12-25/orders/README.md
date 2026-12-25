# When does verification help an intermediate proposer?

We replayed 180 previously examined crafting games with Qwen3.5-9B. The proposer always knows its goal. Verification either omits that goal from the model prompt or displays it. The no-verifier baseline executes the first proposal. The question is whether an intermediate proposer still benefits from verification under omission and loses some of that benefit when the objective is shown.

**Both effects are positive for a proposer that switches to prerequisite-first after repeated failures.** Across all 180 games, omission saves at least 2.261 interactions per game and showing the objective costs at least 1.650 relative to omission. These are conservative limits on this panel. Only 80 games have both scored trajectories complete. The conclusion follows even if each missing suffix takes any physically possible length. We cannot tell whether verification with the objective shown still improves on the unverified baseline. The second intermediate, a per-turn mixture with similar unverified cost, also benefits from omission, but the sign of its objective penalty remains unresolved.

## Selection and scope

The original proposer proposes unfinished crafts from the goal backwards before gathering inputs. A failed proposal stays out until the next success unless no active alternative remains. Prerequisite-first sorts the same candidates by decreasing distance from the public recipe goal, preserving native ties. It reaches the shortest path without verification. The earlier fixed-menu order study and interactive controls covered those endpoints. The predictive analysis also considered uniform permutations and bounds on prerequisite-first. Neither intermediate below appeared in those analyses. We did not invoke the separately guarded prospective six-policy protocol, train a proposer, or revisit any learned-proposer gate.

We selected two different ways to reach halfway between those extremes on the original 60 unscored simulator development games, ten per depth and observation mode. The target was 11.325 interactions. We selected using only no-verifier cost, with all policies, tie breaks, seeds and operating points fixed in PLAN.md, choose_order.py and freeze.json before intermediate evaluation. The frozen settings have SHA-256 digest `64afc6eff0c359c4c35237b14915b316a6bda4fc1e1ae0e9127c76367a81fa23`. This is a local record on previously examined data. Development used a separate seed namespace, with no assertion of content disjointness from all earlier studies.

The **failure switch** starts native. Once observed failures accumulate to two, five or nine for a publicly visible chain of depth two, three or four, it permanently uses prerequisite-first. Success still resets the failed-action exclusion list, while cumulative failures control the order. The **per-turn mixture** independently uses native order with probability 0.7 at each decision and prerequisite-first otherwise. The same seeded choice applies across prompts for a given game and turn. The uniform control takes one seeded random permutation per game and turn. Its mean is for this realization, distinct from averaging over all possible permutations.

| Proposer | Development cost without verifier | Evaluation cost without verifier | Omitted cost | Shown cost | Omission saving | Objective penalty |
|---|---:|---:|---:|---:|---:|---:|
| Native | 16.933 | 16.600 | 8.800 | 11.478 | 7.800 | 2.678 |
| Failure switch | 11.050 | 10.994 | [8.700, 8.733] | [10.383, 11.394] | [2.261, 2.294] | [1.650, 2.694] |
| Per-turn mixture | 11.183 | 10.833 | [6.656, 9.617] | [7.867, 12.544] | [1.217, 4.178] | [−1.750, 5.889] |
| Uniform shuffle | 9.150 | 9.600 | [6.128, 11.378] | [6.861, 13.522] | [−1.778, 3.472] | [−4.517, 7.394] |
| Prerequisite first | 5.717 | 5.661 | [5.700, 10.028] | [6.028, 10.750] | [−4.367, −0.039] | [−4.000, 5.050] |

Each range in this table bounds the full-panel mean over possible continuations. Costs are interactions. For each order, subtraction uses opposite endpoints of the two costs. If the no-verifier, omitted and shown costs are denoted by subscripts zero, B and A, respectively, the quantities are

$$
B_o=J_{0,o}-J_{B,o},\qquad H_o=J_{A,o}-J_{B,o}.
$$

In the switch condition, the totals are 1,979 without verification, 1,566 to 1,572 under omission and 1,869 to 2,051 when shown. Hence both signs hold on average under every admitted completion. On 123 games both signs hold strictly within game. Five games definitely favor showing the objective over omission. For instance, history-only depth-four game 006 finishes in 16, 12 and 11 interactions, respectively. For the switch, using a verifier with the objective shown could cost up to 0.400 more interactions or save up to 0.611 compared with no verification. Its reduction in the objective penalty compared with native lies between −0.017 and 1.028. Neither sign is settled. The per-turn mixture has one definitely reversed game. A shorter unverified path alone does not resolve the scored policy comparison.

The failure switch does not revise the first choice. It can leave good trajectories intact while replacing poor late choices. Of the 180 omission trajectories only 21 reach an observed menu whose order changes. The count is 115 with the objective shown and 180 without verification. The mixed order can change the history immediately and leaves much more future cost unobserved. Comparing the widths makes clear why the data are more informative for the switch. The two estimates do not establish a difference between the underlying penalties. These are separate policies with potentially different visited histories. The penalty contrasts also include each arm's original fitted cutoff.

## Uncertainty and reproducibility

We held the orders, permutation seeds and original thresholds fixed. For each of 20,000 draws we resampled paired whole games within six depth-by-observation strata. The marginal 95% percentile intervals for the lower and upper endpoints are [2.006, 2.517] and [2.050, 2.550] for the switch's omission saving, and [1.417, 1.889] and [2.433, 2.967] for its objective penalty. For the per-turn mixture the lower saving endpoint has interval [0.700, 1.739]. These intervals describe game composition conditional on selection and the score record. They do not give simultaneous coverage across endpoints, settings, future model outputs or fresh games. See episodes.json for all endpoint intervals, depth summaries and numbers of games with guaranteed signs. The vector figure orders.pdf draws lower-endpoint uncertainty just above each bounded estimate and upper-endpoint uncertainty just below.

### Opening diagnostic

These are failures out of 180 original openings with complete candidate scores. The fixed menus here differ from the 552-menu study. First-action regret under optimal continuation equals one for a failure and zero for a success in this generator.

| Proposer | No verifier | Omitted | Shown | Shown minus omitted in percentage points with paired 95% interval |
|---|---:|---:|---:|---:|
| Native | 180 | 18 | 140 | 67.78 [61.67, 73.89] |
| Failure switch | 180 | 18 | 140 | 67.78 [61.67, 73.89] |
| Per-turn mixture | 134 | 13 | 119 | 58.89 [52.22, 65.56] |
| Uniform shuffle | 89 | 14 | 96 | 45.56 [38.89, 52.22] |
| Prerequisite first | 0 | 1 | 52 | 28.33 [22.78, 34.44] |

All five have nine all-rejected openings under omission and 88 with the objective. The fallback choice depends on order. Even though all opening contrasts favor omission, most full-episode signs are unresolved. Under prerequisite-first the unverified baseline already has the minimum possible cost. The observed errors alone force both scored policies to cost more on average.

### Exact support and remaining work

| Proposer | Complete omitted | Complete shown | Both complete | First missing scores, omitted and shown | Upper remaining candidate visits |
|---|---:|---:|---:|---:|---:|
| Native | 180 | 180 | 180 | 0 and 0 | 0 |
| Failure switch | 175 | 81 | 80 | 11 and 267 | 587 |
| Per-turn mixture | 86 | 50 | 44 | 374 and 578 | 5,397 |
| Uniform shuffle | 51 | 25 | 15 | 554 and 650 | 8,095 |
| Prerequisite first | 40 | 41 | 18 | 571 and 615 | 6,540 |

All 900 unverified trajectories completed. The remaining rows are reconstructed using the complete message digest, including action, task rendering and full history, within game and fixed checkpoint. Each intervention starts in its own environment. We halt when a candidate score is missing, without borrowing any future history. A separate recursion then allows every legal proposal and bounds the remaining time. The five chain shapes have longest paths of 9, 12, 18, 22 and 30, within their caps of 14, 22 or 32. Completion is structurally guaranteed, even where the actual scored decisions are missing. A policy failure against that guarantee would trigger review. None occurred. The upper count includes the first missing menu and allows future visits with no further reuse. Across the two intermediates, 1,202 distinct inputs are missing now and at most 5,956 candidate visits remain after immediate reuse. Across all orders the counts are 3,001 and 20,000. No throughput measurement, model launch, fresh validation or calibration fit was performed.

### Rerun

Use Python 3.14 with NumPy 2.4.6 and Matplotlib 3.11.2 for the tested environment. The first script recomputes the development selection and refuses a disagreement with the frozen file. The evaluation script checks digests, executes openings before episodes and verifies all 360 native scored traces. The independent audit uses a symbolic dependency graph and a separate order implementation, reconstructs messages independently from action and observation histories using the original renderer, and checks every action in all 2,700 complete or partial policy-game traces and the physical bounds at every stop. It does not call the simulator's transition method or evaluation code. The eight tests exercise ties, singleton bypass, missing-input refusal, prompt and history separation, the cumulative-failure switch, paired draws, endpoint subtraction and saved counts.

```sh
shasum -a 256 -c SHA256SUMS
python -B choose_order.py
python -B evaluate.py
python -B verify.py
python -B -m unittest -v test_orders
python -B plot.py
```

The simulation, stable order function and aggregate calibration artifact come from the earlier guarded order package, pinned in upstream.sha256. Its design.json is retained for the common development roster and historical parameters only. The new experiment is defined by PLAN.md and freeze.json. cache.json and diagonals.json are exact copies of the prior 13-policy main-run cache and original diagonal records. Their digests are checked in evaluate.py. The roster and prompts are regenerated offline. Each trace entry records action, success indicator, execution route, and whether ordering changed. The frontier digest list is in episodes_games.json. The learned-proposer comparison remains unassessable under its original gate. This analysis supports a finite-panel comparison, with no claim that an independent or learned proposer passed a qualification gate.
