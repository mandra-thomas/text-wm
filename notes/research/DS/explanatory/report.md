# When a goal-dependent feasibility score changes the cost of acting

Explanatory note for Paper A. Frozen gates and published verdicts are unchanged. Every model is separate. Contrasts are aware minus blind unless a reference is named. Numbers are from the metrics JSON named in each paragraph. This file is a held-out reanalysis of populations that HX and the downstream synthesis already inspected. It is not a prospective confirmation. Diagnostic splices use `works` or `useful` and are not deployable.

The mathematical objects are in `framework.md`. Machine-readable tables are the `metrics.json` files beside this note. An independent check is `review_round1.md` (25 tests passed; one wording error, corrected in `closedloop/report.md`).

## The condition

A goal line changes execution cost only when it changes the action the policy executes, and only by the cost of that action plus the later states the new action visits.

On a logged state the two pieces separate. The policy `pv` executes the first candidate with log-odds `L > tau`, and rank 1 if none clears `tau`. `argmax` ignores `tau`. The fail bit changes only when the executed action's `works` bit changes. Regret changes by the difference in `regret` of the two executed actions, including when both actions work. Those are different sums. Qwen3.5-9B on DepDAG confirmatory makes that concrete: pv10 fail `+0.507` per episode and pv10 regret `+0.180` (interval contains 0); argmax fail `+0.567` and argmax regret `−0.253`. Same scores, two policies, two signs on regret (`dsq_depdag/metrics.json`; class split in `decision/metrics.json`).

Closed loop adds the visits. Under `topdown_chain`, every confirmatory episode is won and `opt_steps` is the initial minimum action count, not a function of the policy. Successful steps equal that length, so the aware−blind step gap equals the fail gap for all four models (residual 0). Qwen3.5-9B's gap is `+2.678` failed steps per episode. The extra steps are fallbacks (`+4.456`), partly offset by fewer accepted actions. There is no unnecessary successful action in that proposer: the development counter sums to 0, and the confirmatory logs have no residual success beyond `opt_steps`.

Under the frozen LLM proposer the same model does execute unnecessary feasible actions. Aware−blind fails are `+0.958` per episode and unnecessary actions are `−0.992`. Their sum is about `−0.03`, and the step gap is `−0.133`. The `steps_used` gate failed (`blind` does not beat `none`). That contrast stays **not assessable**. The fail increase and the unnecessary decrease are an arithmetic split of a step count, not a causal effect of the proposer.

## Why the margin-to-tau rule missed this

The rule was locked before these slices. It predicted DepDAG pv10 benefit for Mistral-7B and neither harm nor benefit for Qwen3-8B, Qwen3.5-9B, and Gemma-4-31B. The even confirmatory half confirms only Gemma's "neither." Qwen3.5-9B's even-half pv10 fail change is `+0.423`. The rule does not explain that harm, and its thresholds are not revised here.

Four mathematical reasons, each checked against the confirmatory states:

The rule averages working scores minus failing scores inside a state. The policy's margin is the score gap between the action `pv` executes under blind and the action it executes under aware. On Qwen3.5-9B pv10 those two changes have opposite signs on 105 of 386 changed states (Pearson `r = 0.17` on the changed states). Averaging discards the chosen pair often enough to matter, and the correlation is too weak to carry a decision.

The rule's 0.5-nat band is not a threshold crossing. For Qwen3.5-9B the aware band holds 0.111 of failing candidates and 0.419 of useful candidates; the crossing rates are 0.096 and 0.295. Replacing the band with the crossing rate would still find useful candidates closer to the threshold than failing ones. The harm clause, which requires the failing share to exceed the useful share, would still not fire. The band is the wrong event, and the right event is also not failure-enriched.

The rule has no term for an empty acceptance set. On Qwen3.5-9B pv10, fallback contributes `+0.453` fails per episode, inflation `+0.220`, suppression `+0.187`, and the residual class `−0.353`. The net `+0.507` is what remains after the residual benefits. Suppression is the modal change (183 of 386) and the smallest positive fail contribution, because most suppressed working actions are replaced by another working action (mean fail gap inside that class `+0.153`).

A feasibility margin is not a cost. Fail counts the `works` bit of the executed action. Regret counts `ctg`. The question in `messages_for` asks whether the workshop replies that the action happened. It does not ask whether the action cuts cost-to-go.

## What the pv20 sign change is

Qwen3.5-9B pv20 fail is `−0.080` (interval contains 0). The class table that HX did not compute: 237 changed states, fallback 15, inflation 42, suppression 80, other 100. Signed fail contributions per episode: fallback `+0.087`, inflation `+0.253`, suppression `+0.067`, other `−0.487`. Loosening the false-positive target shrinks fallback and lets the residual benefits dominate. Inflation does not shrink. The same four signs appear on the odd half and the even half. That is stability of a decomposition on games HX already used, not a new rule.

Gemma-4-31B has no pv10 fallback and no pv10 suppression. Its fail change is inflation `+0.093` plus residual benefits `−0.227`, net `−0.140`. Mistral-7B and Qwen3-8B also put a large negative fail contribution in the residual class (`−0.713` and `−0.813`). Qwen3.5-9B is the model for which fallback and inflation exceed that residual. Neutral−blind pv10 fail for Qwen3.5-9B is `−0.053`. The harm relative to blind is not a neutral-template effect. For Qwen3-8B, neutral−blind fail is `−0.407` and aware−blind is `−0.347`, so most of the apparent benefit versus blind is already present under the neutral line.

## Fixed-trajectory splices and closed-loop corrections are different estimands

On DepDAG confirmatory pv10, two splices restore blind scores to a set of candidates. The raw copy (`interventions/metrics.json`) copies blind log-odds onto aware scores and re-decides at the aware tau. The margin edit (`margin_edit/metrics.json`) restores each candidate to its blind margin, `L_blind − tau_blind`, and is the same edit as the closed-loop corrections. Qwen3.5-9B Δ fail per episode versus the unedited aware verifier, with count-matched shams:

| arm (diagnostic) | margin edit | margin sham | raw copy | raw sham |
|---|---:|---:|---:|---:|
| suppressed useful actions (338 candidates) | `−0.593` | `−0.180` | `−0.040` | `+0.007` |
| suppressed feasible, not useful (396) | `−0.273` | `−0.080` | `−0.013` | `+0.026` |
| all suppressed feasible (734) | `−0.693` | `−0.254` | `−0.053` | `+0.031` |
| inflated failures (138) | `−0.280` | `−0.077` | `−0.280` | `−0.019` |

Correction (23 Dec): an earlier version of this paragraph read the raw-copy column as "restoring suppressed useful actions barely moves the fail bit". That reading does not hold. The aware tau (`1.484`) is above the blind tau (`0.516`), so after the raw copy 296 of the 338 suppressed useful candidates are still rejected; the raw copy hardly restores them. Under the margin edit, restoring suppressed feasible actions removes `0.693` fails per episode, more than the whole `+0.507` gap (the edited policy fails `0.880`, below the blind `1.067`), and restoring inflated failures removes `0.280`. Both exceed their shams. The class deltas overlap and do not add to the gap. Details, intervals and scripts are in `margin_edit/report.md`; the class split is post hoc.

The frozen closed-loop suppression correction on the same model recovered the `+2.678` step harm, and the inflation correction recovered none of it. That result stands, and the margin edit on logged states points the same way. The closed-loop arm re-executes, so a restored prerequisite changes later states. The splice re-decides logged states and does not score the successor. Archived traces store `L` only on the path that was taken. A closed-loop counterfactual of these splices is not identified.

## Controlled versus natural proposals

Inside `topdown_chain` the unnecessary term is zero, so nothing cancels the fail gap. Qwen3.5-9B useful rejections rise from 3.74 to 15.68 per episode and all-rejected fallbacks from 1.69 to 6.14. Next-step recovery after a failure falls from 0.717 to 0.555. The same action is never the immediate next step; an earlier copy of the failed action rises from 0.416 to 0.542 of failed steps.

Inside the LLM regime, useful prerequisites proposed are 6.83 per episode under blind and 6.47 under aware. The proposer is not withholding the prerequisite list. What changes is acceptance: useful rejections 1.76 to 3.68, all-rejected fallbacks 1.33 to 3.73, unnecessary executions down by 0.99. The absolute unnecessary term is 1.03 times the fail term. Opposite signs hold in four of six depth-by-observation cells and fail in `history_only` depth 2 and depth 3. The cross-proposer comparison is confounded by the proposer, the seed, the cell size, and censoring (0 on confirmatory topdown; 20 aware and 15 blind episodes on the LLM run). It is not evidence that "a more relevant proposer cancels the cost." The within-regime fact is narrower: a feasibility-only verifier, offered feasible actions that do not cut cost-to-go, will spend steps on them, and a goal line that suppresses feasible actions removes some of those steps while adding failed ones.

## Depth

For Qwen3.5-9B under topdown the step gap is `+1.97`, `+2.38`, and `+3.68` at dependency depth 2, 3, and 4. Divided by mean blind steps the ratios are `+0.36`, `+0.28`, and `+0.30`. The accounting split prices the change in decision count at the blind fail rate (`+0.52`, `+0.83`, `+1.48`) and the change in fail rate at the aware decision count (`+1.45`, `+1.55`, `+2.20`). Both terms grow. The rate term is larger at each depth. This is not a scaling law. Qwen3-8B's decision-count term is negative at every depth: that model takes fewer steps under aware than under blind, and the neutral line accounts for a large part of the closed-loop contrast (`aware−neutral` steps `+1.011`).

Explicit inventory does not remove the Qwen3.5-9B topdown gap. The per-blind-step ratios in the explicit cells are `+0.35`, `+0.31`, and `+0.29`.

## What is standard, and what these logs add

Ranking reversal, the exact change in a threshold set, the half-gap bound, the occupation identity, and additivity of regret on a shared state set are textbook. They are labelled as such in `framework.md`. What is specific to this design is the policy: first acceptance, else rank 1; a score that is a feasibility log-odds; a proposer that may offer actions that work and do not cut cost-to-go. The logs add three empirical restrictions. Under the controlled proposer, extra steps are failures, and for Qwen3.5-9B those failures are mostly fallbacks. Under the LLM proposer, extra failures and fewer unnecessary successes offset in the step sum, while the count of proposed prerequisites barely changes. On logged states, the fail bit moves when a failing action is accepted, not when a useful action is restored.

## Failed hypotheses

Recorded in `failed_hypotheses.md`. The short list: margin-to-tau as an explanation; a failure-enriched crossing hiding inside the 0.5-nat band; one estimand for fail and regret; proposer relevance, measured as fewer useful proposals, as the reason the LLM step count does not move; depth harm as pure exposure; a four-model classifier with a new threshold. None of these is revived.

## Still requires new inference

`gpu_remaining.md`. The identified gap is a closed-loop re-execution that restores one class of scores and then scores the states that restoration actually visits. Archived traces cannot supply those states.
