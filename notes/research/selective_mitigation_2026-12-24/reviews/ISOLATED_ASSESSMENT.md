# Independent assessment for Paper A, 24 December 2026

**Recommendation.** Include an exploratory test of which information survives a controlled prompt contrast. Give the public rule and the training average equal prominence. The clearest evidence comes from Gemma 4 31B and Qwen3.8 27B. In these models the direction of the extracted response usually tracks the change in evidence, and the contrast improves prediction over calibrated ordinary scoring even on a second state question. For each model, replacing the held-out item’s named-prompt update with a training average improves accuracy on the primary task, while retaining the item’s own neutral score. A reliable general-purpose correction, a recovered internal belief, and a demonstrated improvement in agent behavior would each exceed this evidence.

I assessed the two protocols, numerical outputs and original eligibility records independently, using specific implementation checks for definitions. All scores are historical. A held-out item tests fitting across items under a shared generator. It supplies no new confirmation of a correction selected after examining prior data.

## What information the contrast supplies

The primary comparison uses 96 item families in complementary halves of 48. It weights 1,536 cells equally across two unresolved histories, four nonrandom numerical reliabilities and two object names. One history has no observation, the other an inconclusive negative observation. The two neutral probabilities are $1/2$ and $6/26$. The four named prompts for each reliability magnitude cross both names with both directions of reliability. Scores average success log odds and sign-reversed failure log odds. Write $L_A(q)$ and $L_B(q)$ for the named scores at signed reliability level $q$, and $B$ for the neutral score. The projected update for name A is

$$
U_A(q)=\tfrac14\big[L_A(q)-L_B(q)-L_A(-q)+L_B(-q)\big], \qquad U_B(q)=-U_A(q).
$$

The prediction is $\sigma(aB+bU)$, with the logistic function $\sigma$. Each training half sets a nonnegative baseline slope by cross-entropy against neutral probabilities, then a nonnegative update slope against the exact targets across **all** histories and levels. Ordinary scoring uses the same procedure with the named score minus the neutral score. The public rule adds the known signed log likelihood ratio $sq\log 3$ directly to $aB$, with $s$ equal to one for A and minus one for B. It still inherits baseline error. With the actual prior it gives the exact target. A training table indexed by history, signed reliability and name also attains zero error because every lexical item in a cell has the same truth.

Reversal symmetry, disappearance of any naming effect constant across opposite levels, and zero update at numerical randomness follow algebraically. The projection cannot guarantee a correct direction, magnitude, or zero response on settled histories. A wording effect that changes sign with the reliability manipulation survives. On this balanced grid the projected error is identical across reliability signs because the two names exchange roles. These are dependent observations.

## Main evidence

The entries below are excess Brier scores, the mean squared distance to the true probability. Lower is better. Blind uses the calibrated neutral score alone. Sign uses only the public direction with one fitted amplitude. Mean replaces the held-out update by the training average for that history and reliability magnitude, aligned to name and direction, with its own fitted slope. The last column is the percentage of raw projected updates strictly aligned to the true evidence on unresolved nonrandom cells, counting ties as misses.

| Model | Blind | Ordinary | Projected | Rule | Sign | Mean | Correct direction, percent |
|---|---|---|---|---|---|---|---|
| gemma4-31b-it | 0.1130 | 0.0877 | 0.0190 | 0.0155 | 0.0216 | 0.0163 | 99.74 |
| llama3.1-8b | 0.1499 | 0.1499 | 0.1451 | 0.0239 | 0.0628 | 0.1103 | 53.91 |
| mistral-7b-v0.3 | 0.1332 | 0.1197 | 0.0713 | 0.0198 | 0.0426 | 0.0407 | 95.05 |
| olmo2-7b-instruct | 0.1409 | 0.1195 | 0.1054 | 0.0309 | 0.0647 | 0.0952 | 80.73 |
| qwen3-8b | 0.1202 | 0.1249 | 0.1203 | 0.0143 | 0.0299 | 0.1184 | 47.66 |
| qwen3.5-9b | 0.1371 | 0.1104 | 0.1000 | 0.0298 | 0.0527 | 0.0683 | 82.29 |
| qwen3.8-27b | 0.1060 | 0.0995 | 0.0205 | 0.0034 | 0.0103 | 0.0063 | 98.18 |

All seven point estimates favor projection over ordinary scoring. All seven favor both the public rule and the training mean over projection. Even the direction-only control beats projection on six, with Gemma the exception. Strong sign tracking is therefore a response property that can coexist with a poor predictive scale. Qwen3 8B is slightly worse than remaining blind, and one fitted fold sets its projected slope to zero.

The original 12-item gate files allow screening and register settled success throughout. The restrictions below continue to apply to interpretation of these descriptive errors. A failed registration of settled failure prevents treating that history as demonstrably recognized by the model.

| Model | Original restrictions | Ordinary negative | Ordinary positive | Projected either sign | All-cell ordinary | All-cell projected |
|---|---|---|---|---|---|---|
| gemma4-31b-it | None of these restrictions | 0.1322 | 0.0432 | 0.0190 | 0.0371 | 0.0110 |
| llama3.1-8b | settled failure unregistered | 0.1499 | 0.1499 | 0.1451 | 0.0785 | 0.0779 |
| mistral-7b-v0.3 | settled failure unregistered | 0.1422 | 0.0973 | 0.0713 | 0.0574 | 0.0555 |
| olmo2-7b-instruct | calibration not assessable (label control), provenance not assessable, settled failure unregistered | 0.1966 | 0.0423 | 0.1054 | 0.0934 | 0.1184 |
| qwen3-8b | calibration not assessable (label control) | 0.1669 | 0.0829 | 0.1203 | 0.0579 | 0.0690 |
| qwen3.5-9b | settled failure unregistered | 0.1670 | 0.0537 | 0.1000 | 0.0584 | 0.0885 |
| qwen3.8-27b | None of these restrictions | 0.1313 | 0.0678 | 0.0205 | 0.0405 | 0.0090 |

The negative-reliability gain hides a positive-reliability loss for OLMo2, Qwen3 8B and Qwen3.5. Those same three worsen over the complete grid. The all-cell result for Mistral nearly cancels because settled error rises from 0.0152 to 0.0460. At numerical randomness the projected movement is identically zero, yet the corresponding error across histories exceeds ordinary error on six models and ties on Llama. A biased neutral baseline can benefit accidentally from an unjustified change. Reducing movement and improving predictions are distinct tests.

To separate effects of naming A and naming B, both are measured below against the same fitted neutral probability on each open history. Each entry lists the A shift first and the B shift second. For example, on Gemma under negative reliability ordinary scoring depresses both names, even though B should increase the probability.

| Model | Ordinary negative | Projected negative | Ordinary positive | Projected positive |
|---|---|---|---|---|
| gemma4-31b-it | -0.0614, -0.1577 | -0.2875, +0.2578 | +0.0494, -0.1822 | +0.2578, -0.2875 |
| llama3.1-8b | +0.0000, +0.0000 | -0.0062, +0.0090 | +0.0000, +0.0000 | +0.0090, -0.0062 |
| mistral-7b-v0.3 | -0.0497, -0.1078 | -0.1209, +0.1463 | -0.0220, -0.1043 | +0.1463, -0.1209 |
| olmo2-7b-instruct | -0.0161, -0.2687 | -0.0637, +0.0572 | -0.0185, -0.2891 | +0.0572, -0.0637 |
| qwen3-8b | +0.0128, -0.1240 | +0.0003, -0.0002 | +0.0136, -0.1240 | -0.0002, +0.0003 |
| qwen3.5-9b | -0.0900, -0.2637 | -0.1111, +0.0938 | -0.0285, -0.2693 | +0.0938, -0.1111 |
| qwen3.8-27b | +0.0609, -0.0257 | -0.2009, +0.3073 | +0.0758, -0.0531 | +0.3073, -0.2009 |

## Is the held-out response itself useful?

The next table holds the fitted projected slope fixed. Donor error averages all 48 aligned donor vectors within the same test half, including self, before averaging folds. Fixed mean substitutes the training average with no refit. The final two columns give both methods the true prior. These comparisons separate pairing from smoothing and remove the possibility that a mean wins solely by changing the slope or compensating for baseline error.

| Model | Own | Donor | Fixed mean | True prior, own | True prior, fixed mean |
|---|---|---|---|---|---|
| gemma4-31b-it | 0.018994 | 0.019310 | 0.016633 | 0.012730 | 0.010605 |
| llama3.1-8b | 0.145128 | 0.145007 | 0.144708 | 0.095674 | 0.094265 |
| mistral-7b-v0.3 | 0.071337 | 0.071914 | 0.065015 | 0.041918 | 0.032560 |
| olmo2-7b-instruct | 0.105414 | 0.105510 | 0.103396 | 0.067551 | 0.065660 |
| qwen3-8b | 0.120339 | 0.120462 | 0.119920 | 0.101605 | 0.101115 |
| qwen3.5-9b | 0.100040 | 0.100369 | 0.091416 | 0.067628 | 0.059753 |
| qwen3.8-27b | 0.020459 | 0.020287 | 0.008211 | 0.017794 | 0.006233 |

Pairing changes average error by at most 0.00058 in either direction here. This is a point comparison without an equivalence margin. Both mean substitutions improve all seven models. With a true baseline, permuting held-out item updates within cells cannot change average loss at all because truth and baseline are constant across recipients. Under fitted baselines a donor difference can reveal covariance with baseline errors. This benchmark cannot demonstrate that the response identifies useful variation in item truth within a cell.

The 400 paired within-fold item bootstrap replicates refit the slopes. Unadjusted 95% percentile ranges for projected minus ordinary are below zero throughout. Against the rule all are above zero, and against the refitted mean six are above zero with Qwen3 8B touching zero. These are descriptive ranges under fixed folds and shared templates. They support neither a multiplicity-controlled finding nor equivalence. Removing the overlapping boundary item from training and withholding verbs preserve the ordinary, projected and rule ordering for each model.

## Calibration, wording and decision sensitivity

These are open nonrandom errors with both slopes set to one, with fitting restricted to open nonrandom training cells, and with a temperature and intercept fitted to the ordinary score. The last column is absolute probability movement from the fitted neutral baseline when verbal and numerical descriptions of randomness are used as if they formed an opposing pair. This deliberately invalid reversal is a wording stress test.

| Model | Raw ordinary | Raw projected | Open fit ordinary | Open fit projected | Temperature and intercept | Random wording movement |
|---|---|---|---|---|---|---|
| gemma4-31b-it | 0.1718 | 0.0597 | 0.0859 | 0.0188 | 0.0918 | 0.1570 |
| llama3.1-8b | 0.1521 | 0.1094 | 0.1044 | 0.0955 | 0.1177 | 0.0392 |
| mistral-7b-v0.3 | 0.1941 | 0.2122 | 0.0974 | 0.0386 | 0.1180 | 0.1733 |
| olmo2-7b-instruct | 0.1207 | 0.1212 | 0.1032 | 0.0469 | 0.1228 | 0.1595 |
| qwen3-8b | 0.2397 | 0.1682 | 0.1051 | 0.1075 | 0.1300 | 0.0151 |
| qwen3.5-9b | 0.1038 | 0.1213 | 0.0991 | 0.0740 | 0.1101 | 0.1470 |
| qwen3.8-27b | 0.0952 | 0.0919 | 0.0973 | 0.0196 | 0.0971 | 0.2492 |

Raw projection loses to raw ordinary on Mistral, OLMo2 and Qwen3.5. Restricting calibration to the target subset reverses the small Qwen3 8B advantage. An ordinary temperature and intercept beat the primary projection on Llama. On Gemma and Qwen3.8, the best of reliability pairing alone, naming pairing alone, simple quartet averaging, matched-evidence averaging, quartet mean plus a local naming contrast and zero-level naming subtraction has error 0.0420 and 0.0407 respectively. These checks implicate the specific interaction retained by projection beyond additional queries alone.

Qwen3.8 needs slopes 22.13 and 20.46 on small raw updates. Its projected error is 0.0919 with both slopes capped at one and 0.0205 at the default cap. Failure-only scoring gives 0.1089 versus 0.0357 for success-only. The random wording example moves its predictions by 0.2492 on average and raises error from the neutral 0.0081 to 0.0852. Across all models the 16 archive rounding perturbations per model change individual probabilities by less than 0.000003. This addresses decimal serialization only. Wording sensitivity, readout choice and scale remain substantive limitations.

Decision regret measures the expected payoff forgone by choosing between the risky outcome and a safe payoff, compared with a decision using the true probability. It weights errors by their consequences. No agent trajectories are observed. The first four columns use a safe payoff of 0.65 on open nonrandom histories. The next two use the full grid. The final column counts the five tested safe payoffs at which projection strictly improves open regret over ordinary scoring.

| Model | Ordinary | Projected | Rule | Mean | Full ordinary | Full projected | Open wins of five |
|---|---|---|---|---|---|---|---|
| gemma4-31b-it | 0.0391 | 0.0108 | 0.0183 | 0.0096 | 0.0157 | 0.0060 | 5 |
| llama3.1-8b | 0.0537 | 0.0537 | 0.0231 | 0.0537 | 0.0233 | 0.0246 | 0 |
| mistral-7b-v0.3 | 0.0662 | 0.0619 | 0.0164 | 0.0315 | 0.0279 | 0.0327 | 3 |
| olmo2-7b-instruct | 0.0858 | 0.0683 | 0.0209 | 0.0518 | 0.0448 | 0.0600 | 5 |
| qwen3-8b | 0.0612 | 0.0631 | 0.0160 | 0.0616 | 0.0259 | 0.0343 | 1 |
| qwen3.5-9b | 0.0672 | 0.0593 | 0.0218 | 0.0245 | 0.0300 | 0.0327 | 3 |
| qwen3.8-27b | 0.0537 | 0.0230 | 0.0063 | 0.0075 | 0.0215 | 0.0092 | 5 |

Gemma illustrates why probability and decision rankings must be distinguished. At 0.65 projection beats the rule despite greater squared error, yet the training average does even better. The training average matches or improves on projection at 34 of 35 model and payoff combinations. Qwen3.5 at 0.80 is the exception. Only Gemma and Qwen3.8 improve full-grid regret at 0.65 over ordinary scoring. The rule can move a fallible neutral baseline away from a settled endpoint, so its open advantage does not license applying it blindly after decisive evidence.

## Transfer and scope

Frozen fits transfer to 64 families in the graded generator panel (BG). The question asks about state, with varying priors and supported nonrandom levels. Each channel uses its own neutral phrase at random reliability for that prior. Each triple gives ordinary, projected and rule error in that order. The final column uses the coded objective with a fixed companion notice (CSA). Its single-notice reference also changes the rules shown, so it does not isolate naming against a matched neutral prompt.

| Model | BG goal | BG poster | CSA coded objective |
|---|---|---|---|
| gemma4-31b-it | 0.0799 / 0.0241 / 0.0105 | 0.0987 / 0.0214 / 0.0222 | 0.1272 / 0.0612 / 0.0447 |
| llama3.1-8b | 0.2142 / 0.2175 / 0.0560 | 0.2310 / 0.2322 / 0.0702 | Unavailable |
| mistral-7b-v0.3 | 0.1220 / 0.1093 / 0.0156 | 0.1213 / 0.1104 / 0.0136 | Unavailable |
| olmo2-7b-instruct | 0.2704 / 0.2769 / 0.1142 | 0.2564 / 0.2598 / 0.0924 | Unavailable |
| qwen3-8b | 0.1370 / 0.1456 / 0.0212 | 0.1441 / 0.1520 / 0.0241 | 0.3654 / 0.3609 / 0.2934 |
| qwen3.5-9b | 0.1479 / 0.0552 / 0.0207 | 0.1312 / 0.0730 / 0.0261 | 0.2773 / 0.2144 / 0.1004 |
| qwen3.8-27b | 0.1104 / 0.0242 / 0.0045 | 0.1083 / 0.0276 / 0.0044 | Unavailable |

Frozen projection improves both BG channels over ordinary scoring for Gemma, Mistral, Qwen3.5 and Qwen3.8. On the goal channel, Mistral and Qwen3.5 worsen on positive reliability alone. The rule wins all goal comparisons and six poster comparisons. Gemma poster's projected advantage of 0.00078 has a conditional paired interval spanning zero (minus 0.00359 to 0.00203). This does not establish rule superiority everywhere or an advantage over the rule. With stated-state conditional outcome scores and the goal visible, the rule also beats projected belief on all seven at the supported BG prior and levels. These checks cover a specific stochastic outcome and do not establish transition competence on FACT.

Only Gemma passes the recorded CSA readout gates. Qwen3 8B and Qwen3.5 fail G2 and Qwen3.5 also fails GC. For those two the coded readout is not assessable. In the released EXP1b panel using the same item identities, frozen ordinary to projected error on the action-free question changes from 0.1638 to 0.1653 and from 0.1525 to 0.1547 respectively. On the action question it changes from 0.1756 to 0.1666 and from 0.1571 to 0.1363. Supplied exact posteriors are oracle inputs. Neither question establishes generalization to new item families.

## Essential next comparison

For a stronger mitigation claim, use fresh families where items with the same public history category, sign and magnitude have different correct posteriors. Independently vary the prior and the information supplied by the cue so that a public update on a correctly estimated baseline remains a meaningful control. Specify what the model alone could learn beyond those inputs. Freeze the fitting domain, wording reversals, controls, eligibility gates, and a decision payoff before inspecting scores. Hold out generator structures and phrasing. Compare the own update against aligned donor, conditional training mean, blind, matched-query and explicit-rule updates on identical baselines. Include genuinely equivalent paraphrases and resolved histories, with separate sign and neutral splits. If the public inputs completely determine truth, position the exercise as a diagnostic of evidence response. A claim of item-specific decision value needs both a predictive target residual to those controls and a gain on that residual.

## Evidence and handoff

All paths are relative to the review root. The design records are `EXTENSION_PROTOCOL.md` and `TRANSFER_PROTOCOL.md`. The original flags are in `source/notes/research/LS_analysis/gates/<model>.json`. Tables use `independent_outputs/metrics.json` (regimes and shifts), `extension_outputs/metrics.json` (methods, diagnostics, substitution diagnostics, purging and bootstrap), `placebo_outputs/metrics.json` (wording, readouts, rounding and verb holdout) and `transfer_outputs/<model>.json` (state, kernel, coded and EXP1b panels). I cross-checked the primary ordinary, projected and rule errors between replay and extension within $10^{-7}$. Definitions were checked in `independent_replay.py` functions `project`, `features` and `crossfit`, `extensions.py` functions `mean_feature`, `fit_predict`, `metrics` and `substitution_diagnostics`, `placebo.py` function `fair_coin` and the BG construction in `transfer.py`. No raw scores were regenerated. No jobs or pending review actions remain.
