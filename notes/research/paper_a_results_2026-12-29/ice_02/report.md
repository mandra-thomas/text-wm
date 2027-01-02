# Does reasoning change the first search decision?

Gemma 4 31B made a single decision about where to look first. When a resident usually requested the object at the **other** site, expected success within two commands was **47.5% with immediate scores and 85.0% with native reasoning**. The paired improvement was 37.5 percentage points, with a 95% scene interval of 25.0 to 50.0 points. A fixed search order achieved 50%. This pilot replays 16 selected simulator scenes. The percentages are expected success under the known placement probabilities.

## Gemma search replay

The objective was always to retrieve the same target object. One of two objects was at each site, with the two placements equally likely. Twenty balanced demonstrations gave the resident's request and the verified placement. In the favorable history the resident requested the object at the first site in 18 of 20 games. In the reversed history that happened in 2 of 20. We crossed each history with both possible current requests for each scene.

The immediate policy visited the first site if the first-token Yes score exceeded the No score. The native policy used the model's completed Yes or No answer after reasoning. A tie or missing answer would send the policy to the second site. The request-blind policy always visited the second site. All 128 model responses terminated with valid answers. Neither model policy needed a fallback.

| Request history | Fixed order | Immediate | Native reasoning | Native gain over immediate, points |
|---|---:|---:|---:|---:|
| Favorable | 50.0% | 75.0% | 87.5% | 12.5 [0.0, 22.5] |
| Reversed | 50.0% | 47.5% | 85.0% | 37.5 [25.0, 50.0] |

For reversed requests, the immediate estimate was 2.5 points below fixed order, with an interval from 12.5 points below to 7.5 points above. That comparison does not establish harm relative to fixed order. With a third command, all policies recovered to 100% on these routes. The difference concerns the first search decision under a tight action budget.

Reasoning cost substantially more. In the reversed condition, native responses averaged 2,907 generated tokens and 161.6 seconds per decision. The immediate policy uses one forward pass. Collecting its short answer took 0.23 seconds on average, which includes completion overhead. In the favorable condition the corresponding averages were 3,533 tokens, 197.0 seconds and 0.18 seconds. The fixed policy used no model calls.

## Llama 3.3 70B baseline without definitions

A separate experiment asked which of two codes made a pickup more likely to succeed. The original question asked which card made success more likely. The explicit question asked the model to use the frequencies to compare conditional probabilities. Each format and question crossed 16 house and code pairs, two statistical directions, both listings and both X/Y assignments.

| Evidence | Question | Correct | Both directions correct | All eight correct | Chose first code |
|---|---|---:|---:|---:|---:|
| Table | Original | 116/128 | 52/64 | 5/16 | 76/128 |
| Table | Explicit | 125/128 | 61/64 | 13/16 | 67/128 |
| Tickets | Original | 66/128 | 2/64 | 0/16 | 126/128 |
| Tickets | Explicit | 64/128 | 1/64 | 0/16 | 126/128 |

All 512 choices were valid. The two-direction test fixes the house, listing and X/Y assignment and requires correct answers under both statistical rules. The stricter test requires every presentation in a house to be correct. Llama almost always chose the first listed code with tickets, even when the statistical rule changed. This baseline cannot establish a dictionary effect. The [separate 256-choice screen](../cross_family_02/report.md) uses different questions.

## Reproduction and scope

Run `python3 -B replay.py` here with NumPy and the adjacent [baseline estimator](../open_31/estimate.py). The [analysis script](replay.py) regenerates the [planner estimates](planner.csv), [scene outcomes](scenes.csv), [Llama estimates](estimates.csv) and [single-block omissions](omissions.csv). Intervals use 10,000 paired percentile bootstrap draws with seed 291529 over 16 scenes or 16 house and code pairs. Every observation enters the analysis. Only Gemma's planner batch is included. The corresponding Qwen batch is pending at this release.

Each planner scene uses both current requests, with both latent placements weighted by their exact conditional probabilities. A correct first visit always required two commands. An incorrect visit required a second move and then a pickup. We checked this rule for both placements and first visits in all 16 archived scenes and reproduced all scene estimates from the original trajectories. The public replay uses these verified costs and outcomes without distributing simulator assets. In the planner files, rules 18 and 2 indicate the two request histories. Cue A names the target and cue B names the other object. Possession denotes task success. The processing measure counts visits.

The [Gemma observations](gemma.json.gz) and [Llama observations](llama.json.gz) contain anonymous choices, candidate probabilities in log units, candidate mass, scores, lengths, token hashes and timings. The score is the first candidate's log probability minus the second's after rounding each to six decimal places. Candidate order is Yes then No for Gemma and X then Y for Llama. For native replies the score is at the answer boundary. The policy uses the completed answer. For Llama, panels q0b and q1b denote the original and explicit questions. Positive values of l, x, r and y respectively mean code A was listed first, represented by X, statistically favored and chosen. Checkpoints, software, hardware, runtime and file hashes are in the [Gemma receipt](gemma-receipt.json) and [Llama receipt](llama-receipt.json).
