# Which part of the episode penalty can we identify?

The proposer sees the real goal in every arm. A verifier sees it under shown scores (A) and gets no task under omitted scores (B). Neutral exploration is a third reference. The first proposal strictly above the fitted cutoff runs. If none pass, the original policy runs proposal one. The fallback change runs the highest score only after total rejection. Always taking the highest score is a separate control. Ties keep earlier proposals and singleton lists bypass the verifier.

We reproduced all 13 original trajectories per game and checkpoint, using six cells with 30 games each, seed 20261218 and interaction caps 14, 22 and 32 by depth. In the primary model the cutoff is 0.53125 for omission and 1.578125 for display. Scores are rounded on the original 1/64-nat grid with no tolerance. These historical cutoffs use separate calibration with a different generator. Originally scored decisions use exactly matching, within-game, complete-message keys. Each policy executes its own history and stops at its first missing score. Exhaustive search then permits every legal action and computes shortest and longest possible remaining paths. Successful actions each make one unit of necessary progress. Even the longest legal path fits the cap. All original paths succeeded. No incomplete path has been discarded or counted as an observed success. The upper and lower limits describe all 180 games and can be conservative.

## Factorial results

The first letter of a cost names the scoring prompt, the second names the cutoff source. Each score effect compares shown to omission. Each cutoff effect changes from the omission cutoff to the shown cutoff. The interaction is the first difference at the shown cutoff less that at the omission cutoff. We checked both decompositions at all four corners of each game's unknown costs.

$$
D_B=J_{AB}-J_{BB},\quad D_A=J_{AA}-J_{BA},\quad
T_A=J_{AA}-J_{AB},\quad T_B=J_{BA}-J_{BB}.
$$

$$
J_{AA}-J_{BB}=D_B+T_A=D_A+T_B,\qquad I=D_A-D_B=T_A-T_B.
$$

| Model | Original cost omitted, shown | Score effect at omission cutoff | Score effect at shown cutoff | Cutoff effect on shown scores | Cutoff effect on omitted scores | Interaction |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | 8.800, 11.478 | −1.439 to 5.533 | −3.444 to 2.228 | −2.856 to 4.117 | 0.450 to 6.122 | −8.978 to 3.667 |
| Qwen3-8B | 13.067, 11.050 | −5.211 to 0.756 | −1.617 to 2.450 | −2.772 to 3.194 | −4.467 to −0.400 | −2.372 to 7.661 |
| Mistral-7B | 9.833, 9.611 | −1.789 to 1.306 | −2.133 to 1.350 | −1.528 to 1.567 | −1.572 to 1.911 | −3.439 to 3.139 |
| Gemma-4-31B | 7.228, 7.317 | −0.328 to 0.517 | −1.500 to −0.111 | −0.428 to 0.417 | 0.200 to 1.589 | −2.017 to 0.217 |

The primary cost gap is 2.678. Relative to neutral exploration, the displayed and omitted policies cost 2.872 and 0.194 more. Neither shared-cutoff sign is identified. Increasing the cutoff on omission scores alone raises the panel cost by at least 0.450. In the original shown and omission arms respectively, failed actions following acceptance number 135 and 271. Failed defaults number 912 and 294. The net 482 additional failures account for the full cost gap. The opposite signs at the two fixed cutoffs on the opening action cannot be extended to episodes. For the other models the costs relative to neutral in the same order are 1.011 and 3.028 for Qwen3, −0.150 and 0.072 for Mistral, and 0.094 and 0.006 for Gemma. The upper limit for Gemma at the shown cutoff is negative on this panel. These are exploratory comparisons conditional on the historical fits.

## Changing only fallback

See FALLBACK.md for independently verified counts, recovery, paired intervals, the downstream split and comparison with always taking the best score. The fixed-menu comparison previously found differential savings of −0.0089 interactions per menu with interval −0.0287 to 0.0097 on 552 five-action menus from 81 games. That comparison weights games equally, holds future menus fixed, uses different cutoffs and assumes optimal play after one choice. The current policy repeatedly intervenes whenever all proposals fail on its own path. The first differing action is observed in 180 shown games and 88 omitted games. The change avoids 48 more immediate failures under display than under omission. Later on it avoids at least 211 more. A failed action also changes which proposals are temporarily excluded, so equal immediate feasibility does not imply equal subsequent states. Later differences combine repeated intervention with changing exposure. The two studies cannot separate those mechanisms or support a causal mediation fraction.

In Qwen3-8B the differential saving ranges from −3.322 to −0.211, in Mistral from −2.378 to 2.172 and in Gemma it is exactly zero. The original objective penalty is model-specific.

## Offline reproduction

Use the Python dependencies in the top-level README. From this folder run the following commands. The saved inputs are the archival trace summaries for all four models and the original per-game cache and diagonal traces for Qwen3.5. They contain no new native answers. The reference runner in d3 supplies the original environment and renderer. The small offline inventory module checks the diagonal traces. The main four-model raw archive audit is separate.

```sh
python -B analyze.py
python -B divergence.py
python -B fallback.py
python -B routes.py
python -B figure.py
```

Each results subfolder contains replay.json with all games, exact controls, observed prefixes and physical limits. In metrics.json, original records include useful rejections, failures by route, success and recovery. Bounds contains the two endpoint estimates and separate 95 percent intervals for every cost and contrast. The resampling uses 20,000 paired draws of 30 whole games within each of the six cells with seed 2026122503. These intervals can differ from the original study's 2,000 draws. They do not jointly cover every possible continuation. divergence.json records the first observed difference or unresolved prefix. fallback_results.json gives the paired accounting and routes.json bounds later defaults. New native collection remains necessary for exact cells and complete route diagnostics.
