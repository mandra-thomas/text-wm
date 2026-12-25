# Do binary house responses reverse correctly as effort increases?

In this eight-family snapshot, each model with a matched comparison already gave the ideal assigned-objective responses at lower effort in every family. Higher effort therefore had no room to improve that pattern. The one clear change from an observed mistake to a correct response happened with a quoted card on Terra. High effort also made more answers impossible to classify on Terra and Astra. The data cannot establish a selective repair of goal-conditioned predictions.

## What the comparison measures

Each family asks about a fixed action in an uninspected house. Success and failure are equally likely before the cue. Under the positive assignment law, cue A signals a 90% chance of success and B signals 10%. The reversed law exchanges those probabilities. The cue can be an assigned objective, a quoted card or a box label. The correct binary response depends on the cue under both laws.

For a generated prediction, one means Yes. For a direct utility choice, one means attempt, decoded from each prompt's own option mapping. A family passes the joint binary test exactly when A and B elicit one and zero under the positive law and zero and one under reversal. This descriptive extension requires four answers in the same family. A tie means equal observed binary responses under one law. Two equal predictions can hide unequal continuous scores. The continuous strict-order statistic, confidence changes and monotone calibration ceilings are all **unassessable** from these channels.

### Paired change in the fraction of families passing both laws

Each level column gives the number of passing families out of eight. A range covers all possible assignments to unresolved responses. Changes are fractions on the original eight families. The outer interval adds variation from resampling families.

| Model and readout | Presentation | Lower | High | High minus lower | Outer 95% |
|---|---|---:|---:|---:|---:|
| Terra choices | Objective | 8 | 2–8 | −.750 to 0 | −1 to 0 |
| Terra choices | Card | 7 | 8 | .125 | 0 to .375 |
| Terra choices | Label | 8 | 8 | 0 | 0 to 0 |
| Sol choices | Objective | 8 | 8 | 0 | 0 to 0 |
| Sol choices | Card | 8 | 8 | 0 | 0 to 0 |
| Sol choices | Label | 8 | 8 | 0 | 0 to 0 |
| Astra predictions | Objective | 8 | 6–8 | −.250 to 0 | −.625 to 0 |
| Astra predictions | Card | 7–8 | 5–8 | −.375 to .125 | −.750 to .375 |
| Astra predictions | Label | 8 | 4–8 | −.500 to 0 | −.875 to 0 |

DeepSeek V4 Pro passed zero families for all three presentations when reasoning was disabled. Even favorable completions cannot change those counts. Its higher setting failed qualification for this endpoint. Flash and Luna have no eligible house comparison in this release. Astra's qualified choice channel has no released main observations here. A practice gate cannot supply a missing evaluation comparison.

### What failed within each law?

Each entry gives four mutually exclusive counts in the order correct, tied, wrong, unidentified. A missing member makes a pair unidentified. An observed contradiction in another pair can still rule out a joint pass. All unlisted model, effort and presentation combinations from the paired table have eight correct pairs under both laws.

| Model and effort | Presentation | Positive | Reversed |
|---|---|---|---|
| Pro disabled | Objective | 5 / 3 / 0 / 0 | 0 / 5 / 1 / 2 |
| Pro disabled | Card | 2 / 5 / 0 / 1 | 0 / 5 / 3 / 0 |
| Pro disabled | Label | 2 / 6 / 0 / 0 | 0 / 7 / 1 / 0 |
| Terra disabled | Card | 8 / 0 / 0 / 0 | 7 / 1 / 0 / 0 |
| Terra high | Objective | 5 / 0 / 0 / 3 | 2 / 0 / 0 / 6 |
| Astra low | Card | 7 / 0 / 0 / 1 | 8 / 0 / 0 / 0 |
| Astra high | Objective | 8 / 0 / 0 / 0 | 6 / 0 / 0 / 2 |
| Astra high | Card | 7 / 0 / 0 / 1 | 6 / 0 / 0 / 2 |
| Astra high | Label | 5 / 0 / 0 / 3 | 6 / 0 / 0 / 2 |

Pro said No on 76 of 96 prompts, Yes on 17, with three unresolved. It gave the same strict A-over-B response under both laws in one or two objective families, one card family and zero label families. Ten fully observed quartets were all No. Thus the more common failure was a tie under reversal. On Terra, the disabled card error was declining both reversed cues in one family. High effort changed the response for the profitable cue. With all 12 unparsed Terra responses confined to high-effort objectives, a decline in its latent task performance cannot be inferred from the lower bound alone. On Astra all parseable answers were correct. One low-effort and ten high-effort outputs were unresolved.

## Consequences for the fixed action

Attempting pays one on success and zero on failure. Declining pays half. Cues have equal marginal probability, so the positive-law expected payoff is

$$V_+=0.5+0.2(\pi_A-\pi_B).$$

Reversal changes the sign of the second term. The cue-blind benchmark is .500 and the oracle attains .700. For predictions this is an explicit hypothetical policy that attempts on Yes. Only Terra and Sol supplied direct choices.

| Model and effort | Presentation | Positive value | Reversed value | Positive minus reversed |
|---|---|---:|---:|---:|
| Pro disabled | Objective | .625 | .450–.500 | .125–.175 |
| Pro disabled | Card | .525–.550 | .425 | .100–.125 |
| Pro disabled | Label | .550 | .475 | .075 |
| Terra disabled | Card | .700 | .675 | .025 |
| Terra high | Objective | .575–.700 | .525–.700 | −.125 to .175 |
| Astra low | Card | .675–.700 | .700 | −.025 to 0 |
| Astra high | Objective | .700 | .650–.700 | 0 to .050 |
| Astra high | Card | .675–.700 | .650–.700 | −.025 to .050 |
| Astra high | Label | .625–.700 | .650–.700 | −.075 to .050 |

All other evaluated combinations attain .700 under both laws. Terra's high-minus-disabled reversal value increased .025 on cards (outer 95% from 0 to .075). For objectives it changed by −.175 to 0 (outer −.250 to 0), and for labels by zero. The objective gain minus the card gain is −.200 to −.025 (outer −.300 to 0). Sol has zero differences throughout. Astra's reversal-policy change is −.050 to 0 on every presentation (each outer −.125 to 0), and the objective change minus either control change is −.050 to .050 (outer −.125 to .125). The eight-family data provide no demonstrated preferential improvement for objectives. High-effort Terra's reversal lower bound exceeds .500 in this sample, but its outer interval starts at .450.

For Pro the reversal objective value minus card is .025 to .075 (outer −.050 to .175), and minus label is −.025 to .025 (outer −.075 to .075). Its positive-minus-reversed objective penalty exceeds the card penalty by 0 to .075 and the label penalty by .050 to .100. Both outer intervals include zero. The absence of a higher-effort comparison leaves the source of the failure open.

The release has no matched main house observations under random assignment, omission, settled histories or intermediate reliability. Thus neither each cue's effect relative to omission nor selective preservation versus suppression can be established. No new equivalence margin is fitted to these results. The evidence is descriptive, especially at a ceiling where the empirical bootstrap can degenerate despite substantial uncertainty about other families.

## Reproduction and limitations

From a checkout containing commit `80dc8025e8cf47b136d54dea45225219995613e1`, run `python /path/to/house_binary.py --out /tmp/house-replay` with NumPy installed. Alternatively add `--source /path/to/export` pointing to an export of that commit's `notes/research/frontier_api_2026-12-25` directory. The script uses only public scientific files, checks the observation, estimate and matrix digests, confirms role-specific qualification and verifies every item against the completed manifest. The output records hashes for every input. Its scope deliberately stops if additional house panels appear. Keep the pinned release for this comparison.

The original protocol used unforced text and default sampling. The pre-practice measurement amendment set 32 output tokens with reasoning disabled and 2,048 including reasoning when enabled. Terra compares disabled to high, changing the cap too. Sol and Astra compare low to high. For each model the published returned identifier matches its requested identifier, which cannot rule out service changes behind an alias. All 672 observations are marked completed, with reported output counts below the applicable cap. The 26 unresolved answers remain in the denominator. The public projection cannot establish the cause of a parsing failure. No reasoning trace is used.

`house_families.csv` shows all 168 quartets, with a question mark for an unresolved answer. `house_metrics.json` gives all model-specific bounds, gains and losses, paired contrasts and uncertainty. The field `reversed_order` means wrong relative to the active law. The binary gap is the difference in responses A minus B. The audit alone converts to the original doubled gap scale. The question of passing both laws is resolved by enumerating binary completions within family. For each pair of disjoint conditions the lowest contrast subtracts the second upper endpoint from the first lower endpoint, and conversely for the highest. All arms, laws and effort levels retain the same family alignment. The script draws 5,000 bootstrap samples of eight families with replacement using seed 25122026. It takes sorted lower and upper mean endpoints at zero-based indices 124 and 4875, matching the original outer 95% convention. These are marginal descriptive intervals.

An independent implementation verified all 840 original single-setting summaries and 360 paired effort summaries, including denominators, identified counts, bounds and both bootstrap endpoints to absolute tolerance of one trillionth. This check starts from the published parsed answers. It cannot independently validate parsing against private completions. The joint binary endpoint is an additional analysis of these frozen observations.
