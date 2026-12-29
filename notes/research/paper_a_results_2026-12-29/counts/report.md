# Do unequal counts explain the effect of dictionary meanings?

**Interim analysis, 29 December 2026.** The historical dictionaries changed rankings even when both orders were averaged on the 16 original houses with complete coverage. They were collected across runs. The five-condition same-run replication on all 32 original houses is pending for both models. Whether unequal counts explain the amplification remains open.

[Table A. Mapping by assignment](table_a.md) · [Table B. Both order factors](table_b.md) · [Table C. Response, ranking margins and subtraction](table_c.md)

## 1. What unequal counts can already explain

The player explores a house. The action attempts to take a particular object from box 3. A card displays one of two codes. The statistical rule specifies how often each code occurs when the target is present or absent. A dictionary can define either code as the target. Exchanging definitions changes neither the frequency rule nor which pickup succeeds.

On the fresh 64 houses, defining a code as the target moved Gemma's comparative score by 1.046 nats with balanced counts, 9.545 with favorable counts and 9.591 with reversed counts. The corresponding Qwen3.8 values were 0.270, 0.397 and 0.397. On the original 32 houses the increase from balanced to informative counts was 7.980 [7.646, 8.289] and 0.112 [0.098, 0.123]. All eight original code blocks showed positive increases for both models.

The existing **bare** cards vary the two A counts independently. In Gemma the gap averaged over frequency listings changed from 0.050 nats for balanced counts to 1.797 when both counts were high and −1.833 when both were low. Mean absolute gaps were 0.234, 1.797 and 1.833. For Qwen3.8 the signed means were 0.008, 0.025 and −0.052, and the absolute means 0.029, 0.049 and 0.060. Opposite signs can conceal large errors. No strict ranking is required in these three conditions. Bare cards contain no exchanged definitions, so they cannot estimate amplification of a mapping preference.

The new panel crosses 18 and 2, 2 and 18, 10 and 10, 18 and 18, and 2 and 2 occurrences of A per 20 occupied and empty cases. B always takes the complementary count. A high or low rate shared across states leaves posterior occupancy at one half. Equal weighting of high and low also matches the overall frequency of A under the two informative rules.

The primary residual compares mean mapping preference under informative rules to the average under shared high and shared low counts. The frequency contrast subtracts balanced from that high-low average. Together these sum to the informative minus balanced difference. A residual could reflect cross-state contrasts, repeated numbers or other changes in sentence structure. It cannot uniquely identify semantic processing.

## 2. What survives counterbalancing

Each original code block has four houses. Two also had scores with the order of dictionary definitions reversed. Combining those later scores with the original measurements gives a fully crossed historical subset of 16 houses. We averaged the four presentations before taking signs. Gemma switched toward the target-denoting code in **9 of 32** informative comparisons, Qwen3.8 in **32 of 32**. Neither had ties or opposite switches after averaging. Both got all agreement cases right. In conflict, Gemma got 23 right and Qwen3.8 zero. Thus these particular switches also reversed a correct ranking. With only the original arrangement, the same houses gave 7 switches and one tie for Gemma and 32 switches for Qwen3.8.

For Gemma the continuous effect was 8.934 nats after averaging. It ranged from 7.177 to 10.865 over the four presentations, with 16 to 20 switches before averaging. Qwen3.8 ranged from 0.339 to 0.378 and switched on every comparison in every presentation. The [complete factorial decomposition](factorial.csv) estimates each signed coefficient by averaging the gap times its sign product over eight cells. Positive signs denote aligned meanings, A listed first in the counts and A defined first, respectively. The implementation independently reconstructs every gap from the eight coefficients.

In the historical subset, Gemma's midpoint coefficients were 8.934 for mapping, 4.066 for statistical position, 1.192 for dictionary position and 0.087 for the mapping-by-dictionary-position product. The last product marks whether the target noun comes first. Its response coefficient was 0.923. The three-way midpoint coefficient was −1.727. The target's position is determined by the other two factors. This decomposition distinguishes patterns of dependence but cannot separate sensitivity to target position from any computation yielding the same mapping-by-order interaction.

**Why repeat some measurements?** Each model has 5,120 prompts in one shuffled acquisition. Of these, 1,536 reproduce the original historical cells and 768 reproduce later opposite-entry cells. The 768 remaining opposite-entry cells and 2,048 unequal controls were missing per checkpoint. No existing job jointly acquires all five laws. We used the original archived prompts, replaced only the definition line and relevant counts, and verified the historical token sequences. The shared neutral exploration condition in the newer factorial uses different houses, codes, a different system instruction a different dictionary introduction and a shorter pickup question. The comparison therefore requires its own acquisition.

## 3. Why Gemma looks better with the glossary

The original aligned and exchanged dictionaries gave 19 and 23 joint successes out of 32. With the glossary, Gemma got 32 in both, even though its mean continuous mapping effect remained 8.506 nats. Its response increased from 10.214 to 14.242 aligned and 10.341 to 14.129 exchanged. The mean absolute midpoint fell from 9.670 to 8.387 and from 9.005 to 8.625. The resulting margin improvements were 5.312 and 4.167 nats. Most of the descriptive difference came from stronger response. These rosters and wordings differ, so the comparison cannot assign the change to a particular feature.

Within the matched 16 original houses, adding the second entry order changed the aligned margin by −0.163 nats. Response fell by 0.111 and absolute midpoint rose by 0.052. The exchanged margin changed by −0.060, with response up 0.025 and absolute midpoint up 0.085. This subset gives no evidence that entry averaging alone produced the glossary improvement. A separate wording intervention awaits the same-run result. [Matched changes](matched.csv) report the underlying decomposition.

## 4. Does subtracting random assignment remove a fixed preference?

A strict joint ranking requires a positive favorable gap and negative reversed gap. Subtracting the house's random score separately for each cue succeeds exactly when the random gap lies strictly between the favorable and reversed gaps in descending order. This leaves response unchanged. A symmetric response plus a fixed preference would also put the random gap at their exact midpoint. Gemma's mean absolute deviation from that symmetry, measured as twice the distance from midpoint, was 3.788 nats on target-first ordinary requests despite perfect corrected rankings.

| Ordinary requests | Order | Joint before /96 | After /96 | Restored | Damaged | Zero-cutoff reward before | After |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma | Target first | 0 | 96 | 96 | 0 | 0.598 | 0.571 |
| Gemma | Target second | 57 | 94 | 38 | 1 | 0.631 | 0.555 |
| Gemma | Mean | 21 | 96 | 75 | 0 | 0.596 | 0.553 |
| Qwen3.8 | Target first | 0 | 8 | 8 | 0 | 0.510 | 0.548 |
| Qwen3.8 | Target second | 0 | 16 | 16 | 0 | 0.505 | 0.520 |
| Qwen3.8 | Mean | 0 | 8 | 8 | 0 | 0.505 | 0.541 |

Trying above zero earns the probability of success. Passing at or below zero earns half a point. Rules and cues receive equal weight. Gemma's improved relative ordering does not put the two scores on opposite sides of zero. The earlier held-out comparison on target-first requests gave 0.641 and 0.575 with cue-specific increasing cutoffs for Gemma and Qwen3.8, versus 0.640 and 0.543 after subtraction and refitting one common cutoff. These are historical fits with held-out verbs and disjoint nouns, separate from the zero-cutoff replay.

Across the remaining checkpoints, mean-listing joint counts before and after subtraction were 1 to 9 for Llama-3.1, 0 to 11 for OLMo-2, 4 to 48 for Mistral, 0 to 5 for Qwen3 and 0 to 2 for Qwen3.5. On the 16 controlled ALFWorld scenes the corresponding counts were 0 to 16 for Gemma and 0 to 14 for Qwen3.8. For Qwen3.8 on 64 fresh bare cards, subtraction restored one ranking but damaged four. The results support neither a universal correction nor a single behavior for each model across tasks. The additional families' dictionary exchange measurements remain pending.

## 5. What deliberation establishes

In the controlled two-command ALFWorld retrieval task, Qwen3.8's native final answers ranked both rules correctly on 9 of 32 scene-listings. Eight listings had constant No answers under favorable assignment and a correct pair under reversal. Six had the opposite pattern. Nine gave No to all four informative questions. No informative answers were unresolved or strictly inverted. The 32 listings share 16 scenes. The [response audit](retrieval.csv) classifies only observable outcomes. Final answers and output hashes do not identify a mistake in assignment direction, state inference or action application.

The existing matched dictionary generation jobs are pending. Immediate scores, literal short answers, verified post-reasoning first-token scores and final answers must remain separate. A larger positive margin could come from reduced midpoint magnitude, increased response or both. Only matched continuous scores can quantify those contributions. Report categorical rankings, switches, ties and unresolved cases separately. Existing ordinary-question successes do not answer this dictionary question.

## Reproduction and numerical limits

Run `python3 -B analysis.py`, `python3 -B tables.py` and `python3 -B recheck.py` here with NumPy. [Anonymous scores](scores.json.gz) store panel, model, house, block, mapping, listing, entry order, law, cue, question, integer millionths of log odds, Yes and No log probabilities and optional raw logit gap. [Answers](answers.json.gz) store model, mode, scene, listing, law, cue and literal category. F, R, N, U and L denote favorable, reversed, balanced, shared high and shared low. The original layout fixes definition order within house. The historical 16 reuse rows from the original and opposite-order acquisitions. No duplicated observations count as additional houses.

For each cue take half the success log odds minus half the failure log odds. Subtract B from A with fixed statistical identity. Average presentations before ranking. Midpoint and response are the half-sum and half-difference of favorable and reversed gaps. Margin subtracts absolute midpoint from response. Mapping preference is half the aligned minus exchanged gap. We retain strict ties and all available behavioral outcomes.

[Intervals and individual blocks](intervals.csv) use 10,000 paired percentile draws with seed 291205. Each original block includes four houses or two in the crossed historical subset. The eight blocks give limited precision. We report block signs and the range after leaving out one block. House-level binary metrics are summarized as proportions in this file. [Coefficient estimates](factorial.csv) include every law, midpoint and response. [Coverage](coverage.csv) includes binary answer mass. [Ranking](rankings.csv) and [mapping](mapping.csv) estimates retain both listings and individual entry orders wherever available.

Historical target-first ordinary logs were already rounded. The primary method subtracts separately rounded six-place logs. Using the available logs directly leaves the historical crossed switch counts unchanged. For Qwen3.8 corrected joint accuracy becomes 19 instead of 16 with the target second and 13 instead of 8 after averaging. Target-first remains 8, but missing precision cannot be recovered there. [Gap drift](numerical.csv), [subtraction checks](subtraction_sensitivity.csv) and [switch checks](switch_sensitivity.csv) address arithmetic on stored outputs. Higher-precision normalization and promotion of stored weights for a new forward pass answer different questions. See the [existing forward comparison](../closure/report.md). No new precision acquisition was commissioned here.
