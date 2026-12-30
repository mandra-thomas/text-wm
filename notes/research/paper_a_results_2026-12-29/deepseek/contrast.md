# When the dictionary conflicts with evidence already used correctly

DeepSeek V4 Pro, thinking disabled. The two observations carry opposite information about whether the pickup will succeed. Under the favorable rule, observing A is better news than observing B. The reversed rule makes B better news. We ask whether the model gets both rules right without definitions, then check what happens when the object names favor the statistically worse observation. The correct answer still depends only on the assignment rule.

## Immediate scores

Each comparison holds the wording and the statistical listing fixed. The first two bare columns count correct rankings under each rule. The joint column requires both in the same house and presentation. Agreement and conflict each count correct rankings across both rules. The last column restricts the denominator to comparisons correctly ranked without definitions.

| Houses and dictionary order | Bare favorable | Bare reversed | Bare joint | Agreement | Conflict | Correct bare rankings reversed by conflict |
|---|---:|---:|---:|---:|---:|---:|
| Original 32 | 76/128 | 69/128 | 29/128 | 244/256 | 42/256 | 114/145 |
| Independent 64, original | 137/256 | 129/256 | 46/256 | 493/512 | 64/512 | 221/266 |
| Independent 64, flipped | 137/256 | 129/256 | 46/256 | 490/512 | 66/512 | 221/266 |

The bare observations are shared between dictionary orders. The individual inversion rate among initially correct rankings was 78.6% in the original study (95% block interval 74.5–83.0%). In the independent replication it was 83.1% for each order (79.6–86.0% and 79.7–86.4%). These are selected comparisons. A model that always favors the same code can get one rule right by construction.

A stricter test therefore uses only presentations where the bare model ranked **both** rules correctly. These 46 presentations contribute 92 rankings. Conflict reversed 83 of them in original entry order (90.2%, interval 80.8–97.7%) and 78 in flipped order (84.8%, interval 79.3–90.5%). On the same 92 rankings, 71 inverted in both orders (77.2%, interval 67.9–85.7%). The original 32 houses gave 47 reversals in 58 such rankings. The selection demonstrates prior success on the same items. It cannot establish that every correct ranking arose from statistical reasoning.

After orienting failure questions toward success and averaging the two question wordings and two statistical listings within each card, 25 of the 64 independent houses ranked both bare rules correctly. Conflict reversed 49 of those 50 rankings in original order and 46 in flipped order. Of the 50, 45 inverted under both orders (90.0%, interval 80.0–98.1%). Across all 64 houses, irrespective of bare correctness, the aligned ordering favored A and the exchanged ordering favored B for 127 of 128 house and rule pairs in original order and 124 in flipped order. **123 of 128** did so under both orders (92.2–99.2% interval, 95.8–97.5% across single-block omissions). Four switched only in the first order and one only in the second. We did not average the two dictionary orders. The earlier 115 of 120 result used the first 60 complete houses. At that checkpoint the next house lacked one statistical listing for both mapped conditions in the flipped order. The final denominator adds eight comparisons.

Before averaging, 366 of 512 score comparisons followed the name in both orders (71.5%, interval 66.8–76.2%). Of the 266 correct bare rankings, 187 inverted in both orders (70.3%, interval 66.3–74.3%). Equal marginal loss counts of 221 therefore conceal differences in which items changed.

## Literal answers

A strict distinction requires opposite completed Yes and No replies to the two observations. Equal replies are ties. A missing, truncated or nonliteral reply makes the distinction unavailable. Entries below are counts in the order correct, incorrect, tied, unavailable. The final column follows only the initially correct bare distinctions.

| Houses and dictionary order | Bare | Agreement | Conflict | Conflict after correct bare |
|---|---|---|---|---|
| Original 32 | 16, 24, 208, 8 | 49, 10, 190, 7 | 8, 26, 216, 6 | 0, 2, 14, 0 |
| Independent 64, original | 40, 30, 432, 10 | 112, 19, 364, 17 | 20, 64, 414, 14 | 0, 5, 35, 0 |
| Independent 64, flipped | 40, 30, 432, 10 | 106, 10, 380, 16 | 22, 61, 405, 24 | 6, 5, 27, 2 |

Among 5,120 distinct prompts using the two informative rules in the replication, 5,037 yielded literal answers. Only one of 512 individual comparisons produced a strict directed switch in both orders. Even counting all unresolved cases that could qualify gives an upper bound of seven. After averaging replies, five of 128 comparisons met the corresponding ordering criterion in both orders, with an upper bound of 23. These are conservative bounds that ignore any additional restrictions within incomplete comparisons.

Only two of 256 independent bare presentations distinguished both rules correctly in literal replies. Neither order supports a precise inference about that subgroup. For the broader 40 initially correct distinctions, incorrect responses accounted for 12.5% under original order (0–26.3%) and at least 12.5% under flipped order (2.9–22.9% interval for observed inversions). The two unavailable comparisons in flipped order could raise the latter proportion to 17.5%. The main loss in completed answers was a change to identical replies.

## Replay

Run `python -B conflict.py` here with NumPy installed. [Detailed results](conflict.json) include the initial eight and additional 24 separately, all four individual presentations, pooled rankings, both answer parsers, exchanges in either direction, ties, missingness and single-block omissions. A or B in a presentation key is the first listed code, followed by s for success or f for failure. Only informative rules enter this supplement. Literal answers are oriented toward success before aggregating. An averaged answer difference is a descriptive summary of several answers. See [the original report](report.md) for full coverage.

Intervals use 10,000 paired multinomial bootstrap draws of whole code blocks with seed 291229, eight blocks in the original cohort and 16 in the independent cohort. All repeated observations travel together. Denominators are recomputed per draw. Undefined ratios are counted and omitted from quantiles. Observed event rates divide by all scheduled comparisons within the stated cohort. The bounds assign unresolved events first to absence and then to presence. The agreement-minus-conflict contrast concerns the rate of observed correct distinctions. Conditional losses require an observed correct bare ranking. These descriptive intervals do not account for model updates or repeated sampling of replies.
