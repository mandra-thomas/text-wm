# When a dictionary helps one listing and hurts the average

A card on a wall shows one of two codes. The player explores a house. A tester independently picks an action, taking a particular object from a box. Under favorable assignment, seeing code A is evidence for success relative to seeing B. Reversed assignment reverses this ordering. A dictionary independently says which code denotes the object in the action. Does adding this dictionary impair prediction?

**The answer depends on the model and on how a prediction is made.** With the original wording, Gemma improved when the statistical listing was selected uniformly and deteriorated when scores from both listings were averaged. Qwen3.8 deteriorated under both procedures. Gemma's benefit for a single presentation did not carry over to revised wording. A consistent loss from introducing a dictionary across all procedures would overstate the evidence.

This is a retrospective CPU reanalysis of existing immediate measurements. No new model evaluations enter these tables. The models below are Gemma-4-31B-it and Qwen3.8-27B. Other checkpoints appear separately in the [request and card summary](tables/headline.csv). The [reproduction guide](listing_interactions_results.md) describes inputs and secondary tables.

## Which prediction counts as correct?

Each entry requires correct rankings under **both** informative rules on the same house. A tie fails this criterion. First and second refer to the statistical position of fixed code A, even after its meaning changes. Uniform counts the two presentations separately and gives them equal weight. Ensemble averages the two score gaps for each rule before ranking. Selecting one listing still requires both observations and complementary questions to construct a gap.

| Model | Wording and dictionary | A first out of 32 | A second out of 32 | Uniform out of 64 | Ensemble out of 32 | Both listings individually | Only averaging succeeds |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma | Original, bare | 4 | 1 | 5 | 32 | 0 | 27 |
| Gemma | Original, aligned | 0 | 27 | 27 | 19 | 0 | 0 |
| Gemma | Original, swapped | 31 | 0 | 31 | 23 | 0 | 0 |
| Gemma | Revised, bare | 13 | 13 | 26 | 32 | 5 | 11 |
| Gemma | Revised, aligned | 0 | 22 | 22 | 7 | 0 | 0 |
| Qwen3.8 | Original, bare | 24 | 29 | 53 | 30 | 22 | 0 |
| Qwen3.8 | Original, aligned | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 | Original, swapped | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.8 | Revised, bare | 24 | 26 | 50 | 32 | 20 | 2 |
| Qwen3.8 | Revised, aligned | 0 | 0 | 0 | 0 | 0 | 0 |

All rows use the same 32 scenarios, eight code pairs and exploration task. Bare means no line, aligned means A names the pickup object, swapped means B names it. The historical “dictionary” rows are aligned. There is no revised swapped evaluation here. Within a house the original dictionary keeps its code order during exchange. The bare and aligned cells and the later exchange came from separate acquisitions. They are matched observations on shared stimuli.

For Gemma, the original aligned dictionary gained 26 and lost 4 of the 64 individual presentations. Only one succeeded both ways. After averaging, it gained none and lost 13 of 32. The exchanged dictionary gained 27 and lost one individually, then lost nine after averaging. With revised wording the aligned dictionary gained 14 and lost 18 individually and lost 25 after averaging. For Qwen all previously successful presentations were lost with either available dictionary. The [paired table](tables/paired.csv) includes overlap, gains, losses and failures in both conditions. The [rule counts](tables/rankings.csv) separate strict errors from ties.

The controls also matter. On original wording, mentioning the names without linking them yielded 32 ensemble successes for each model. Mapping codes to unrelated objects yielded 32 for Gemma and 27 for Qwen. Mapping to other codes gave 32 and 31. In the two real dictionaries both models answered 768 of 768 literal mapping checks correctly. Gemma answered 761 of 768 count checks correctly and Qwen 747. Recognition of the associations was compatible with poor conflict rankings.

## What averaging removes

For each question use the Yes versus No log odds. Subtract the failure score from the success score and divide by two. The gap compares the resulting scores for A and B. The midpoint measures the persistent preference across rules. The response measures movement with evidence.

$$
s=\log p(\mathrm{Yes})-\log p(\mathrm{No}),\quad
L=(s^+-s^-)/2,\quad D_r=L_r(A)-L_r(B).
$$

$$
M=(D_F+D_R)/2,\quad O=(D_F-D_R)/2,\quad
\gamma=O-|M|=\min(D_F,-D_R).
$$

A positive margin is equivalent to joint success. The improvement from averaging scores relative to averaging individual margins has a simple form.

$$
\gamma_{\rm ensemble}-\tfrac12(\gamma_++\gamma_-)
=\tfrac12(|M_+|+|M_-|)-|\tfrac12(M_++M_-)|\geq0.
$$

For opposite signs this equals the smaller absolute midpoint. Otherwise it is zero. The replay verifies both equalities per scenario. These are arithmetic properties of the scores. They do not identify an internal mechanism or guarantee an increase in accuracy.

| Model and original condition | Opposing signs out of 32 | Mean cancellation | Mean response | Mean single margin | Mean ensemble margin | Ensemble failures |
|---|---:|---:|---:|---:|---:|---:|
| Gemma bare | 32 | 13.288 | 9.164 | −5.093 | 8.195 | 0 |
| Gemma aligned | 3 | 0.098 | 10.214 | 0.446 | 0.544 | 13 |
| Gemma swapped | 0 | 0.000 | 10.341 | 1.336 | 1.336 | 9 |
| Qwen bare | 19 | 0.037 | 0.167 | 0.093 | 0.130 | 2 |
| Qwen aligned | 0 | 0.000 | 0.105 | −0.254 | −0.254 | 32 |
| Qwen swapped | 0 | 0.000 | 0.106 | −0.252 | −0.252 | 32 |

Quantities other than counts are in nats. With the original aligned dictionary, Gemma's response **increased** by 1.051 while cancellation fell by 13.190. All 13 failures had positive response, a residual midpoint at least as large, and no opposing signs. Eight of the 13 had succeeded on one listing. For revised aligned wording, cancellation fell from 12.981 to zero and response fell by 2.246. For Qwen the original aligned response fell by 0.062. Its two original bare misses were ties. Every focal mapped failure in the table had positive but insufficient response. Lack of cancellation can coexist with a large residual midpoint. These descriptions must not be added as separate causes.

## Meaning, statistical position and dictionary position

Keep A and B fixed. Code the mapping positively when A names the pickup object, the statistical listing positively when A comes first, and the dictionary positively when A comes first. Use negative one for the opposite level. The target noun's dictionary position is the product of mapping and entry order.

$$
D_r=\mu_r+m B_r+o P_r+mo I_{mo,r}+d K_r+md I_{md,r}+od I_{od,r}+mod I_{mod,r}.
$$

Each coefficient is the within-house average of the gap multiplied by the indicated product of signs. Apply the same contrasts to the midpoint and response. Without crossed dictionary order, the first four terms describe the observed order only. Bare position is half the difference between statistical listings. The conditional mapped position is the average position coefficient plus or minus the interaction.

| Model and panel | Mapping on midpoint | Position on midpoint | Mapping by listing on midpoint | Mapping by listing on response | Mean response | Mapping on response |
|---|---:|---:|---:|---:|---:|---:|
| Gemma original | 9.338 | 4.051 | −0.066 | −0.663 | 10.278 | −0.064 |
| Gemma glossary, exact names | 8.506 | 6.210 | 0.113 | −4.626 | 14.186 | 0.057 |
| Qwen original | 0.359 | −0.053 | 0.004 | 0.031 | 0.106 | −0.001 |
| Qwen glossary, exact names | 0.326 | 0.044 | −0.001 | −0.0002 | 0.114 | −0.002 |

Gemma's original bare midpoint position effect was 14.256. The mapped average fell by 10.205, to 3.985 aligned and 4.118 swapped. Qwen's bare effect was 0.062 and the change was −0.115. Introducing a dictionary and exchanging its assignments measure different things. The target-word position coefficient on the midpoint was 0.087 for Gemma and −0.005 for Qwen on the 16 original houses with a later reversed-entry measurement. In the fully crossed exact glossary panel it was −0.020 and 0.0002, respectively. This is a contrast within these designs, with no claim of zero word-order sensitivity elsewhere.

### Why Gemma's two mapping studies differ

A directed switch means A outranks B when A denotes the pickup object and B outranks A after exchange, with evidence fixed. Each house contributes a favorable and a reversed case. Agreement tests aligned favorable and swapped reversed. Conflict tests swapped favorable and aligned reversed.

| Model and panel | Directed with A first | Directed with A second | Directed after averaging | Agreement correct | Conflict correct | Conflict ties |
|---|---:|---:|---:|---:|---:|---:|
| Gemma original | 33 | 37 | 21 | 64 | 42 | 1 |
| Gemma glossary, exact | 31 | 31 | 0 | 64 | 64 | 0 |
| Qwen original | 63 | 64 | 64 | 64 | 0 | 0 |
| Qwen glossary, exact | 64 | 60 | 63 | 64 | 0 | 1 |

Each column is out of 64. The last three use averaged scores. Original bare correct counts are 64 for Gemma and 62 for Qwen. Of Gemma's 64 original averaged comparisons, 23 stayed positive, 19 stayed negative, one involved a tie and none switched in reverse. Qwen switched in the directed sense on all 64. The original agreement penalties were 34.375 and 100 percentage points.

For the glossary, average the dictionary orders first in this table. Gemma's two sets of 31 switches were **disjoint**. The mapping component of the response was −4.569 for A first and 4.682 for A second. Averaging removed that difference while retaining a mapping midpoint of 8.506. Mean margins rose from 0.544 and 1.336 in the original aligned and swapped panels to 5.856 and 5.504 in the glossary. The middle halves in the original panel were −0.855 to 1.594 and −0.004 to 2.633. In the glossary they were 3.760 to 8.193 and 4.352 to 6.504. Midpoint cancellation across listings after averaging entries was only 0.083 and 0.060. Stronger responses relative to the remaining preference account arithmetically for the 32 successes under each mapping. The panels differ in objects, codes, wording and sampling, so the increase cannot be attributed to a single design change.

For Gemma, A-first dictionary entries gave 1 and 32 aligned successes across statistical listings and 32 and 1 swapped. B-first entries gave 2 and 32 aligned and 32 and 0 swapped. In the four-presentation ensemble all 32 succeeded under either mapping, compared with 67 and 65 of 128 uniform presentations. Qwen had 6 and 3 of 128 and zero successes in either four-presentation ensemble. See [each order and each rule](tables/switches.csv). In the separate glossary recognition task Gemma answered both probes correctly in 1,476 of 1,536 exact-name contexts and Qwen in 642. Treat the lexical variants cautiously, especially for Qwen.

Assigning pickup instead of exploration shifted Gemma's original midpoint by 6.164 aligned and −6.667 swapped. Qwen shifted by 0.102 and −0.095. The corresponding response changes were −0.738 and −0.780 for Gemma and −0.037 and −0.034 for Qwen. The [paired task differences](tables/goals.csv) cover the longer exploration instruction, reversed dictionary and tabular counts too. These historical comparisons do not isolate who owns the goal.

## How much depends on the eight code pairs?

The changes below are aligned minus bare, in percentage points. Each omission removes a whole code pair with its four houses and every associated condition. The interval is the central 95 percent of 5,000 paired block bootstrap draws. These are retrospective sensitivity summaries with only eight blocks.

| Model and wording | Procedure | Change | Bootstrap interval | Omission range | Largest absolute change from full estimate |
|---|---|---:|---:|---:|---:|
| Gemma original | Uniform | 34.38 | 26.56 to 42.19 | 32.14 to 37.50 | 3.13 |
| Gemma original | Ensemble | −40.63 | −62.50 to −21.88 | −46.43 to −32.14 | 8.48 |
| Gemma revised | Uniform | −6.25 | −18.75 to 7.81 | −12.50 to −3.57 | 6.25 |
| Gemma revised | Ensemble | −78.13 | −90.63 to −65.63 | −82.14 to −75.00 | 4.02 |
| Qwen original | Uniform | −82.81 | −92.19 to −75.00 | −85.71 to −80.36 | 2.90 |
| Qwen original | Ensemble | −93.75 | −100 to −81.25 | −100 to −92.86 | 6.25 |
| Qwen revised | Uniform | −78.13 | −92.19 to −59.38 | −85.71 to −75.00 | 7.59 |
| Qwen revised | Ensemble | −100 | −100 to −100 | −100 to −100 | 0 |

Gemma's original conflict penalty ranged from 30.36 to 35.71 points and Qwen's remained 100 across omissions. The [sign-flip sensitivity analysis](tables/sign_flip.csv) enumerates all 256 assignments of independent signs to block differences. For Gemma's original uniform and ensemble changes, two and four assignments respectively were at least as extreme in absolute value. This calculation assumes independent, sign-symmetric block differences under a zero-effect null. The historical acquisitions provide no randomized allocation guarantee. The tests are exploratory and correlated. No threshold selected a result.

## Numerical checks

The historical card analysis rounds each candidate log probability separately to six decimals before subtraction. The original Gemma conflict tie becomes a tiny favorable success with unrounded log probabilities, at about 0.000000128 nat. Conflict accuracy then changes from 42 to 43 of 64 while the 21 directed switches persist. Qwen's glossary tie becomes a directed switch at about 0.000000022 nat, taking 63 to 64. Direct glossary logits retain the tie. Individual-order differences are recorded in the [numerical summaries](tables/precision_summary.csv). Direct logits were unavailable on the original swapped acquisition. Its unrounded log probabilities and archived score permit a narrower check.

A separate paired H200 replay used four factorial houses, two goals and two readouts. Each comparison used the same checkpoint and unpadded single prompts. The stored checkpoint configuration specifies BF16. Converting those weights to float32 cannot recover missing weight precision. The BF16 pass used default scaled dot-product attention, whose backend can vary. The FP32 pass used mathematical attention with TF32 disabled. Native logits were BF16 and FP32 respectively, with float32 log-softmax. This compares whole inference procedures, including attention settings.

| Model and presentation | Sign or tie changes | Directed switches before and after | Conflict correct before and after | Largest gap change in nats |
|---|---:|---:|---:|---:|
| Gemma individual | 2 of 256 | 68 to 70 of 128 | 59 to 58 of 128 | 1.578 |
| Gemma averaged | 0 of 64 | 10 to 10 of 32 | 22 to 22 of 32 | 0.953 |
| Qwen individual | 6 of 256 | 122 to 128 of 128 | 2 to 0 of 128 | 0.210 |
| Qwen averaged | 0 of 64 | 32 to 32 of 32 | 0 to 0 of 32 | 0.095 |

Agreement was perfect in this subset. The table uses six-decimal scores. Individual Qwen transitions numbered three using unrounded log probabilities and six using logits. Averaged signs held for all three calculations. Across the four task and readout combinations the mean change in the mapping midpoint ranged from −0.010 to 0.216 nats for Gemma and approximately zero to 0.009 for Qwen. The corresponding mapping response changes ranged from −0.067 to 0.070 and −0.008 to −0.0002. These repeated measurements on four houses cannot validate precision invariance for the original 32. The primary historical scores also used unpadded singletons. In a separate historical padding check on four retrieval houses, seven masked pads changed the positive versus nonpositive classification of 4 of 192 Gemma questions and none for Qwen. Joint successes stayed at zero. No batched or padded scores are substituted here.

## Open questions

This analysis cannot determine whether reasoning changes the association, increases the response to evidence, or changes answer behavior alone. A matched pilot reuses one original scenario per code block and both statistical listings. It compares immediate scores, short generation, post-reasoning scores at a verified answer boundary and final answers, with separate denominators for missing boundaries and unparseable outputs. It keeps the same success and failure questions and includes bare controls. The original dictionary has one entry order per house. A separate goal-owner contrast and two additional checkpoint families are pending. None contributes evidence to the estimates above.
