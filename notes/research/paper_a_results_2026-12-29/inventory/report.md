# Why one listing improved while averaging stayed perfect

**29 December 2026.** In the original 32 houses and the 64-house replication, Gemma ranked the two bare codes correctly under both assignment rules in every house after averaging the two ways of listing the frequencies. A single listing was much less reliable. The fraction correct rose from 5 of 64 listings to 81 of 128. Both greater response to the assignment rule and weaker sensitivity to which code was listed first contributed. The code strings and target nouns changed together. Their separate effects remain open.

## Gemma bare cards

A denotes the same statistical cue throughout. A first and A second refer to its position in the assignment frequencies. Each count requires both favorable and reversed rankings to be strictly correct. We average scores before testing the ensemble signs.

| Outcome | Original 32 | Fresh 64 |
|---|---:|---:|
| A first | 4/32 | 38/64 |
| A second | 1/32 | 43/64 |
| Both listings individually correct | 0 | 19 |
| Exactly one correct | 5 | 43 |
| Neither correct | 27 | 2 |
| Averaged scores correct | 32/32 | 64/64 |
| Opposing midpoint signs | 32/32 | 64/64 |
| Mean response | 9.164 | 11.948 |
| Mean absolute single-listing midpoint | 14.256 | 10.419 |
| Mean absolute positional component | 14.256 | 10.419 |
| Mean absolute invariant component | 0.968 | 2.254 |
| Mean absolute positional component of response | 1.013 | 1.560 |
| Mean single-listing margin | −5.093 | 1.530 |
| Mean averaged margin | 8.195 | 9.694 |
| Mean margin gain from averaging | 13.288 | 8.164 |

All score magnitudes are in nats. The original absolute midpoint is 14.256469719, which rounds to 14.256 at three decimals. Calculations use unrounded aggregates. The [distribution file](distribution.json) gives means, quartiles, extremes and classifications for both checkpoints and all mappings. [House values](houses.csv) and [block means](blocks.csv) retain the two orders separately.

### What changed mathematically

We rechecked 13,824 paired-question inputs against their underlying score journals. For each question, round the Yes and No log probabilities separately to six decimal places and subtract. For each observed code, take half the difference between success and failure questions. Subtract B from A to obtain the gap. Write the favorable and reversed gaps as $D_F,D_R$. Within each listing the midpoint, response and margin are

$$
M=(D_F+D_R)/2,\qquad O=(D_F-D_R)/2,\qquad H=O-|M|=\min(D_F,-D_R).
$$

A strictly positive margin means both rankings are correct. Averaging the two listings gives the order-invariant component. Half their difference gives the positional component. We apply this split to both midpoint and response. The two identities checked for every house are

$$
\frac{|M_1|+|M_2|}{2}=\max(|M_{\rm invariant}|,|M_{\rm position}|),
$$

$$
G=H_{\rm ensemble}-\frac{H_1+H_2}{2}
=\frac{|M_1|+|M_2|}{2}-|M_{\rm invariant}|.
$$

The gain is the smaller absolute midpoint when signs oppose, and zero otherwise. In every Gemma bare house the first listing favored A on average across rules and the second favored B. Position therefore dominates strictly in every house. This explains why the fall in average absolute midpoint is exactly the fall in positional magnitude. The absolute preference remaining after averaging rose by 1.286 nats. The response rose enough to offset that increase, raising the ensemble margin by 1.498 nats even though accuracy was already at ceiling.

| Change from original to fresh | Mean | Block bootstrap 95% interval | Range after omitting one block |
|---|---:|---:|---:|
| Stronger response | 2.784 | 1.783 to 3.740 | 2.570 to 3.114 |
| Smaller absolute midpoint | 3.838 | 3.176 to 4.465 | 3.727 to 3.996 |
| Individual margin | 6.622 | 5.103 to 8.013 | 6.386 to 7.110 |
| Ensemble margin | 1.498 | 0.451 to 2.456 | 1.311 to 1.836 |
| Averaging gain | −5.124 | −5.871 to −4.319 | −5.332 to −4.979 |

The two terms account arithmetically for 42.0% and 58.0% of the individual margin improvement. The uncertainty calculation resamples eight original and sixteen fresh code blocks independently, retaining four houses and both listings per block, with 10,000 draws and seed 291229. [All changes](differences.csv) and [each block omission](leave_one_out.csv) are available. These are descriptive intervals over the observed inventories. The small number of blocks, planned vocabularies and reused layouts limit population inference.

### Is this specific to bare Gemma cards?

Each classification below counts individual listings. A fixed A or B preference picks that same code under both rules. Inversion means both signs are strictly wrong. A tie in either gap goes in the tie column. No scores were missing. The final two columns count houses. Position dominates precisely when the two midpoints have opposite signs. The [full joint tables](distribution.json) also distinguish equality from invariant dominance.

| Model and mapping | Houses | Correct | Fixed A | Fixed B | Inverted | Tie | Position dominates | Average correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma bare | 32 | 5 | 27 | 31 | 0 | 1 | 32/32 | 32/32 |
| Gemma bare | 64 | 81 | 26 | 21 | 0 | 0 | 64/64 | 64/64 |
| Gemma aligned | 32 | 27 | 37 | 0 | 0 | 0 | 3/32 | 19/32 |
| Gemma aligned | 64 | 63 | 65 | 0 | 0 | 0 | 5/64 | 47/64 |
| Gemma exchanged | 32 | 31 | 0 | 33 | 0 | 0 | 0/32 | 23/32 |
| Gemma exchanged | 64 | 65 | 0 | 63 | 0 | 0 | 3/64 | 50/64 |
| Qwen3.8 bare | 32 | 53 | 3 | 0 | 0 | 8 | 19/32 | 30/32 |
| Qwen3.8 bare | 64 | 115 | 5 | 1 | 0 | 7 | 24/64 | 62/64 |
| Qwen3.8 aligned | 32 | 0 | 63 | 0 | 0 | 1 | 0/32 | 0/32 |
| Qwen3.8 aligned | 64 | 0 | 127 | 0 | 0 | 1 | 0/64 | 0/64 |
| Qwen3.8 exchanged | 32 | 0 | 0 | 64 | 0 | 0 | 0/32 | 0/32 |
| Qwen3.8 exchanged | 64 | 0 | 0 | 127 | 0 | 1 | 0/64 | 0/64 |

Gemma's response also increased with aligned definitions, from 10.214 to 11.699, and exchanged definitions, from 10.341 to 11.745. Their absolute positional components fell only from 3.991 to 3.568 and 4.118 to 3.524. Qwen's bare response changed from 0.167 to 0.177, and position magnitude from 0.064 to 0.041. The dramatic change is concentrated in Gemma's bare condition. Qwen still always fails at least one informative ranking with either mapping after averaging.

## What differed in the experiments

The original bare, aligned and exchanged observations came from separate acquisitions. The fresh observations came from one acquisition. The original bare scorer ran on Futurama and the fresh one on ICE. A full template replay using archived tokenizer files reproduced all 13,824 token-sequence hashes, token counts and Yes/No candidate IDs. Substituting only the nouns and arbitrary code strings in each original message pair reproduced all 4,608 corresponding fresh prompts, including both question polarities and the balanced rule. The same room layout and incidental looks recur twice for each original context.

| Feature | Audit |
|---|---|
| Checkpoints | Gemma 4 31B IT at `842da3794eaa0b77d5f08bae87a17459d91ff475` and Qwen3.8 27B at `37561816e66b5b9153b1b64c10968c18c1e6f4a0` across both samples |
| Elicitation | Same system instruction, model-specific chat template, nonthinking prefill, action success and failure questions, Yes then No candidates. Gemma IDs 10784 and 3771, Qwen 9175 and 2665 |
| World | Fair prior, six boxes, two incidental empty looks outside box 3, neutral exploration, independent tester and a take action from box 3. Same verb for every item |
| Frequencies | Same count prose out of 20. Both statistical orders within house. The original dictionary presentation puts the A definition first in two houses per four-house block and B first in two. Both inventories cross physical code orientation with entry order across those four houses |
| Mapping | Same identifier introduction between the prior and assignment paragraphs. The bare condition omits that line. Exchange reverses the two referents while preserving the code order |
| Original vocabulary | 64 distinct nouns, screened against documented prior material, with substring overlaps excluded during selection. Code candidates began with ZY followed by one letter from BCDFGHJK and one from RSTVWX. The generator excluded prior hits, shuffled eligible codes with seed 272612, then paired the first 16 |
| Fresh vocabulary | 128 distinct nouns from a shuffled fixed pool with prior nouns and a named exclusion list removed. Seed 281308 also drove earlier shuffles. All 32 codes from Q, one of BCDFGHJK, one of LMNR, and Z were paired in enumeration order. The generator does not select fresh codes by scores or tokenizer length. Length matching concerned a separate filler arm |
| Scoring | Single unpadded H100 forward passes, BF16 with SDPA, implicit positions, FP32 log-softmax. Original and fresh archived inference and loading modules were byte-identical. Worker wrappers, collection dates and machines differ |

The original bare and aligned checks reproduced 12 and 24 anchors per model, respectively, with zero maximum score drift on repeats or against reference. Eight fresh anchors checked twice per model also showed zero score drift. Using unrounded candidate values changes one original Gemma bare gap from a tie to a miss and leaves joint counts unchanged. The [separate four-house precision test](../closure/report.md) changed some individual signs, with no averaged sign changes. It used different items and cannot exclude machine or precision effects here. No evidence of a change in scoring convention emerged.

## What the existing inventories can tell us

The two arbitrary codes have equal lengths within every Gemma pair and a common one-token prefix. All original codes are two tokens and all fresh codes are three. No code token crosses a quotation boundary. Under favorable A-first presentation the first two code starts are 14 tokens apart originally and 15 in the replication. First and second count positions average 178.31 and 192.31 originally, then 177.50 and 192.50, indexed from zero. The distance from the end of the count clauses to the question averages 181.31 versus 180.50 tokens. The target noun in the prior averages 2.16 versus 1.25 tokens. Total success-prompt length barely changes, from 461.78 to 462.25 tokens. Qwen has one unequal-length fresh code pair and one original pair with two three-token codes. See [Gemma offsets](gemma_tokens.csv), [Qwen offsets](qwen_tokens.csv) and [summary](token_summary.json). The representative prompts hold the observed cue at A and use the favorable rule and success question. Each listing is recorded separately. Summary statistics use A first.

Original block mean positional magnitudes range from 13.147 to 15.034 nats. Every fresh block falls below every original block, spanning 8.825 to 12.421. All eight original block mean margins are negative, compared with two of sixteen fresh blocks. Averaging the two new versions of each [repeated layout](same_layout.csv), position magnitude fell and margin rose in all 32, while response rose in 31. That rules out changed room layouts or one exceptional block as sufficient explanations.

Within [noun-length groups](strata.csv), the strongest fresh margins occur among one-token nouns, which account for 51 of 64 fresh houses and just 3 of 32 original houses. Standardizing fresh means to the original frequencies of one-, two- and three-token nouns leaves a 5.284-nat margin increase, comprising 1.026 more response and 4.258 less positional magnitude. This comparison covers 31 original and 64 fresh houses, with only three fresh three-token nouns. Separately standardizing total prompt length on the overlapping 461- and 466-token groups leaves a 6.331-nat increase. Both checks require at least three observations per panel per stratum. They are retrospective associations. No within-Gemma comparison holds code length fixed across inventories.

### Controlled follow-up

Only the off-diagonal Gemma bare prompts are needed. We retain each original context and select the first fresh copy for zero-based block positions zero and three, the second for positions one and two. This uses all eight original and sixteen fresh code pairs. We exchange only the two literal codes within each matched context, keeping both orders, both informative rules, both cue identities and both question polarities. The 1,024 historical diagonal scores are reused. The 1,024 new scores are pending. The primary outcome is the mean effect of exchanging codes on single-listing margin, equally weighted across contexts. The companion context effect and their interaction use the same matched subset. The context difference in bare prompts is the target noun. New versus old acquisition is confounded with off-diagonal status, especially for the interaction. The design separates the inventories but cannot isolate a tokenization mechanism.

## Related checks

The [historical crossed subset](../counts/table_b.md) still gives 9 of 32 directed switches for Gemma and 32 of 32 for Qwen after averaging both order factors. The common-acquisition five-condition comparison, extra checkpoints and matched deliberation remain pending. The [glossary comparison](../counts/table_c.md) gives Gemma strong evidence responses alongside a persistent mapping preference. It is a different manipulation. Generated choices, immediate scores and native answer-boundary scores must remain separate.

Across the [controlled retrieval answers](native.csv), Qwen achieved 9 of 32 jointly correct listings under native reasoning. Six more discriminated the favorable rule only, eight the reversed rule only, and nine neither. Across 64 rule-specific comparisons, 32 discriminated correctly and 32 answered No for both cues. None strictly inverted or lacked an answer. These are observable patterns and do not identify the internal reasoning error. Gemma had 27 joint successes and one unresolved comparison. The [separate external pilot](../external/REPORT.md) now includes both immediate checkpoints.

## Reproduction

Run `python3 replay.py`, `python3 independent.py` and `python3 features_summary.py` in this folder with NumPy installed. They use the neighboring [score and answer release](../counts/report.md) and the two tokenizer offset tables. The controlled analysis in `crossover.py` requires a verified crossed file and has no empirical output at this checkpoint.
