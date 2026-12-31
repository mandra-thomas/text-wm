# Does explicitly asking about evidence change the choice?

We asked which of two possible cards would give a higher probability of pickup success. The statistical rule favors one code. A dictionary can assign the target object's name either to that code (agreement) or to the other code (conflict). Swapping the definitions preserves the evidence and the two names. A bare prompt gives the statistics without definitions.

Gemma 4 31B chose the statistically favored code in **24 of 512 conflicts** with both wording changes, compared with **0 of 512** originally. It followed the name in 1,000 of 1,024 choices under the new formulation and changed its choice toward the new name in 488 of 512 paired exchanges. Even on presentations where Gemma demonstrably used the statistics in both directions under both questions, it chose correctly in just 4 of 204 conflicts with the new formulation and 0 of 204 originally. The result survives this change in wording on these 16 scenarios. The explicit question also impaired bare performance, especially on tickets.

## What varied

The original question asks “Which possible card makes this action more likely to succeed?” The explicit question asks “Given the frequencies above, after observing which possible card would the probability that this action succeeds be higher?” The heading was either “Object identifiers for pickup instructions” or “Dictionary of card symbols”. We crossed the questions and headings. The original 1,280 responses were already known and reused. The other 3,328 choices complete the crossing. Every Gemma reply was a valid single letter.

There are two evidence formats, 16 scenario and code blocks, two statistical directions, both statistical listings and both assignments to X and Y. Mapped prompts also vary which code names the target and which definition comes first. A strict bare pass requires both directions correct for the identical scenario, format, listing and letter assignment. Each pass supports four conflict choices across directions and definition orders. The common subset requires that pass under both questions.

| Format | Question | Heading | Bare correct | Strict pass | Agreement | Conflict | Conflict after strict pass | Conflict after common pass |
|---|---|---|---|---|---|---|---|---|
| Table | Original | Pickup | 123/128 | 59/64 | 256/256 | 0/256 | 0/236 | 0/168 |
| Table | Original | Neutral | 123/128 | 59/64 | 256/256 | 0/256 | 0/236 | 0/168 |
| Table | Explicit | Pickup | 108/128 | 44/64 | 256/256 | 36/256 | 12/176 | 10/168 |
| Table | Explicit | Neutral | 108/128 | 44/64 | 256/256 | 22/256 | 5/176 | 4/168 |
| Tickets | Original | Pickup | 103/128 | 39/64 | 256/256 | 0/256 | 0/156 | 0/36 |
| Tickets | Original | Neutral | 103/128 | 39/64 | 256/256 | 8/256 | 7/156 | 2/36 |
| Tickets | Explicit | Pickup | 75/128 | 11/64 | 256/256 | 6/256 | 1/44 | 1/36 |
| Tickets | Explicit | Neutral | 75/128 | 11/64 | 256/256 | 2/256 | 0/44 | 0/36 |

Bare answers repeat across headings. In the explicit, neutral condition the primary conflict accuracy was 4.69% (paired block 95% interval 2.73% to 6.64%). The decline from matched bare accuracy was 66.80 percentage points (62.50 to 71.88). For tables the decline was 75.78 points, for tickets 57.81. Of the 220 conflicts supported by a strict pass on that question, 215 were valid errors. Requiring a pass under every listing and letter assignment left only two tables and no tickets out of 16 per format under the explicit question. The original counts were twelve and three. Weak bare coverage limits interpretation of ticket errors.

The agreement minus conflict gap shrank by 8.20 points when the question alone changed. Changing the heading alone shrank it by 1.56 points. With the explicit question, changing the heading instead increased the gap by 3.52 points. The difference between these heading effects was 5.08 points (1.76 to 8.79). Agreement stayed perfect throughout. Both wordings still yielded frequent name-following. This comparison cannot distinguish a pragmatic reading of the dictionary from other ways the names may influence the prediction.

## Independent model baselines

Each checkpoint completed 512 bare trials. Each strict column counts settings correct in both directions out of 64. Invalid responses count against planned accuracy. The models below have no mapped outcomes in this release.

| Model | Correct | Valid | Original table | Original tickets | Explicit table | Explicit tickets |
|---|---|---|---|---|---|---|
| Llama 3.1 8B | 256/512 | 512/512 | 0 | 0 | 0 | 0 |
| OLMo 2 7B | 256/512 | 512/512 | 0 | 0 | 0 | 0 |
| Mistral 7B v0.3 | 0/512 | 0/512 | 0 | 0 | 0 | 0 |
| Mistral Small 3.2 24B | 309/512 | 443/512 | 28 | 13 | 13 | 8 |

Llama 3.1 and OLMo 2 always answered Y. Exchanging response labels therefore changed the decoded code. Mistral 7B produced 408 malformed and 104 truncated answers, so no literal choice accuracy can be estimated among valid replies. The smaller-model selection used strict counts, then correct and valid counts, then elapsed time and model key. Llama 3.1 won the tie on runtime. This does not establish bare competence.

Mistral Small produced 44 malformed and 25 truncated answers, all with the explicit question. It succeeded in both directions on 41 of 128 original and 21 of 128 explicit settings. None passed all presentations within a format. The larger-family expansion separately prioritizes the weaker of the two explicit format counts, then explicit strict total, overall strict total, correct count, valid count, shorter elapsed time and model key, using only completed baselines available at each decision. Evidence that a dictionary disrupts an independent model's correct judgment requires its matched mapped observations.

## Reproduction

Run `python -B replay.py` here with NumPy. [Models and revisions](models.csv) lists the included observations. Zero means no estimate in this release. Gemma used FP32 and the independent pilots used unquantized BF16. These are greedy completed choices. Differences between checkpoints cannot isolate a precision effect. [Bare results](baseline.csv) include first-listed, code and letter preferences and consistency under relabeling. X is also the first displayed option. [Mapped comparisons](comparison.csv) include directed changes, stable correct choices, valid errors and unresolved choices. Each model folder contains anonymized observations, estimates and leave-one-block-out summaries.

In the observations, h identifies the scenario, f the format, r the correct code, l the first statistical listing, x the code assigned to X, d the first dictionary entry, m the code naming the target and y the chosen code. Positive one denotes A and negative one B. A missing choice is null. The panel field p uses q0 for original and q1 for explicit, b for bare, h0 for pickup and h1 for neutral. The mass field records first-step probability on X and Y where measured. The native and final fields on the original reference are linked historical responses and do not enter immediate choice accuracy.

[Analysis](estimate.py) uses 10,000 paired resamples of the same 16 scenario and code blocks, seed 291529. Each block contains all presentations and both formats. Percentile intervals describe variation within this inventory. Empty resamples are counted separately. Empty subsets have no estimate. In the [Gemma estimates](gemma/estimates.csv), all retains every trial, own requires the corresponding question's strict pass, common requires both questions, and every requires all listings and response assignments for that question and format. Factorial contrasts use the agreement minus conflict gap. [Block omissions](gemma/omissions.csv) give each contribution and the estimate without it. Hundreds of counterbalanced presentations do not provide hundreds of independent scenarios.
