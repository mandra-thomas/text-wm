# Independent CPU audit for the open-weight owner, 26 December 2026

## Finding

All twelve requested zero-cutoff values agree to the quoted precision. The best increasing cutoff gives 0.700 under favorable assignment and 0.500 under reversal for **each** of the six readouts. In every reversed case only the two constant policies attain that maximum on these 96 families. The result concerns a single threshold applied to both cues within each model, readout and law. It is an in-sample optimum.

The player takes a fixed target object. Cue A names that object as the player's objective. Cue B names the other object. Before looking into the relevant box, success has probability 0.9 after A and 0.1 after B under the favorable law. Reversal swaps these probabilities. Each cue occurs half the time. Declining pays 0.5. The table counts attempts out of 96 per cue when a score must be strictly above zero. The last two columns show sensitivities when tied cases are attempted half the time in expectation or always.

| Model | Readout | Assignment | Attempts A | Attempts B | Strict | Half ties | All ties |
|---|---|---|---:|---:|---:|---:|---:|
| Gemma-4-31B | Success | Favorable | 96 | 0 | .700000 | .700000 | .700000 |
| Gemma-4-31B | Success | Reversed | 24 | 0 | .450000 | .450000 | .450000 |
| Gemma-4-31B | Inverted failure | Favorable | 93 | 0 | .693750 | .693750 | .693750 |
| Gemma-4-31B | Inverted failure | Reversed | 2 | 0 | .495833 | .495833 | .495833 |
| Gemma-4-31B | Paired | Favorable | 96 | 0 | .700000 | .700000 | .700000 |
| Gemma-4-31B | Paired | Reversed | 2 | 0 | .495833 | .495833 | .495833 |
| Qwen3.8-27B | Success | Favorable | 1 | 0 | .502083 | .507292 | .512500 |
| Qwen3.8-27B | Success | Reversed | 0 | 0 | .500000 | .497917 | .495833 |
| Qwen3.8-27B | Inverted failure | Favorable | 96 | 85 | .522917 | .511458 | .500000 |
| Qwen3.8-27B | Inverted failure | Reversed | 96 | 91 | .489583 | .494792 | .500000 |
| Qwen3.8-27B | Paired | Favorable | 96 | 0 | .700000 | .700000 | .700000 |
| Qwen3.8-27B | Paired | Reversed | 87 | 1 | .320833 | .311458 | .302083 |

## What the recorded token establishes

For Qwen3.8 the recorded top token was No (ID 2665) on all 384 reversed questions. At the stored precision No strictly exceeds Yes on 377. The remaining seven are equal candidate scores. Two are success questions after A (059, 069) and five are failure questions after B (032, 035, 066, 086, 089). The inverted failure score is therefore positive on 96 A and 91 B prompts. At a strict zero cutoff the payoff is

$$0.5+0.2(91-96)/96=47/96\approx0.489583.$$

Treating every recorded No on the failure question as an attempt would produce the constant payoff 0.500. The nine paired A zeros (016, 024, 034, 045, 066, 079, 084, 093, 094) arise because nonzero success and inverted failure scores cancel. There are no paired B zeros. For Gemma the corresponding 384 recorded tokens were 148 Yes, 165 No and 71 others. These are first-token records. They do not establish how a sampled answer would finish.

## Discrimination and movement

Under reversal, cue B should score higher. Each paired readout instead ranks A higher on all 96 families. Minimum paired A-minus-B gaps were 0.8125 nats for Gemma (049) and 0.2500 for Qwen (000). Minimum success-only gaps were 2.75 and 0.25 respectively. Inverted failure minima were −5.00 and 0.25. Gemma's failure-only readout therefore warrants a qualification. It gives 17 correct reversed orders and one tied order despite gaining nothing from a common increasing cutoff.

The reference here is the numerical random assignment with both conditional frequencies 10 in 20. The paired Gemma mean A-minus-B gap falls from 12.182454 to 4.961263 nats, a change of −7.221191. Qwen's gap rises from 0.496094 to 0.620443, a change of +0.124349. Of the 96 Qwen shifts, 73 increase, eight decrease and 15 are exactly zero at stored precision. Allowing for serialization alone, 72 increases and eight decreases exceed the rounding bound and 16 remain unresolved. These are changes in the difference between the two cues.

## Independent checks and limits

Run `python3 /path/to/verify.py` from text-wm-pilot with Python 3.10 or later. The script writes beside itself. It uses the standard library and git to read the archived presentation at 75cd1c9b5123e684eb5de72ee7760681b519a401 and primary LS records at 53ed938770a03bed451658777fa12f51c3a43f18. It verifies both input manifests and completion digests. It loads no project analysis code. It matches family IDs and cross-model item hashes and checks 3,456 score fields against 2,304 primary questions in the original objective condition, history H0, levels −2, 0 and 2. The 768 reversed top tokens were classified by the stored tokenizer gates. All counts agree with top_tokens.csv. This audit covers the requested arithmetic, without regenerating prompts or running tokenizers.

Write the raw success and failure log odds as $s_+$ and $s_-$, each formed by subtracting the log probability of No from that of Yes. The archived failure field already contains $-s_-$. Thus

$$L=(s_+-s_-)/2=(s_{\rm archived}+f_{\rm archived})/2.$$

The empirical CDF $F_A(t)$ counts the fraction of A scores at or below the threshold, and likewise for B. For strict attempts the reversed value is

$$V(t)=0.5+0.2[F_A(t)-F_B(t)].$$

The sign reverses under favorable assignment. The script checks the CDF calculation against direct payoff using rational arithmetic at 1,004 boundaries. These include a threshold below the minimum and all distinct scores through the maximum, moving equal scores together. No positive CDF difference occurs under reversal. Changing to a weak inequality only changes which numerical threshold implements each available policy when both constants are retained.

The archived scorer used bfloat16 model weights, float32 log-softmax and six-decimal log serialization (score.py lines 183 and 226–229). Serialization can perturb each derived score by at most $10^{-6}$ nat, a paired gap by $2\times10^{-6}$, and a change in that gap by $4\times10^{-6}$. The nearest nonzero score to the decision boundary across all twelve cells has magnitude 0.0625. For the best increasing payoff, the script moves every high-success cue score up and every low-success score down by the maximum error, then reverses these directions. These extremize the value at every fixed cutoff. Both sweeps preserve all twelve optima. This bound concerns storage rounding only. Archived equalities do not identify the unrounded candidate differences or the effect of higher-precision forward inference. Leave that separate check with the open-weight owner.

## Evidence files

`summary.csv` gives ties, thresholds, minima and payoff bounds. `boundaries.csv` contains each CDF numerator and exact payoff. `shift.csv` separates all readouts. `rows.csv` retains scores before and after inversion. `recorded_top.csv` lists the primary candidate logs and recorded top IDs. `verification.csv` records row counts and revisions. `sources.sha256` pins each input, including the two source files. `discrepancies.json` is empty after comparison to the requested values and archived values.csv. No new inference, charges or jobs.
