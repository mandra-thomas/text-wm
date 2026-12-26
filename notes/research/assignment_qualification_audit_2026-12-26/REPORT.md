# Which assignment experiments distinguish outcomes when their classification checks fail?

The studies ask whether an assigned task changes a model’s prediction of a hidden physical outcome in the direction warranted by the assignment process. Their practice items reveal the contents or give a verifiable fact. Here we recover what those checks measured, keeping every original qualification and continuation decision. The new analyses of practice scores are retrospective. Different tasks use different units and should be interpreted separately.

## Known outcomes, factual readings and bounded answer vocabularies

At the original zero threshold, a wrong sign or tie counts as a classification error. For discrimination, compare the score for the correct-Yes case with the score for its matched correct-No case. Within-pair comparisons hold the family fixed. Pooled AUROC also compares cases across families, giving half credit for ties. A high AUROC describes relative ordering on those examples. It does not establish a threshold for a new task or calibrated probabilities.

| Check | Strict accuracy at zero | Matched rankings | Meaning |
|---|---:|---:|---|
| Qwen one box, physical failure question | 49/64 | 31/32 | Cutoffs trained on the other seven practice families classified 63/64. |
| Qwen independent light, failure question | 8/16 in each display | 6/8 in each display | Threshold adjustment recovers some accuracy. Two pairs are misordered per display. |
| Qwen one-box settled action, option letters | 14/32 when X is optimal, 32/32 when Y is optimal | 31/32 | The two options have a strong letter bias. Relative discrimination does not establish optimal direct decisions. |
| Qwen fresh controls, reading a displayed probability | 0/12 true Yes, 12/12 true No | 12/12 | Complete separation, AUROC 1.000, despite half of the binary answers being incorrect. |
| Qwen fresh controls, reading the assignment law | 9/12 true Yes, 12/12 true No | 9/12 | Three within-family reversals persist. AUROC is 0.920. |
| Gemma historical assignment, physical and reading questions | 62/64 physical, 64/64 reading | 32/32 physical, 32/32 reading | Frequency prose accounts for both errors. Its physical AUROC is 0.984. |
| Qwen historical assignment, physical and reading questions | 48/64 physical, 60/64 reading | 32/32 physical, 32/32 reading | The mechanism’s physical AUROC is 0.938. Several absolute classification checks failed. |

The historical comparison repeats eight practice families across four presentations. Conditioning further on question polarity gives four physical pairs per presentation. Literal reading of a demonstrated history asks about the first observed assignment. Passing that check alone cannot establish that the model learned the distribution. In the fresh controls, Qwen separately qualified for the state and action scores and native prediction and reply readouts. Its law- and display-reading evaluations were withheld.

In the wall-card study we reconstructed 72 cue-by-wording practice cells across two checkpoints. We kept direction-reading, favorable-assignment ordering, settled physical prediction and response to noisy evidence separate. Gemma passed the physical criteria in 33/36 cells and the additional interpretation criteria in seven of those. Qwen passed the physical criteria in 36/36 and the additional interpretation criteria in one. For Gemma’s original count prose with an arbitrary code, all 48 mapping answers were correct, while only 7/12 practice families had a positive favorable gap. For Qwen’s coded tickets, mapping had 21 strict wins in 24 matched comparisons and three ties, yet just 12/24 correct in each direction at zero. These figures explain how two checks on the same prompts can lead to different claim eligibility.

## The symmetric pilot contributed behavioral evidence

We replayed the registered Qwen analysis and obtained the archived metrics exactly. Both objects could be targeted and both target actions had to rank correctly under both informative assignment directions. All six cue conditions passed physical and interpretation screens. With an assigned request, all 24 families passed the favorable ranking and zero passed the reversed ranking for success alone, inverted failure alone and their combination. No individual reversed target was strictly correct. Among 48 reversed targets there was one tie for success alone, two for inverted failure and none for the combined score. On the combined readout, joint family correctness was 0/24 for each of the five linguistic cues and 5/24 for a color mark. Marks improved on assigned requests by 20.8 percentage points, with a descriptive paired bootstrap interval from 8.3 to 37.5 points. The frozen continuation threshold was 13/24 for marks. The color effect is exploratory and pertains to this wording and these families.

## Which Gemma contrasts change with masked left padding?

For each family and condition we recovered both cue scores with and without padding. We subtracted the alternative-cue score from the target-cue score under each input convention, then compared the two differences. These are within-family changes on archived technical prompts. The table uses the combined score, which averages success and sign-inverted failure log odds.

| Technical prompts | Matched cue contrasts | Strict ordering reversals | Largest absolute change in the contrast, nats |
|---|---:|---:|---:|
| Symmetric objects | 12 | 0 | 0.688 |
| Fresh assignment controls | 44 | 2 | 0.938 |
| Assignment-law descriptions | 40 | 1 | 1.688 |
| Wall cards with contents revealed | 144 | 43 | 0.640 |

For differences between cue conditions, two of 30 symmetric cue comparisons changed sign even though all 12 underlying cue rankings retained their signs. Across 360 wall-card wording comparisons, 98 reversed strictly and three entered or left a tie. These repeated comparisons share families. The symmetric check covered two families under balanced assignment. Both reversals in the fresh controls occurred with a supplied probability. The wall-card checks revealed the contents, which makes the cue irrelevant to the physical outcome. A reversal of a small residual preference on those trials cannot overturn a result on hidden contents. It does establish that identical repeated scores can coexist with fragile differences between scores.

As a sensitivity comparison, 22/32 unpadded arbitrary-code margins under count prose and 20/32 under tables were within 0.640 nats at balanced assignment. The arbitrary-code count wording failed the favorable-order interpretation check. The table wording passed. Neither had a strong-rule code margin this small. The largest technical shift is an empirical yardstick, with no guarantee for evaluation examples. The supplementary replication asks the same hidden-house questions using different padding conventions, including a zero-pad explicit-mask reference.

## Numerical reports and direct choices

At two sites Qwen’s same 80 numerical practice prompts all produced 32-token continuations starting with the word “To”. Every numerical response truncated. The direct-choice instrument yielded 80 valid answers at each site and every answer was PASS. The sites repeated the same prompts. There were 80 distinct numerical prompts and 80 distinct choice prompts, each run twice. Extending those observed prefixes can establish whether an explanation finishes, but a prose prefix already fails the original bare-number format. A separately registered numerical-format pilot changes the answer instruction and validates it before collecting held-out responses. It measures a new elicitation condition.

## Reproduction and scope

The files include a compact verified symmetric pilot extract, both historical checkpoints’ practice diagnostics, the Qwen physical-question diagnostics and paired-score plot, and the complete wall-card, fresh reading and option-letter diagnostics. The command `python3 reading_analysis.py INPUTS.json OUT.json` regenerates the reading metrics from authorized source records. The input JSON maps cue_roster to the compressed wall-card manifest, cue_scores to the directory containing each checkpoint’s receipts, cue_closed to the verified metrics and checksums, fresh_roster to the compressed fresh-control manifest, fresh_scores to its closed Qwen directory, and one_box_practice to the closed Qwen practice directory. It verifies the wall-card and fresh-control receipt digests and reproduces their reported accuracy counts. No hidden evaluation rows from the subsequently registered supplementary experiments enter this audit.

For the padding replay, supply a JSON file with a studies mapping from each of symmetric, fresh, laws, cards and history to its source-code directory and model receipt directory, plus symmetric_second_site pointing to the second set of symmetric receipts. The historical replay takes the historical-assignment study directory. Both scripts write their outputs beside the script, so use separate working copies.
