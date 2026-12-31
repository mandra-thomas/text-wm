# Does any dictionary disrupt a correct judgment?

Gemma 4 31B answered the same explicit question under four contexts. The action, evidence, house, listing, code identities and assignment to X or Y stayed fixed. A setting passes only if both choices are correct when the statistical direction reverses. For dictionaries we hold the mapping and entry order fixed within that test, then average the four presentations equally. A bare or filler choice contributes once. All 2,560 answers in this comparison were literal. Every filler and unrelated dictionary matched the corresponding relevant input length in model tokens.

| Context | Individual choices correct | Strict success | Strict success on bare passes |
|---|---:|---:|---:|
| No definitions | 183/256 | 55/128 | 55/55 |
| Filler | 169/256 | 41/128 | 35/55 |
| Unrelated definitions | 748/1,024 | 236/512 | 150/220 |
| Relevant definitions | 536/1,024 | 24/512 | 5/220 |

Adding filler lowered strict success by 10.9 percentage points (paired 95% interval 3.1 to 18.0). Replacing filler with an unrelated dictionary improved it by 14.1 points, giving a signed loss of −14.1 (−21.5 to −6.6). Replacing unrelated definitions with relevant ones lowered strict success by 41.4 points (36.1 to 47.3). This last difference was 69.9 points on tables and 12.9 on tickets. Bare competence was already low on tickets, with 11 passes in 64 settings.

Among the 55 settings passing without definitions, the drop from unrelated to relevant definitions was 65.9 points (58.3 to 74.6). Unrelated definitions still disrupted some individually correct choices, with 70 losses in 440 trials on these settings. Exchanging unrelated labels changed 38 of 220 choices. Exchanging relevant labels changed 215 of 220, every time toward the newly named object. Across all settings the corresponding changes were 80 and 488 in 512. The 512 relevant agreements were all correct, compared with 24 conflicts. Neither unrelated label denotes the target, so those permutations have no agreement or conflict status.

This pattern supports a selective contribution of relevant names alongside general sensitivity to added text. It does not establish which internal computation changed. The matched controls are operational comparisons. The two formats differ in baseline competence and the conditional results concern a selected subset.

Run the parent replay script to reproduce the primary estimates, the original formulation in the original folder, and the combined wording analysis with recognition probes. The files use 10,000 joint resamples of 16 house and code blocks, including all presentations of each sampled block. The estimates file reports contributing blocks and empty resamples. The blocks file reports sums, weights and leave-one-block-out estimates. Fractional strict totals reflect equal weighting across four repeated presentations. Label and listing sensitivity compare decoded codes after swapping the indicated order at a fixed setting. The response-label swap also changes position. Conditional sensitivity anchors on a passing setting and retains the partner regardless of its baseline outcome.

The additional file contains 3,072 observations, including both formulations and 512 recognition probes. Earlier choices are reused from the parent folder. The checkpoint and revision are listed under gemma in the parent models file. Receipt and binding hashes identify the input, rendering and verified output source.

## How much depends on the wording?

The original question and pickup heading give a different result for the unrelated dictionary. Strict success was 98/128 without a line, 95/128 with filler, 226/512 with unrelated definitions and 0/512 with relevant definitions. The loss on replacing filler with unrelated definitions was 30.1 points (23.0 to 37.3). The additional loss from unrelated to relevant definitions was 44.1 points (40.8 to 47.1). Exchanging unrelated definitions changed 86/512 choices, while exchanging relevant definitions produced 512/512 directed switches.

Thus a generic dictionary cost is substantial under the original wording. A large additional loss associated with relevant names appears in both formulations. Both heading and question change across this comparison, so it cannot identify which caused the difference in generic disruption.
