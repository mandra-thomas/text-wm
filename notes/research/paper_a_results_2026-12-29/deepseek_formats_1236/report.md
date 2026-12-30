# DeepSeek V4 Pro on tables and colored tickets

**Interim checkpoint, 30 December 2026 at 12:36 UTC.** Five of the planned 64 houses have complete observations. A sixth has 28 of 80. The data do not yet establish whether DeepSeek reproduces the difference between Gemma’s scores and completed answers.

## What changed when the definitions were exchanged?

The same two codes give statistical evidence about whether a pickup will succeed. The player is exploring. We hold the rule, listing, order of definitions and action fixed while exchanging which code means the target object. A directed switch occurs when the model favors A over B with aligned definitions and B over A after exchange. A completed switch requires opposite literal Yes and No answers in both mappings. A score switch uses the relative first-token Yes versus No log odds. Each house supplies eight comparisons per format, crossing two rule directions, two statistical listings and two definition orders.

Across the **five complete houses**, the ticket format increased completed switches by 15 percentage points and score switches by 2.5 points. Their difference was 12.5 points. This is an exploratory description of the first five complete blocks. Omitting house 16 changes the difference to −3.1 points. The direction depends on which houses are included.

| Readout | Table switches | Ticket switches | Ticket minus table | Paired 95% percentile range |
|---|---:|---:|---:|---:|
| Literal replies | 3/40 | 9/40 | 15 points | 0 to 30 points |
| Candidate scores | 30/40 | 31/40 | 2.5 points | −25 to 27.5 points |
| Difference between changes | | | 12.5 points | −12.5 to 45 points |

The ranges use 10,000 resamples of the five observed code blocks, pairing all conditions within each block. They reflect variation among these five houses only. See the [house counts](houses.csv) and [all omissions](interim.json).

## What the replies distinguish

A correct distinction means Yes for the statistically favored code and No for the other. Inversion means the opposite. Two identical replies tie. The bare condition lacks a dictionary. In agreement the favored code denotes the target. In conflict the other code does. Each table row below uses the same five complete houses. Individual accuracy counts each reply separately.

| Format and condition | Correct | Inverted | Tied | Individual accuracy |
|---|---:|---:|---:|---:|
| Table, bare | 2 | 5 | 13 | 17/40 |
| Table, agreement | 10 | 4 | 26 | 46/80 |
| Table, conflict | 6 | 10 | 24 | 36/80 |
| Ticket, bare | 5 | 5 | 10 | 20/40 |
| Ticket, agreement | 17 | 8 | 15 | 49/80 |
| Ticket, conflict | 6 | 19 | 15 | 27/80 |

Conflict produces the same number of correct distinctions in the two formats. Tickets produce more inversions and fewer ties. The observed bare replies provide no house, rule and listing combination that is correct in both formats. The matched conditional comparison for replies is therefore undefined.

## Full planned comparison and coverage

One network interruption left no verified answer, and 4,691 slots were unsent at this checkpoint. All 428 returned answers were literal and had both candidate log probabilities, including 215 tables and 213 tickets. The mean combined Yes and No mass was 0.999991 for tables and 0.999983 for tickets. We preserved every planned slot and included the available partial house in the [full analysis](bounds.json). No missing answer was coded as a tie.

Across the planned 512 exchanges per format, the possible ticket minus table change ranges from −90.0 to 93.4 percentage points for replies and −91.6 to 92.0 points for scores. The difference of these changes can range from −182.0 to 185.0 points. These are bounds from incomplete coverage. The full analysis also gives paired block intervals, outcomes by starting correctness, counts of Yes/Yes and No/No, and individual accuracy. It uses 10,000 shared draws of 16 code blocks with seed 291529. Selected comparisons are conditional on observed eligibility.

## Reproduction

DeepSeek V4 Pro used the original 64-house format inventory with thinking disabled, 32 output tokens allowed, the top 20 candidates and no temperature override. A single response supplies both readouts. The comparison asks whether success is more likely than failure. A is favored under the 18-of-20 rule and B under reversal. In the [coded data](observations.json.gz), 1 means Yes and 0 means No. Each candidate score is the Yes log probability minus the No log probability.

Run `python -B replay.py` in this directory with NumPy. The [replay](replay.py) checks the export digest, pairing and category counts and recomputes [the planned analysis](formats.py) and separate complete-house summaries. The [verification record](checks.json) identifies the input manifest, checkpoint and export. Verification matched all 5,120 positions to the source manifest and checked the returned receipt identities, token bytes, candidate lists and numerical values. The release excludes raw text and provider identifiers.
