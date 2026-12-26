# Reproduce the pickup decision analyses

Read the [results and interpretation](decision_results.md) or [machine-readable estimates](metrics.json). From this directory, run the following with Python and NumPy. We tested Python 3.14.3 and NumPy 2.4.6.

    python -B replay.py

To keep a fresh copy of the computed estimates, choose an unused output name.

    python -B replay.py --output rebuilt.json

The driver checks the SHA-256 manifest, reconstructs the analyses from five CSV files and compares every result against the published estimates with absolute tolerance 1e-11. Run with assertions enabled. No credentials, model weights, GPU or network are needed. The replay starts at numerical observations after the original model and prompt checks.

## Observations

The Qwen data come from the [fresh assignment controls](../futurama-wave2-ow/metrics.json) and the [assignment frequency study](../futurama-wave2-law/metrics.json). Both use the same 32 families, four per verb. Each noun occurs in only one family. Common prompts reused across these studies do not constitute independent replications. All Qwen rows here are before inspection with thinking disabled. The source summaries give technical and practice outcomes for each checkpoint.

- [aids.csv](inputs/aids.csv) contains the two questions for both instructions, both strong rules and seven presentations. Family and verb are integer indices. Level 2 is favorable and level −2 is reversed. H0 denotes no inspection. The yes column records the generated success forecast, with one for Yes and zero for No. The failure question has no forecast field value.
- [laws.csv](inputs/laws.csv) and [mild.csv](inputs/mild.csv) contain the corresponding scores for eight descriptions. The occupied and empty columns count target assignments per twenty houses in each state. The balanced reference is in laws.csv.
- [explore.csv](inputs/explore.csv) gives the two question scores for the neutral exploration task without an assignment statement.
- [gemma.csv](inputs/gemma.csv) contains 192 matched observations from a separate Gemma-4-31B-IT study of 96 families. Only the random, noisy-empty condition is included. The probability is the parsed numerical answer on a zero-to-one scale. A one in the try column denotes TRY and zero denotes PASS. Both prompts used greedy decoding, thinking disabled and a 32-token limit. All these answers were valid.

A names the target and B names the alternative. A question score is the natural log of the first-token probability ratio of Yes to No. The s and f questions ask about success and failure. We combine them and compare the two instructions as follows.

$$
L=\frac{s_{\mathrm{success}}-s_{\mathrm{failure}}}{2},
\qquad D=L_A-L_B.
$$

## Reading the outputs

The display keys O, S, T, P, TP, S2 and PS denote prose alone, the format control, the count table, the success probability, both aids, a different control heading and the occupancy probability. The control names both tasks and includes denominators and an unrelated archive number. The table replaces denominators with counts. The probability replaces the archive number with the conditional chance of success. Occupancy gives the chance that the target is present, which is equivalent to success in this game.

In displays, common fits use both rules with equal weight. The reversal fits use only reversed examples. Increasing policies try strictly above the smallest training cutoff that maximizes expected reward, with always trying eligible and represented by null. Learned policies also consider the complement, trying at or below a cutoff. Direction ties favor increasing. The by_rule values list reversal before favorable assignment. Family gain is the difference in attempts between better and worse pickups, averaged over included rules. Expected payoff equals half a point plus one fifth of that gain.

For pointwise 95% intervals we resample four families with replacement within each verb, retaining all instructions and rules together. The script uses the first 1,200 of the original 4,000 draws with seed 20261225, refits on each training split and scores the held-out verb. Results use the original tie convention for these fresh studies. The earlier [wording analysis](../cpu_reassessment/README.md) used its own protocol.

In reversed_readouts and frequency_split_explore the two changes from the neutral score are reported in target then alternative order. In frequency_prediction the suffix 2 or 5 gives the lower count per twenty. Each error array lists the balanced predictor first and the two-frequency predictor second. The family errors take absolute values before averaging across pairs. Description errors take absolute values afterward.

The eight descriptions use ordinary counts, empty houses first, percentages, a table, a teacher, a ticket draw, substitution and a machine, in the order in WORDS in [replay.py](replay.py). In gemma_random_after_empty the best fit minimizes disagreements with choices. The lower cutoff endpoint is inclusive and the upper endpoint exclusive. Equal numerical answers always receive the same decision.
