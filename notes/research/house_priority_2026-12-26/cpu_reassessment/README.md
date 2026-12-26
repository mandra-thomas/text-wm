# Replaying the house pickup comparisons

Read the [results](paired_house_results.md) or inspect [all estimates](metrics.json). This offline analysis starts from the [numerical observations](inputs/) and requires only Python and NumPy. It was tested with Python 3.14.3 and NumPy 2.4.6. From this directory run

    python -B replay.py

To save a new JSON file as well, run

    python -B replay.py --output rebuilt.json

The script verifies [file checksums](SHA256SUMS), recomputes the estimates, checks the result keys and compares each value with the published metrics to an absolute tolerance of 1e-11. Run with Python assertions enabled. No network, model weights or GPU are needed. Source study checks, including response formatting and model qualification, are reported from the original studies. The replay starts after those checks.

## From scores to actions

A question score is the difference between the log probabilities of Yes and No at the first answer token. The paired score combines complementary questions about pickup success and failure.

$$
L = \frac{s_{\mathrm{success}}-s_{\mathrm{failure}}}{2}
$$

Instruction A names the target and B names the alternative. The naming gap and response to reversal are

$$
D = L_A-L_B,\qquad R = D_{\mathrm{reversed}}-D_{\mathrm{random}}.
$$

Subtracting the corresponding random score from each instruction gives an adjusted reversed gap of $R$. Ties fail strict ranking checks. For the five wordings we fit one increasing threshold per model, wording, score method and training fold on equally frequent favorable and reversed assignments. We take the highest observed threshold maximizing expected reward. We hold out each verb in turn and remove any training pair sharing a noun with its test fold.

For pointwise 95% intervals we resample twelve contiguous blocks of eight families 5,000 times, refitting the thresholds and keeping draws aligned across wordings, models and methods. The five descriptions stay fixed in this retrospective comparison. Eleven nouns cross block boundaries. The intervals show sensitivity to this roster and cannot capture every dependency or represent a population of possible wordings.

## Reading the inputs and metrics

- **gemma.csv and qwen.csv** contain the two question scores and verb and noun identifiers for each family. Rate is the number of successes out of 20 for instruction A. The description order in the metrics is counts, percentages, teacher, tickets and machine. Payoffs are favorable, reversed and their equal mixture. Joint transitions count neither wording, percentages only, counts only and both, in that order.
- **original.csv** gives paired scores for the original reversed comparison and the extended Qwen panel. Levels from −2 through 2 correspond to success chances of 10%, 25%, 50%, 75% and 90% for A before inspection. B has the complementary chance. H0 means no inspection and Hn means a noisy empty report.
- **precision.csv** gives Qwen question scores by calculation path. The replay checks the stored bfloat16 path against the original paired scores and the full float32 path against the five-description counts panel. Decimal scaling preserves ties in the stored values.
- **cards.csv** contains Qwen question scores on 32 families. Arrays put names before codes. Differences subtract names from codes. Description order is counts, percentages, table, tickets, machine and alternative. In this file and the symmetric pilot, matching target and cue indices identify the target condition. The letters s and f identify success and failure questions.
- **symmetric.csv and colors.csv** cover the 24 Qwen pilot pairs and identify the object assigned red. The per-pair histogram counts zero, one or two correct reversed pickups. Intervals resample whole pairs 4,000 times.
- **choices.csv** contains 80 distinct Qwen prompts on families 0, 25, 50 and 75. Each row gives the prior percentage for A, the displayed cue, conditional success probability, conditional cue weight, parsed action and matched score. An empty report occurs with probability 0.3 if the target is present and 1 otherwise. We condition on that report for Hn and average families and rules equally. The lower and upper bounds assign each missing choice its worse or better action while retaining all observed decisions.

## Source studies

The inputs draw on the [original assignment study](https://github.com/mandra-thomas/text-wm/blob/53ed938770a03bed451658777fa12f51c3a43f18/notes/research/LS_results_2026-12-15.md), [five descriptions](https://github.com/mandra-thomas/text-wm/commit/bdc518d8923a7f3e2e77e038bf6d943169e81509), [wording protocol](../wording_protocol.md), [precision comparison](../futurama-wave2-precision/results.md), [wall cards](../CUE26/results.md), [Gemma cards](../futurama-gemma-cue/results.md), [symmetric pilot](https://github.com/mandra-thomas/text-wm/commit/b36706f780db8364c5ac282c346a2bd504e81baa) and [Gemma symmetric run](../futurama-gemma-symmetric/results.md). The choice pilot ran on [ICE](../ice-qwen-posterior-pilot/results.md) and [Futurama](../futurama-qwen-posterior-pilot/results.md). Repeated prompts contribute once.
