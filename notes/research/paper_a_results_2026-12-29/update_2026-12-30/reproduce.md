# Replicating the 30 December analyses

Run the following from this directory in a checkout of the results branch with Python 3, NumPy and SciPy. The parent directory contains the earlier score panels and shared estimators. Run without Python optimization so the integrity assertions are active.

```sh
python3 -B replay.py
python3 -B role.py
python3 -B numerical/replay.py
cd ..
shasum -a 256 -c SHA256SUMS
```

The release preserves numerical measurements and answer categories. It omits generated prose, private reasoning, machine identifiers and operational logs. Model revisions are Gemma 4 31B IT at `842da3794eaa0b77d5f08bae87a17459d91ff475` and Qwen3.8 27B at `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The release includes verified dictionary batches available at 00:45 UTC and the subsequently verified numerical checks. Float representations may differ across library versions.

## Comparative responses

In each model's `-responses.json.gz`, the identifier encodes panel, response type, zero-based house, card, count for code A when occupied, statistical listing, definition order, displayed code and, for score-only prompts, evidence format. Each code pair spans four consecutive houses. Fields include logits, log probabilities in Yes then No order, combined mass, whether the unrestricted top token was a candidate, timing, generation length, truncation and recorded judgments. Scores subtract the log probabilities after rounding each to six decimal places and use integer millionths. Replies encode Yes as one and No as zero. All included replies are literal so expanded and literal categories agree. Short and native generation limits were 128 and 16,384 tokens. Native scores use the first answer position after a verified reasoning boundary.

The `-outcomes.csv` files retain the two listings and two definition orders, their averages and the historical order subset. The historical subset has 1,536 prompts per full response mode. Bare prompts have no definitions and are reused. In a row labeled 18 or 2, the number indicates the informative rule. For a joint outcome the denominator counts houses. For switch_rate each house contributes the mean of two rule indicators. Multiplying by twice the valid house count gives the switch count. Lower and upper are coverage bounds over all 64 planned houses, distinct from percentile intervals. The `-paired.json` files include 10,000 paired draws over houses and separately code blocks with seed 291529. Conditional statistics resample the contributing observations. The `-native-subset.csv` and `-native-paired.json` files restrict the before and after measurements to the completed native houses. Support tables describe mass and generation coverage by condition.

## Five assignment rules

Each row of `-controls.json.gz` stores panel, model, house, block, mapping, statistical order, entry order, law, displayed code, polarity, integer score, Yes and No log probabilities, raw logit gap, and candidate diagnostics including probability mass. F and R denote favorable and reversed. N is balanced, U and L are high and low uninformative. The [shared analysis](../counts/analysis.py) uses the original order and earlier data from [the counts study](../counts/report.md) for paired comparisons. The main comparison is within the integrated32 panel with both orders averaged. The order-specific mapping, ranking, factorial coefficient, matched-change and interval tables accompany the summary. The bootstrap seed is 291205.

## Reasoning and goal ownership

The checkpoint files named `gemma.json.gz` and `qwen.json.gz` each cover 768 planned keys. A null native entry means pending. A completed entry with no candidate score remains unavailable. The `-labels.json` files contain only reply classes and votes. The [prior definitions](../balance/report.md) are unchanged. The replay uses the original estimator and independently reconstructs strict signs, paired transitions, scale measures and interactions from the archived factorial keys. The visible-answer checks start from recorded labels, without redistributing completions.

The role file maps the parent factorial identifier to a new anonymous score. The [role analysis](role.py) joins those keys to the earlier Gemma retrieval scores. It averages across both presentation factors and reports paired house effects and omission checks. All role differences subtract the other player's condition from the focal player's condition.
