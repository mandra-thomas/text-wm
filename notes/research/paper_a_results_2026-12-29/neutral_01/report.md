# Matched Gemma reasoning on neutral direct choices

**Interim.** Verified 480 of 1,280 choices across 6 of 16 houses. This cumulative report includes the [first two houses](../overnight_01/report.md) once. The denominator in each table covers verified observations only. Missing batches contribute no outcomes.

Gemma 4 31B selected the card that made pickup success more likely under an explicit probability question and a neutral dictionary heading. The immediate and reasoning runs share all user messages, mappings, evidence formats, listings and answer labels. The reasoning configuration also changes the chat template and generation behavior. This comparison cannot isolate the causal effect of more computation.

Literal scoring requires a terminated X or Y after trimming whitespace. The prespecified final rule additionally accepts an exact final line of the form `Answer: X` or `Answer: Y` with one case-sensitive marker. Truncations count as invalid. Transition denominators are initially wrong or initially correct choices, as indicated. A dash means no eligible observations.

## All matched choices

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 69/96 | 96/96 | 96/96 | 0/96 | 0/96 | 0/96 |
| Agreement | 192/192 | 191/192 | 192/192 | 1/192 | 0/192 | 0/192 |
| Conflict | 4/192 | 177/192 | 192/192 | 15/192 | 0/192 | 0/192 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | 27/27 | 0/69 | 0/69 |
| Bare | Final | 27/27 | 0/69 | 0/69 |
| Agreement | Literal | — | 0/192 | 1/192 |
| Agreement | Final | — | 0/192 | 0/192 |
| Conflict | Literal | 173/188 | 0/4 | 0/4 |
| Conflict | Final | 188/188 | 0/4 | 0/4 |

## Settings with immediate bare competence

Both statistical directions had to be correct without definitions at the same house, format, statistical listing and response label assignment. The subset depends only on immediate answers.

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 42/42 | 42/42 | 42/42 | 0/42 | 0/42 | 0/42 |
| Agreement | 84/84 | 84/84 | 84/84 | 0/84 | 0/84 | 0/84 |
| Conflict | 0/84 | 78/84 | 84/84 | 6/84 | 0/84 | 0/84 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | — | 0/42 | 0/42 |
| Bare | Final | — | 0/42 | 0/42 |
| Agreement | Literal | — | 0/84 | 0/84 |
| Agreement | Final | — | 0/84 | 0/84 |
| Conflict | Literal | 78/84 | — | — |
| Conflict | Final | 84/84 | — | — |

## Runtime and verification

Reasoning generated 462,159 tokens in 22,420.4 generation seconds and used 22,749 allocated GPU seconds (6.32 GPU hours). The immediate answers were reused. [Batch receipts](batches.csv) record allocation time including any restarts. No monetary cost is inferred.

Run `python3 -B replay.py` here with NumPy. [Estimates](estimates.csv) separate formats and include unresolved outcomes, token counts and timing. [Block totals](blocks.csv) keep whole house and code blocks together. The original bootstrap samples the 16 planned blocks, giving unobserved blocks zero counts and omitting draws with empty denominators. Treat incomplete results as descriptive. Input bindings permit verification against the immediate choices. Visible text and internal reasoning remain private, so the numerical release cannot independently reconstruct extraction from raw generations.
