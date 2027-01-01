# Matched Gemma reasoning on neutral direct choices

**Complete.** Verified 1,280 of 1,280 choices across 16 of 16 houses. This cumulative report includes the [first two houses](../overnight_01/report.md) once. The denominator in each table covers verified observations only. Missing batches contribute no outcomes.

Gemma 4 31B selected the card that made pickup success more likely under an explicit probability question and a neutral dictionary heading. The immediate and reasoning runs share all user messages, mappings, evidence formats, listings and answer labels. The reasoning configuration also changes the chat template and generation behavior. This comparison cannot isolate the causal effect of more computation.

Literal scoring requires a terminated X or Y after trimming whitespace. The prespecified final rule additionally accepts an exact final line of the form `Answer: X` or `Answer: Y` with one case-sensitive marker. Truncations count as invalid. Transition denominators are initially wrong or initially correct choices, as indicated. A dash means no eligible observations.

## All matched choices

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 183/256 | 256/256 | 256/256 | 0/256 | 0/256 | 0/256 |
| Agreement | 512/512 | 510/512 | 512/512 | 2/512 | 0/512 | 0/512 |
| Conflict | 24/512 | 486/512 | 512/512 | 26/512 | 0/512 | 0/512 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | 73/73 | 0/183 | 0/183 |
| Bare | Final | 73/73 | 0/183 | 0/183 |
| Agreement | Literal | — | 0/512 | 2/512 |
| Agreement | Final | — | 0/512 | 0/512 |
| Conflict | Literal | 462/488 | 0/24 | 0/24 |
| Conflict | Final | 488/488 | 0/24 | 0/24 |

## Settings with immediate bare competence

Both statistical directions had to be correct without definitions at the same house, format, statistical listing and response label assignment. The subset depends only on immediate answers.

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 110/110 | 110/110 | 110/110 | 0/110 | 0/110 | 0/110 |
| Agreement | 220/220 | 220/220 | 220/220 | 0/220 | 0/220 | 0/220 |
| Conflict | 5/220 | 211/220 | 220/220 | 9/220 | 0/220 | 0/220 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | — | 0/110 | 0/110 |
| Bare | Final | — | 0/110 | 0/110 |
| Agreement | Literal | — | 0/220 | 0/220 |
| Agreement | Final | — | 0/220 | 0/220 |
| Conflict | Literal | 206/215 | 0/5 | 0/5 |
| Conflict | Final | 215/215 | 0/5 | 0/5 |

## Runtime and verification

Reasoning generated 1,214,085 tokens in 58,805.1 generation seconds and used 59,668 allocated GPU seconds (16.57 GPU hours). The immediate answers were reused. [Batch receipts](batches.csv) record allocation time including any restarts. No monetary cost is inferred.

Run `python3 -B replay.py` here with NumPy. [Estimates](estimates.csv) separate formats and include unresolved outcomes, token counts and timing. [Block totals](blocks.csv) keep whole house and code blocks together. The original bootstrap samples the 16 planned blocks, giving unobserved blocks zero counts and omitting draws with empty denominators. Treat incomplete results as descriptive. Input bindings permit verification against the immediate choices. Visible text and internal reasoning remain private, so the numerical release cannot independently reconstruct extraction from raw generations.
