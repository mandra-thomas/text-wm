# Matched Gemma reasoning on neutral direct choices

**Interim.** Verified 160 of 1,280 choices across 2 of 16 houses. This cumulative report includes the [first two houses](../overnight_01/report.md) once. The denominator in each table covers verified observations only. Missing batches contribute no outcomes.

Gemma 4 31B selected the card that made pickup success more likely under an explicit probability question and a neutral dictionary heading. The immediate and reasoning runs share all user messages, mappings, evidence formats, listings and answer labels. The reasoning configuration also changes the chat template and generation behavior. This comparison cannot isolate the causal effect of more computation.

Literal scoring requires a terminated X or Y after trimming whitespace. The prespecified final rule additionally accepts an exact final line of the form `Answer: X` or `Answer: Y` with one case-sensitive marker. Truncations count as invalid. Transition denominators are initially wrong or initially correct choices, as indicated. A dash means no eligible observations.

## All matched choices

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 24/32 | 32/32 | 32/32 | 0/32 | 0/32 | 0/32 |
| Agreement | 64/64 | 63/64 | 64/64 | 1/64 | 0/64 | 0/64 |
| Conflict | 1/64 | 61/64 | 64/64 | 3/64 | 0/64 | 0/64 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | 8/8 | 0/24 | 0/24 |
| Bare | Final | 8/8 | 0/24 | 0/24 |
| Agreement | Literal | — | 0/64 | 1/64 |
| Agreement | Final | — | 0/64 | 0/64 |
| Conflict | Literal | 60/63 | 0/1 | 0/1 |
| Conflict | Final | 63/63 | 0/1 | 0/1 |

## Settings with immediate bare competence

Both statistical directions had to be correct without definitions at the same house, format, statistical listing and response label assignment. The subset depends only on immediate answers.

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 16/16 | 16/16 | 16/16 | 0/16 | 0/16 | 0/16 |
| Agreement | 32/32 | 32/32 | 32/32 | 0/32 | 0/32 | 0/32 |
| Conflict | 0/32 | 31/32 | 32/32 | 1/32 | 0/32 | 0/32 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | — | 0/16 | 0/16 |
| Bare | Final | — | 0/16 | 0/16 |
| Agreement | Literal | — | 0/32 | 0/32 |
| Agreement | Final | — | 0/32 | 0/32 |
| Conflict | Literal | 31/32 | — | — |
| Conflict | Final | 32/32 | — | — |

## Runtime and verification

Reasoning generated 150,184 tokens in 7,274.4 generation seconds and used 7,383 allocated GPU seconds (2.05 GPU hours). The immediate answers were reused. [Batch receipts](batches.csv) record allocation time including any restarts. No monetary cost is inferred.

Run `python3 -B replay.py` here with NumPy. [Estimates](estimates.csv) separate formats and include unresolved outcomes, token counts and timing. [Block totals](blocks.csv) keep whole house and code blocks together. The original bootstrap samples the 16 planned blocks, giving unobserved blocks zero counts and omitting draws with empty denominators. Treat incomplete results as descriptive. Input bindings permit verification against the immediate choices. Visible text and internal reasoning remain private, so the numerical release cannot independently reconstruct extraction from raw generations.
