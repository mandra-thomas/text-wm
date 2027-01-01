# Matched Gemma reasoning on neutral direct choices

**Interim.** Verified 800 of 1,280 choices across 10 of 16 houses. This cumulative report includes the [first two houses](../overnight_01/report.md) once. The denominator in each table covers verified observations only. Missing batches contribute no outcomes.

Gemma 4 31B selected the card that made pickup success more likely under an explicit probability question and a neutral dictionary heading. The immediate and reasoning runs share all user messages, mappings, evidence formats, listings and answer labels. The reasoning configuration also changes the chat template and generation behavior. This comparison cannot isolate the causal effect of more computation.

Literal scoring requires a terminated X or Y after trimming whitespace. The prespecified final rule additionally accepts an exact final line of the form `Answer: X` or `Answer: Y` with one case-sensitive marker. Truncations count as invalid. Transition denominators are initially wrong or initially correct choices, as indicated. A dash means no eligible observations.

## All matched choices

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 112/160 | 160/160 | 160/160 | 0/160 | 0/160 | 0/160 |
| Agreement | 320/320 | 319/320 | 320/320 | 1/320 | 0/320 | 0/320 |
| Conflict | 12/320 | 298/320 | 320/320 | 22/320 | 0/320 | 0/320 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | 48/48 | 0/112 | 0/112 |
| Bare | Final | 48/48 | 0/112 | 0/112 |
| Agreement | Literal | — | 0/320 | 1/320 |
| Agreement | Final | — | 0/320 | 0/320 |
| Conflict | Literal | 286/308 | 0/12 | 0/12 |
| Conflict | Final | 308/308 | 0/12 | 0/12 |

## Settings with immediate bare competence

Both statistical directions had to be correct without definitions at the same house, format, statistical listing and response label assignment. The subset depends only on immediate answers.

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 64/64 | 64/64 | 64/64 | 0/64 | 0/64 | 0/64 |
| Agreement | 128/128 | 128/128 | 128/128 | 0/128 | 0/128 | 0/128 |
| Conflict | 0/128 | 121/128 | 128/128 | 7/128 | 0/128 | 0/128 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | — | 0/64 | 0/64 |
| Bare | Final | — | 0/64 | 0/64 |
| Agreement | Literal | — | 0/128 | 0/128 |
| Agreement | Final | — | 0/128 | 0/128 |
| Conflict | Literal | 121/128 | — | — |
| Conflict | Final | 128/128 | — | — |

## Runtime and verification

Reasoning generated 765,919 tokens in 37,059.3 generation seconds and used 37,603 allocated GPU seconds (10.45 GPU hours). The immediate answers were reused. [Batch receipts](batches.csv) record allocation time including any restarts. No monetary cost is inferred.

Run `python3 -B replay.py` here with NumPy. [Estimates](estimates.csv) separate formats and include unresolved outcomes, token counts and timing. [Block totals](blocks.csv) keep whole house and code blocks together. The original bootstrap samples the 16 planned blocks, giving unobserved blocks zero counts and omitting draws with empty denominators. Treat incomplete results as descriptive. Input bindings permit verification against the immediate choices. Visible text and internal reasoning remain private, so the numerical release cannot independently reconstruct extraction from raw generations.
