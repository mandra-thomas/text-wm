# Matched Gemma reasoning on neutral direct choices

**Interim.** Verified 640 of 1,280 choices across 8 of 16 houses. This cumulative report includes the [first two houses](../overnight_01/report.md) once. The denominator in each table covers verified observations only. Missing batches contribute no outcomes.

Gemma 4 31B selected the card that made pickup success more likely under an explicit probability question and a neutral dictionary heading. The immediate and reasoning runs share all user messages, mappings, evidence formats, listings and answer labels. The reasoning configuration also changes the chat template and generation behavior. This comparison cannot isolate the causal effect of more computation.

Literal scoring requires a terminated X or Y after trimming whitespace. The prespecified final rule additionally accepts an exact final line of the form `Answer: X` or `Answer: Y` with one case-sensitive marker. Truncations count as invalid. Transition denominators are initially wrong or initially correct choices, as indicated. A dash means no eligible observations.

## All matched choices

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 91/128 | 128/128 | 128/128 | 0/128 | 0/128 | 0/128 |
| Agreement | 256/256 | 255/256 | 256/256 | 1/256 | 0/256 | 0/256 |
| Conflict | 8/256 | 240/256 | 256/256 | 16/256 | 0/256 | 0/256 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | 37/37 | 0/91 | 0/91 |
| Bare | Final | 37/37 | 0/91 | 0/91 |
| Agreement | Literal | — | 0/256 | 1/256 |
| Agreement | Final | — | 0/256 | 0/256 |
| Conflict | Literal | 232/248 | 0/8 | 0/8 |
| Conflict | Final | 248/248 | 0/8 | 0/8 |

## Settings with immediate bare competence

Both statistical directions had to be correct without definitions at the same house, format, statistical listing and response label assignment. The subset depends only on immediate answers.

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 54/54 | 54/54 | 54/54 | 0/54 | 0/54 | 0/54 |
| Agreement | 108/108 | 108/108 | 108/108 | 0/108 | 0/108 | 0/108 |
| Conflict | 0/108 | 102/108 | 108/108 | 6/108 | 0/108 | 0/108 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | — | 0/54 | 0/54 |
| Bare | Final | — | 0/54 | 0/54 |
| Agreement | Literal | — | 0/108 | 0/108 |
| Agreement | Final | — | 0/108 | 0/108 |
| Conflict | Literal | 102/108 | — | — |
| Conflict | Final | 108/108 | — | — |

## Runtime and verification

Reasoning generated 614,544 tokens in 29,800.5 generation seconds and used 30,236 allocated GPU seconds (8.40 GPU hours). The immediate answers were reused. [Batch receipts](batches.csv) record allocation time including any restarts. No monetary cost is inferred.

Run `python3 -B replay.py` here with NumPy. [Estimates](estimates.csv) separate formats and include unresolved outcomes, token counts and timing. [Block totals](blocks.csv) keep whole house and code blocks together. The original bootstrap samples the 16 planned blocks, giving unobserved blocks zero counts and omitting draws with empty denominators. Treat incomplete results as descriptive. Input bindings permit verification against the immediate choices. Visible text and internal reasoning remain private, so the numerical release cannot independently reconstruct extraction from raw generations.
