# Matched Gemma reasoning on neutral direct choices

**Interim.** Verified 1,120 of 1,280 choices across 14 of 16 houses. This cumulative report includes the [first two houses](../overnight_01/report.md) once. The denominator in each table covers verified observations only. Missing batches contribute no outcomes.

Gemma 4 31B selected the card that made pickup success more likely under an explicit probability question and a neutral dictionary heading. The immediate and reasoning runs share all user messages, mappings, evidence formats, listings and answer labels. The reasoning configuration also changes the chat template and generation behavior. This comparison cannot isolate the causal effect of more computation.

Literal scoring requires a terminated X or Y after trimming whitespace. The prespecified final rule additionally accepts an exact final line of the form `Answer: X` or `Answer: Y` with one case-sensitive marker. Truncations count as invalid. Transition denominators are initially wrong or initially correct choices, as indicated. A dash means no eligible observations.

## All matched choices

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 161/224 | 224/224 | 224/224 | 0/224 | 0/224 | 0/224 |
| Agreement | 448/448 | 446/448 | 448/448 | 2/448 | 0/448 | 0/448 |
| Conflict | 18/448 | 422/448 | 448/448 | 26/448 | 0/448 | 0/448 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | 63/63 | 0/161 | 0/161 |
| Bare | Final | 63/63 | 0/161 | 0/161 |
| Agreement | Literal | — | 0/448 | 2/448 |
| Agreement | Final | — | 0/448 | 0/448 |
| Conflict | Literal | 404/430 | 0/18 | 0/18 |
| Conflict | Final | 430/430 | 0/18 | 0/18 |

## Settings with immediate bare competence

Both statistical directions had to be correct without definitions at the same house, format, statistical listing and response label assignment. The subset depends only on immediate answers.

| Outcome | Immediate correct | Literal correct | Final rule correct | Literal invalid | Final rule invalid | Truncated |
|---|---:|---:|---:|---:|---:|---:|
| Bare | 98/98 | 98/98 | 98/98 | 0/98 | 0/98 | 0/98 |
| Agreement | 196/196 | 196/196 | 196/196 | 0/196 | 0/196 | 0/196 |
| Conflict | 3/196 | 187/196 | 196/196 | 9/196 | 0/196 | 0/196 |

| Outcome | Extraction | Wrong to correct | Correct to wrong | Correct to invalid |
|---|---|---:|---:|---:|
| Bare | Literal | — | 0/98 | 0/98 |
| Bare | Final | — | 0/98 | 0/98 |
| Agreement | Literal | — | 0/196 | 0/196 |
| Agreement | Final | — | 0/196 | 0/196 |
| Conflict | Literal | 184/193 | 0/3 | 0/3 |
| Conflict | Final | 193/193 | 0/3 | 0/3 |

## Runtime and verification

Reasoning generated 1,064,751 tokens in 51,522.8 generation seconds and used 52,278 allocated GPU seconds (14.52 GPU hours). The immediate answers were reused. [Batch receipts](batches.csv) record allocation time including any restarts. No monetary cost is inferred.

Run `python3 -B replay.py` here with NumPy. [Estimates](estimates.csv) separate formats and include unresolved outcomes, token counts and timing. [Block totals](blocks.csv) keep whole house and code blocks together. The original bootstrap samples the 16 planned blocks, giving unobserved blocks zero counts and omitting draws with empty denominators. Treat incomplete results as descriptive. Input bindings permit verification against the immediate choices. Visible text and internal reasoning remain private, so the numerical release cannot independently reconstruct extraction from raw generations.
