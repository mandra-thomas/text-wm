# Does native reasoning change dictionary interference?

**Interim analysis on the first two of eight predetermined houses.** Each selected house keeps one of the four fixed presentations. The eight-house design assigns two houses per presentation. These first two use AA and BB. They yield repeated contrasts within two independent houses. The other six houses remain outstanding. No population interval is warranted.

For each house, goal, prediction question and mapping we require a positive statistical A-minus-B gap under favorable assignment and a negative gap under reversal. Each gap combines both codes and both complementary questions. For a switch, hold the rule fixed and compare mappings. We use the same immediate messages, house, presentation and prompt identities as the native comparison. All 768 selected prompts per checkpoint match the immediate panel before model-specific template changes. The user message is unchanged. Native generation enables the thinking template, with medium effort for Qwen. The template, computation and answer position change together.

## First completed Qwen3.8 batch

| Endpoint | Immediate | After reasoning |
|---|---|---|
| Favorable | 8 of 16 | 15 of 16 |
| Reversed | 8 of 16 | 16 of 16 |
| Both rules correct | 0 of 16 | 15 of 16 |
| Meaning agrees with evidence | 16 of 16 | 16 of 16 |
| Meaning conflicts with evidence | 0 of 16 | 15 of 16 |
| Directed switches | 16 of 16 | 1 of 16 |
| Reverse switches | 0 of 16 | 0 of 16 |

Fifteen of 16 initially incorrect rule rankings recovered. All 16 initially correct rankings stayed correct. Seventeen of 32 were unchanged. Fifteen switches became correct under both meanings and one persisted. There were no tied or invariant-wrong comparisons. No joint comparisons were initially correct, so a joint deterioration rate is undefined.

| Paired component in nats | Immediate | After reasoning | Change |
|---|---:|---:|---:|
| Evidence response | 0.098 | 17.835 | 17.737 |
| Absolute midpoint | 0.434 | 3.214 | 2.780 |
| Strict joint margin | −0.336 | 14.621 | 14.957 |
| Mapping preference | 0.434 | 3.202 | 2.769 |

The margin equals evidence response minus absolute midpoint. The first three rows use 16 mapping-specific comparisons. The last uses eight pairs of mappings. Changes use unrounded values. Qwen regained evidence-consistent rankings despite a larger raw preference. Relative to mean evidence response, preference fell from 3.200 to 0.090 for explore pickup, 6.385 to 0.283 for retrieve pickup, 3.154 to 0.099 for explore presence and 4.714 to 0.290 for retrieve presence. These are within-condition ratios of means on two houses. Raw changes cannot distinguish altered score scale from changes in how the model uses evidence.

**Answer coverage limits the result.** All 192 prompts, including random assignment, had a verified score boundary. The mean combined probability of Yes and No rose from 0.671 to 0.756. The first visible token was outside the two candidates 35 times. There were 34 literal Yes answers and 107 No answers. Another 51 ended in a different format, 50 with more than 100 visible characters. None truncated. The score never depends on whether the generated answer is literal.

Strict completed replies resolved 10 of 32 rule rankings, all correct, including five favorable, five reversed, eight agreement and two conflict. Only 2 of 16 joint comparisons and 1 of 16 exchange comparisons were evaluable. Both joints passed and the exchange was stable and correct. No constant four-answer ties occurred among the evaluable rankings. No goal-question cell had a complete set of literal replies across both mappings and rules. Correct completed-answer invariance is therefore poorly measured.

## Verification and interpretation

The native collector checked the exact thought delimiter and visible suffix, verified the consumed input sequence against the prompt and all previous tokens, and saved candidate log probabilities at the forward step predicting the first visible token. That prefix excludes the answer token. An independent log-sum calculation and greedy top-token check agreed. The records retain candidate probabilities and coverage flags. Original token streams and hidden reasoning are unavailable for offline regeneration of the prefix. The numerical replay checks the stored measurement.

For completed categorical answers we take the difference in Yes votes between positive and complementary questions and compare those differences across codes. Every required answer must be literal. Ties fail strict ranking. We report no log odds for completed answers. The fully crossed study has no matched short-generation or visible-explanation arm. The separate original-card pilot adds short generation. The 64-house comparative study adds explanations but changes the question and roster.

Run `python3 -B matched.py` in this directory. [Full metrics](matched.json) include separate goals, questions, missingness, individual margin values, before/after transitions and quartiles. The first two houses are batch U. “All” retains the eight-house planned denominator. Immediate marginal tables describe every planned row. Use change for paired comparisons on the exact same evaluable units. Each missing counter key represents zero. Treat pooled scale ratios only as common-scale descriptions.
