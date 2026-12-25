# First live OpenAI measurement checks

Before admitting a main experiment, we tested the two OpenAI models intended for first-token scoring on 12 house questions each with reasoning disabled. The score compares the probabilities of the exact first-token answers Yes and No. A reported probability for just the emitted answer leaves the other candidate censored. The technical screen asks whether enough first-position responses are aligned to proceed to the practice test. A separate competence gate decides which scientific endpoints can be used.

| Model | Scheduled | Completed | Aligned first positions | Both candidate probabilities observed | Technical score screen |
|---|---:|---:|---:|---:|---|
| GPT-6 Luna | 12 | 11 | 11 | 5 | Passed |
| GPT-6.1 Terra | 12 | 12 | 12 | 2 | Passed |

The two models together supplied 7 exact answer-score pairs out of 24 scheduled questions. This small set establishes that exact scores can sometimes be read and that censoring is common on these prompts. The surviving exact pairs do not constitute an unbiased sample of all questions. One Luna generation hit its output limit. Some Terra responses included punctuation after the first token. A first-token probability can be usable in that case even when the frozen whole-answer behavioral parser rejects the response. Reasoning comparisons must pass their own behavioral checks.

The live publisher reconciles model identities, unique request counts, reported input and output tokens, charges calculated at the fixed tariff, and outstanding reservations before recording a snapshot. A first partial snapshot at `4c0a9de4` read the model counts and accounting groups at different instants. Terra was one request ahead in the model matrix. Commit `2a345b76` uses one accounting instant for both. The independent checker rejects such inconsistent snapshots. From the experiment directory run `python3 check_public.py matrix.json accounting.json` using files from one commit. The checker recomputes costs and the published pilot gate arithmetic. Invoice reconciliation and undisclosed changes to the served weights remain outside this test.

The database separately controls admission to main-panel spending. The provider must complete its practice wave, pass the technical checks for the endpoints to be used, and reproduce the pilot bookkeeping and score extraction from the public and private records. The paired downstream analysis also requires the approved cost of its possible continuations to fit inside that provider’s remaining allocation. The live matrix records the current status for each model and effort.

[Live matrix](MATRIX.md) · [Coded provider observations](observations.jsonl.gz) · [Reproducible accounting snapshot](accounting.json) · [Numerical checker](check_public.py)

## First house practice result

Luna with reasoning disabled passed the 12-question technical screen and then **failed the 96-question house scoring gate**. Ninety practice responses aligned to the first token, six truncated, and 27 of 96 exposed both candidate probabilities. The frozen gate requires all 96 to align as well as settled-state and evidence discrimination. This prevents scaling the Luna house log-odds experiment. Its behavior and cross-environment tests have separate eligibility criteria. The exploratory residual-mass analysis on the earlier 12 questions leaves the practice decision unchanged. [Recorded pilot snapshot](https://github.com/mandra-thomas/text-wm/blob/76642903/notes/research/frontier_api_2026-12-25/matrix.json)

[Full independent Luna practice reconstruction and cost](LUNA_SCORE_PILOT.md)
