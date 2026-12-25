# Competence gates and measurement validity in text world models

A language model can rank actions well, accept almost every failed action at a fixed cutoff, and produce replies that a classifier cannot reliably interpret. These measurements answer different questions. This retrospective CPU audit traces how the original prerequisites limit conclusions about state tracking, evidence use, and verifier utility.

| Question | Result |
|---|---|
| Can a cutoff hide good ranking? | Llama-3.1-8B ranked opening candidates at 0.995 AUROC but accepted all 786 failures at zero. A cutoff fitted on other games admitted 39 failures and 535 of 536 working actions. Action type alone perfectly separated the labels in this panel. |
| Which question-free ALFWorld results survive replay? | All four historical decisions reproduced. Qwen3.5-9B showed a change, Gemma 4 31B met the equivalence margins, Qwen3-8B failed a numerical check and Mistral failed reply-validity checks. |
| Does a correctly directed response reflect the strength of evidence? | Three Qwen checkpoints showed positive average sensitivity but zero correct endpoint reversals in 64 families on the polarity-averaged poster test. Gemma reversed 59 of 64 outcome orderings and failed a separate coherence control. |
| How does post-training qualification affect forecast accuracy? | Requiring competence in both arms retained 14 of 37 conditions. The finite-data forecast's mean absolute error fell from 0.071 to 0.028. The box-confusion forecast's error fell from 0.062 to 0.030. |

The [full analysis](REPORT.md) reports study-specific limits and both favorable and adverse findings. The [gate ledger](GATE_LEDGER.tsv) and [coverage table](COVERAGE.tsv) distinguish reproduced decisions, aggregate checks, and missing evaluation data. The [reproduction guide](REPRODUCE.md) identifies which steps require archived scores.
