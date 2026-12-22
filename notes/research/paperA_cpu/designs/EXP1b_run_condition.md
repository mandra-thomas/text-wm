# EXP1b run-condition record (2026-12-22)

`EXP1b_run_condition.json` in this folder is the output of `python -m wf.research.lsqb.trigger` (rule W, design
section 3.2), byte for byte, applied to EXP1's frozen `metrics.json` (SHA-256
`741f18d364e16da36e4c2158e595535bac81ba94078c008aaacf8da0b8491964`, the file of EXP1's single analysis on its finished
models). Rerunning the trigger on that file reproduces it exactly.

| Model | EXP1 status | EXP1 yes/no status (announced random, settled success) | Rule-W decision |
|---|---|---|---|
| Qwen3-8B | complete | shifts, shifts | run |
| Qwen3.5-9B | complete | shifts, shifts | run |
| Gemma-4-31B-it | no entry (EXP1 analysis pending as a pre-declared addendum) | none | run (EXP1 yes/no status absent), held |

**Gemma-4-31B-it is held, not run now.** The record reads "run (EXP1 yes/no status absent)" for it because EXP1's
metrics file has no entry for it. Its EXP1 analysis has not been skipped: its EXP1 scoring is still to be completed and
analysed by the identical frozen analysis, reported as a pre-declared addendum. Its EXP1 status is therefore pending,
not absent in the sense of section 3.2 (a model EXP1 did not score or refused). Its EXP1b jobs, the smoke included,
wait for that addendum, after which rule W is applied to its EXP1 metrics. This is a scheduling decision; no rule,
gate, item or analysis changes. It is recorded in `notes/deviations.md` (EXP1b, D-R1).

**Consequence for the record.** The scorer binds every saved file and the gates file of a model to the SHA-256 of the
record it ran under, and the analysis requires that every gates file carry the SHA-256 of the record it is given. This
record is used for Qwen3-8B and Qwen3.5-9B. Gemma's later run needs a record made from its EXP1 addendum metrics, so
how its run and the single analysis are tied to two records must be fixed in a logged deviation before any Gemma EXP1b
job; the Qwen3-8B and Qwen3.5-9B files stay bound to this record.

Jobs run from the commit tagged `research-EXP1b-state-posterior-runcond-2026-12-22`, whose ancestors carry the design
freeze tag (e71ca24) and the parameters tag (b801a23).
