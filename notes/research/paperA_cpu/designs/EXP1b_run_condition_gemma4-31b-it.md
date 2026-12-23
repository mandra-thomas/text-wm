# EXP1b run-condition record for Gemma-4-31B-it (2026-12-23, deviation D-G1)

`EXP1b_run_condition_gemma4-31b-it.json` in this folder is the output of `python -m wf.research.lsqb.trigger` (rule W,
design section 3.2), byte for byte, applied to the `metrics.json` of EXP1's pre-declared Gemma-4-31B-it addendum
(SHA-256 `447371590665d81f36cdb20a0a443338246050d8e1a94b00fc702b6c530bb91a`; the identical frozen EXP1 analysis, run on
Gemma alone). Rerunning the trigger on that file reproduces it exactly. Record SHA-256:
`20c3901626edb9646b524d50314c93381cdb619cd5c573b86d05cb3d99b66ec8`.

| Model | EXP1 status in the addendum metrics | EXP1 yes/no status (announced random, settled success) | Rule-W decision |
|---|---|---|---|
| Gemma-4-31B-it | complete (categories A, A) | shifts, shifts | run |
| Qwen3-8B | no entry | none | run (EXP1 yes/no status absent): not used |
| Qwen3.5-9B | no entry | none | run (EXP1 yes/no status absent): not used |

**Only the Gemma entry is used.** The addendum metrics contain Gemma alone, so the trigger, applied mechanically, writes
"status absent" for the two Qwen models. Their decisions are those of `EXP1b_run_condition.json` (from EXP1's main
metrics), under which they were scored and analysed (D-A1); that record and their files are unchanged. Under this
record only Gemma-4-31B-it is scored, in a separate run root, selected by `EXP1B_ONLY_MODELS=gemma4-31b-it` and
`EXP1B_RECORD_REL` set to this record's path (`pace/EXP1b_submit.sh`, deviation D-G1).

Jobs run from the commit tagged `research-EXP1b-state-posterior-deviation-2026-12-23-DG1`.
