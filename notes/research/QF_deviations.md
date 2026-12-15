# QF: deviations

## D1 (2026-12-15, before any QF score existed): a rounding fault in SB-FMT's reproduction check

**State when it was found.** SB-FMT was frozen at tag `research-QF-fmt-frozen-2026-12-15` (152f752), and its job 7760775
was pending. The job was cancelled while pending. No model had been loaded, and no score of any QF study existed.

**What was wrong.** Before SB-FMT scores anything, it rescores 60 of PA-SB's neutral practice prompts and stops the model
if PA-SB's stored scores do not come back. The design asks for a median difference of at most 0.125 nats, one step of the
bfloat16 scores. Differences of exactly one step are stored with float rounding, for example as 0.12500012, and the code
compared them with 0.125. A median of exactly one step could therefore fail, although the rule allows it.

**How likely it was.** For OLMo-2 it was not a risk: on the 4,416 practice prompts that FU-SBM later rescored on an L40S,
the median difference from PA-SB's scores is 0.0625. For Llama-3.1-8B and Mistral-7B no such rescoring of these prompts
exists. natcons's small smoke against its main run (18 scores per model, other prompts) has a median of exactly one step.

**What changed.**

1. The median is compared with 0.125 plus 0.001. The allowance covers rounding only. The limit still means "at most one
   0.125 step": 0.12500012 passes, and the next half step (0.1875) fails, as a test checks. The limit on the 95th
   percentile stays at 0.5 nats.
2. A failed check runs again on a resubmission. Every earlier result stays in the file, with its commit, job and GPU.
   Before, a failed result stayed on disk and blocked the model.
3. The job runs on an H100 or H200 only, where PA-SB scored these three models. Stored scores do not show that an L40S
   passes for Llama and Mistral.

**What did not change.** Items, prompts, formats, the practice gate, the rule for choosing a format, SB-X and its
analysis, the Gemma study, and all predictions.
