# Manuscript handoff: local semantic reread and the unfinished outcome file

Branch `research/paperA-local-gpu`. The manuscript was not edited. Study 7's frozen gates were not changed. No human annotator labeled the packet.

## What was measured

An independent four-way rule (success, failure, ambiguous, unclassifiable) was applied once to archived greedy generations. The stored Study 7 classifier was used only as a file check.

On the 548 composition failures, Qwen3.5-9B's stored success shares are 0.679 aligned and 0.367 swapped. The independent rule matches both shares exactly (difference 0.312, bootstrap interval 0.263 to 0.364, 91 games). Kappa against the stored labels is 1. PAR's original 200 failures give stored shares 0.590 and 0.270; the independent rule gives 0.595 and 0.270. Neutral is 0.110 in both.

The same model's teacher-forced log-odds disagrees in sign with the independent label on 150 of 1,096 composition rows (0.137). Every disagreement is a clean one-sentence success observation. For this checkpoint the gap between the string likelihood and the written prediction is not a classifier miss.

Llama-3.1-8B, Mistral-7B and OLMo-2-7B have practice generations and no evaluation file, because the generation gate failed. Of Llama's 228 stored `other` practice rows, 196 are paraphrase failures (`You don't`, `You can't`, `There is no`). The gate is recording the old classifier's refusal of those paraphrases. Mistral's and OLMo's stored `other` rows mix clean observations, state paraphrases and multi-event replies. The thinking-on file's stored `other` rows are mostly meta text (`we need`, `the user`), which the independent rule calls unclassifiable.

Gemma-4-31B's evaluation failures agree with the stored classifier (kappa 0.95). That does not repair the audit, which missed its certification count. Qwen3-8B's evaluation file exists and was labeled; Study 7 still does not read it.

## Outcome-format file

Confirmatory DepDAG outcome-format scores are still 942 of 1,031 states. The 89 missing states are 11 depth-4 history games, and every saved state has all four conditions. The primary contrast was not computed. Resume command and checkpoint are in `notes/research/local_sem/README.md`. This machine has no CUDA device, so the resume was not started. New rows may be appended only after a bridge sample meets the existing head tolerance (max 1.0 nat, median 0.3).

## Development policy screen

On the qualification half of Qwen3.5-9B's yes/no scores, a pre-stated rule selected separate feasibility and utility scoring over rank-one fallback. The blind 20% failure threshold is −0.25, so acceptance sets are rarely empty and abstention never fired. Under the selected rule the aware infeasible rate on the selection states is 0.125 against 0.077 blind; the interval includes 0. This is a fixed-trajectory screen on an already used partition, not a closed-loop result and not a deployed mitigation.

## Suggested claim

Qwen3.5-9B's written success shares of about 68% and 37% on the fresh ALFWorld failures, and about 59% and 27% on the earlier 200, are properties of the generated sentence. They are not an artifact of the prefix classifier. The same sentences disagree with the sign of the two-string score on about one row in seven. Models whose generation gate failed often did so because a paraphrase of failure was labeled `other`.

Do not claim human validation, a completed outcome-format contrast, or a demonstrated reduction in closed-loop cost.

## Reproduction

`python -m wf.research.local_sem cpu` with the paths in `notes/research/local_sem/README.md`. Numbers are in `notes/research/local_sem/cpu/semantic/metrics.json` and `notes/research/local_sem/cpu/prospective/metrics.json`.
