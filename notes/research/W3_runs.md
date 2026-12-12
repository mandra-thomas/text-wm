# W3 run record

Design: [W3_oracle_info_design.md](W3_oracle_info_design.md). Frozen at the annotated tag
`research-W3-design-frozen-2026-12-11`, commit `33233bc8eb4e5271388ca68270f6b45224bb196d`. ICE checkout:
`/storage/ice1/2/1/gmat3/research/W3/code`, detached at that tag. On ICE, the items, X2's stored scores and the
rendered prompts match `wf/research/w3/frozen.json` (checked 2026-12-11 before submission).

**Do not move the ICE checkout.** Every job refuses to run unless the checkout is clean and exactly at the tag. This
file and later notes are committed on the branch only, not checked out on ICE.

## Submission, 2026-12-11

Command, on the ICE login node, in the checkout: `bash pace/w3_submit_chain.sh`. Account `coc`, quality of service
`coc-ice`, nice 300.

| Job | Id | Where, time limit | Starts when |
|---|---|---|---|
| Smoke, four models, six pairs | 7689000 | one L40S, 20 min | free |
| Gate, writes `gates/gate.json` | 7689001 | CPU, 20 min | the smoke ends, in any state |
| Main job A: Qwen3-8B, OLMo-2-1124-7B-Instruct | 7689002 | one L40S, 96 min | the gate passes (cancelled otherwise) |
| Main job B: Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 | 7689003 | one L40S, 48 min | the gate passes; exits without work unless the gate also releases the secondary models |
| Analysis, writes `analysis/` | 7689004 | CPU, 90 min | both main jobs end, in any state |

Ledger: 2.74 GPU-h reserved (worst case 164 minutes), cap 3. Expected use about 1.6 GPU-h. Scratch: 63 MB for the
checkout, under 100 MB of scores.

## If something stops

- **The gate fails:** main jobs A and B are cancelled by Slurm, and the analysis still runs and reports that no model
  is complete. Nothing is retried automatically; the reasons are in `gates/gate.json` under `problems`. Release 2.40
  GPU-h in the ledger.
- **A main job dies for an infrastructure reason:** it may be resubmitted once, from the same checkout, with
  `W3_MODE=main W3_JOB=a W3_MODELS=qwen3-8b:olmo2-7b-instruct sbatch -A coc -q coc-ice -p ice-gpu --nice=300
  --export=ALL -t 96 -J W3-main-a pace/w3_gpu.sbatch` (for B: `W3_JOB=b`,
  `W3_MODELS=llama3.1-8b:mistral-7b-v0.3`, `-t 48`). It skips finished scores. Reserve the time in the ledger
  first. Then rerun the analysis with `W3_MODE=analysis sbatch -A coc -q coc-ice -p ice-cpu --export=ALL -t 90
  pace/w3_cpu.sbatch`.

## Mutation test of the test suite

CPU job 7689014 (2026-12-11, at the frozen code) changed one line of the code at a time, 43 in all, and ran the tests.
41 changes made a test fail. The two that did not are not test gaps: one replaces the bootstrap's world index by a
relabelling that gives the same clusters in the test data, and the other removes the gate's deletion of an old
verdict, which the gate then overwrites anyway. The job uses no score and gates nothing.

## Outcome

All five jobs completed on 2026-12-11: smoke 7689000 (12:47, 3 min), gate 7689001 (pass, secondary models released),
main A 7689002 (49 min), main B 7689003 (28 min), analysis 7689004 (13:42). About 1.35 GPU-h used of 2.74 reserved.
Results: [W3_results.md](W3_results.md); automatic report [W3_report.md](W3_report.md); metrics [W3_metrics.json](W3_metrics.json).
