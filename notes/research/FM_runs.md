# FM run record

Design: [FM_design.md](FM_design.md). Freeze tag `research-FM-design-frozen-2026-12-11`, commit 3a2034d. ICE checkout:
`/storage/ice1/2/1/gmat3/research/FM/code`, at the tag; it is not moved during the chain. Items: SHA-256 e669c112...

## Before the freeze (CPU, no score)

| Job | What | Result |
|---|---|---|
| 7688528 | tokenizer dry run | clean, every model and cell |
| 7689275 | precision simulation | `FM_power_sim.json` |
| 7689276, 7689547 | test suite | 44 pass each time |
| 7689598 | sbatch, squeue and sacct from a CPU node | all work |

## The chain (submitted 2026-12-11 06:47 EST)

Submitted with `bash /storage/ice1/2/1/gmat3/research/FM/code/pace/fm_submit.sh`. Ledger: 2.47 GPU-h reserved
(smoke 15, main 93, expand 40 minutes).

| Job | Id | Depends on |
|---|---|---|
| FM-smoke-3a2034d (GPU, 15 min) | 7689628 | none |
| FM-gate-3a2034d (CPU, 7.5 h) | 7689629 | afterany 7689628 |
| FM-main-3a2034d (GPU, 93 min), FM-analyse1-3a2034d (CPU) | not submitted yet | the gate job submits them if the gate passes |
| FM-expand-3a2034d (GPU, 40 min), FM-analyse2-3a2034d (CPU) | not submitted yet | analyse1 submits them if the expansion rule passes |

Later ids appear in `chain/submit.log` on ICE. A stop leaves a note in `analysis/`: STOPPED_gate, STOPPED_incomplete,
SUBMIT_FAILED or ERROR.

## Final check of the job chain

`review_FM_chain_final_2026-12-11.md` arrived after the tag. Its blocking point, evidence that an ICE CPU node can submit
jobs, was already settled (job 7689598), and the edits it asked to have committed are in the tag. Its three minor points
are left as they are: each fails closed, or concerns only the wording of a stop note.
