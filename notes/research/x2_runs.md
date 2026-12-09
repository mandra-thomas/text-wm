# X2 family: run record

Job ids on PACE ICE (account coc, QOS coc-ice), recorded by the coordinator. No X2-family job has started as of 2026-12-09 02:10 EST.

| Study | Smoke (GPU) | Gate (CPU) | Checkout | Nice |
|---|---|---|---|---|
| X2, harmonized TextWorld (tag `research-X2-design-frozen-2026-12-08`) | 7633754 (TextWorld, 10 items × 4 models), 7633755 | 7633756 | `research/X2/code` | 2000 |
| X2-D1, raw-transcript arm (tag `research-X2-D1-frozen-2026-12-08`) | 7635331 | 7635332 | `research/X2/code_tx` | 2000 |
| X2N, object names × goal desirability (tag `research-X2N-frozen-2026-12-08`) | 7636307 | 7636308 | `research/X2/code_x2n` | 2000 |

Related X1 jobs: chat smoke 7633732, transcript smoke 7633733, gate 7633734 (checkout `research/X/code_x1`, nice 1000).

## Dependency change (2026-12-09 02:05 EST, before any of these jobs ran; not a design change)

The X2 smokes 7633754 and 7633755 were submitted with `--dependency=afterok:7633732` (X1's chat smoke), a dependency recorded nowhere. With `afterok`, a non-zero exit of X1's chat smoke for any one model would leave the X2 smokes unable ever to start and their gate 7633756 waiting forever. The dependency was changed with `scontrol update` to `afterany:7633732`: the X2 smokes still wait until X1's chat smoke has finished (so the shared scorer fix X1-D7/X2-D2 is exercised there first), but no longer require it to succeed. The X2 smoke and its own gate check the scorer's output independently. Nothing else about these jobs changed; their stored environments were verified complete on 2026-12-09 (no comma-split `--export` values; see `research/post-course-2026-12`, `notes/research/status_2026-12-09.md`).

## Gates and full runs (2026-12-09)

| Study | Gate | Readout committed | Full run (GPU) | Analysis (CPU) | Submitted from | Nice |
|---|---|---|---|---|---|---|
| X1 | 7633734 pass (04:01 EST) | `x1_design.md` §7a, 73119a2; X1-D8 cost rule applied (at most 2.6 GPU-h, cap 5.6) | 7655682 (chat, 4 models), 7655683 (transcript, 5 checkpoints) | 7655684 | `research/X/code_x1` at tag `research-X1-design-frozen-2026-12-09` (73119a2) | 1000 |
| X2 | 7633756 pass (08:46 EST) | `x2_design.md` §10, 3b3bee3; projected about 1.45 GPU-h | 7658558 (TextWorld), 7658559 (ALFWorld), 4 models each | 7658560 | `research/X2/code` at 3b3bee3 (notes-only descendant of the tag) | 2000 |
| X2-D1 | 7635332 pass (08:45 EST) | `x2_d1_tx_design.md` §7, ce78f2c; projected about 0.47 GPU-h | 7658561 (4 models, both item sets) | 7658562 | `research/X2/code_tx` at ce78f2c (notes-only descendant of the tag) | 2000 |
| X2N | first gate 7636308 failed (NameError in the gate script; X2N-D1, approved by the owner); re-tagged `research-X2N-frozen-2026-12-09` (a19546e); rerun smoke 7662625, gate 7662626 pass (14:10 EST) | `x2n_name_design.md` §13, e7cabec; projected about 1.47 GPU-h, limit about 8.1 | 7663154 (Qwen), 7663155 (Llama), 7663156 (Mistral), 7663157 (OLMo), all naming conditions each | 7663158 | `research/X2/code_x2n` at e7cabec (notes-only descendant of the new tag) | 2000 |

Every full-run job was submitted as `VAR=... sbatch --export=ALL` and its stored environment checked with
`sacct --env-vars` (no `*_LIMIT`, models as listed).

The first X2N smoke's outputs (job 7636307, at e034b34) are kept unread on ICE in
`research/X2N/smoke_first_run_e034b34_UNREAD_superseded_by_X2N-D1/` and in the archive copy.
