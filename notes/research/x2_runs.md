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
