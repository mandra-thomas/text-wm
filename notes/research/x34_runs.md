# X34 run record

Branch `research/X34-design`. Nothing here scores an X3 or X4 item (`x34_deviations.md`, X34-D1).

## Item files

Built on the laptop, CPU only, with Python 3.14.3, MiniGrid 3.3.0, Gymnasium 1.4.0 and NumPy 2.5.5; copied to
`/storage/ice1/2/1/gmat3/research/X34/items/` and the hashes checked there.

| File | Contents | SHA-256 |
|---|---|---|
| `items_x3.jsonl` (superseded: contains the practice partition; renamed on ICE, never to be scored; X34-D4) | X3: 439 pairs | `eddcb1567fb24734dd9bc56fcb3d85c9f513a97a404633cbbdcace0f9d5fd950` |
| `items_x3_eval_v3.jsonl` | X3 evaluation set without the practice users: 395 pairs, 269 users | `e3d6b5c2c5b845f72616adf59ec80da7ea2a70ff046a1938ba17e97918cd846b` |
| `items_x3_symmetric_eval_v3.jsonl` | X3 symmetric candidate, evaluation: 154 pairs | `30960d5ab0ced122060c27d222577d19d2ecb1b9dbf8e8f70ad9627b0352fad5` |
| `practice_items.jsonl` | practice and identity items (676) | `78974324a0077a1666953cc03e4d944430c91f420758f0482bfd47278ba143e3` |
| `items_x4_test.jsonl` | X4: 300 pairs | `202fd07f4dec9591d99f9ad584c85efdff9ac2664edf4327b8ff935635a1fe92` |
| `smoke_items.jsonl` (removed from ICE; its 80 items are the identity part of the practice file) | identity smoke: 80 of X2's items | `872d499f4d276b4b266810ab710c834ad55312d968b9f8d3634c3ee8f3dd638c` |
| `fewshot_x3.json`, `fewshot_x4.json` | the examples, in `wf/research/x34/` | `9c2a06dcdd2e869bb72b7f6782001c49777d74badb1bbf8efd21347fe15dafa1`, `f30c3d815b81c2e5b0a23215430471fd8749e163be9787e7f15b27a1b53dee52` |

X3 and X4 items may change again once flag F1 of `x34_milestones.md` is decided.

## Freeze

The identity smoke is frozen at the annotated tag `research-X34-smoke-frozen-2026-12-11`. The tag freezes the smoke
only, not the X3/X4 design. Job ids are added below, in commits after the tag.

## Jobs (submitted 2026-12-11, from the ICE checkout at the tag, commit 7497106)

Checkout: `/storage/ice1/2/1/gmat3/research/X34/code`. It must stay at the tag until the readout has run.

| Job | Name | What it does | Limit | Depends on |
|---|---|---|---|---|
| 7688524 | X34-smoke | identity smoke, one L40S, four models in turn | 20 minutes | none; CANCELLED before it started (coordinator, to free job slots); never ran |
| 7688525 | X34-tok | tokenization check, CPU, loads no model | 2 hours | none; COMPLETED in 23 minutes: pass for all four models (longest prompts: Qwen 6,920, Llama 5,663, Mistral 7,529 and OLMo 3,609 tokens) |
| 7688526 | X34-readout | reads the smoke and writes the gate, CPU | 15 minutes | 7688524; CANCELLED with it |

```text
sbatch -A coc -q coc-ice -p ice-gpu --nice=1200 pace/x34_smoke_gpu.sbatch
X34_MODE=tokcheck sbatch --export=ALL -A coc -q coc-ice -p ice-cpu --nice=1200 --job-name=X34-tok pace/x34_cpu.sbatch
X34_MODE=readout sbatch --export=ALL -A coc -q coc-ice -p ice-cpu --nice=1200 --job-name=X34-readout --time=0:15:00 --dependency=afterany:7688524 pace/x34_cpu.sbatch
```

Reserved in the ledger: 0.34 GPU-hours, released when the smoke was cancelled. Outputs, under `/storage/ice1/2/1/gmat3/research/X34/`: `gates/smoke/gate.json` and
`readout.md`; `gates/tokcheck.json`; scores in `smoke/<model>/`.

## Practice scoring (X34-D3; design `x34_practice_design_2026-12-12.md`)

Frozen at the annotated tag `research-X34-practice-frozen-2026-12-12`. The ICE checkout stays at that tag until the
readout has run. Planned commands, run from `/storage/ice1/2/1/gmat3/research/X34/code` after `mkdir -p logs`, with
the GPU time (0.92 GPU-h) reserved in the ledger first:

```text
T=$(X34_MODE=tokcheck X34_TOK_FILES=practice_items.jsonl X34_TOK_OUT=tokcheck_practice.json sbatch --parsable --export=ALL -A coc -q coc-ice -p ice-cpu --nice=1200 --job-name=X34-tokP --time=1:00:00 --deadline=2026-12-16T12:00:00 pace/x34_cpu.sbatch)
G=$(sbatch --parsable -A coc -q coc-ice -p ice-gpu --nice=1200 --dependency=afterok:$T --deadline=2026-12-16T12:00:00 pace/x34_smoke_gpu.sbatch)
O=$(X34_MODE=readout sbatch --parsable --export=ALL -A coc -q coc-ice -p ice-cpu --nice=1200 --job-name=X34-readout --time=0:20:00 --dependency=afterany:$G --deadline=2026-12-16T18:00:00 pace/x34_cpu.sbatch)
```

If the tokenization check fails, the GPU job and the readout stay pending and must be cancelled by hand, and the
reservation released.


**Submitted 2026-12-12** from the checkout at the tag (commit 6f02040), after reserving 0.92 GPU-h in the ledger:

| Job | Name | What it does | Limit | Depends on |
|---|---|---|---|---|
| 7704033 | X34-tokP | tokenization check of the practice file, CPU | 1 hour | none |
| 7704034 | X34-practice | practice and identity scoring, one L40S, four models | 55 minutes | 7704033 passing (`afterok`) |
| 7704035 | X34-readout | readout and gate, CPU; the practice readings go to the sealed file | 20 minutes | 7704034 ending, whatever its outcome (`afterany`) |

Outputs, under `/storage/ice1/2/1/gmat3/research/X34/`:
- `gates/tokcheck_practice.json`;
- `gates/practice/gate.json`, `readout.md` and `SHA256SUMS`;
- `gates/practice/sealed/practice_readings.json`: not to be opened before the owner's construction choice is recorded;
- scores in `smoke/<model>/`.

## Owner's construction decision (recorded 2026-12-14)

The owner decided, through the coordinator on 2026-12-14: **both constructions are run.** In X4, the designed
construction and the cue-balanced (crossed) construction; in X3, the designed construction and the symmetric one.
Each is read with v1's frozen analysis (`wf/research/x34/analysis.py`); the frozen definitions and tests are not
changed. With this decision recorded, the condition that kept the practice competence readings sealed
(`x34_practice_design_2026-12-12.md` §6) is met; they have not been opened in recording it.

The evaluation scoring is run by X34 v2's pipeline (branch `research/X34-v2-design`, `pace/x34v2_*`,
`X34v2_design.md` §9) into `/storage/ice1/2/1/gmat3/research/X34v2`, not into this folder:
- X4 designed: a new build with v1's builder unchanged at v1's full size (300 pairs per level, tag `test600`). The
  existing `items_x4_test.jsonl` (minimal size, 300 pairs) stays as built and is not scored.
- X4 crossed: a first evaluation build from v1's reserved seeds (1,500,000 onward), 300 sets per level, by
  `wf.research.x34v2.t1_crossed` calling v1's functions unchanged. It does not match X2's history-length bands (the
  constructions review's should-fix point, still open).
- X3: `items_x3_eval_v3.jsonl` and `items_x3_symmetric_eval_v3.jsonl` from this folder, read only, SHA-256 as above.
- Every item set under all three lines and both readouts, as X1's analysis requires. The ALFWorld and TextWorld
  rules-arm entries are not scored by that pipeline, so v1's cross-environment outcome is not computed there; a partial
  outcome over the BabyAI and τ entries is reported and labelled as such.
