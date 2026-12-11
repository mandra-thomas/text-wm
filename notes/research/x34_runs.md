# X34 run record

Branch `research/X34-design`. Nothing here scores an X3 or X4 item (`x34_deviations.md`, X34-D1).

## Item files

Built on the laptop, CPU only, with Python 3.14.3, MiniGrid 3.3.0, Gymnasium 1.4.0 and NumPy 2.5.5; copied to
`/storage/ice1/2/1/gmat3/research/X34/items/` and the hashes checked there.

| File | Contents | SHA-256 |
|---|---|---|
| `items_x3.jsonl` | X3: 439 pairs and their descriptive twins | `eddcb1567fb24734dd9bc56fcb3d85c9f513a97a404633cbbdcace0f9d5fd950` |
| `items_x4_test.jsonl` | X4: 300 pairs | `202fd07f4dec9591d99f9ad584c85efdff9ac2664edf4327b8ff935635a1fe92` |
| `smoke_items.jsonl` | identity smoke: 80 of X2's items | `872d499f4d276b4b266810ab710c834ad55312d968b9f8d3634c3ee8f3dd638c` |
| `fewshot_x3.json`, `fewshot_x4.json` | the examples, in `wf/research/x34/` | `9c2a06dcdd2e869bb72b7f6782001c49777d74badb1bbf8efd21347fe15dafa1`, `f30c3d815b81c2e5b0a23215430471fd8749e163be9787e7f15b27a1b53dee52` |

X3 and X4 items may change again once flag F1 of `x34_milestones.md` is decided.

## Freeze

The identity smoke is frozen at the annotated tag `research-X34-smoke-frozen-2026-12-11`. The tag freezes the smoke
only, not the X3/X4 design. Job ids are added below, in commits after the tag.

## Jobs (submitted 2026-12-11, from the ICE checkout at the tag, commit 7497106)

Checkout: `/storage/ice1/2/1/gmat3/research/X34/code`. It must stay at the tag until the readout has run.

| Job | Name | What it does | Limit | Depends on |
|---|---|---|---|---|
| 7688524 | X34-smoke | identity smoke, one L40S, four models in turn | 20 minutes | none |
| 7688525 | X34-tok | tokenization check, CPU, loads no model | 2 hours | none |
| 7688526 | X34-readout | reads the smoke and writes the gate, CPU | 15 minutes | 7688524 ending either way |

```text
sbatch -A coc -q coc-ice -p ice-gpu --nice=1200 pace/x34_smoke_gpu.sbatch
X34_MODE=tokcheck sbatch --export=ALL -A coc -q coc-ice -p ice-cpu --nice=1200 --job-name=X34-tok pace/x34_cpu.sbatch
X34_MODE=readout sbatch --export=ALL -A coc -q coc-ice -p ice-cpu --nice=1200 --job-name=X34-readout --time=0:15:00 --dependency=afterany:7688524 pace/x34_cpu.sbatch
```

Reserved in the ledger: 0.34 GPU-hours. Outputs, under `/storage/ice1/2/1/gmat3/research/X34/`: `gates/smoke/gate.json` and
`readout.md`; `gates/tokcheck.json`; scores in `smoke/<model>/`.
