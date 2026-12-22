# PB-COR runs

Frozen tag `research-PB-COR-frozen-2026-12-22` (annotated, tag object 7099484), commit
`cd826002e51691308aff2492102ea503f4f7348f`. Design note `notes/research/PB_COR_design.md`; reviews
`notes/research/review_PB_COR_2026-12-22.md` (with the confirming review) and its response. No earlier freeze tag existed.

Execution checkout (https clone of the tag, clean, left writable; the jobs write only outside it):
`/storage/ice1/2/1/gmat3/research/PB_COR/exec/research-PB-COR-frozen-2026-12-22/`.

| Job | Slurm id | File | Limit | Dependency | Output |
|---|---|---|---|---|---|
| PB-COR-calib | 7875130 | `pace/research/PB_COR_calib.sbatch` (run list `PB_COR_runlist_calib.json`) | 1:00:00, no new unit in the last 15 min | none | `research/PB_COR/calib2/` (lead in `calibration_summary/calibration.json`) |
| PB-COR-main | 7875131 | `pace/research/PB_COR_main.sbatch` (run list `PB_COR_runlist_main.json`) | 9:00:00, no new unit in the last 15 min | `afterok:7875130` | `research/PB_COR/main/` (analysis in `main/analysis/`) |

Both submitted 2026-12-22 from the execution checkout with no `PBCOR_*` overrides, no `--deadline`, CPU only
(`-p ice-cpu`, 24 cores, 90 GB), `-A coc -q coc-ice`; logs in `research/PB_COR/logs/PB-COR-{calib,main}_<id>.out`. No GPU
ledger rows (CPU jobs). The main job reads the lead from the calibration file through `scripts/research/PB_COR_gate.py`
and refuses to start without a complete calibration of the same commit. Before submission `calib2/`, `main/` and
`main_prep_carry/` did not exist. A resubmission of the main job follows the rule of design note section 10 (kept
prepared data in `main_prep_carry/`, never refitted).
