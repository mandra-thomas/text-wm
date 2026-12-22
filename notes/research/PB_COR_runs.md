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

**22 Dec, main 7875131 failed (scratch quota).** At 2:33 (03:06 EST) the runner stopped with rc=1: a torch save in a unit's `.tmp` folder failed ("unexpected pos") because scratch reached its 300 GB quota, and the carry copy of prepared data failed on the same quota, so `main_prep_carry/` was never written (only a partial `main_prep_carry.new`, 20 KB, which the job script removes before any new carry). At that point 645 of 676 condition units had `DONE`; the 31 unfinished units are all in the spare seeds 3025 and 3026 (both worlds). (Corrected 22 Dec from "646" and "30": the archived unit records carry job id 7875131 on 645 units and 7879260 on 31, and the resubmission log lists "41 to run", 10 preparation and 31 condition units.) Space was freed by deleting verified copies of older study folders (none of PB_COR).

| Job | What | Commit | State |
|---|---|---|---|
| 7879260 | main resubmission, same file, same exec checkout (HEAD cd82600, clean), submitted 22 Dec about 04:50 EST | cd82600 | submitted |

By the resubmission rule (design, section 10), the prepared data of (world, seed) 3025 and 3026 are refitted on the new node because no carry was kept; if the refit's hashes differ from those read by their finished units, the analysis drops those (world, seed)s as `prep_not_assessable`. Those are the two spare seeds, so 24 complete seeds remain in that case.

**22 Dec, deviation of the code from the design text (group error weighting; found by the results review).** Design section 9 defines a model's group-mean effect error as "the mean over groups of the absolute difference"; the frozen `group_error` (`wf/research/pbcor/measure.py`, cd82600) weights each group by its share of grouped probes. The planted calibration used the same code. The code is not changed. Recomputed post hoc with the unweighted mean, every selectivity contrast keeps its sign and significance and every per-condition reading in both worlds is unchanged (`notes/research/PB_COR_analysis/exploratory/exploratory.json`, key `posthoc_review_2026-12-22.unweighted_group_error`).
