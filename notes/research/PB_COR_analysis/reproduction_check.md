# PB-COR: local reproduction of the frozen analysis

The frozen analysis (`scripts/research/PB_COR_analysis.py`, the command of `pace/research/PB_COR_main.sbatch`) was rerun on
2026-12-22 in a clean detached checkout of commit cd826002e51691308aff2492102ea503f4f7348f (tag
`research-PB-COR-frozen-2026-12-22`; `git status --porcelain` empty), on a copy of the archived run folder (`main/`), the
archived reference folder (`design2/`) and the archived calibration file, with the frozen calibration run list:

    python scripts/research/PB_COR_analysis.py --root main --refs design2 --calib-file calibration_summary/calibration.json \
        --calib-plan pace/research/PB_COR_runlist_calib.json --out repro

Local environment: macOS, the repository's `.venv` Python (not the cluster environment). Exit code 0, about 11 s.
`reproduction_compare.py` walks both metrics.json files leaf by leaf (relative tolerance 1e-9 for numbers). Its output:

```
numeric leaves 19442 max rel diff [0.3333333333333333, '/arms/LR9 ML/sel_contrast[0]']
diffs beyond 1e-9 or non-numeric: 7
('/arms/LR9 ML/sel_contrast[0]', 8.540177112501205e-18, 1.2810265668751807e-17)
('/arms/LR9 ML/sel_contrast[1]', -3.1413950674000396e-17, -2.794877431620821e-17)
('/arms/LR9 ML/sel_contrast[2]', 4.8494304899002805e-17, 5.356930565371183e-17)
('/calibration_file/path', '/storage/ice1/2/1/gmat3/research/PB_COR/calib2/calibration_summary/calibration.json', '<local copy>/calibration_summary/calibration.json')
('/secondary/per_kind_shrink_contrast/LR9 ML[0]', 8.540177112501205e-18, 1.2810265668751807e-17)
('/secondary/per_kind_shrink_contrast/LR9 ML[1]', -3.1413950674000396e-17, -2.794877431620821e-17)
('/secondary/per_kind_shrink_contrast/LR9 ML[2]', 4.8494304899002805e-17, 5.356930565371183e-17)
```

Reading: of 19,442 numeric leaves, the only differences are the three entries of ML's selectivity contrast against itself
(`arms["LR9 ML"].sel_contrast` and its copy `secondary.per_kind_shrink_contrast["LR9 ML"]`), which are zero by construction
and differ only in floating-point residue (below 1e-16 in absolute value), and the recorded path of the calibration file
(cluster path in the job, local copy here; its SHA-256 `calibration_file.sha256` is identical). Every reading, gate, p-value
and interval matches. report.md differs only in the printed residue of that same zero contrast.
