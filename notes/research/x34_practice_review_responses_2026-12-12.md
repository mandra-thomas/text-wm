# Responses to the review of the practice scoring (2026-12-12)

The review is saved verbatim in `review_x34_practice_2026-12-12.md`.

| Finding | Response |
|---|---|
| B1: the old X3 file contains the practice items | Fixed. The evaluation files compared are recorded with their SHA-256 in the build report and the run record. The old file is renamed on ICE and marked superseded (X34-D4). The tokenization check no longer uses it |
| S1: the set-aside rule confuses no evidence with evidence of none | Fixed: a candidate is set aside only if every model's upper bound is below 0.70; otherwise "not determined (practice set too small)", referred to the owner. Power is stated (design §5) |
| S2: practice competence previews the gates | Fixed. The "may not" list is extended to models, prompts, examples, readouts, thresholds and construction parameters. The practice readings are sealed in a separate file, opened only after the owner's construction choice is recorded. The construct-validity review was completed before any score. The 0.70 reference is gone from the readout |
| S3: predictions on point estimates; confounded comparisons | Fixed. Difference intervals are computed (X3 jointly over users, X4 independently), predictions are scored on them, and the confounds are listed. The crossed part adds a within-history statistic free of history cues |
| S4: the X4 seed partition is only a convention | Fixed: `check_seed_range` refuses practice seeds outside the practice tag and the reverse; tested. A crossed evaluation seed range is reserved, and the binding rule for M10 is logged (X34-D4) |
| S5: run the tokenization check first | Fixed: the GPU job depends on the tokenization check passing (`afterok`) |
| S6: the identity smoke never ran | Fixed in the run record and the design |
| Minor 1: guard checks metadata only | Fixed: the X3 user must appear in the history; the X4 game id must equal level and seed; tested |
| Minor 2: any model allowed | Fixed: the panel is fixed in the job script |
| Minor 3: stale docstrings | Fixed |
| Minor 4: practice X3 file names | Fixed: suffixed by population |
| Minor 5: stale build log | Noted. The authoritative build is the one recorded in `x34_practice_build_report.json` |
| Minor 6: bootstrap coverage; X3 families | Stated as approximate. Practice cannot speak to the per-family gate |
| Minor 7: tokenization check pins nothing | The practice file's SHA is pinned for the GPU job and the readout. The tokenization check names its files in the run record |
| Minor 8: queue priority | 1200 was assigned in the brief; unchanged |
| Minor 9: "no rules-stated prompt" | Clarified in design §7 |
