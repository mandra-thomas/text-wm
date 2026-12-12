# XA run record

- **Study.** XA: exploratory integrated analysis of archived scores. CPU only, 0 GPU-hours, no ledger reservation (no GPU job).
- **Branch.** `research/XA-integrated`, cut from `research/DK-dissociation` (1e8e78e). No frozen tag: everything here is exploratory, and no test is confirmatory.
- **Plan.** `XA_plan.md`, committed at 7eeb73a before any XA quantity was computed. It was revised after the independent review (section 6) at d667330.
- **Code on ICE.** `/storage/ice1/2/1/gmat3/research/XA/code`, cloned from a bundle of the branch and checked out at 2aca427 (clean).
- **Inputs, read-only.** `research/{B2,B7Bt,FAM,DR,B}` on ICE. B's 1B `B_metrics.json` is used only for the cross-check. It is not on ICE, so it was copied from the archive into `research/XA/inputs/` (SHA-256 `18237c7e…`, the same value in `MANIFEST_B_2026-12-10_1214.sha256`).
- **Job.** 7709258 (`XA-an`), `ice-cpu`, 2 CPUs, 16 GB, a 1-hour limit, `--deadline=2026-12-15T12:00:00`, `--nice=300`. It runs the planted tests first and then the analysis. It stops if the tests fail, if a score is missing, or if the cross-check against the source studies' stored per-run metrics fails.
- **Outputs.** `research/XA/out/analysis/` on ICE: `XA_metrics.json`, `XA_figdata.json`, `XA_report.md` and `SHA256SUMS`. The report and its checksums are copied to [XA_analysis/](XA_analysis/).
- **Scratch use on ICE.** 141 MB in all: the code checkout and its bundle, the 10 MB input copy, and the 55 MB metrics file. The job finished COMPLETED in 1 min 53 s (exit 0); nothing is queued.
