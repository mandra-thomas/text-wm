# Study T: run record

Design: `T_stages_design.md`. Every job runs from the ICE checkout `/storage/ice1/2/1/gmat3/research/T/code` at the
freeze tag, with outputs under `/storage/ice1/2/1/gmat3/research/T/`. Append-only after the freeze. If the design is
ever re-tagged after a smoke, delete `research/T/smoke`,
`gates/submitted.txt` and `gates/analysis_job.txt` first (the scorer refuses to resume under another tag, and the two
marker files would stop the new chain).

## Before the freeze (CPU only; no model loaded, no score)

| Job | What | Outcome |
|---|---|---|
| 7688794 | item build | failed at assembly: a key clash (the world seed was overwritten by the provenance record's seed); fixed |
| 7688902 | item build | done, 331 of 331 pairs (two items per pair) |
| 7688961 | dry run | failed: the tokenizer-only download crashed after finishing, and the leakage check failed on a shared room text that is not leakage; both fixed |
| 7689125 | dry run | passed (`check rc=0`), every checkpoint's sequences and X2's chat tokenization gate, on the two-item pairs |
| 7689440 | item build | done, 331 of 331 pairs, three items per pair (the count-equal success added); SHA-256 `2d66e074…`, the scored file |
| 7689526 | tests | passed, 18 of 18, at 2dacd38 (before the fresh review's fixes) |
| 7689682 | tests | 18 of 19 passed at 1f14db3: the planted-effect test's checkpoints sat above the new 0.98 AUC ceiling, so its "higher" carried the ceiling note; the test now plants an AUC of about 0.94 |
| 7689693 | tests | **passed, 19 of 19, at ef2ec90, the tagged commit** |
| 7689683 | dry run | **passed (`check rc=0`)** at 1f14db3, which differs from the tag only in a test and this note: 1,986 TextWorld and 981 ALFWorld items for every checkpoint, 1,655 chat items for the six chat checkpoints, 981 A-format items; X2's chat tokenization gate passes for all six; no training game of A2 among the items |
| 7689294 | tests | failed: the test environment lacked the `requests` package (3 of 16 tests; the other 13 passed); added |

### Why the smoke-gate test failed, and what changed

`test_smoke_gate_per_unit` writes a made-up smoke and expects the gate to pass it. It failed once because the gate
refused the "small" job (OLMo-2-1B and A2's adapters). Three things were behind it.

1. **The test's assumed speed was wrong.** It gave every unit 3 seconds per item set, which is 0.33 s per ALFWorld item.
   That is 1.4 times the measured rate of a 7B model (0.236 s) and 4 times that of the 1B model (0.081 s, from C's logs).
   The first repair only halved the made-up number, which showed nothing. The test now uses **measured** rates and a
   cold 300 s load of the 28 GB base.
2. **The small job had little margin.** At the measured rates, with the overheads then assumed, it projected about 1.13
   h against a limit of 1.06 h (85% of 1.25 h). With the allowance of point 3 it would have been about 0.96 h, so the
   refusal came mostly from pessimistic assumptions, not from the job. It was given more time (1.5 h) as margin; the
   85% rule was not changed. (The jobs were later merged into two of 3 h each, to hold fewer job slots; the same rule and
   test apply.)
3. **The start-up allowance was lowered** from 120 s to 45 s per transcript unit. This one does loosen the check. The
   ground is the dry run: building and checking a checkpoint's transcript sequences, start-up included, took about 15 to
   30 s on CPU.

The test now also checks that the gate still bites: at 2.2 times the measured time (an A40's speed) it must refuse the
longer job, and at 20 times it must refuse everything.

## Chain (submitted 2026-12-11, from the ICE checkout at the tag)

Tag `research-T-design-frozen-2026-12-11`, commit ef2ec90. Ledger: 7.0 GPU-h reserved (the whole cap). Command:
`bash pace/T_submit.sh`, nice 300, L40S.

| Job | Name | Wall time | Starts |
|---|---|---|---|
| 7689842 | T-smoke | 1 h | when a GPU is free |
| 7689843 | T-main-A | 3 h | after 7689842 ends, in any state |
| 7689844 | T-main-B | 3 h | after 7689842 ends, in any state |
| (not yet) | T-analysis | 8 h CPU | submitted by the first main job to start; after both mains |

Where to look, under `/storage/ice1/2/1/gmat3/research/T/`: `gates/smoke_gate.json` (the smoke's readout),
`gates/smoke_gate_<job>.json` (what each main job decided), `logs/gate_refusals.log`, `logs/unit_failures.log`,
`logs/retries.log`, `logs/analysis_submit.log`. The file `logs/ANALYSIS_NOT_SUBMITTED` exists until the analysis is
submitted; if it is still there when both mains have ended, run
`T_MODE=analyse sbatch --export=ALL --job-name=T-analysis -t 8:00:00 pace/T_cpu.sbatch` from the checkout.
Results: `analysis/T_report.md`, `analysis/T_metrics.json`, `analysis/SHA256SUMS`.

The fixes answering the fresh review's findings were not re-reviewed; they are covered by the tests above.

## Review of the late fixes (2026-12-11, before any score)

A fourth, fresh reviewer read everything changed after 1ade1d87 (`review_T_late_fixes_2026-12-11.md`): no real bug; the
chain was left queued. To hold to when reading the report: E1's neutral-gap and Brier co-scales also carry the pairs'
limit, though the report does not mark them; and a determined E3 "at the ceiling" should be read cautiously.
