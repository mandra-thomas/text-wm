# W2s2 run record

Every job of W2s2 is recorded here, with its command, commit and purpose. In the design-time section, nothing is a gate of
record or a treatment run, and none of the jobs loads model weights or reads a score. The jobs of record are in the last
section.

## Design-time CPU jobs (2026-12-13; development tree `/storage/ice1/2/1/gmat3/research/W2s2/dev`)

| Job | What | Result |
|---|---|---|
| 7721650 | `scripts/research/W2s2_measure.py`, first codebook, `modify` run on coded text with the natural mention set | Token inflation 1.112. Coding did **not** commute with the construction, which led to `coding.build_coded` (design section 4.3) |
| 7721671 | the same, with `build_coded` | Commutes exactly at seeds 16 and 31; cue tables identical |
| (login node, seconds) | `scripts/research/W2s2_codebook.py --words <system word list>` | The codebook redrawn after review S1: 96 two-token codes with unique first tokens |
| 7721887 | `W2s2_measure.py`, final codebook | Training tokens 1.066, steps 170 to 181 (seed 16), scoring tokens 1.079, longest item 811. Saved as `W2s2_measure_2026-12-13.jsonl` |
| 7721880 | `pace/W2s2_check.sbatch` with `W2S2_DEV=1`, outputs under `dev/out` | 30 unit tests passed (W2s2, W2s, W2). Every data-gate check passed at all eleven seeds (16 to 24, 31, 32): commutation, decoding, clean occurrences, matched-pair invariants, cue broken (0.846 to 0.858 in both columns) and kept, coded cue tables identical, token totals identical between versions, longest sequence 1,817, items and evaluation lines clean. Run time 399 s |
| 7722043 | the same data gate after the implementation-review fixes (outputs under `dev/out2`) | 31 unit tests passed. All 114 checks passed at all eleven seeds, including the coordinator's mention check: what the construction sees as mentioned in the room line, every action and every observation, and the acted types, equal the natural ones under the decoding map for the unmodified, broken and sham versions (sum of the per-field type-set sizes 618,874 to 622,767 per seed). Run time 487 s |
| 7722165 | the same data gate after the confirming review's fixes (outputs under `dev/out3`) | 31 unit tests passed. All 115 checks passed at all eleven seeds, including the new vocabulary check: every word of every coded sample text, item and evaluation line, lower-cased, is a frame word or a code. Run time 493 s |

All CPU jobs used `-p ice-cpu --nice=2000`.

## Freeze and submission

Not frozen, not submitted. The coordinator does both after the owner approves an allocation. *(Written before the freeze; superseded by the next
section: frozen at tag `research-W2s2-design-frozen-2026-12-13`, commit 15bd472, and submitted on 2026-12-13.)*

## Jobs of record (2026-12-13, EST; appended after the analysis)

**Funding.** The minimal plan (six pairs, seeds 16 to 21) was funded at 13:34 from the owner's 6-GPU-h sprint pool by the
coordinator, under the owner's delegation, after DR3p's actuals left 2.68 GPU-h in the pool. The full plan (nine pairs,
3.42 GPU-h reserved) did not fit. Reservation: 2.42 GPU-h, study W2s2.

**Freeze.** Tag `research-W2s2-design-frozen-2026-12-13` at commit 15bd472. Every job below ran from a clean checkout of
that commit (`dirty=0` in every log header) with `W2S2_PLAN=minimal`, `-A coc -q coc-ice --nice=0
--deadline=2026-12-16T17:00:00`. Submissions are logged in the archive's `jobs.txt`.

| Job | What | Ran | Outcome |
|---|---|---|---|
| 7725688 | `W2s2-check` (ice-cpu): unit tests and the data gate of record | 13:35:48 to 13:44:38 | 31 unit tests passed; all 115 data checks passed (497.1 s); `gates/data_gate.json` pass |
| 7725880 | `W2s2-calib` (ice-gpu, one H200, `-t 0:25:00`): calibration runs at seeds 31 and 32, then the gates, then the smoke | 13:45:00 to 13:57:50 | competence gate **pass** (both runs pass C1, C2, C2′ and C3 with finite losses; only the neutral line scored); timing gate **pass** (slowdown 0.941 against 1.088 allowed); smoke gate **pass** |
| 7725881 | `W2s2-runs` (ice-gpu, one H200, `-t 2:00:00`, `afterany:7725880`): coded backbone scoring, then broken and sham at seeds 16 to 21 | 13:58:02 to 15:30:02 (1:32:00) | 12 of 12 runs complete; none missing, diverged or failed; no stop-rule stop; backbone scored (`status/runs_end.json`) |
| 7725882 | `W2s2-analysis` (ice-cpu, `afterany:7725881`) | 2 min 48 s elapsed; the script ran 15:33:13 to 15:33:27 | W2s metrics hash and plan verified; `analysis/W2s2_metrics.json`, `W2s2_report.md`, `SHA256SUMS` written |

No resubmission was needed or made; the one allowed resubmission is unused. No deviation was logged.

**Compute.** Calibration job 0.214 GPU-h (estimate 0.23); main job 1.533 GPU-h (estimate 1.75); total **1.747 GPU-h**
against 2.42 reserved (0.673 unused) and 2.0 expected. Calibration runs took 335.8 s and 271.6 s (estimate about 305 s);
main runs 444.1 to 449.6 s each (estimate 510 s); every run on an NVIDIA H200.

**Archive.** Outputs were copied to `text-wm-runs-archive/research_2026-12/W2s2/` (`analysis/`, `gates/`, `status/`,
`runs/`, `logs/`, `smoke/`, `data/check.json`, `jobs.txt`, `hp_1b.json` (the hash-checked copy of W2's learning-rate
file), `W2s2.bundle` (a git bundle of `research/W2s2` at 15bd472); `dev/` holds the pre-freeze development trees, which
are not results). `analysis/SHA256SUMS` verifies. The analysis files are also copied to `notes/research/W2s2_analysis/`.

**Result.** See `W2s2_results.md`: coded sham effect present (1.03 nats, 0.70 to 1.37); kept fraction 0.56 (0.33 to
1.00), "not determined", row R5. The note was reviewed independently (`review_W2s2_results_2026-12-13.md`).
