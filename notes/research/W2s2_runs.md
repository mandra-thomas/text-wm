# W2s2 run record

Every job of W2s2 is recorded here, with its command, commit and purpose. Nothing below is a gate of record or a treatment run.
None of the jobs loads model weights or reads a score.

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

Not frozen, not submitted. The coordinator does both after the owner approves an allocation.
