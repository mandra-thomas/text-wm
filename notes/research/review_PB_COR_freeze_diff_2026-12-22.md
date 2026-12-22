# PB-COR: review of the freeze diff (b87c992 to cd82600), 2026-12-22

Independent review of `git diff b87c992 cd82600`, which became the tag `research-PB-COR-frozen-2026-12-22` without review.
The question is whether anything in the diff can break or bias a normal first run of the calibration (Slurm 7875130) or the
main run (Slurm 7875131, `afterok` on the calibration), and whether the resubmission path hashes and restores correctly.

**Verdict: first run safe.** Nothing in the diff changes which units are trained, what they read or what is measured in a
first run. The runner (`wf/research/pbcor/run.py`) is untouched; the calibration sbatch and the `--calib` analysis path are
untouched. In a first main run the restore branch cannot fire (no carry folder exists), the carry branch fires only when the
runner already failed, and the analysis changes only turn a former hard refusal into a recorded drop that cannot trigger
unless a prepared file is rewritten mid-run. The one issue worth fixing (M1) affects later uses of the main sbatch, not this run.

## What was checked

- The full code diff (main sbatch, analysis, tests) against the runner it drives (`run.py` at cd82600), including how the
  cache is filled, freed and checked, and when the runner returns a non-zero code.
- ICE state at 00:12 EST: the execution checkout `exec/research-PB-COR-frozen-2026-12-22` is at cd82600 with an empty
  `git status --porcelain`; `$ROOT/main` and `$ROOT/main_prep_carry` do not exist; partition `ice-cpu` MaxTime is 18:00:00 and
  QOS `coc-ice` has no MaxWall, so the 9 h limit is accepted; calibration log normal (six data-preparation units done at about
  80 s each, as in the smoke).
- Light tests: the local `text-wm-pilot/.venv` has no torch, so `tests/research/test_PB_COR.py` skips as a whole there. Run
  instead on the ICE login node with the study's environment (`envs/train`, pytest 9.2.0, torch 2.14.1) in a `git archive`
  export of cd82600 in a temporary folder (not the execution checkout, which stays clean): **29 passed** in 28.6 s.
- The carry and restore lines of the main sbatch, copied verbatim into a shell simulation on the ICE login node (GNU
  coreutils): first run with no carry; save after an incomplete job; restore; corrupted file; missing listed file; cache holding
  only empty folders; extra unlisted file in the carry.

## Findings

### Blocking

None.

### Major

**M1. The carry folder is not tied to a run and is never removed** (`pace/research/PB_COR_main.sbatch`, lines 37 to 42 and 48
to 53). `main_prep_carry` sits at a fixed path under `$ROOT`, its manifest records neither the run folder, the commit nor the
plan, and nothing deletes it after a job that finishes (rc 0). If any main job ever ends incomplete, every later use of this
sbatch restores those files into its cache: a fresh run folder after a post-tag fix and new calibration, or a run with a
`PBCOR_RUN` override. No arm would train on the stale files, because in a fresh folder the preparation units have no DONE
record, so they are redone and every arm waits for them. But arms that do not need the estimated propensities (all but IPWH and
IPWT) hash whatever `hidden.npy` and `transcript.npy` are present when they start (`run.py` line 161, `prep_hashes`), so they
would record the stale files' hashes, the later arms the refitted ones, and the analysis (line 195) would drop those
(world, seed)s as `prep_not_assessable`. Effect: false drops, never bias. **No effect on the first run** (the folder does not
exist now). Fix for any future job, as a logged deviation if it touches a frozen file: delete `$CARRY` when the runner returns 0,
and write the run folder and `RUN_IDENTITY.json` hash into the carry, refusing to restore on a mismatch.

### Minor

**m1. Empty-cache manifest** (main sbatch line 49). `xargs -0 sha256sum` without `-r` runs `sha256sum` with no arguments when
the cache holds only empty folders (a (world, seed) folder is created before its first file). The manifest then gets one line
for standard input (`-`). In a batch job standard input is `/dev/null`, so the restore check passes and restores empty folders:
harmless, but the manifest is misleading. Use `xargs -0 -r`.

**m2. Restore verifies only listed files** (line 40). `sha256sum -c` checks the files the manifest names; `cp -a "$CARRY"/.`
then copies everything in the folder, so a file added to the carry after the save is restored unverified (shown in the
simulation). Nothing writes there except the save itself, and the analysis's cross-arm hash comparison is a backstop, so this
is a hardening point only.

**m3. A drop in a normal run is possible only in a corner case, and it is recorded, not silent** (analysis lines 189 to 196 and
218 to 227). Within one job every arm of a (world, seed) reads the same prepared files: they are written once, renamed into
place atomically, and freed only after the last arm of that (world, seed) has finished. A mismatch requires a preparation unit
that fails after its file was renamed into place (for example its record write on the shared disk fails), is retried, and gives a
file that is not identical in content; the exact-quantity preparation is plain numpy and the propensity refit runs on the same
node with one thread and the same seed, so this is very unlikely. Before the diff that case stopped the analysis; now the
(world, seed)'s 13 units leave, the seed drops from both worlds (the seed set is the intersection over worlds and arms, line
452), and the drop is printed to `main/analysis.log` and written to `metrics.json` and `report.md`. The drop rule reads hashes
only, so it is blind to outcomes. With 26 seeds, two such drops still leave the 24 that `MIN_SEEDS` requires.

**m4. The 15-minute stop is enough for the end-of-job analysis** (line 44). The stop forbids new units after limit minus 15
minutes; units already running finish. The analysis runs only if every unit is done (rc 0). The worst case is therefore a run
whose last units start just before the stop: the longest unit (training a condition, 390 to 480 s, plus planner readings, 31 s;
or a propensity fit, about 400 s) ends about 8 to 9 minutes later, leaving at least 6 minutes. The analysis has no resampling
(paired t-tests over seeds and Holm), and the planted script ran thousands of such decisions in 2.5 to 9 minutes; reading 676
small unit folders adds well under a minute. A carry save is also small: a (world, seed)'s prepared data are about 40 MB
(soft targets 80 000 episodes by 6 steps by 8 observations in float32, twice, plus propensities), seconds to copy and hash.
This worst case needs a run of more than 8.75 h, about twice the measured 4.2 h. If the analysis were ever cut by the limit,
nothing is lost: it is deterministic and can be run by hand at the same checkout (log it as a deviation). A hard kill at the
limit skips the carry save, which the design note already covers (units then not assessable).

**m5. The new provenance checks are consistent with the runner** (analysis lines 207 to 208, 226, 606). The probe check uses
the same `PR.sha` as the runner and compares with the `probes_sha` that the runner wrote into `RUN_IDENTITY.json` from the plan;
the plan's `refs` and the sbatch's `--refs` are the same folder (`$ROOT/design2`), so a normal run passes. `checkout_status()`
only records; the analysis writes outside the checkout and `PYTHONDONTWRITEBYTECODE=1` is set, so it will read clean. The check
is skipped if an identity has no `probes_sha`, which cannot happen for runs of this runner. The shell carry and restore path has
no test in the suite; the simulation above is the only check of it.

## Resubmission path: hashing and restore correctness

The save (lines 48 to 52) runs only when the runner returned non-zero and the cache is not empty. It copies the cache to
`main_prep_carry.new`, writes a sorted SHA-256 manifest of every file (the manifest's own name excluded; the redirect creates it
before `find` runs, so the exclusion is needed and present), and only then replaces the old carry and copies the manifest to
`logs/prep_carry_<job>.sha256`; a failure at any step leaves the previous carry intact. The cache holds only unfinished
(world, seed)s, because the runner deletes a (world, seed)'s folder when its last arm finishes. The restore (lines 39 to 43)
verifies every listed file and copies the folder into the new job's cache with the same relative layout (`LR1_seed3001/...`),
which is exactly where the runner looks (`cache_dir`), so a preparation unit with a DONE record and a restored file is skipped,
not refitted. In the simulation the restored files were byte-identical to the originals, and a corrupted or missing file made
the restore refuse with the intended message. Over a chain of jobs the logic holds: a restored carry is saved again with
whatever the next job leaves unfinished, and a job killed before its save leaves the previous carry, whose files are still the
first node's. Points M1, m1 and m2 are the only defects found.

## Queue state at review (00:12 EST, 2026-12-22)

7875130 PB-COR-calib RUNNING (2:39 of 1:00:00, node atl1-1-01-002-36-0); 7875131 PB-COR-main PENDING (Dependency).
