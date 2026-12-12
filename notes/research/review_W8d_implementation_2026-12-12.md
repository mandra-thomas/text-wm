## W8d implementation review (worktree `research/W8d`, commit 980e6c0)

**Verdict.** I found no blocker. Every file path and file layout in the chain lines up:
- The training job writes runs to `$RUN/runs/OLMo-2-1124-7B/LR9`, the manifest to `$RUN/adapter_sha256.txt`, the run list to `$RUN/runlist.txt` and `$RUN/train_gate.json`. W8c's `lm.py` and `gate.py` read those same paths, and so does the W8d analysis (`--b2-runs "$RUNS7"`, `--root7 "$RUN"`).
- The manifest format and the run-list format are parsed correctly by W8c's `adapter_hashes` and `read_runlist`.
- W8c's `wf/` and `tests/` are unchanged from 5acfd27. `wf/research/b2`, `wf/research/house` and `scripts/research/B2_analysis.py` are identical to b270e21. The B7Bt tag is annotated and points at b270e21. The probe hash file exists at that tag.
- Because the training job runs B2's runner with the B7Bt checkout as its working directory, the recorded `git_commit` will equal b270e21.
- `recipe_ok` accepts a B7Bt-style `config.json` (lr stored as the float 1e-4, `keep_adapter` true).
- The scale contrasts are signed as the design defines them, and the 1B PR seed 8 and 7B-incompetent exclusions follow section 6.
- The 100-episode cut of the value-of-information units pairs 1B and 7B units correctly. The check is transitive: each unit's episode hashes must equal those of the same W8d reference file, cut to the same length.
- Holm counts a "not computed" test as p = 1.

All 17 W8d tests pass locally. The analysis and the training gate also run without crashing on an empty run folder, on missing W8c data, and on a training gate with no runs (outputs under `/private/tmp/claude-501/s/713173697456/scratchpad/w8d_implrev/`). The B2 references are cheap (about 1 s per 20 value-of-information episodes with exact predictors on one core), so the 1 h prepare limit is not a concern.

The real risks are in the job scripts. The training job has little time margin, and a timeout silently removes the training gate, the planner job and the report. The three-failure stop does not work as written. And the planner may run on a different GPU type than the one that produced the stored scores its scoring check compares against. The analysis has a few seed-set and wording mismatches with the design; none changes a primary estimate.

---

**I1 (major): a training timeout removes the training gate, the planner job and every report.**
- `pace/research/W8d_submit_chain.sh:17` gives the training job `-t 2:10:00` (130 min).
- Measured cost from the design (section 10): 12 runs × about 8.6 min, plus about 3 min for the first run, is about 106 min.
- On top of that come process start-up, `keep_bf16`, and the gate itself, which hashes 12 × 160 MB adapters and reads 24 score files. Realistically that totals 110 to 112 min, leaving about 18 to 20 min, which is roughly one retried run.
- A single run that fails late (for example at probe scoring) and retries costs about 17 min.
- If the job hits its limit, `train_gate.json` is never written. The job then ends non-zero, so the `afterok` dependency plus `--kill-on-invalid-dep=yes` (`W8d_submit_chain.sh:20`) cancels W8d-lm.
- The result: no training gate, no analysis, and nothing reports the training. This contradicts section 10's statement that "a failed training gate … the analysis then reports the training only".

**Fix.** Put a wall-clock guard in the loop of `W8d_train.sbatch:42-51`, for example `(( SECONDS > 110*60 )) && { echo "time guard: $OUT not started"; continue; }` before each run (and before the retry). The training gate then always runs and the job exits 0. Optionally, also make the gate step itself immune to `set -e` (`... || echo "train gate crashed"`), so the planner job starts and its analysis reports.

**I2 (major, together with I1): "three failed runs: stopping" does not stop.**
- At `W8d_train.sbatch:50`, `break` sits inside the inner `for ARM` loop. It leaves only that loop, and the outer `for SEED` loop goes on to start the next seed's runs. After the third failure, every later failure just breaks the inner loop again.
- Under a systematic late failure (each attempt plus its retry costing about 17 min), this runs straight into I1.
- B7Bt's script used `exit 5`. The design (section 10) says three failures stop the loop and "the gate then decides".

**Fix.** Use `break 2`. Optionally stop even earlier: once two different seeds each contain a failed run, at most 4 seeds remain, so the gate (5 seeds needed) can no longer pass.

**I3 (major risk, cheap to remove): the planner's scoring check may compare scores from different GPU types.**
- Training, and the stored `scores_final.jsonl`, run on an H200 (`W8d_train.sbatch:8`). The planner job allows `(gpu-h100|gpu-h200)` (`W8d_gpu.sbatch:8`).
- The scoring check (`lm.py:222-240`, W8's tolerance: median absolute difference at most 0.25 nats, signed mean within ±0.15, correlation at least 0.99) already absorbs two other changes: a bf16-rounded adapter, and a different batch shape (bs 384, length-sorted, against B's bs 32).
- `notes/numerical_sensitivity.md` reports that a GPU-type change alone moves 7–9B scores by 0.07 to 0.39 nats on average, and that it shifts means systematically.
- W8c's pre-freeze evidence (median difference 0) was taken at 1B on the same GPU type, so nothing measured covers a 7B model across GPU types.
- If the smoke's check fails on seed 3, W8c's gate fails and the whole planner stage is lost. If the check fails on other seeds, those seeds silently drop (NOT_RUN) and S1/S3 can fall below 5 seeds.

**Fix.** Constrain W8d-lm to `gpu-h200`, matching the environment that produced the stored scores, and record that in the design. If H200 queue time is a concern, at least record the GPU type in the report beside each check.

**I4 (minor): provenance problems in the planner job.**
- (a) W8c's `lm.py` hard-codes `BASE_ID = "allenai/OLMo-2-0425-1B"` (`lm.py:44`) and writes it as `base_id` into every 7B unit's `run_meta.json` and `job_meta_*.json` (`lm.py:350`). Nothing reads that field, and the `base` field holds the correct 7B path, but the archived record is wrong. Since `lm.py` is frozen, note this in the design (section 9 or 10) or in a deviation entry, so the archive is not misread.
- (b) `W8d_gpu.sbatch:41` resolves `BPATH` from `olmo_revisions.json` without the revision check the training job does (`W8d_train.sbatch:38`). Add `[[ "$BPATH" == *7df9a82518afdecae4e8c026b27adccc8c1f0032 ]] || { echo ...; "${ANA[@]}" || true; exit 0; }`.

Nothing else in `lm.py` is 1B-specific:
- adapter paths (`adapter_final_bf16`), stored scores, calibration, observation check, tokenization, `logits_to_keep` and dtype handling are all generic;
- the 7B tokenizer path is the one B's `score_probes` used;
- memory at bs 384 for 7B in bf16 fits on 80 GB (about 15 GB of weights; the logits kept are only the reply positions).

**I5 (minor): the seed sets for the attributable condition and the precondition differ from the tests' own seeds.**
- `analysis.py:196` says the conditions are "computed on the test's own seeds", but they are not:
  - The 7B gap used for S2 (`g7`, lines 197 and 207) is computed on S1's seeds, which include seed 8; S2 excludes seed 8.
  - The 1B gap `g1` (lines 198-202) excludes only 1B PR seed 8. It ignores 7B-incompetent seeds and the episode-identity check.
  - The 1B replication precondition `rep1` (lines 193-195) uses every seed from 3 to 8 with a 1B P unit. The design says "on these seeds", meaning S2's or S3's seeds.
- Separately, the S3 size-gap qualifier is attached only to "difference" readings (lines 214-224). Design section 6 states it without that restriction: "qualified … unless …". A "no difference" S3 with a large gap between the sizes without the line would be reported unqualified.

**Fix.** Compute `g7`, `g1` and `rep1` over `T["S2"]["seeds"]` (and `T["S3"]["seeds"]` for S3). Apply the S3 qualifier to every computed reading, or state in the design that it applies only to differences. Add a test.

**I6 (minor): descriptive layers include excluded runs, and the probe layer is incomplete.**
- `layers` (`analysis.py:359`, W8c's `A.layers`) averages over every collected unit. That includes 1B PR seed 8 and usable-but-incompetent 7B runs, with no label saying so.
- `probe_layer` (`analysis.py:290-331`) reads `scores_final.jsonl` from any 7B seed folder, including runs that are unfinished or failed.
- `probe_layer` also omits the section-5 row "share predicted at least 0.5 with the line whose exact value is below 0.5", which design section 6 says is "recomputed".

**Fix.** Pass the exclusion sets to the layers (or label the table "all runs, including excluded"). Restrict the probe layer to runs whose training-gate status is `finished`. Add the wrong-crossing share, using `cues.aligned.ref.int` as `W8d_probe_prelim.py` does.

**I7 (minor): there is no resume path, though design section 10 provides one.**
- `W8d_submit_chain.sh:12` refuses an existing `RUN_DIR`. A coordinator-authorised resume would therefore have to hand-submit each job with the right `RUN_DIR`, `STOP_MIN` and `MODE`.
- The training gate exists only inside the GPU training job. After any deviation re-tag, `train_gate.json`'s commit no longer equals `HEAD` (`W8d_gpu.sbatch:38`), so even a pure job-script fix needs a GPU allocation just to rerun a CPU gate.

**Fix.** Add `RESUME=1` as W8c did, and a `MODE=traingate` to `W8d_cpu.sbatch` that runs `wf.research.w8d.train_gate` with the same arguments.

Resume behaviour within each job is otherwise sound:
- B2's runner resumes from `adapter_final`, or retrains after deleting partial score files; `keep_bf16` is safe to interrupt.
- `lm.py` skips units whose `DONE` matches `{commit, n}`; its outputs and `check.json` are written atomically and reused at the same commit.
- `sim refs` skips existing reference units, which are written atomically.

**I8 (minor): the planner's stop margin is tight.**
- The time limit is 165 min and no new unit starts after 150 (`W8d_submit_chain.sh:19`).
- A unit started at minute 149.9 runs about 6 to 9 min at 7B (longer on an H100). The analysis then reads all 1B W8c units, including the 500-episode value-of-information files with diagnostics.
- If the job is killed in that window, no report is written (`MODE=analysis` by hand remains possible).

**Fix.** `STOP_MIN=145`. Alternatively, move the analysis to a short CPU job `afterany` the planner, which would also cover the I1 cancellation case.

**I9 (minor): checks to run before submitting.**
- All three jobs fail closed if a tag is missing: `git tag --points-at HEAD | grep -q '^research-W8d-design-frozen-'` (cpu, gpu and train scripts), and `git describe --exact-match --match research-B7Bt-main-frozen-2026-12-12` in `code_b7` (`W8d_train.sbatch:25-27`).
- A clone made from a git bundle without tags would therefore burn queue time and then cancel the planner.

**Fix.** Have `W8d_submit_chain.sh` check both tags, the existence of `code_b7`, and that the B7Bt calibration gate's `lr` equals the string `"1e-4"` before calling `sbatch`.

**I10 (nit): pipe and exit-code details in the job scripts.**
- `git tag --points-at HEAD | grep -q` under `set -o pipefail` (`W8d_cpu.sbatch:22`, `W8d_gpu.sbatch:34`, `W8d_train.sbatch:23`) could in principle fail with SIGPIPE if many tags were printed. With one or two tags it is harmless.
- A prepare-job failure (tests or references) cancels the planner with no report. That fail-closed behaviour is acceptable, but section 10 should say so.

---

**Checked and found correct (no action needed):**
- The training gate:
  - recipe keys, base revision and probe hash;
  - B7Bt's stability rule (every logged loss from step 60 on at most 0.25, with non-finite values counting as unstable);
  - B2's validity and competence rules, called as B2 calls them;
  - reproduction is reported only;
  - missing or partial runs give finished = false with no crash;
  - the smoke models need only to be usable;
  - the minimum of 5 seeds.
- Run-list order: threshold units for seeds 3 to 8 (P before PR) come before any value-of-information unit.
- W8c's gate with W8d's inputs: references computed for seeds 3 to 14 at W8d's commit, the smoke directory layout, and the `DONE`, check and references commit checks.
- The GPU job's commit checks on `train_gate.json` and `gate.json`, `--stop-at` measured from the job start, `--decompose-arms ""`, and the `--export` usage (no commas).
- The 1B units are read at W8c's commit 5acfd27 and paired with W8d's references.
- `same_episodes` together with the 100-episode cut.
- The S1, S2 and S3 formulas and their minimum seeds, the "not interpretable" and "seeds disagree in sign" prefixes, and Holm with p = 1 for missing tests.
- The report does not crash when there are no units, no W8c data, or a training gate with no runs.
