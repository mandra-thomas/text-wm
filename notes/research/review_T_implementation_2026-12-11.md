# Study T: implementation review

(Saved verbatim from the independent implementation reviewer, 2026-12-11; reviewed at commit 4e85653.)

Reviewed: worktree `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-T` at `4e85653`. Read-only. Scratch scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/T/review_impl/`.

## Verdict

**Not ready. Ready after fixing three BLOCKING items (about 30 minutes of work) and the SHOULD-FIX list.** The core TextWorld transcript path and the bootstrap/Holm code are sound (checks listed at the end). But as the code stands today, the smoke unit for `olmo7b-base` crashes before scoring anything, so the smoke gate would fail and **nothing at all would be scored**. The A2 lineage would never produce a reading, and the pre-freeze CPU dry run cannot pass.

## BLOCKING

**B1. The A-format build crashes on every ALFWorld failure item, and takes the `olmo7b-base` smoke unit (and so the whole chain) down with it.**
- Where: `wf/research/T/score.py:120-164` (`a_build`) → `wf/research/wmformat.py:93-98` (`item_first_obs`).
- Cause: in X2's frozen ALFWorld file, the stored `history_pairs` of all 327 `failure` and all 327 `mfail` items contain one extra trailing pair, the queried action itself with "Nothing happens.". Their `history_text` does not. Twins have no extra pair. (TextWorld items are fine: 0 of 1,216 have it.) `item_first_obs` rebuilds the text from the pairs, finds a mismatch, and raises `ValueError`.
- Evidence: with the real OLMo-2-7B tokenizer, `a_build` raises `ValueError x2a_78114f6c5ebed95b: history_text does not split into the opening observation and its steps`. After dropping that trailing pair, `a_build` passes on all 981 items with decision index 0 everywhere.
- Why it stops everything: the smoke unit is `olmo7b-base/tx+aformat`, and `score.main` builds every format before loading the model (`score.py:335-343`). The exception kills the tx scores for `olmo7b-base` too, so `T_smoke_gate.py` reports missing smoke scores and `pass=false`. All three adapter units crash the same way in the main job.
- The `ValueError` is the lucky outcome. Without it, the A-format prompt would have contained the failure outcome of the queried action.
- Fix: in `score.py:42-46` (`_pairs_list`), drop the last pair when `history_pairs[-1][0] == t["action"]` and `history_text` has one fewer `"\n> "` than there are pairs. Raise if any item still fails `W.item_first_obs`. This also fixes S1. Add a test that runs `a_build` on the real ALFWorld items with a stub tokenizer (e.g. whitespace tokenization).

**B2. Every A2 reading silently comes out "not scored", because the scorer and the analysis use different names for the A2 base unit.**
- Where: the scorer writes the untrained base in A format under `aformat/olmo7b-base` (`score.py:281-282`, `unit_name` returns the checkpoint key). The analysis looks for `aformat/a2-base` (`analysis.py:386-387`, `a2_units`; also `:522` in `a2_arm_summary`, and the competence-matched loop at `:431-434`).
- Evidence: a full synthetic run through the real directory layout gave `a2-base -> a2-S_s1 | E1pp_competence -> not interpretable: a2-base fails validity: not scored` for all 9 A2 tests, and an empty `a2_arms` table. Renaming the directory to `a2-base` made all 9 tests read normally.
- Fix: make `unit_name(ckpt, adapter, fmt)` return `"a2-base"` for the A format with no adapter. Use it in `score.main` and in `T_smoke_gate.py:44,85`, so the scorer, gate and analysis share one name. Do not instead put `olmo7b-base` into `a2_units()`: `analysis.py:432-434` picks the format from the `"a2"` prefix.
- The tests do not cover this. Add one asserting that the unit names the scorer writes, over `K.ALL_UNITS`, are exactly the names the analysis reads.

**B3. The pre-freeze CPU dry run fails for all seven downloaded checkpoints.**
- Where: `wf/research/T/fetch.py:103-104`. In the `--tokenizer-only` branch, `rec` has no `shards` or `shard_bytes` key, so the final print raises `KeyError: 'shards'` and the process exits 1.
- Consequence: in `pace/T_cpu.sbatch:44` (`|| { rc=1; continue; }`), each downloaded checkpoint is skipped and the check exits non-zero. Design section 7 requires this dry run before the freeze.
- Evidence: reproduced with `snapshot_download` mocked.
- Fix: print the shard line only when `not tokenizer_only`.

## SHOULD-FIX

**S1. The negative-control cue AUCs for ALFWorld are wrong, in the code and in the design's table in section 4.2.**
- Where: `analysis.py:347-355` reads `history_pairs[-1]` as the last observation and uses `len(history_pairs)`. For ALFWorld failures that is the queried action with "Nothing happens." (same root cause as B1).
- Corrected values for success twins against mention-matched failures on ALFWorld:
  - last observation names the object: **0.974** (design table says 1.000);
  - last observation names the receptacle: 1.000 (unchanged);
  - object named in the last two observations: **0.500** (design table says 0.974);
  - shorter history: **0.700** (design table says 0.831);
  - "last action is not a move": 0.549, not the 0.049 the code prints.
- The argument in section 4.2 still holds (0.974 is near-perfect), but the sentence "AUC 1.000 in both item sets" and three table cells are wrong.
- Fix: B1's normalization of `history_pairs` before anything reads it, then correct the table.

**S2. The smoke gate's time projection is far too optimistic for chat units, so it can pass a job that will not fit its wall time.** `scripts/research/T_smoke_gate.py:69-95`.
- (a) `score_chat` records `n_scored = len(todo)`, which counts item × arm (six per item). The gate multiplies seconds per (item, arm) by the number of **items**, so each chat unit is under-counted sixfold.
- (b) In the smoke, `tx+chat` share one load, so the chat timing records `load_s=0`. In the main job, each chat unit is its own process and reloads (and re-downloads) the weights.
- (c) Tokenization checks and sequence building are outside `score_s`; only 30 s is allowed for them.
- Measured rates on ICE (L40S, OLMo-2-7B-Instruct):
  - X2 chat: 7,296 scores in 620 s (0.085 s each), so about 11 min of scoring per chat unit at 1,324 items;
  - X2-D1 transcript: 0.208 s per item (TextWorld), 0.236 s (ALFWorld).
- My estimate for `T-main-olmo7b` and `T-main-tulu`: about 1.5 h on an L40S. With those rates, the gate projects about 0.9 h. On an A40 (slower) the real time could exceed 2.0 h, and the job would lose chat units (secondary readouts only).
- Fix: in `score_chat`, record `n_items = len(items)` beside `n_scored` and have the gate use seconds per **item**. In the projection, use the unit's maximum `load_s` across its smoke formats for every main-job unit. Widen the fixed allowance to about 120 s per unit.

**S3. If the gate job crashes, the chain hangs forever instead of ending.**
- ICE's Slurm has no `kill_invalid_depend` (checked with `scontrol show config`). So if `T-gate` exits non-zero, the three main jobs stay PENDING as DependencyNeverSatisfied, and the analysis job's `afterany` never fires.
- The likeliest cause is the delayed-twin file not being at `T_ROOT/items/` (see S4).
- Fix: add `--kill-on-invalid-dep=yes` to the three main `sbatch` calls in `pace/T_submit.sh:20`. The cancelled mains then satisfy the analysis job's `afterany`, and it writes a report saying nothing was scored.

**S4. Nothing puts the delayed-twin file where the jobs read it.**
- `score.py:56` and `T_smoke_gate.py:38` read `/storage/ice1/2/1/gmat3/research/T/items/items_T_textworld_delayed.jsonl`. No script creates that folder or copies the file, and `research/T/` on ICE holds only `code/`.
- `config.py:18` still has `T_DELAYED_SHA = None`, which makes every tx and chat unit exit.
- Fix: commit the file (under 1 MB) into the repo and read it from there. Alternatively, have `T_submit.sh` copy it and verify its SHA-256 before submitting. Set `T_DELAYED_SHA` in the same commit.

**S5. A coordinator resubmission of a main job will usually be refused, defeating the one-resubmission rule.**
- `_meta` (`score.py:215-217`) refuses to resume a unit whose stored `commit` differs. But the main jobs may run at any notes-only descendant of the tag (design section 9), and the coordinator normally commits run-log notes after submission. A resubmission then fails every unit that already has partial scores.
- Fix: store the tag's commit (`TAG_COMMIT`, passed in as an argument) as the strict resume key, and keep HEAD in the record without checking it.

**S6. Downloads can write to scratch.**
- `hf_xet` 1.8.0 is installed in the `train` environment. Its cache defaults to `$HF_HOME/xet`.
- `HF_HOME` is `research/T/code/hfcache`, or the shared `hfcache` if the submitting shell exports it as the brief recommends. The brief forbids writing to the shared one.
- Fix: in `T_gpu.sbatch:73`, add `HF_HOME="${LOCAL}/hf" HF_XET_CACHE="${LOCAL}/xet"` to the fetch command (and the same in `T_cpu.sbatch:44`).

## MINOR

1. **Mixed GPUs.** `config.py` allows L40S or A40, and a resumed unit may mix them (recorded in `gpus`, never refused). Numeric noise is negligible, but the timing differs. Pin L40S, or note it in the report.
2. **Stale smoke directory.** If the design is re-frozen after any smoke, `_meta` refuses to resume `smoke/` at the new commit. Delete `T_ROOT/smoke` before a re-freeze, or key the smoke directory by commit.
3. **OOM retry.** The header of `T_gpu.sbatch:24` says CUDA OOM is retried. It is not: only `fetch.py` exits 75. Fix the comment.
4. **Report text.** `analysis.py:671-672` says "mean over three seeds", but only seed 1 is scored. The competence-matched table leaves "Pairs" blank (`analysis.py:687`); record `u.n`.
5. **Missing analysis.** The ALFWorld one-object put-form stratum (design sections 4.1 and 11, "a subset in the metrics") is not implemented.
6. **Log write.** `T_submit.sh:25` writes to `T_ROOT/logs`, which does not exist yet on ICE. The `tee` would fail after all jobs are submitted. Add `mkdir -p`.
7. **Provenance.** `c_ladder_score.env_record` hashes `pip freeze`, but the `train` venv was created without pip, so that hash may be of an empty string. The torch and transformers versions are still recorded.
8. **Tests.** The 10 tests pass (107 s) but never exercise `a_build`, the score/gate/analysis directory layout, or the gate script. The synthetic run in `review_impl/e2e.py` could be turned into a test.

## Checked and found correct

- **Transcript tokenization:** with the real OLMo-2-7B base and SFT, OLMo-2-1B base and Tülu SFT tokenizers, `tx_build` passes on all 981 ALFWorld items and all 993 X2 TextWorld items plus the 4 delayed twins built so far. Decision index is 1 for every TextWorld item, 0 for every ALFWorld item. (Not run: Llama-3.1 base, which is gated; the Tülu tokenizer was used instead.)
- **Chat:** X2's tokenization gate passes for OLMo-2-7B SFT and Instruct and Tülu SFT and RL on a 64-item sample. `LogoddsScorer(load=False)` with an injected tokenizer and model needs nothing else.
- **Items:** `limit_items` takes complete pairs; the delayed-twin join and id checks are correct; each pair has exactly one item of each kind.
- **Cluster facts verified:**
  - the shared cache layout and pinned snapshots exist;
  - `HF_HUB_CACHE` is read by huggingface_hub 2.4.0;
  - X2 and X2-D1 score paths used for the reproducibility check exist;
  - the A2 adapters and `run_meta.json` inputs exist, and the leakage check's shard filter matches only `traj/train/`;
  - account, QOS and partition are right, and the L40S and A40 features exist in `ice-gpu`.
- **Adapter loading** matches A2's own code, and each unit runs in its own process, so nothing carries over.
- **Job scripts:** unit strings match between `T_UNITS` and `gate.json`; exit 75 propagates; the EXIT trap runs after a SIGTERM (tested); no commas in `--export`; wall times sum to 6.25 GPU-h.
- **Analysis:** the decision/full/after-decision formulas, paired bootstrap draws, Holm, gate blocking and reading rules are correct. The gate script and analysis ran end to end on synthetic scores in the real layout. `B = 4000` should take about 30 minutes of CPU, well within 4 h.
