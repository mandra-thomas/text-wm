# Replicating the original informative-task correction comparison

Read [PROTOCOL.md](PROTOCOL.md) before running anything. This code fixes all 26 independent training seeds in advance. It requires a complete 78-unit cohort and contains no planner queries, scheduling logic or access to other studies' unreleased outcomes. It uses the same three arms, original probe file and original training code. A separate reviewed operational wrapper controls cluster workers, wall time and receipts.

The clean local **release** tree is `10a242655376cb815ecf39d244ecf8b2f7005e91`, including the public LM archives and original calibration receipt. Its Git object database must also contain the original trainer commit. The clean **training** tree on the cluster is `865e3772008c8ee98e79441d72b4033f6de30b7e`. Neither checkout should contain this package. The program and protocol are external to both and their hashes are part of the lock.

## Local verification and compilation

Use a Python interpreter with NumPy and SciPy. Verification used NumPy 2.4.6 and SciPy 1.18.1. Let `PKG` point to this directory and `RELEASE_TREE` to the clean LM release. Use a new absent local compilation directory `LOCAL` and an absolute, previously unused destination `REMOTE` on the cluster. No score files from any current study are needed.

```sh
python -B -W ignore::ResourceWarning "$PKG/test_replicate.py" "$RELEASE_TREE"
python -B "$PKG/replicate.py" --source "$RELEASE_TREE" compile --root "$LOCAL" --execution-root "$REMOTE"
python -B "$PKG/replicate.py" --source "$RELEASE_TREE" preflight --root "$LOCAL" --lock-sha "$LOCK_SHA"
```

Capture the printed lock SHA-256 in the frozen record *outside* the run directory before submission. The compiler replays four original neutral-only training records with the original gate code. It checks the source and released manifest, reconstructs the original probe bytes, and writes `runs.jsonl`, `probes.jsonl`, `gate.json`, `gate_replay.json` and `lock.json`. The first two files are the only inputs used directly by the original trainer. The local preflight verifies the compiled copy. Remote preflight must also verify the absolute execution path. An omitted execution-root argument binds the roster to the local directory and is only appropriate for a local fixture.

## Worker interface

Transfer the five files to exactly the absent execution root and verify the frozen digests. Verify the original execution commit, a clean tree, model snapshot and stack before execution. From the clean original training checkout, the operational wrapper runs the following interface. It must provide the base path and absolute deadline and run within an authorized GPU allocation.

```sh
python -m wf.research.lm.preflight --runs "$REMOTE/runs.jsonl"
python -m wf.research.lm.train --runs "$REMOTE/runs.jsonl" --root "$REMOTE" --model qwen3-8b --base "$BASE" --commit 865e3772008c8ee98e79441d72b4033f6de30b7e --micro 16 --score-bs 128 --est 1600 --stop-at "$DEADLINE_UNIX"
```

Use the original `--max-runs 1` switch for technical verification of the first fixed unit. That unit belongs to the cohort. Further workers use the exact same list and root. The original trainer skips completed records. Do not replace a failed training unit with a new seed. The trainer may leave `CLAIM` files after successful completion. Verify terminal scheduler status and final worker fingerprint checks, and require `DONE` in every unit before release. Never open the main task comparison for progress monitoring.

The 78 units contain 1,560,000 training episodes across arms, with 48,828 optimizer steps and 589,680 scored rows. On the 18 earlier runs, means projected to 24.51 GPU-hours on L40S or 32.00 on RTX PRO 6000 Blackwell Server Edition. Peaks were 32.20 and 32.96 GB respectively. These empirical projections exclude queueing, retries, model loading outside recorded units, and extra deployment overhead. No planner allocation is included. Keep the original training and validation logs and adapters.

## Offline analysis only after terminal verification

Copy the five frozen inputs and the output `runs` tree to an isolated archive. For each unit the analyzer requires `DONE`, `config.json`, `train_meta.json`, `run_meta.json`, `train_log.jsonl`, `val.json` and `scores_final.jsonl`. Preserve the original absolute probe path in the configuration. The analyzer uses the copied probe file and verifies that path against the frozen roster. Verify copied scientific file checksums against the terminal source before use. The analyzer checks each unit's metadata and row uniqueness, runs the original metric functions, and stores every unit's input checksums, per-seed effects, both neutral contrasts and the standalone decision in the output. Choose an absent output file.

```sh
python -B "$PKG/replicate.py" --source "$RELEASE_TREE" analyze --root "$ARCHIVED" --lock-sha "$LOCK_SHA" --out "$METRICS"
```

A nonzero exit requires investigating provenance or completeness. Do not issue a partial result or change a threshold. The original released six-seed replay exists only in the separate test harness. The historical H4 p-value uses all five observed primary tests. The prospective replication leaves four positions uncomputed and therefore uses the first Holm step for removal. No historical outcome enters the prospective test.
