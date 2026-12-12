# FAM: run record

Design: [FAM_design.md](FAM_design.md). ICE directory `/storage/ice1/2/1/gmat3/research/FAM` (code checkout in `code/`, cloned from a git bundle). Probe file: `probes/probes.jsonl`, a copy of B2's (SHA-256 `39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847`, identical to `B2_probes.sha256`). Ledger study FAM, cap 7.0 GPU-h.

## Before the freeze (no score read)

| Job | What | Result |
|---|---|---|
| 7702377 | engineering probe (`pace/research/FAM_engprobe.sbatch`, commit faaf076, H100, 1 min 27 s, nice 300): download of `Qwen/Qwen3-1.7B-Base` at `ea980cb0…` to node-local `/tmp`, SHA-256 verified, deleted at exit; tokenization of every B2 probe and of 16,000 training sequences; one tiny S run for throughput, its scores deleted unread | 0 straddles; replies' first tokens always differ; no BOS added; longest sequence 103 tokens; 0.50 s a training step; 33 s to score one world; peak 37 GB; full run projected at 354 s. Ledger: 0.25 reserved, 0.22 released after the job |
| (login node) | `scripts/research/FAM_extract_b2_reference.py` on B2's frozen `B2_metrics.json` | `FAM_b2_reference.json`, 84 OLMo runs, source SHA-256 `a4e600bd…` |
| (login node) | stability rule checked on B's and B2's existing training logs | flags 0 of 180 OLMo-2-1B runs and 10 of 12 OLMo-2-7B runs (B's ten unstable runs) |
