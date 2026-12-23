# CLX Gemma pilot: completed records, 23 December 2026

Gemma-4-31B-it completed the frozen proposer-only crafting pilot: 215 goal-and-seed pairs, with both the no-verifier arm and the list-oracle arm, giving 430 episode records. The first arm executes the top proposed action; the second selects the first environment-feasible action from the capped proposal list. No task-line contrast or world-model score is computed by this pilot.

Scoring job 7891737 and its resume job 7891738 completed with exit code zero. The frozen completion check in the resume job reported zero missing episode records. All 647 files in this package matched the SHA-256 hashes computed on PACE. This is an output-completeness and transfer-integrity record, not a validated scientific analysis. The pilot analysis module still requires independent review before its estimates or design projections are used. Other proposers were still running when this package was assembled.

The execution tag is research-CLX-pilot-2026-12-23 at a76c8a4, recorded in the Slurm START log. The raw run_info record has a null commit_hash; it is retained unchanged, and the execution log is the source for the code tag. The archive contains the original episode and state-cache records, smoke output and run metadata. It does not include model weights or the recipe database.

To verify the raw records, extract records.tar.gz into an empty directory and run `shasum -a 256 -c RECORDS_SHA256SUMS` there. The archive preserves paths beneath runs/gemma4-31b-it. SHA256SUMS verifies the compressed archive, the raw manifest, metrics.json and this report.
