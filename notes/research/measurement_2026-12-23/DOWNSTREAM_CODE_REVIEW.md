# Pre-execution review of logged workshop choices, 23 December 2026

**Conditional pass.** I reviewed downstream.py at SHA-256 `73fbda573693c75598334e1ee083a62f8e27cbb0e4c4856ad5d55801e3748761`, test_downstream.py at `ab7bff20c90196a1194b0bc88cde862f3a625b0eedea0f4f8a5a38f232c572ff`, the implementation handoff, audit, amended plan and design review. I ran only synthetic checks and archive metadata verification. I computed no archive contrasts and decoded no score-shard numerical values.

## Resolve one reporting discrepancy before execution

The base plan says to suppress a **comparison** for zero bootstrap spread or sparse support. The amendments discuss suppressing **intervals** and retaining estimates. Lines 366–375 apply the stronger restriction only to sparse comparisons. In a synthetic example with ten games, five of each class, constant signed and absolute markers and a corruption marker equal to the class, the code returned a corruption-minus-absolute difference of 0.5 and a deletion range from 0.5 to 0.5, while listing zero spread as a suppression reason. The Markdown table prints the numeric comparison as well.

Apply the stronger, comparison-specific rule consistently. Retain each slot, suppression reason, valid and invalid draw counts and undefined deletion count. Withhold the comparison value, interval, deletion range and sign flag when sparse or when the paired spread is zero. Preserve descriptive single-marker estimates and raw event summaries. Add a nonsparse zero-spread test covering both an identical marker pair and a nonzero constant difference, and update the implementation note. A regression test plus a check that the diff touches only this reporting behavior is sufficient to close the issue. No other execution blocker identified.

## Verification

- The metadata-only run passed. Before decoding candidate rows, the reader authenticates the pack and exclusion list and verifies the complete game partition, parity, disjointness and exact sealed complement. It builds menus and prompts only from permitted confirmatory games. The score reader checks game and partition before the permitted key, shard assignment and all key components. It verifies blind coverage and never puts those rows into the numerical input. All four authorizations finish before numerical decoding. The flat metadata matcher relies on pinned historical files. It is inappropriate for untrusted or unpinned JSON.
- Prompt normalization, Unicode JSON serialization and digest truncation match the historical scorer at `68ba106`. Candidate identity and menu order are validated by key, rank, action, task and constant remaining messages. Checksums pin run metadata and both shard completions. I independently checked the eight recorded model revisions against the roster at that commit. The original gate set, including craft-only, positive development failure count, complete finite development support, no fallback and finite published thresholds are required for all four models. The earlier qualification snippet exposure is already disclosed in the plan. The current reader needs no such inspection.
- The scan uses rounded scores, strict acceptance and rank-one fallback as at `0f208e3`. A neutral fallback examines the entire menu. A new fallback can cause harm by losing a working acceptance even when rank one remains rejected. Independent exhaustive replay of 32,768 five-candidate Boolean cases confirmed both prefix implications, choices and harms or rescues. The code separately checks net failure identity and choice decomposition. Independent scalar calculations matched all six markers exactly on 500 random synthetic menus with ties and distinct cutoffs.
- In 1,688 synthetic comparisons, direct duplication of states by game multiplicity matched the grouped ranking calculation for original, resampled and deleted-game samples, including ties and undefined denominators. Positive and negative weights multiply even for the same game. Common neutral-working mixed-menu support, sparse classes, invalid draws, complement counts and game-level net support are handled appropriately. Paired differences use jointly valid draws and their sample standard deviation. A synthetic run serialized cleanly with 16 fixed common-cutoff difference slots and none for the condition-specific sensitivity. All 18 supplied tests passed at the reviewed revision.
- The output treats these as retrospective associations in logged choices. The qualification gate concerned omission. Neutral error requires simulator labels, and four markers require the intervention scores. Prefix corruption is mathematically necessary for harm. The pointwise intervals and approximate adjusted comparisons cannot establish forecasts, superiority, causal attribution, episode outcomes or a numerical noise bound.

## Recheck from the main checkout

```sh
work=notes/research/measurement_2026-12-23
.venv/bin/python -B -m pytest -q -p no:cacheprovider "$work/test_downstream.py"
.venv/bin/python -B "$work/downstream.py" --excluded "$EXCLUDED" --metadata-only
```


