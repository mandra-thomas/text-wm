<!-- Confirming check of 1529ca1 by the practice reviewer, received as a message and saved verbatim. -->

Confirming check of the X34 practice fixes at 1529ca1: clear to freeze once one sentence is added to the design (SF-1 below). The three minors are recommended, not required.

WHAT I CHECKED
I checked out 1529ca1 into scratch and rebuilt the practice file from it. It reproduces SHA-256 78974324… exactly. All 37 tests in tests/test_x34.py pass.

Against the previous file (b6eb73fa), only the X4 crossed part changed. The designed X3, symmetric X3, designed X4 and identity parts have identical item hashes. In the new crossed part:
- Z shares no word with X or with W in all 60 worlds. The old file broke this rule in 32 of 60 worlds.
- Every one of the 60 worlds still has the full structure: two histories, each a success for one pick-up and a failure for the other.
- Every label agrees with the engine and with the text checker.
- Every practice seed is inside the practice partition.

On ICE (read-only check), the file hashes match the run record: practice_items.jsonl is 78974324…, items_x3_eval_v3.jsonl is e3d6b5c2…, and the symmetric evaluation file is 30960d5a…. The old file is now SUPERSEDED_contains_practice_items_x3_eddcb156.jsonl. No smoke/ score directory exists yet.

I also ran the whole file through the scorer and the new readout in mock mode for Qwen and OLMo, with fake X2 scores set equal to the mock scores so that the gate could pass. The gate behaved correctly, and OLMo has no X3 parts.

1. ARE THE FINDINGS FIXED AS STATED?
- B1 is fixed. The build report now names the three evaluation files with their SHA-256 (e3d6b5c2, 30960d5a, 202fd07f). The run record and X34-D4 mark the old file as superseded, and it has been renamed on ICE.
- S1 is fixed. A candidate is set aside only if every model's upper bound is below 0.70. Otherwise the reading is "not determined" and goes to the owner. The power figures are stated in the design.
- S2 is fixed. The "may not" list now covers models, prompts, examples, readouts, thresholds and construction parameters. The readings are sealed, and the 0.70 reference is gone from the readout.
- S3 is fixed. Three things now hold:
  - the X3 difference is bootstrapped jointly over the union of users;
  - the X4 difference is bootstrapped independently;
  - the within-history statistic is correct and free of history cues.
  On that statistic: a model that always prefers the same object scores exactly 0.5, because the two histories of a world cancel. The confounds are listed in the design, and the predictions are now scored on intervals.
- S4 is fixed. check_seed_range is called in build_level and build_crossed and is tested in both directions. Seeds from 1,500,000 are reserved for a crossed evaluation build, and the binding rule for the M10 scorer is logged in X34-D4.
- S5 is fixed in the design text. The run record has no submission commands yet (see M-2).
- S6 is fixed.
- Minor 1 is fixed. All 492 practice items pass the new _allowed. An evaluation item relabelled with a practice user is refused, and a test shows it.
- Minors 2, 3, 4 and 9 are fixed.

2. DOES ANYTHING IN gate.json OR readout.md REVEAL COMPETENCE?
No. I listed every field of the mock gate.json. They are the five criteria, the score counts, the identity differences against X2, timings (overall and per part), the longest prompt, tokenization problems, GPU, revision and job ids. readout.md shows only the identity table and a pointer to the sealed file. The job prints only pass and the five criteria to its log.

SF-1 (SHOULD-FIX, one sentence in design §6). The seal covers only the derived readings. Each model's raw score file, smoke/<model>/scores.jsonl, stores L and item_set for every item, so anyone who opens it can compute competence. That includes someone debugging an I1 failure. Add: "Until the sealed file is opened, no one computes success-against-failure statistics from smoke/<model>/scores.jsonl. Debugging I1 to I5 uses counts, finiteness and identity differences only."

3. CAN THE JOB STILL CRASH OR PASS WRONGLY?
I found no way for the gate to pass wrongly. It still fails closed when a model never ran, a file is truncated, an arm outside the two neutral ones appears, or a commit or SHA does not match. I found no way for the GPU job to crash either. The longest crossed history is unchanged at 8,423 characters, so OLMo's longest prompt stays at an estimated 3,870 tokens against the limit of 4,032, and the tokenization check runs before the GPU job.

MINOR
- M-1. The readout itself can crash on one specific partial run. In practice_readings, the "independent" branch of the difference calls np.percentile on draws that may all be NaN, and that raises IndexError. This happens when exactly one crossed item has both arms scored. I reproduced it: X3 and designed X4 complete, plus one crossed item, gives IndexError and no gate.json for any model. The window is about two scores per model, and only if the job times out there, but the fix is one line: return [None, None] when the list of draws is empty, as _boot already does.
- M-2. Write the three planned submission commands into x34_runs.md before the tag:
  - the tokenization check with X34_TOK_FILES=practice_items.jsonl, plus X34_TOK_OUT so it does not overwrite the old gates/tokcheck.json;
  - the GPU job with --dependency=afterok on the check;
  - the readout with afterany on the GPU job.
  The default X34_TOK_FILES in x34_cpu.sbatch still names items_x3.jsonl. That file no longer exists on ICE, so a run without the variable fails, which is safe. Also note that if the check fails, the GPU job and the readout stay pending forever and must be cancelled by hand. Finally, the run record's table lists smoke_items.jsonl as being in the ICE items folder, and it is no longer there.
- M-3. check_seed_range tests only the two ends of the range. A range that spans the whole practice partition, for example offset 3,500,000 with 2,000,000 worlds, would pass. Test any overlap of [offset, offset+n) with the partition instead. This cannot happen with today's arguments.
