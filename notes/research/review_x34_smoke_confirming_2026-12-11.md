<!-- Confirming check of 12f11d7 by the implementation reviewer, saved verbatim. -->

# Confirming check of the X34 fixes (HEAD 12f11d7, 2026-12-11)

**Verdict: clear to freeze and submit.** I found no BLOCKER and no SHOULD-FIX. There are five MINOR notes; two are operational and worth a glance before submission (N1, N2). I changed nothing in the repo and submitted no jobs.

## Notes (all MINOR)

- **N1. Do not move the ICE checkout's HEAD between the GPU job and the readout job.** I5 compares run_meta's commit with the readout checkout's HEAD. A commit or pull in between (for example, adding x34_runs.md) would make the gate fail falsely. It cannot cause a false pass. I4 and I5 otherwise behave as written.
- **N2. `notes/research/x34_runs.md` is currently untracked in the worktree.** x34_smoke_design.md says the freeze tag is named there. Commit it before tagging if it should be in the tagged tree. The sbatch clean-tree check ignores untracked files, so it will not block the job.
- **N3. The guard checks labels, not X2 membership.** `require_identity_items` tests `env` and `x34_prompt`, so a hand-edited record labelled `textworld` with `x34_prompt: "x2"` would be accepted. No real X3 or X4 item can get through (see point 2), and an invented item would fail I3, though only after being scored. The expected item SHA (872d499f…) is read from the items folder on ICE and is not pinned in code, so check that the copied file has this SHA.
- **N4. The gate does not detect duplicate score rows.** The last row for an item and arm wins: a contradictory duplicate placed first still passed. The scorer never writes duplicates, so this is theoretical.
- **N5. The old stopping rule is gone.** The a3835ff design cancelled the job if it had not started by 2026-12-16 12:00. The new design has no such line.

## 1. The smoke path

- **What it scores.** The 80 items rebuild from X2's frozen files to the same SHA. Each item equals its X2 source in every field except its ids. Over four models and both arms (640 renders), every prompt equals X2's own, holds neither goal line, and contains no action-rules paragraph. Only `absent` and `yn_absent` can be scored.
- **Crashes.** All 35 tests pass at this HEAD, including the mock end-to-end smoke with resume after a truncated file. The `pytest.log` in the v2 folder shows one failure, in the cue test; it does not reproduce at HEAD. All X34 modules parse under serve2's Python 3.11, and both sbatch files pass `bash -n`. I did not run the real tokenizers or weights.
- **Wrong passes.** I ran the readout on X2's real stored neutral scores for all four models: it passes, with 160 of 160 scores exactly equal per model. These corruptions each made it fail on the right criterion:
  - a dropped row, a truncated line, a NaN score, an extra row;
  - a 0.02-nat difference, a wrong item hash;
  - a missing tokenization file, run record, model folder or X2 file;
  - an over-long prompt, a commit mismatch.

  The duplicate row in N4 was the only one that passed.
- **`tokcheck` mode.** It loads tokenizers only and scores nothing. The two X3 items that would have failed it are gone: every rebuilt X3 item's success reply opens with `{"` and every error reply with `Error`. Both few-shot files match the committed copies, time is two hours, and output is written after each model.
- **Budget.** 20 minutes is ample against X2's measured rates.

## 2. Can an X3 or X4 item bypass the guard?

No. I offered it every record in the rebuilt X3 items, reserve and symmetric sets and in the X4 test and smoke sets, each as built and again with `x34_prompt` forced to `"x2"`. It accepted none. It also refuses an unlabelled X2 item, a rules-stated one and an empty file. The check runs before the output folder is created and before any model loads. The readout separately refuses any item outside the two identity parts.

## 3. Do the gate's five criteria match the design?

Yes. I1 to I5 in `smoke_readout.py` match x34_smoke_design.md §3, and all must hold for every model passed in (the sbatch passes all four). I4 adds a 64-token margin the design does not state; it is stricter, so harmless.

## 4. Are the responses accurate for my findings?

Yes. I checked each one:
- **B1, S1 to S6:** accurate. S1's fix rejects three candidates and keeps 439 pairs. For S5, the code now passes both histories' states and the test covers both variants; on the rebuilt X4 test items, Z is never in front (0 of 600) and every label and reply replays correctly. S6's `matrix_cells` does what it says.
- **Minor 1, 2, 3, 5, 7, 10, 11, 12:** accurate. **Minor 9:** accurate; failures now end 143 left and 157 right. **Minor 4:** accurately left open and listed under M9. **Minor 6 and 13:** correctly moot. **Minor 8:** accurate; tokcheck will measure it.

I did not check the responses to the methodological review, beyond seeing that the seeded swapped-object draw (R11) is in both builders.
