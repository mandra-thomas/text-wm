# F3: confirming implementation check (2026-12-11), verbatim

The implementation reviewer, on 872cf5b (run) and fbb7e3a (read), before any F3 score. Responses: `F3_belief_design.md`
section 12.2.

---

# F3 confirming implementation check

**Commits.** I ran things at 872cf5b. The branch then moved to fbb7e3a, which I only read. Each finding names its commit. The Slurm scripts, gate, probes and scorer are identical in both.

## BLOCKING

**1. Every main job would do no work, even when the gate passes (872cf5b and fbb7e3a).**
`pace/research/F3_gpu.sbatch:51` prints `g.get("problems", [])[:5]`. The rewritten gate stores `problems` as a dict, so the slice always raises, including when the dict is empty. The script reads that error as "gate not passing" and exits 0.

- *Evidence.* I ran the chain in mock mode with a gate that passed `qwen_block` and `olmo`. All three mains stopped with `KeyError: slice(None, 5, None)`, then "no work done", rc=0. A standalone test on two Python versions failed too, with an empty and a non-empty dict. With only that line changed in a scratch copy, the per-arm logic worked: `qwen_block` and `olmo` ran and the failed `qwen_plain` did not.
- *Consequence.* The chain spends the smoke, scores nothing, and reports every cell as "no scores: not run".
- *Fix.* Print `g.get("problems")` without slicing. Add a test that extracts this embedded check from the script and runs it on a file written by `gate.main`; no current test runs it.

## SHOULD-FIX

**2. At fbb7e3a, most chat cells probably cannot reach "distortion" or "mixed", whatever F3 finds.**
Those readings now need E2 "residual remains", on at least 20 failures whose neutral predicted success is at most 0.10, and no qualifier (1) (mean neutral success above 0.10 on near-certain-away failures). X2's stored scores (positive wording) already bear on both:

| Item set | Model | Mean neutral P(success) on failures | Failures at or below 0.10 | Likely outcome |
|---|---|---|---|---|
| TextWorld | OLMo | 0.35 | 3 of 331 | E2 not readable |
| ALFWorld | OLMo | 0.44 | 0 of 327 | E2 not readable |
| TextWorld | Qwen | 0.36 | 198 of 331 | qualifier (1) likely fires: "cause not isolated" |
| ALFWorld | Qwen | 0.83 | 46 of 327 | qualifier (1) likely fires: "cause not isolated" |

The OLMo rows are close to settled. The Qwen rows depend on which failures Qwen answers "away". F3 also averages in a reversed wording I have no data for, so this is a strong expectation, not a proof. `qwen_plain` has no X2 data.

- *Why now.* The rule may be right, but the outcome is foreseeable from data already read. "Cause not isolated" would then look like a finding when it was mostly fixed in advance.
- *Fix.* Put this table in section 10, say which cells can reach which readings, and decide before the freeze whether OLMo is worth about a third of the GPU budget. Do not loosen the rule to make cells readable.

**3. Two deliberate breakages still pass the tests (872cf5b).**
Of nine mutations run before you stopped me, seven were caught. Missed: removing the "neutral-line gap not above zero" check (`test_gap_not_above_zero...` accepts any "not assessable" status, and competence fails first), and selecting E2's subset on the averaged wording. Ten were not run.
- *Fix.* Assert the exact status in the first; add a case where the two wordings disagree for the second.

**4. Section 12.1 still contains the placeholder `IMPLCONF` (fbb7e3a).** Fill it before tagging.

## Status of my earlier findings 1–9

| Finding | Status | Basis |
|---|---|---|
| 1. Gate wall time | Fixed | Read; its test passes. 3.50 GPU-h worst case |
| 2. E2 yes-shift leak | Fixed | Ran at 872cf5b: the worlds that read "residual remains" no longer do, in either item set. A belief-only world with a success offset of up to 3 nats was not a false residual either |
| 3. X2 reproduction | Fixed | Read; test passes; "X2 reproduced: yes" end to end |
| 4. Gate job dies | Fixed | Read only; ICE behaviour not checked |
| 5. One bad cell | Fixed | Read; test passes |
| 6. Run and code checks | Fixed | Ran: the CPU script refused a dirty tree and changed code. Metadata check read; its test passes |
| 7. Tests | Mostly | See finding 3 above |
| 8. Literal rule | Moot | It no longer affects a reading |
| 9. Report | Fixed | Generated and read; tables align |

## Also checked, no problem found

- **Ran at 872cf5b:**
  - All 32 tests pass, in 310 s on a loaded machine.
  - `here_receptacle` is right on all 331 TextWorld and 327 ALFWorld failures.
  - Unit counts and the probe SHA match the note.
  - The analysis CLI ran at 10,000 draws and its checksums verify. With no gate file it wrote the "nothing read" report.
  - Planted worlds (belief only, direct, half, less, null, belief away) all read as designed.
  - A main rerun at a different commit is refused, as section 9 says.
- **Read only:** `Boot` weights, `Arr`, the E1 and E2 tests, the Holm family, `Cell.b`, NaN masking for the probes twins lack, and fbb7e3a's new `account()` and qualifiers. The fbb7e3a versions are unrun by me, so run the suite there on ICE.

## Verdict

**Do not freeze yet.** Finding 1 must be fixed and tested. It is one line, but without it the study collects no data. Finding 2 needs a written decision before the tag; 3 and 4 are quick. No further full review is needed once the suite and a mock smoke → gate → main pass at the final commit.

**Local runs.** My mutation run is killed and I have no F3 runs left. The tracked worktree was not touched. I did see a pytest run in the SYN worktree; it is not mine, so I left it alone.
