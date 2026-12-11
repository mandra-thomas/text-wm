<!-- Confirming implementation review of F1 version 2, by the same reviewer agent; saved verbatim. Responses: f1_coherence_design.md, section 14. -->

# Confirming implementation review of F1 version 2

**Verdict: ready after the listed fixes.** I found no blocker and no error that would bias a primary estimate. Fix S1 and S2, extend the tests (S3), and fill the two placeholders before the tag.

**What was reviewed.** The files changed while I was reviewing. This review covers the uncommitted working tree on top of 95ffbd4: `analysis.py` ade86e5, `report.py` fa37681, `tests/test_f1c.py` 8ab258a, `f1_power.py` 9e3a725 (SHA-1 prefixes). **Freeze exactly these, or have later edits checked.** The unchanged test file gives 29 passed, 1 skipped.

**Not checked:** ICE, real tokenizers, and the TextWorld builder test (I read 178 finished worlds instead).

## SHOULD-FIX

### S1. The job script allows a commit that the analysis then refuses
**Where:** `pace/f1_gpu.sbatch` lines 41–44; `analysis.py`, `main`.

The main job may run at a notes-only descendant of the freeze tag. `run_meta.json` then records that commit. The analysis job passes `--commit "${TAG_COMMIT}"`, and any other commit raises `SystemExit`. If someone pulls a notes commit, such as the run record, into the ICE checkout while the mains are queued, all scoring completes and **no report is written**, with nobody watching. `x1._run_meta` would also refuse a retry.

The check is also all-or-nothing. One model with a wrong commit, a wrong items SHA or a mock flag aborts the report for all four.

**Fix:**
- Delete lines 41–44 and require `HEAD` to equal the tag for the mains too. This matches section 12.
- In `analysis.main`, turn each per-model refusal into a status row ("refused: reason") and continue with the other models.

### S2. The model selection rule contradicts section 5 and makes the S label circular
**Where:** `analysis.py`, `reading_for` (`used = [...]`); design sections 5 and 7.

The summary now averages only models whose own S label is positive, and then tests whether S is positive on that average. The "S positive" label is close to guaranteed, yet it is one of the eight confirmatory tests. N0 and R are averaged over the same selected models. Section 5 still says that which models are read "is decided **only** by X2's competence gate". The selection is pre-specified and the dropped model is visible in the report, but it is selection on an outcome, which the shared brief forbids.

**Fix:** compute S, N0 and R over every model that passes the gate. Use the S-positive subset only for the two shares, where a ratio needs it. If the current rule stays, correct section 5 and say that "S positive" is a selection criterion, not a confirmatory result.

### S3. The tests miss errors in the rules that gate the readings
**Where:** `tests/test_f1c.py`.

I planted one bug at a time and ran the whole file. **Caught:** wrong cells (S, N0, line fit), yes/no and full score swapped, the competence line swapped, Holm removed, the every-model rule for "not material" removed, the sign of "R negative", and the share inverted. This is a large improvement on version 1.

**Not caught:**

| Planted bug | Consequence if it happened |
|---|---|
| per-model Holm dropped | per-model labels too liberal, and these now choose the used models |
| every-model rule for "most" dropped | "coherence" read when one model does not show it |
| perception thresholds lowered to 0.40 and 0.35 | a near-chance manipulation check passes |
| yes-plus-no mass rule set to zero | an unusable check passes |
| sign of the probability shift reversed | wrong sign in the report table |

Most of these ran on the current files; the cell, readout, competence, Holm and per-model Holm cases ran on the version one edit earlier, and the "R negative" and inverted-share cases on 95ffbd4. The baseline passed each time. By reading, two more would pass: "perceived by any model" instead of all, and the full score using the yes/no gate.

**Fix:** five short tests.
- Task inference at about 50% correct must not be "perceived".
- `first_mass` of 0.3 on the check arms must not be "perceived".
- One model perceiving and the other not must give a manipulation-failed code.
- The "most" label must fail with one member's share at 0.5.
- `per_world` must return the right sign of `prob` on a hand-set case.

## MINOR

- **M1. The note's order and the code differ for disagreement.** In `account`, `models_disagree` replaces the code even when the manipulation failed. Section 8 puts manipulation failure second from the top. Check `perceived` first, or state the order.
- **M2. A slightly wrong sentence.** With both shares "not material", N0 positive and R undetermined, the code is `present_without_fit`, which says "how much fit adds is not determined". Both shares are determined there. It errs on the cautious side.
- **M3. Promised output is missing.** Section 7 promises labels for models that fail the gate. They are in `metrics.json` (`all_models_descriptive_yn`) but not in the report. The comment there says "unadjusted", but they are Holm-adjusted across all scored models.
- **M4. Submission settings are not written down.** `--kill-on-invalid-dep=yes` appears only in section 14. Put the exact commands in the run record, including `F1_LIMIT=8`, `F1_JOB_LIMIT_H=2.0` and `F1_CAP_LEFT_H=4.5`. The example in `f1_gpu.sbatch` says 10 worlds and the note says 8; the smoke and the gate must use the same number.
- **M5. A re-tag needs a fresh smoke folder.** `_run_meta` refuses to resume at a different commit, so after a permitted re-tag the old `smoke/` directory must be moved first.
- **M6. Placeholders.** `POWER_TABLE` and `BUILD_REPORT` are still unfilled.

## Two problems I found that are already fixed

1. In 95ffbd4 the "coherence" reading could not be reached at 300 worlds: 0 of 60 simulations of pure coherence. With the "most" label, it is now reached in 40 of 40, at both strong and weak effect sizes.
2. In the intermediate version, a line-fit share that was material with an own-object share **not determined** was read as "does not add a material share". With a true fit share of 0.30, this false null appeared in 7 of 40 simulations, and in 18 of 40 at weaker effects. The new code `fit_shown_share_undetermined` and its test fix it. The note's table matches.

## Checked and found correct

- **Cells and shares.** S, N0, R, line fit and the pursue-nothing contrast match section 6, including the identity linking R, N0 and line fit. Both shares match their formulas. The full score, which has only actions on P, uses the right subset.
- **Labels.** Margins, intervals, alphas and the two Holm families (eight and three tests) match section 7.
- **Account table.** It covers every label combination and, apart from M1 and M2, matches section 8. "Not coherence" needs both shares not material, N0 and R positive, the pursuit perceived and the fit judged.
- **Items (178 worlds, all built).** Hashes match and now cover the task lines. In the 61 I compared in detail, pursuing histories have equal length and differ only in the object and target lines, the history is identical across the three actions, and no example object is used. The word-overlap prediction is exactly +4, 0 and −4 for own, neither and other.
- **Arms.** 99 records per world, so 29,700 per model, as section 12 says. Resume does not double count.
- **Gate.** It deletes any old result first, fails closed, and records mass without failing on it. On L40S I project about 1.3 h per main job, against a threshold of 1.6 h.
- **Job scripts.** L40S only; X2's environment activation is used correctly, with the cache paths set after `_common.sh`.
- **Report.** It renders with no scores, an empty model, an incomplete model, only degenerate models, a model that passes the gate without the effect, and a mix. `metrics.json` is strict JSON.

## Verdict

**Ready after the listed fixes.** S1 is the one that could lose the result while nobody is watching. No further full review is needed if the fixes stay within S1–S3 and M1–M6.

