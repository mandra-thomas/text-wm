**Verdict.** I found no bug that would corrupt a score or flip a sign, so nothing is BLOCKING.

- **Raw-history rung.** The prompt, models, revisions and template settings match X2's. `git diff 3b3bee3..HEAD` touches no X1, X2, logodds or families code, and all four `run_meta` files match on revision, few-shot SHA and items. Running the analysis on X2's real scores gave the expected values: Qwen effect 13.49 nats, OLMo 0.297, and Llama and Mistral AUCs equal to X2's own metrics. The stored-score mapping and sign are therefore right.
- **Blocks and replay.** No block leaks the task line. The replayed state agrees with the text on all 1,216 items (0 disagreements), and Km is identical within all 331 pairs.
- **Tests and frozen inputs.** All 37 tests pass with `W3_X2_ITEMS`, and `frozen --check` passes.

The weak points are the tests (21 of 23 mutations survived), provenance checks in the analysis, a Bonferroni level that loosens when a model is incomplete, and Slurm dependencies that are not written down. Fix 1–7 before the tag.

**Findings**

1. **SHOULD-FIX – planted tests do not pin the estimands** (`tests/test_w3.py:152-330`). I mutated a scratch copy and ran the fixture tests; a control mutation confirmed the copy is what runs. Only "bootstrap off" and "reproduction negated" were caught. Surviving mutations:
   - **Estimands:** κ_F, κ_K and κ_Q divided by raw history instead of the matched block; κ_K using F's reading gates and zone interval.
   - **Intervals and p-values:** primary zone or residual using the 95% interval; info (Holm) sign flipped; `info_K` p taken from F; world clustering broken.
   - **Loading:** aligned/swapped swapped in `L0_X2`; missing L0 or duplicates ignored.
   - **Other readouts:** sign-change direction reversed; "known" subset flipped; matched-block mass ignored; rho_P against L0; rule gain zeroed.
   - **Gate:** completeness, GPU, mass, missing tokenization record and secondary-OK checks each removed.

   Cause: the synthetic data give L0, Km, Qm and Fm the same effect, κ_K is asserted only when equal to κ_F, and `load_model` and Holm p-values are never tested.
   Fix:
   - plant distinct effects (e.g. L0=2, Fm=1.5, F=0.75, Km=1, K=1) and assert point estimates;
   - cover `load_model` with small files (aligned≠swapped, one missing, one duplicate, one wrong hash);
   - assert info p-values, up/down shares and the known split;
   - add two models with different data, and one failing gate case per criterion, including secondary-only (`pass` true, `run_secondary` false).

2. **SHOULD-FIX – Bonferroni level depends on which jobs finish** (`analysis.py:340-345`). The claim set is built from complete models only. I marked OLMo incomplete and the level fell from 99.17% to 98.33%, so an unfinished job narrows Qwen's intervals. The claim set needs only X2's stored scores, so it is knowable now. Fix: compute n_claim from X2's L0 scores for all four models (2), and report an incomplete claim model as "not read" without shrinking the family. Apply the same to Holm.

3. **SHOULD-FIX – analysis does not verify provenance** (`analysis.py:62-92`, `main`; `w3_cpu.sbatch`). It never reads the main runs' `run_meta.json` or `gate.json`. Nothing checks that scores came from the tag commit, the pinned revision, an L40S, the full run (`limit` 0) and non-mock mode, and metrics.json records none of it. `w3_cpu.sbatch` also allows HEAD to differ from the tag in analysis code. Fix:
   - load each `run_meta`, treat a commit, revision, gpu, items, design-sha or synthetic mismatch as a "problem" (incomplete), and write it and the gate verdict to metrics.json;
   - report gate-dropped models as "not run (gate)", as §9 promises; they now appear only as "incomplete (14564 missing)";
   - add the GPU script's "HEAD differs outside notes/" guard, and set the metrics `synthetic` flag.

4. **SHOULD-FIX – chain dependencies unspecified, with two traps** (no submit script; neither sbatch sets `-t`, `-p` or `--nice`).
   - **Smoke → gate.** The smoke exits 1 if any model fails (`w3_gpu.sbatch:55-60`). With `afterok`, a Llama or Mistral smoke failure stops the gate running, contradicting §9 ("otherwise they are dropped"). It must be `afterany`.
   - **Failed gate.** Mains on `afterok:gate` sit as DependencyNeverSatisfied, and the `afterany` analysis waits behind them while the owner is away. Use `--kill-on-invalid-dep=yes` on the mains.

   Also: `W3_WALL_A/B` (hours) are hand-typed separately from `-t`, so the cost rule can check a wrong limit; and `R/logs` must exist before `sbatch`, because the script's `mkdir` runs after Slurm opens the output. Fix: commit `pace/w3_submit_chain.sh` (like F3's) that makes the log folder, derives `-t` and `W3_WALL_*` from one variable, and encodes the dependencies.

5. **SHOULD-FIX – resume refuses after a notes commit** (`w3_gpu.sbatch:34-37` with `x1._run_meta`). The main job accepts a notes-only descendant of the tag, but `_run_meta` requires the same commit. If the ICE checkout moves between a killed main and its retry, both models exit "resumed with a different commit" and the only retry is spent. After a re-tag, the old `smoke/` folder also makes the smoke refuse. Fix: require HEAD == tag in every mode, and have the submit script move any old `smoke/` and `gates/` aside.

6. **SHOULD-FIX – §6's outcome-to-interpretation table is not implemented.** The report prints three readings and no interpretation, so the mapping would be done by hand after seeing data. Fix: add a function returning the row label or "no named interpretation", test every row, and print it. Note that the table has no row for (kept or larger) with residual "not determined" or "negative"; state that it falls to "any other combination".

7. **SHOULD-FIX – a reversed effect reads "removed"** (`analysis.py:217`). `zone([-2,-1])` and `zone([-3,0.1])` both return "removed". Fix: add "reversed" (upper bound below −0.25), list it as a zone when an interval crosses −0.25, or at least flag it. Put it in §6 before freezing.

8. **MINOR – swapped-line mass never checked** (`analysis.py:245`), though g uses the swapped line. X2's swapped medians are about 1.0; the new blocks are unknown. Add "swapped" to the lines for c≠L0, keeping L0 at X2's rule.

9. **MINOR – resume loses a unit if the last line is complete JSON without a newline.** `_read_jsonl` keeps it, `_append` joins the next record to it, and both become unreadable (reproduced). Rewrite the file when it does not end in "\n".

10. **MINOR – gate leaves no verdict on other exceptions** (`gate.py:118`). Only SystemExit is caught; a malformed row or missing file raises, so an older gate.json survives. Delete `--out` at start and catch Exception → `pass: false`.

11. **MINOR – bootstrap p can be exactly 0** (`analysis.py:194`), printed as "0.0000". Use (k+1)/(B+1). The report also prints the nat-difference p beside the ratio without naming its hypothesis.

12. **MINOR – report narrower than §7.** d_z, probability shift and answer-change shares have no intervals in the table (metrics.json has them); probe accuracy is missing.

13. **MINOR – claim versus coverage.** §4 claims state agreement on all 1,216 items; the test covers the 662 scored (the claim is true, per my run). The Km leakage test asserts only `kt <= kf`; equality holds for all pairs, so assert it.

14. **MINOR – environment activation.** W3 calls `serve2/bin/python` directly, skipping `activate_serve`'s `LD_LIBRARY_PATH` nvjitlink fix that X2 and X2N used. The smoke will show a problem; `module purge` or that line removes the risk.

**Checked and fine:** goal-effect sign, AUC direction, one shared world draw, residual and mass logic, offline HF variables, colon-separated model list, stack assertion, X2 paths on ICE, gate reads no effect. Time projection is sound: smoke prompts average 2,743 characters against 2,784 for the full run, and NaN timing fails closed. `frozen --check` (about 1 minute) plus about 80 s of bootstrap fits a short CPU limit.
