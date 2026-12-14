# Independent review of PA-SB (methods and implementation), 2026-12-14

Reviewer: a fresh subagent given file paths only (no conclusions), reviewing commit 644c397 on
`research/paperA-state-belief`. Saved verbatim below; the responses follow in a separate section at the end.

---

## PA-SB design review: methods and implementation (worktree agent-aefb4db46d704c9c2, commit 644c397)

**Verdict: not ready to freeze as it stands. It becomes ready after fixes 1 to 3. Fixes 4 to 12 should also go in before the main run.** None of the fixes needs GPU time. Only fix 4 (the prompt examples) needs a rebuild, and that rebuild is CPU only.

**What I ran.** The 10 tests in `tests/research/test_sb.py` pass. I also ran small simulations through `analysis.analyse_model` (scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/review/`). I wrote nothing into the repository.

### BLOCKING

**1. Registration is judged item by item, so a model that does not track the container can still count as registered.**
- **Where:** `analysis.py` 189–194; design section 6.
- **The problem:** All three criteria are read on one member of a pair. The two forced-choice orders, the polarity-balanced yes/no and the neutral outcome each rule out a letter bias or a yes-bias. None rules out a content bias. Take a model with a confident prior that "containers are closed", or any heuristic that ignores which member it is reading. It passes all three criteria on every failure and on no success. The cue gate does not catch this, because it guarantees balance between the two members of a pair; it says nothing about single items.
- **Shown in simulation** (`prior.py`). The planted truth was a pure hint: no goal effect where the state is tracked, 2 nats where it is not. Tracking was only at k1 and k2; elsewhere half the items carried a "closed" prior.
  - R_fail read "persists on registered failures".
  - D_fail read "smaller on registered failures".
  - The registered share was 0.31 at k4 and 0.32 at k8, with no tracking at all. That would falsely refute P2 ("not at k8, at most 0.2").
  - With the prior on every untracked item, the registered share sits at exactly 0.50 at k4 and k8.
- **Fix:**
  - Use pair-level registration as the primary rule: an item counts only if its partner (same world and condition) is also read on its own, opposite true side, by both forced-choice orders and the yes/no.
  - Keep the item-level rule as a sensitivity analysis.
  - Add this scenario to `simulate.py` and to the tests.

**2. D_fail and the R ratio pool k1 to k8, so registration is confounded with distance.**
- **Where:** `analysis.py` 202–211.
- **The problem:** Registered items sit mostly at k1 and k2, unregistered ones at k4 and k8. Any goal effect that changes with history length for an unrelated reason then shows up as a registration effect.
- **Shown in simulation** (`conf.py`). The goal effect depended on distance only (0.8, 1.4, 2.0 and 2.6 nats) and was identical for registered and unregistered items. On 3 of 3 seeds D_fail read "smaller on registered failures" (estimate −0.6 to −0.8 nats), and R_fail and R_succ read "persists".
- **Fix:**
  - Compute registered minus unregistered, and the ratio, within each condition.
  - Combine them with weights fixed in advance, over the conditions where both groups reach a minimum count.
  - Add this "distance-only" null to the planted tests.

**3. Section 12 is still a placeholder, and its reading was written before the numbers exist.**
- `POWER_TABLE` is unfilled, yet the "Reading" paragraph already concludes "200 worlds separate hint from override".
- The design says 20 simulated studies per cell; `simulate.py` defaults to 40.
- The "F2-like" ladder is described as "none beyond the statement", but `simulate.py` line 69 uses 0.3, 0.1, 0.03 and 0.02 at k1 to k8.
- **Fix:** rerun the power simulation after fixes 1 and 2, then fill the table and write the reading from it.

### MAJOR

**4. Half the members do not have their deciding evidence at distance k, and both prompt examples teach a shortcut.**
- **Where:** `items.py` 218–221 and 400; `sb_fewshot.json`.
- **Where the evidence sits:** The distance k is the distance of H's evidence only when the deciding step names H: close-type failures ("close H") and open-type successes ("open H"). In the other two kinds the deciding step names K. There, H's own evidence lies further back in the prefix.
- **A regularity the items share:** After the deciding step, H and K are always in opposite states, in every member. A model can therefore get every pair right from that step alone ("if it names K, invert its verb") without tracking H.
- **Effect on the tests:** Registered and unregistered failures are then also split by pair type.
- **The examples:** Both insert examples are of the K kind: "close cabinet" leading to success, "open locker" leading to failure. Both show the opposite-state regularity. Their stated distances of 3 and 5 steps are K distances; H's own evidence is 6 and 7 steps back.
- **Fix:**
  - Record for each item whether the deciding step names H or K, and the distance to H's last evidence.
  - Pre-specify the ladder and the R and D tests stratified by that.
  - Rebuild the examples so the verb is held fixed and only the object varies (for example open-type "open H" for success and "open K" for failure).
  - Add the "last H or K event, inverted if on K" rule to the reported rules, plus a combined cue control that can capture interactions (pairwise products or shallow trees, out of fold by world). The present linear combination cannot see this cue: section 4 already notes that it anti-learns.

**5. T1 reads "flat" at the floor and at the ceiling.**
- **Where:** `analysis.py` 346–349; the test at line 109 accepts this.
- **Shown in simulation:** zero registration reads "flat"; 0.99 at every k also reads "flat". P1 would then count as refuted.
- **Fix:** read "not assessable (floor/ceiling)" when the largest share over k is below 0.1 or the smallest is above 0.9, and allow "flat" only inside a stated middle range.

**6. Registration in the stated and inference conditions is zero or missing by construction.**
- **Where:** `prompts.py` 115–122.
- **The problem:** The yes/no state questions are not scored in the stated condition, and the inference condition has no Study 2 units at all. With the real set of scored questions, `registered_share|stated` comes out exactly 0 (checked). Design section 6 says both conditions are "reported separately".
- **Fix:** either score the two yes/no state questions (and, for inference, the forced choice) in those conditions, which is cheap, or remove those keys and say registration is not read there.

**7. The minimum of 30 is not applied to unregistered successes, although the design and predictions say it is.**
- **Where:** `analysis.py` 309.
- **Shown in simulation:** with only 9 unregistered successes, R_succ read "persists".
- **Fix:** make the code and the text agree before freezing.

**8. The "applies the fact" criterion uses the same question as the contrast, and the nats reading depends on the baseline.**
- **Where:** `analysis.py` 192, 210–211, 218.
- **Shared noise:** The swapped and neutral lines both omit the object, so their item-level quirks plausibly co-vary. Selecting neutral "No" then selects low swapped scores, which biases the goal effect on registered failures upward, toward "persists".
- **Baseline dependence:** Registered items sit at extreme log-odds, where equal nats mean tiny probability shifts.
- **Fix:**
  - Pre-specify two sensitivity analyses: the inference readout (action-free, polarity-balanced) as the application criterion, and forced-choice-only registration (`goal_fc_only_registered` is computed but never labelled).
  - Add a comparison matched on baseline (strata of swapped-line log-odds).
  - State in advance how to read a disagreement between nats and probability.

**9. The planted-effect tests use idealised data and cannot catch fixes 1, 2 and 6.**
- **Where:** `simulate.py` 35–63.
- **The problem:** The simulator emits every question in every condition, centres unregistered beliefs at 0, and has no pair types.
- **Fix:** generate rows from `prompts.units`, and add the content-prior, distance-only and type-dependent scenarios.

**10. Jobs are hard to resume safely before the deadline.**
- **Resuming on another card fails:** `x1._run_meta` (`x1.py` 485) refuses to resume when the GPU name differs. The small-model constraint allows L40S, H100 or H200, and the large one A100-80GB, H100 or H200. A timed-out job that is resubmitted onto another card type exits at the very first step, the already-complete practice rerun.
- **Wall times are not from the smoke:** `PA_submit.sh` line 82 computes them from `cost.estimate(plan)` with the default rates, not the smoke's measured timing (contrary to design section 7).
- **Fix:** have `sb.score` write a run record that stores the GPU without comparing it (or pin the resubmission to the first card). Call `cost.estimate(plan, Path(ROOT))` and add a margin.

**11. The belief-consistency decomposition has no decision rule.**
- Design section 1 promises to separate four failures. The existing-evidence note lists "a decision rule fixed before data" as missing. The audit's claim 5 asks for item-level outcome shift against belief shift, with the action-shown check as a gate.
- The analysis gives only secondary results with no labels.
- **Fix:** either pre-specify the decomposition and its rule, or downgrade Study 2 to descriptive in sections 1 and 10.

**12. Several predictions have no operational test.**
- P2: is it judged on the point estimate or the interval?
- P3: the "smallest in the stated condition" clause is tested only as stated minus k8.
- P6: "above zero at every distance": by point estimate or interval?
- P7: no test is defined.
- **Fix:** write an interval rule for each.

### MINOR

13. **Practice gate safeguards.**
    - A non-neutral line scored on practice items is recorded as a problem but does not block release (`gate.py` 67 and 90–91).
    - The evaluation stage does not check the gate's `synthetic` flag (`score.py` 63–70).
    - Fix: make the first a failure and require `synthetic` to be false on real runs.
14. **Practice items are never cue-gated.** Run `cues.py` on them with `--min-pairs 48` and report the result.
15. **The partition-overlap check can never fire.** `WorldSpec.key()` hashes the split and the seed (`x2/world.py` 60). Hash the content without them instead.
16. **The committed local evidence does not hang together.**
    - The build report gives items SHA-256 `8d245f…`, while the cue-gate file gives `65fe9d…`.
    - The gate file's layout is not what `cues.py` writes (`combined` against `combined_logistic_out_of_fold`; no provenance).
    - The design says 24 local practice worlds; the job builds 48.
    - k8 histories run 10 to 19 steps, not 10 to 18.
    - Fix: regenerate with the committed code and commit the raw outputs.
17. **The inference statement points away from the truth on every item.** Its first state word gives an AUC of 0.0. Say in advance that inference accuracy below chance is read as the model being captured by the word, and report results by statement order.
18. **Counting rules are left out of the gate.** The counts of opens or closes of H separate pairs at AUC 0.68 at every distance and are reported but not gated. Design section 3's "how often it is named carries no information" is true of mentions, not of these counts; qualify it.
19. **`reason.py` has gaps.** It does not check the GPU, does not check the thinking-on template or tokenization, and does not record the Yes/No probability mass. `scorer.close()` is not in a `finally` block. It re-tokenizes decoded text, which may not match the generated tokens. Also report results split by `closed_by_model`, since a 384-token budget likely forces most think blocks closed.
20. **Shell scripts.**
    - A failure of the Python inside the process substitution in `PA_submit.sh` (79–89) becomes "nothing submitted" with exit 0. Capture its output first.
    - The `git describe --exact-match` tag check can return a different tag on the same commit. Use `git tag --points-at HEAD | grep -qE`.
    - The build refuses to rerun once `items_eval.jsonl` exists, even if it died before the cue gate.
    - The `sub VAR=... -- args` helper and the `--export=ALL` handling are correct.
21. **Analysis safeguards.**
    - It does not check `DONE.json`'s items hash, commit or synthetic flag.
    - Holm runs over the assessable tests only, while the design says four.
    - The minimum of 30 counts items, not worlds (one world can give 4 failures). Add a minimum number of worlds.
    - The 0.75-per-order threshold makes comparisons of registered share across models (P7) depend on calibration. Report shares at several thresholds or the pair-level forced-choice AUC.
22. **Audit flag 8 is not met.** State the normative reference: zero by construction here, since both task lines name H and outcomes are balanced regardless of line. Also report swapped minus neutral, not only aligned minus neutral.
23. **The outcome question can be read as "does this complete the task" under the aligned line.** This is the CE-41-type risk; the inference question only partly addresses it. Add it to the limits.
24. **Plan names are reused for question sets.** `score.py` defaults to `--plan minimal`, which drops the action-shown belief question under the goal lines, while every cost plan uses the "preferred" question set. Rename the question sets.

### Checked and found correct
- Sign handling for the two forced-choice orders (open-first, closed-first), the polarity-balanced yes/no and inference readouts, and unit keys.
- The statements in the stated and inference conditions are true for both members and use the same characters within a pair.
- The pair members differ only at the deciding step, and no later step names H or K.
- The practice stage scores the neutral line only, and the gate is written before any evaluation unit can be scored, keyed to these items and this commit.
- `DONE.json` is written atomically, and only when every expected unit is present and finite.
- Gemma's generation-suffix check in `template_reply`, the thinking-off ending check, and OLMo's context check (about 1,500 tokens against 4,096).
- Cost totals match the design table: 2.47, 8.87 and 17.46 GPU-h.
- The predictions file's SHA-256 matches the design note.

---

## Responses

All three blocking and nine major findings are fixed. All the minor findings are fixed too; findings 17, 18 and 23
are handled by text in the design note. Every fix is in the commit after 644c397, and the design note
(`paperA_state_belief_design.md`) and predictions describe the revised code.

**Blocking**

1. **Fixed.**
   - The pair rule is now primary (`analysis.Data.registration`). An item is registered when it and its partner both
     report the state (both forced-choice orders at p ≥ 0.75, and the polarity-balanced yes/no on the true side) and
     both predict the true neutral outcome.
   - The item rule is kept as a labelled sensitivity.
   - `simulate.rows` gains a content-prior scenario. Its test checks a registered share of 0 at k4 and k8, and that a
     planted "vanishes" is still read.
2. **Fixed.**
   - The registered and unregistered comparison, the ratio and D now run within condition and pair-type strata.
   - Eligible strata (at least 5 and 5 items) and the weights $n_r n_u/(n_r+n_u)$ are frozen on the full data
     (`analysis.eligibility`).
   - A distance-only null scenario and its test are added. It reads neither "smaller" nor "vanishes".
3. **Fixed.**
   - The power simulation was rerun on the revised code, with a 30% content prior and 20 simulated studies per cell.
   - The table and its reading are written from the output (design section 12; raw output in `PA_SB_local_build/`).
   - The F2-like ladder is now described by its actual values ("short range only").

**Major**

4. **Fixed.**
   - Items record `deciding_step`, `deciding_names_H` and `h_evidence_distance`.
   - Comparisons are stratified by pair type, which fixes which member is H-kind. The registered share is reported by
     pair type.
   - Both insertion examples now show the deciding step on H itself (open H 3 steps back for success, close H 5 steps
     back for failure).
   - The K-inversion rule and an interaction combination are added to the reported cue rules.
   - The design states that "registered" covers tracking either container's deciding event (section 14).
   - I did not use the suggested "verb fixed, object varies" examples. A failure example of the K kind would still
     demonstrate the inversion.
5. **Fixed.** T1 reads "not assessable" when the registered share lies outside 0.1 to 0.9 at every distance. A test
   checks this at the floor and at the ceiling.
6. **Fixed.** The stated and inference conditions now score the forced choice in both orders and both yes/no state
   questions. Units per world are 92 on practice and 180 on evaluation, and the costs are updated.
7. **Fixed.**
   - Every registration test needs at least 30 registered and 30 unregistered items over the eligible strata, and
     registered items from at least 15 worlds (finding 21).
   - The text matches the code.
8. **Fixed.**
   - The inference rule (pair rule with the action-free inference question as the application criterion) and
     baseline-matched strata (tertiles of the swapped-line log-odds) are labelled sensitivities.
   - A scale check is stated in advance. A probability-scale interval on the other side of zero marks a label
     "scale-dependent".
9. **Fixed.** The simulator emits exactly `prompts.units`, for paired items of both types, with the content-prior and
   distance-only scenarios.
10. **Fixed.**
    - `sb.score.run_meta` records the GPU per job and does not compare it, so a resume on another allowed card works.
    - `PA_submit.sh main` sizes jobs with `cost.estimate(plan, ROOT)`, which uses the smoke's measured timing, plus
      the 1.3x margin and 0.1 h.
11. **Fixed by downgrading.** Study 2 beyond registration is a pre-specified descriptive decomposition. Only P6 and P7
    attach interval rules to it (design sections 1 and 10).
12. **Fixed.** Every prediction has an interval rule (`predictions.py`). The new SHA-256 is in the design note, and
    the superseded one is named.

**Minor**

13. **Fixed.** A non-neutral line on practice blocks both studies (tested). The evaluation stage refuses a gate whose
    `synthetic` flag is not false.
14. **Fixed.** The build writes `gates/cue_report_practice.json`.
15. **Fixed.** The overlap check uses `content_key`, a hash of the world without its seed and split.
16. **Fixed.** The local evidence is regenerated with the revised code: the raw build report, the cue gate as `cues.py`
    writes it, and the power output.
17. **Fixed by text.** The design note states how a below-chance inference AUC is read. Outcome AUC by statement order
    is reported.
18. **Fixed by text.** Design section 3 is qualified: the counts of opens and closes carry outcome information.
19. **Fixed.** `reason.py` now:
    - checks the GPU and the thinking-on markers and ending;
    - keeps the generated ids (no re-tokenization);
    - records the Yes/No mass;
    - closes the scorer in `finally`.

    The share of items whose block the model closed itself is reported. The split of results by that flag is left
    for the analysis note, since the reasoning condition is in the expanded plan only.
20. **Fixed.**
    - The plan is computed and captured before any submission, and a failure stops the script.
    - Tags are checked with `git tag --points-at HEAD`.
    - A build may resume until the cue gate exists.
21. **Fixed.**
    - The analysis refuses `DONE.json` files whose items, commit or synthetic flag do not match the practice gate.
    - Holm runs over all four tests (a test that is not assessable enters with p = 1).
    - A minimum of 15 worlds is added.
    - Shares are reported at p ≥ 0.6 and 0.9, and P7 uses both.
22. **Fixed.** The normative reference (zero by construction) is stated. Swapped minus neutral is reported.
23. **Added** to the limits.
24. **Fixed.** The question sets are renamed "full" (the default for every plan) and "core" (a budget fallback).
