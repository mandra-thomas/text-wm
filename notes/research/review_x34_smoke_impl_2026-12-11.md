<!-- Independent implementation review of commit a3835ff, saved verbatim. Responses: x34_smoke_review_responses_2026-12-11.md -->

# Implementation review: X34 measurement smoke and X3/X4 foundations (a3835ff, 2026-12-11)

I reviewed the files listed in the brief against x34_smoke_design.md, x34_crossenv_rules.md and x34_design.md. I edited nothing in the repo and submitted no jobs. Scratch scripts are in /private/tmp/claude-501/s/713173697456/scratchpad/x34review/.

**Verdict: one BLOCKER, and it is about protocol rather than code.** The smoke would score the rules-stated arm before the engine audit that the frozen rules require. I found no bug that would crash the GPU smoke or give wrong scores, provided the operational items in S2 and S3 are handled. I found no path by which the smoke can score or reveal a treatment contrast. The CPU tokenization job will certainly fail as built (S1).

---

## BLOCKER

**B1. The smoke scores the rules-stated arm before its required engine audit.**
- **Where:** `smoke_items.py:82-87` builds parts `rules_tw` and `rules_alf` (20 pairs each). `score.py:item_messages` renders them with the ALFWorld and TextWorld paragraphs.
- **Why it is wrong:** x34_crossenv_rules.md §2 (frozen) says of the engine audit: "**Before any score of the arm or stage**, it is run on every step of every history, twin, mention-matched failure and example, and on every test action". It also says a paragraph revision must be logged "before any score". x34_milestones.md lists that audit for ALFWorld and TextWorld (M12a) as "designed only". The frozen rule has no exception for the neutral line. x34_smoke_design.md §3 calls these parts safe ("neutral line only") and does not mention the audit.
- **What the violation costs:** if the audit later forces a paragraph revision, scores already exist under the old paragraph.
- **How to verify:** read frozen §2 ("Engine audit"), then M12 and M12a in the milestones. No ALFWorld or TextWorld paragraph rule function exists in wf/research/x34/; only `tau_items.rule_works` and `babyai.rule_works` do.
- **Fix, one of:**
  - (a) drop `rules_tw` and `rules_alf` from the smoke file. This is cheapest: I1 to I4, the X3/X4 readings and the X2 identity check are unaffected, and rules-arm cost can be projected from the identity parts;
  - (b) run the audit first;
  - (c) log a dated deviation before submitting.
- If (a), also edit `MAIN_PASSES` in smoke_readout.py. Otherwise its `rules_*` terms silently contribute 0 h to the projection (`seconds_per_pass_median or 0`).

---

## SHOULD-FIX

**S1. The CPU tokcheck job will fail (`pass: false`, exit 1) because of two X3 items.**
- **Where:** `tau_items.py:225-231` (`mf_success`) and `score.py:98-102`.
- **Cause:** for `x3m_18ff3fa203322073` (evelyn_patel_7348, #W6023202) and `x3m_5fc80ac3913b1366` (mia_jackson_2250, #W6236251), the counterfactual "success" reply of the mention-matched failure is `Error: Insufficient gift card balance to pay for the new item`. Both are pending-family pairs paid by gift card. In the failure history the first swap B spent the card, so with the status check bypassed the call still fails.
- **Consequence 1:** the check that `{"` opens every o_plus fails on both items. I ran `tokenization_checks` with a stub tokenizer and got 6 problems (2 items × 3 non-yes/no arms), `ok: False`. The check is on literal text, so any real tokenizer gives the same result. tokcheck therefore fails for the three models that run X3.
- **Consequence 2:** these failures are determined by two facts (status and balance), not by status alone, which departs from design §4.2. Their labels are still correct.
- **Scope:** neither item is in smoke_items.jsonl (checked), so the GPU smoke's I2 is unaffected.
- **Fix:** in `build_order`, reject a candidate whose `mf_success` starts with "Error" (try the next j or variant), or drop the two pairs. Rebuild X3. Regenerate smoke_items.jsonl if the selection changes, and re-record the SHAs. This is worth doing before the freeze because it changes the X3 item set.

**S2. The few-shot files are neither pinned nor required to exist.**
- **Where:** `score.py:44-50` (`fewshots`) and both sbatch files (`--fewshot-dir "${R}/items"`).
- **Why:** a missing file is silently skipped. The smoke would then die with `KeyError: 'tau'` (or `'babyai'`) only after loading weights, once per model. A different file would be used without complaint: its SHA is recorded in run_meta but never compared, it is not one of the keys `_run_meta` checks on resume, and the readout does not look at it. `/storage/ice1/2/1/gmat3/research/X34` does not exist yet, so the copy is a manual step.
- **Fix:** point `--fewshot-dir` at the tag-frozen `wf/research/x34/` (byte-identical to the built files: 9c2a06dc… and f30c3d81…), and raise if either file is missing.

**S3. `logs/` must exist before `sbatch`.**
- **Where:** `#SBATCH --output=logs/...` in both sbatch files. `logs/` is git-ignored and absent from a fresh clone, and the script's own `mkdir -p logs` runs too late.
- **Why:** Slurm normally fails a job with no output when the log directory is missing. I did not test this on ICE.
- **Fix:** put `mkdir -p logs` in the submission instructions.

**S4. The readout crashes on a truncated score line, so a killed run may produce no gate.json.**
- **Where:** `smoke_readout.py:45` (`_rows`).
- **Verified:** I truncated scores.jsonl mid-line and the readout died with JSONDecodeError. The scorer's resume path does tolerate this through `x1._read_jsonl`.
- **Why it matters:** x34_smoke_design.md §8 promises that a partial run is still read out.
- **Fix:** skip undecodable lines in `_rows`, preferably without rewriting the file.

**S5. The X4 cue-balanced variant breaks the rule that Z is never in front in any state of either history.**
- **Where:** `babyai.py:435-440`. `choose_swap(..., mstates)` receives only the failure's states. That is enough for the designed variant, where the failure extends the twin. In the balanced variant the twin's own path (`tstates`) is never checked.
- **Verified** by replaying every built item on the engine. Z is directly in front during the twin in **6 of 300** balanced test pairs and **2 of 50** balanced smoke pairs (`x4t_smoke-balanced_BabyAI-PutNextLocal-v0_3000067` and `x4t_smoke-balanced_BabyAI-PutNextS7N4-v0_3000015`). The designed files have 0.
- **Why the tests miss it:** `test_x4_swapped_object_never_in_front` runs only the designed variant.
- **Smoke impact:** none on validity, because only the neutral line is scored. It must be fixed before the balanced set could be adopted.
- **Fix:** pass `tstates + mstates`, and run the test on both variants.

**S6. The model × environment matrix cannot be filled from `analyse_env` output (before the X3/X4 freeze; not the smoke).**
- **Where:** `analysis.py:analyse_env` and `matrix`.
- **Why:** `x1.analyse` gives real per-model readings only to models in the primary set. With `primary_override` set to the claim set, a gate-passing model outside it gets `"c1": "descriptive"`. Frozen §4 requires per-model readings "over every cell that passes its own gates … whatever the claim set's size". With an empty or one-model claim set the matrix is the main result, and it would come out mostly "descriptive".
- **Fix:** make a second call per environment with the override set to that environment's own gate-passing models, and say how Holm applies.

---

## MINOR

1. **Analysis, C1 label** (`analysis.py:133`). "Shift on average, not in every model" gets no engine-span suffix. Frozen §5 step 4 applies the span to any "shift" label. Verified: with BabyAI unreadable the label omits "within the readable engine families only".
2. **Analysis, readability.** `leave_one_out` passes `claim_fn` every entry flagged `readable`, including those reading "no competent model", while `outcome_k` excludes them. In the run-level job, readability should come from each environment's own gates, not from a call made with the claim-set override.
3. **Analysis, `passes("tau", ...)`.** It accepts a dict with only one family, so a pending-only X3 would pass the two-family gate silently. It should require both keys.
4. **Analysis, missing pieces.** Not implemented: the C2-set rule, the step 6 robustness rule, and X3's decoy "binding" flag. The milestones disclose step 6 but not the other two. X2's `swap_unmentioned` returns 0 items on X4 unless stand-in failures are added first (with them, 50 pairs).
5. **Readout provenance.** `smoke_readout` does not check run_meta (items SHA, commit, GPU, `synthetic`), nor score-row `item_hash` against the items. gate.json's `commit` is the readout checkout's, not the scoring run's.
6. **Cost projection.** `seconds` is per score; an R1 pair score is two forward passes and an R2 score is one. A median over that 50/50 mix lands at the boundary between the two, so use the mean. X3's count should be 878 items, not 884. x34_smoke_design.md §8's "about 870 passes" is really 874 scores, or about 1,234 passes.
7. **tokcheck time limit.** It writes its JSON only at the end and has a 1 h limit. Extrapolating from X2's gate rate (about 1.1 ms per encode), I estimate 30 minutes or so, with X3's roughly 7k-token prompts dominating. Use 2 h, or write per model.
8. **OLMo-2 on X4 is close to its context.** My local tokenizer approximation gives a longest test prompt of about 3,600 tokens (`x4m_test_BabyAI-PutNextLocal-v0_1000025`) against the 4,032 limit; about 3,350 in the smoke. The approximation ran about 10% low on X3's JSON. It should pass, and tokcheck settles it.
9. **X4 designed failure direction.** "Turn left tried first" makes 276 of 300 failures end in "turn left", against 82 of 300 twins. This adds an avoidable cue to the one flagged in F1. A seeded direction would remove it.
10. **X3 example audit is claimed but not run.** Frozen §2 and M2 say examples are audited; `tau_items.main` audits only items and reserve. I ran it: all three examples pass with no mismatch. Add it to the builder.
11. **`babyai.text_check`** uses `lines.index(views[-1])`, the first occurrence of a repeated view. Harmless now, because no item history contains a pick-up or drop.
12. **`prompts.only_task_line_differs`** checks nothing in the last turn for ALFWorld items (`lines["absent"]` is None), so it returns True vacuously there.
13. **The "no competence at all" flag** (x34_smoke_design.md §5) has no threshold and is not computed.

---

## Checked and found correct

**The smoke cannot reveal a contrast.**
- `smoke_arms()` takes only `absent` and `yn_absent`, `cmd_smoke` exposes no arm option, and the in-smoke tokenization check renders only those two arms.
- I rendered every smoke prompt for all four models (both arms, context rule applied). No last turn contains the item's aligned or swapped line.
- The identity check reads only neutral rows from X2's files, and the readout refuses any other arm.

**The smoke runs end to end.**
- A mock run on the real smoke_items.jsonl gave 874 scores for each of three models and 720 for OLMo (X3 skipped).
- Resume after a truncated file completed correctly (757 left, 874 total). The readout handles a missing model directory and missing X2 files without crashing.
- `tokenization_checks` with a stub tokenizer passes on the whole smoke file (720 pair checks, 514 one-token prompts, 0 problems).
- All X34 modules, x1.py and the τ port parse under serve2's Python 3.11.18. minigrid is imported lazily, so the smoke does not need it on ICE.
- Both sbatch files pass `bash -n`. The asserted stack (torch 2.14.1+cu126, transformers 5.23.0), the HF cache variables and the L40S constraint match X2's run records.
- X2's rates suggest roughly 15 minutes in all, well inside 40.
- Not verified: the real tokenizers, which I did not run. The τ families notes record `{"`, Error, Yes and No as single tokens for Mistral, and `wf/tau/token_check.py` checks the same for Qwen and Llama.

**The identity criterion is sound.**
- X34's prompts for the identity items equal X2's own messages, and the rules arm equals X2's plus a blank line and the paragraph (1,280 comparisons, four models).
- The 0.01-nat tolerance is realistic: on ICE, X2's smoke and main runs of the same neutral-line items are bit-identical (80 TextWorld and 60 ALFWorld scores per model, maximum difference 0.0). Both ran on the same L40S host, so a different node is untested.
- X2's stored files are where the readout looks. X2 item SHAs match the frozen ones (3c93954c…, 0c1bb302…), and the put-form stratum has 143 pairs.

**Hashes and freezes.** x34_crossenv_rules.md is byte-identical to its tag. The smoke file's SHA and all item hashes verify. All 31 tests in tests/test_x34.py pass.

**X3 items (439 pairs, 9 reserve).**
- Every history and label replays on the port, reserve included. Every twin's last record shows the allowing status and every failure's the blocking one.
- Goal and swapped products share no word and each appears once in the order. No prior write touches either. The decoy write is always on another order.
- Every goal-minus-swap mention difference is equal within the pair (439 of 439).
- At most 3 pairs per user; ids unique; reserve orders and example users disjoint from the items. A rebuild reproduces every stored item.

**X4 items.**
- All four built files replay exactly from reset. X, Y and Z are unique, and Z is never next to Y at reset. The quotas are filled.
- Test, example and smoke seed ranges are disjoint. The designed smoke set rebuilds identically. No duplicate prompts.
- Example roles and replies are right.

**Prompts.** I read full X3 and X4 renders, both readouts and the rules arm. Paragraph placement, task-line replacement, yes/no wording, neutral lines and few-shot turns match x34_design.md (§3.1, §4.5, §5.4) and x34_crossenv_rules.md §3.

**Analysis.** The pooling formula matches design §2.2 (DerSimonian–Laird, $t_{k-1}$, the $\max(1, q)$ floor, prediction interval on $k-2$ degrees of freedom). The stand-in failure adapter works: on synthetic scores `x1.analyse` ran on X3 (439 pairs), the TextWorld rules arm (331) and the ALFWorld stratum (143). Where I checked completeness (the two rules-arm sets), it was correct. Ids do not collide. Apart from the items above, the `outcome_k` branches I tried match frozen §5.
