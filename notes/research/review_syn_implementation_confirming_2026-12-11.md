# Confirming implementation review of SYN version 3 (commit 45de5fd), 2026-12-11, verbatim

---

# Confirming implementation review of SYN v3, commit 45de5fd (diff against 77d5a1d)

## Answers
- **Pilot and gate: yes, the code is fit to freeze and run unattended now.** I found no BLOCKING or SHOULD-FIX issue in the code the pilot runs. Before tagging, fix the two items in "Before the tag"; they are in the note, not the code.
- **Main run: no BLOCKING issue left.** My six SHOULD-FIX findings are resolved. Four MINOR points follow.

**Not checked, because it needs ICE:** the real tokenization gate, the ICE rebuild of the new items (`--check-frozen` will refuse a mismatch), and whether sbatch accepts the account and partition flags. I did not see the record of the 200-item real-tokenizer check cited in the response table.

## Before the tag
The jobs refuse a HEAD that is not exactly the tag, so these cannot be added afterwards without re-tagging.
1. **Unfilled placeholder.** `notes/research/synthetic_tsys_design.md:768` ends "…equal to their mean. MATCHSIM". `notes/research/syn_matchsim.json` exists but is untracked. Fill in the result and commit the file.
2. **Ambiguous gatekeeping sentence (section 3.8).** "Only if it reads positive are the design family…" now follows the new replication sentence, so "it" reads as the replication's gate. The code does the right thing: the design family is gated on the main C1, the replication on its own. Only the wording needs fixing.

## What I ran
- **Tests and build:** 40 tests passed. All three item files rebuild to the SHA-256 values in `frozen.json`. Passes per model are 3,240 / 22,230 / 44,460, matching the note, and every planned prompt renders correctly.
- **Pilot drill:** I ran `syn_gpu.sbatch` in a scratch clone with a scratch tag. Paths, the deadline value and the stack check were stubbed, and scoring was in mock mode.
  - A failing model leaves `gate.json` with `pass: false` and the reasons, and the job ends with rc=1.
  - With one score file cut mid-line and another cut just before a newline, the rerun rescored only what was missing: 2,160 of 2,160 unique scores for all four models.
  - The main mode did no work with an absent gate or a failing one, and the deadline guard worked.
- **Lock:** `wf/runs.py:160` already uses the same `flock` call in the project's normal run setup, so I do not expect it to be a new risk on ICE storage.
- **D0/D2 redesign:** no single surface rule I tabulated is above 0.70 at both depths. The "other box's final state" rules are now 0.00 to 0.51, and 47–80% of pilot pairs per cell are adversarial.
- **Mutations:** the four earlier survivors are now caught. So are four new ones: matching sides swapped, matching disabled, heterogeneity rule disabled, and the replication using the main gate.
- **Analysis edge cases:** I tried a half-complete model, an almost empty one, opposite models, failure at D2 only, a negative effect, and no confidence overlap. Nothing crashed, and the labels, claim sets and banner were right. The full-size analysis takes 14 s.
- **`confidence_matched`:** the code matches the section 3.4 formula. In your simulation D|b recovers about 1 under the uncertainty truth and about 1.6 under the budget truth, with no wrong verdict in 40 runs. With little overlap it runs slightly low (mean about 0.93).

## MINOR
1. **Release cost after a resumed pilot is too low** (`gate.py:47-48`, `score.py:236`). A killed invocation writes no timing record, so `checks_s` then covers only the prompts left at the resume but is scaled as if it covered all 2,160. It matters only if the pilot times out and is retried. One-line fix: use `sum(checks_s) / sum(n_scored) × n_prompts`, since `n_scored` is already recorded.
2. **Policy items no longer get the mention check.** They are failures only, so they form no pairs and `check_pair` skips them. The items are correct now; a later change would go unnoticed.
3. **`syn_submit_main.sh --model`.** A misspelled tag submits nothing and ends in an sbatch dependency error. A retry made while other models are still running analyses too early, though the banner will say so.
4. **Replication verdicts when the main C1 is not positive.** The N, U and Dd labels are read through their own gate, but no account verdict is derived, because `accounts` is left empty. Say in section 3.7 that this is intended.


---

# Response (2026-12-11, before the freeze; no score exists)

Both "before the tag" items are fixed. MINOR 1: the tokenization-check time is now seconds per prompt, summed over invocations. MINOR 2: the build checks the policy items' mentions. MINOR 3: a misspelled model tag is refused. MINOR 4: stated in section 3.7. The 200-item real-tokenizer check was rerun on the rebuilt items on ICE (2026-12-11): no problem for any of the four models; longest prompt 877 tokens.
