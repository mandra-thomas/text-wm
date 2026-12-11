# Confirming methodological review of Study T (commit 60864e8)

(Saved verbatim from the same independent methodological reviewer, 2026-12-11.)

## Verdict: freeze after one blocking fix and two small should-fixes

**Decide on finding 1 before your running build finishes.** It is a two-number change plus a rebuild, and cannot be made after the freeze.

| First-round blocking finding | Status |
|---|---|
| 1 surface cues in cb | **Partly resolved**: recency, last-action and step-count cues are gone, but a new perfect cue appears (finding 1) |
| 2 E3 coupled to E1 | Resolved: probit scale; the ±0.15 margin does equal about 0.03 in AUC at 0.8 |
| 3 gate population | Resolved |
| 4 trivial change reads "higher" | Resolved, with one side effect (finding 2) |
| 5 incomplete outcome table | Resolved for completeness: all 392 reading combinations return an interpretation with no error. One omission remains (finding 3) |

## BLOCKING

**1. The new pair is still separated perfectly by a repetition artefact.** (`delayed.py`, `DELAYS`; §4.2; `CUES` in `analysis.py`.)

The success ends with two identical `inventory` steps and the failure with one. So "the last two actions are identical" and "the last two replies are identical" both score 1.000. That is not movement evidence, yet §4.2 calls both remaining cues "the evidence itself". Neither is in `CUES`, so the report would not show them. Verbatim repetition can itself affect a language model, possibly differently by training stage, and cb carries E1–E3 and the gate.

Adding one `inventory` step to each end (**success twin + 3 against mention-matched failure + 2**) removes it, with the same item count:

| Cue (AUC as a success score, all 331 pairs) | now: 2 vs 1 | proposed: 3 vs 2 |
|---|---|---|
| last two actions identical | 1.000 | 0.500 |
| last two replies identical | 1.000 | 0.500 |
| no room description in the last two observations | 1.000 | 0.500 |
| swapped object not in the last two observations | 0.659 | 0.500 |
| object recency; last action; steps; last observation; object mentions | 0.500 | 0.500 |
| fewer characters | 0.714 | 0.714 |
| fewer moves in the history | 0.789 | 0.789 |
| number of `inventory` steps | 1.000 | 1.000 |
| receptacle is in the most recent room description (the evidence) | 1.000 | 1.000 |

It also removes the swapped-object imbalance from my earlier finding 9. What remains is a 3-against-2 count, a much weaker cue, and it should be stated.

*Fix:* `DELAYS = {"ddtwin": ("twin", 3), "dmfail": ("mfail", 2)}`; recency check 3 instead of 2; add to `CUES`: last two actions identical, number of `inventory` steps, fewer moves; correct §4.2, §7, §12 and the swap strata. Your compiled cache makes the rebuild cheaper. *Minimum if you keep 2 vs 1:* report the cue, correct the claim, and read E1 "higher" or "lower" only when pp agrees in sign (repetition scores 0.5 on pp).

*Limit:* these values are computed from the frozen items plus "You are carrying nothing." My 12-world engine build, in my own cache, had not finished under the current machine load, so **this is not confirmed on engine-built items**. Where the agent carries something, the reply differs but is the same on both ends, so these AUCs should hold apart from character count.

## SHOULD-FIX

**2. "Negligible" readings bypass the Holm equivalence test.** `_cls` maps "within the margin (negligible)" to "same". That label needs only an unadjusted 95% interval inside the margin, so it can feed row 4's "without a competence change" when Holm-adjusted equivalence failed. In a constructed case (interval 0.003 to 0.029, margin 0.03) the equivalence p at Holm's first step is 0.14, yet the class is "same". *Fix:* class "same" only if the Holm TOST p is also below 0.05, otherwise "not determined".

**3. The combined reading silently drops a determined E3.** Whenever E2 is higher, lower or scale-dependent, rows 3–6 never mention E3. "E2 higher, E3 lower" (goal pull grows and blurs discrimination) and "E2 higher, E3 not determined" give identical text, though that distinction separates accounts A1 and A2. *Fix:* append the E3 reading to every interpretation.

## MINOR

**4.** Row 4's "not explained by competence" slightly overclaims, since E1 is one AUC on one population. Suggest "with no change in measured competence beyond the margin". Row 7's "improves" should be "moves toward better discrimination under the aligned line".

**5.** The character-count (0.714) and fewer-moves (0.789) readers would pass the 0.70 gate. State this beside the gate: passing shows above-cue reading only if the checkpoint's AUC exceeds about 0.79.

**6.** §7 says "four cue readers" and lists nine. `a2_arm_summary`'s docstring still says three seeds, and it omits R−P (the family has it).

## Checked and not a problem

- **The joint mass gate.** I worried that the stricter p("You take") + p("You can") ≥ 0.25 might void the families. On X2-D1's archived transcripts, neutral line, X2 pairs, the medians are 0.82 (OLMo-2-7B-Instruct), 0.55 (Llama-3.1-8B-Instruct), 0.77 (Qwen3-8B) and 0.70 (Mistral), all passing. Two caveats: none is a base model, and the `inventory` steps may draw probability toward another "You are carrying…" reply. **Disclose this in §8:** one T checkpoint's mass has now been looked at, and "set without data" holds for the threshold's choice but not for this check.
- **Degeneracy as a report, not a gate:** agreed.
- **The A2 changes and milestone rules:** adequate.

## Conduct

I killed nothing and did not write to `T/twcache` or `T/build`. I computed no goal contrast and no success–failure gap; the mass check used neutral-line masses only. The worktree is unmodified by me; `git status` shows an untracked `notes/research/T_stages_runs.md` that is not mine. Scripts: `cues2.py` and `mass_neutral.py` in `/private/tmp/claude-501/s/713173697456/scratchpad/T/review_method/`.
