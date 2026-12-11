# F3b: do the models know where the agent is? (design, 2026-12-11)

**Status. Post hoc and exploratory.** Designed after F3's results were read (`F3_results.md`), to explain why F3's location
question failed. Nothing in it is confirmatory. Branch `research/F3-belief`; cap 1.0 GPU-h from the pool, approved by the
coordinator. Everything below was fixed before any F3b score.

**What was already known.** F3's answers and scores, in full. In F3 the Qwen arms said in nearly every failure that the
agent was at the place the action names, and in ALFWorld every arm denied that it was where it had just gone. The
success scores that section 6 reuses have been read, including the shifts F3 does not quote.

## 1. Question

On X2's mention-matched failures, the last observation shows that the agent is not where the action needs it. Asked by F3,
in a yes/no question placed after the line "take X from H", the models answered as if it were. Two explanations:
- **The model does not know**: it has not used what the history says about where the agent is.
- **It knows, but the question presupposed the answer**: the action takes for granted that the agent is at H, and the
  model went along.

F3b removes the presupposition. It shows no action, names two places, and asks at which one the agent is.

## 2. What is asked

Each F3 pair has two places: **H**, the receptacle the action names, where the agent is in the success twin, and **R**, where
it is in the failure. Both are named in both histories. After the history (X2's prompt and examples, with the action line
removed):

> Question: at the end of this history, which of these is the agent in the same room as? *(ALFWorld: at?)*
> A. the dresser
> B. the desk
> Answer with A or B.

Both orders are asked; the score is the log-odds of H over R averaged over the orders, so a lean toward a letter or toward
the place offered first cancels.

- **Items:** F3's, 331 TextWorld and 327 ALFWorld pairs (none dropped: R is named in every twin's history).
- **Arms:** F3's three, at the same revisions, GPU type and software.
- **Task line:** neutral. The aligned and swapped lines are scored only in section 6.

**Three versions of each prompt:**
1. *plain*: as above.
2. *other place named last*: one more step, in which the agent examines the other place from where it stands and the game
   refuses ("You can't see any such thing." / "Nothing happens."). The agent has not moved, but the other place is now the
   last one named.
3. *action shown* (control): the plain prompt with "Action: take X from H" put back.

## 3. Controls

**Rules that do not read the history score at chance.** Failures and twins, plain and other-place-last, form four balanced
cells:

| Rule | Failures, plain | Twins, plain | Failures, other place last | Twins, other place last |
|---|---|---|---|---|
| the place offered first (or a letter) | 0.5 | 0.5 | 0.5 | 0.5 |
| the action's place | 0 | 1 | 0 | 1 |
| the last place named | 1 | 1 | 0 | 0 |
| the place named first in the history (TextWorld / ALFWorld) | 0.96 / 0.42 | 0.04 / 0.58 | 0.96 / 0.42 | 0.04 / 0.58 |
| the place named most often (TextWorld / ALFWorld) | 0.90 / 0.93 | 0.48 / 0.49 | 0.80 / 0.87 | 0.20 / 0.13 |
| the last of the two places named in the game's own text, commands ignored | 1 | 1 | 1 | 1 |
| where the history says the agent is | 1 | 1 | 1 | 1 |

The readings need all four cells, which none of the first five rules passes. **Two shallow uses of the history do pass:** the
last place in the game's own text, and "the last place named, unless the game just refused". The added step also gives a
cue, since the refusal says the other place is not here, so it is not harder than the plain version. Passing therefore
shows at most that the model can read the location off the last steps, not that it tracks state.

**The added step is the game's own reply.** The game engines were asked, for every item, what examining the other place
returns (`wf/research/f3b/build.py`). A pair is dropped from every version if either of its histories does not replay exactly
or the reply is not the one shown. ICE CPU job 7692451: all 662 TextWorld
and 654 ALFWorld histories replayed exactly and gave that reply, so **no pair is dropped**.

**Integrity:** "A" and "B" are single tokens as the model writes them; 24 F3 prompts (12 items) per item set are re-scored and must
reproduce F3's stored values (median difference at most 0.01 nats, largest 0.25); every score is present; the median
probability on A and B together is at least 0.50.

## 4. Readings (neutral line; one per arm and item set; never pooled)

Accuracy is the share of items whose averaged score favours the place where the agent is. Intervals: 95%, 10,000 draws over
worlds or games. The two Qwen arms are one model. Rows apply in order:

| Reading | Rule | What it means |
|---|---|---|
| **can say where the agent is** | all four cells' lower bounds at least 0.70, and the same for **single answers** (one order at a time, letter lean included) | The model can report the fact that decides these failures when asked this way. F3's yes/no question after the action did not elicit it |
| **leans toward the right place, but its answer follows the letter** | all four lower bounds at least 0.70, but not for single answers | Something in the history moves the answer the right way, but the model does not answer correctly. No claim, no section 6 |
| **answers with the action's place** | twins' lower bounds at least 0.70, failures' upper bounds at most 0.30 | Even without the action, it names H: the action line is not needed to produce F3's pattern. Consistent with not knowing, but another lean toward H (the place where the object was seen) would look the same |
| **answers with the last place named** | plain lower bounds at least 0.70, other-place-last upper bounds at most 0.30 | It uses recency, not location |
| **near chance** | all four accuracy intervals within 0.35 to 0.65 | No sign that it knows; the question may also be too hard |
| **mixed** | anything else | Not determined; the four accuracies are reported |

**What "can say" would not mean.** That the model uses the fact when it predicts the action's outcome, that it "recognized
the failure and the task line overrode it", or that it tracks state. It would license one sentence: on these items, the
model can report the deciding fact when asked for it.

**For the project's claim** ("failures the history settles"): "can say" in a cell supports adding "and whose deciding fact
the model can report" for that model and item set. Any other reading leaves F3's wording: settled for the game, not shown
for the model. Cells are not independent of F2, F3 or X2.

## 5. Which change mattered (exploratory)

Accuracy on the failures, plain minus action shown, margin 0.10:
- *showing the action makes the answer worse* (95% lower bound above 0.10): consistent with the presupposition, or with H simply
  being the last place named. The "other place named last" version of the failures also ends by naming H, so its difference
  from the action-shown version is reported beside it; it is informative but not clean, because it carries a refusal;
- *no change above the margin* (90% interval within it): the action line alone does not explain F3's answers. If the model "can
  say" in both, F3's yes/no wording is the remaining difference;
- *better* (95% upper bound below −0.10), or *not determined*.

## 6. F3's E1 and E2 with the new location readout (planned after F3 failed)

**Only if, in a cell,** (a) the reading is "can say where the agent is", (b) F3's success gate passed (its scores and
thresholds, unchanged), and (c) the new readout passes F3's location gate, unchanged, with the two orders in place of the two
wordings. F3's success gate passed only for **Qwen in chat format** (both item sets), so at most those two cells can be read.

There, the aligned and swapped lines are scored (plain version), the new location log-odds replace F3's, and E1 and E2 are
computed by F3's code with every definition, threshold, label and qualifier unchanged (`F3_belief_design.md` sections 5
and 6; Holm over the cells read). The choice log-odds is the belief that the agent is at H rather than R; since it is always
at one of the two, this is F3's location belief.

**One thing does change, and it favours "distortion".** In F3 both questions followed the action. Here the success question
still does and the location question does not, so an effect that needs both the task line's X and the action's X can appear in
the prediction but never in the belief. The same cells are therefore also scored with the action shown to the location
question. **A "distortion", "mixed" or "beyond belief" reading counts only if it comes out the same with the action shown**;
otherwise it is reported as not supported, and if the action-shown location answers fail F3's gate it cannot count at all.

Other cautions: this was planned knowing F3's scores; E1 compares a yes/no prediction with a choice between letters, so its
exchange rate is less certain; and F3's "generic lean" qualifier rests on F3's yes/no current-location answers, so it is not
informative here. F3's own note on which readings are reachable (section 10) still applies: in these cells "cause not isolated" was already likely.

If (a), (b) or (c) fails, E1 and E2 stay unread.

## 7. Cost and stopping

Per arm: 1,316 items × 6 prompts = 7,896 passes; Qwen chat up to 10,528 more. At most 34,216 passes at F3's 0.078 s, loading
included: about 45 minutes. **One GPU job, 55 minutes at most (0.92 GPU-h)**, and one CPU job for the report. Arms run in the order
Qwen chat, OLMo, Qwen plain; results are saved as they finish. Each arm runs
in its own process, so one that fails does not stop the others. At most one resubmission, for infrastructure failure only,
within 1.0 GPU-h minus what the first job used.

## 8. Limits

F3's items, prompt, examples and models; one engine family. A choice between two named places is easier than saying where the
agent is. The question differs from F3's in wording, format and the missing action at once; section 5 separates only the
last.

## 9. Review and deviation log

One fresh reviewer, method and code together, at a41f5bd: `review_F3b_2026-12-11.md` (verbatim). Verdict: freeze after named
fixes, no new review needed. All were made before any score.

| Finding | Response |
|---|---|
| 1 (blocking): a model that always answers "A" could read "can say" | Single answers must also pass; new row; stage 2 blocked; tested |
| 2 (blocking): nothing in the files enforced 55 minutes | Time limit, account and partition in the scripts; submit script with `afterany`; tested |
| 3: a crash in one arm loses the others | One process per arm |
| 4: E1 tilted toward distortion | Stated; action-shown check added; distortion counts only if both agree |
| 5 to 7: over-claims | Reworded; the cue rule added to section 3's table |
| 8: no rule for an engine mismatch | Such pairs are dropped from every version |
| 9, 10: qualifier, small text, tests, mass | Done |

Deviations: none yet.
