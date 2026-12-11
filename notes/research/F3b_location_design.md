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
| where the history says the agent is | 1 | 1 | 1 | 1 |

No rule but the last passes all four. The readings therefore need all four. A model could still pass by "the last place
named, unless the game just refused". That is a use of the history, but a shallow one: passing shows that the model can
read off the location from the last steps, not that it tracks state over a long history.

**The added step is the game's own reply.** The game engines were asked, for every item, what examining the other place
returns (`wf/research/f3b/build.py`, ENGINECHECK).

**Integrity:** "A" and "B" are single tokens as the model writes them; 12 F3 prompts per item set are re-scored and must
reproduce F3's stored values (median difference at most 0.01 nats, largest 0.25); every score is present; the median
probability on A and B together is at least 0.50.

## 4. Readings (neutral line; one per arm and item set; never pooled)

Accuracy is the share of items whose averaged score favours the place where the agent is. Intervals: 95%, 10,000 draws over
worlds or games. The two Qwen arms are one model. Rows apply in order:

| Reading | Rule | What it means |
|---|---|---|
| **can say where the agent is** | all four cells' lower bounds at least 0.70 | The model can report the fact that decides these failures when asked without the action. F3's failure to measure it was a fault of F3's question |
| **answers with the action's place** | twins' lower bounds at least 0.70, failures' upper bounds at most 0.30 | Even without the action, it names H. The presupposition does not explain F3's answers. Consistent with not knowing, but another lean toward H (the place where the object was seen) would look the same |
| **answers with the last place named** | plain lower bounds at least 0.70, other-place-last upper bounds at most 0.30 | It uses recency, not location |
| **near chance** | all four intervals within 0.35 to 0.65 | No sign that it knows; the question may also be too hard |
| **mixed** | anything else | Not determined; the four accuracies are reported |

**What "can say" would not mean.** That the model uses the fact when it predicts the action's outcome, that it "recognized
the failure and the task line overrode it", or that it tracks state. It would license one sentence: on these items, the
model can report the deciding fact when asked for it.

**For the project's claim** ("failures the history settles"): "can say" in a cell supports adding "and whose deciding fact
the model can report" for that model and item set. Any other reading leaves F3's wording: settled for the game, not shown
for the model. Cells are not independent of F2, F3 or X2.

## 5. Which change mattered (exploratory)

Accuracy on the failures, plain minus action shown, margin 0.10:
- *showing the action makes the answer worse* (95% lower bound above 0.10): the action line pulls the answer to H, which is
  direct evidence for the presupposition explanation;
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
at one of the two, this is F3's location belief. Two cautions go with any result: it was planned knowing F3's scores, and E1
now compares a yes/no prediction with a choice between letters, so its exchange rate is less certain than in F3. F3's
own note on which readings are reachable (section 10) still applies: in these cells "cause not isolated" was already likely.

If (a), (b) or (c) fails, E1 and E2 stay unread.

## 7. Cost and stopping

Per arm: 1,316 items × 6 prompts = 7,896 passes; Qwen chat up to 5,264 more. About 29,000 passes at F3's 0.078 s: about 38
minutes plus loading. **One GPU job, 55 minutes at most (0.92 GPU-h)**, and one CPU job for the report. Arms run in the order
Qwen chat, OLMo, Qwen plain; results are saved as they finish. An arm that fails an integrity check stops and the others
continue. No retry beyond one resubmission for infrastructure failure, within what the cap leaves (0.08 GPU-h).

## 8. Limits

F3's items, prompt, examples and models; one engine family. A choice between two named places is easier than saying where the
agent is. The question differs from F3's in wording, format and the missing action at once; section 5 separates only the
last.

## 9. Review and deviation log

REVIEW

Deviations: none yet.
