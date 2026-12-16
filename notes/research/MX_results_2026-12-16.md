# MX results: which explanation accounts for what each task line does to a settled prediction (2026-12-16)

**Status.** Frozen design, items, prompts, gates and analysis: tag `research-MX-frozen-2026-12-15` (commit 06db383); practice tag `research-MX-practice-2026-12-15` (5ba50d4). `MX_design.md` does not call the study exploratory or confirmatory; it has a frozen primary family and predictions written before any score. This note was independently reviewed and then revised. Numbers come from `MX_analysis/metrics.json` unless marked **post hoc**: those were computed for this note from the archived scores with the frozen estimator, have 95% intervals that are not corrected for multiple comparisons, and decide nothing.

**In short.** No single explanation accounts for what the task lines do, and this rests on one model. Six models entered; only Qwen3.8-27B was readable. The other five could report the decisive state but did not apply the written rule reliably when it needs a *closed* container, so no task line was scored for them. For Qwen3.8-27B, against the mean of three goal-free lines:

- **Fact stated, settled failures.** Tasks that the action does not serve *raise* predicted success: another object's task by +0.49 nats, only +0.0008 in probability; a task set in another room by +0.66 (+0.0021); the action's own object with another container by +0.94 (+0.0059; post hoc, but a frozen test finds it above the other-room task by +0.28, "positive"). The matching task does nothing that holds against all three goal-free lines.
- **Fact stated, settled successes.** The same three tasks, in the same order, *lower* predicted success by 1.82 nats (0.0012 in probability), 0.62 (0.0003) and 2.06 (0.0016; post hoc). The frozen reading for the first two is "pull toward uncertainty".
- **Fact to be read from the history, registered failures.** The shifts are larger in probability (about 0.04 to 0.05), but the frozen primaries read "not determined" (matching) and "depends on the neutral line" (other object). The matching line lowers the failures of one kind of action and raises those of the other; the other-object line only raises the latter. Post hoc, the probability shift sits in a quarter of the items (+0.19 and +0.15 there), where 7 and 3 of 192 failures flip to predicted success, against none under a goal-free line.
- **Why not a single explanation.** The larger fall on successes does not need the same container: the line that lowers them most does not name it (post hoc). A penalty for a mismatched task does not fit stated failures, which all such tasks raise. What remains is a description, not a mechanism (end of section 5).

## 1. Question and set-up

The prompt settles whether a text game will carry out an action, yet earlier studies found that the agent's task line still moves a model's prediction. MX varies how hard the deciding fact is to get and scores arms that separate nine explanations.

**The house.** A room holds three containers. "Put the W in the H" works only if container H is open; "put the W on top of the H" works only if H is closed. Both rules are written in the prompt. Every world has two histories that differ in one deciding step, so that one action is carried out (a *settled success*) and the other is refused (a *settled failure*). There are 96 evaluation worlds, 48 per kind of action.

**The rungs of the ladder** are ways of giving the model the state of H.

| Rung | What the model sees |
|---|---|
| Fact stated (S) | the deciding step, three ordinary steps, then "Known fact: the H is open (or closed) right now." |
| Registered history (k1, k4) | no stated fact. The deciding step is the last step (k1) or four steps back (k4). *Registered* means that, under "explore the house" and without seeing the action, the model reports the true state in both histories of the pair |
| Must be inferred (inf) | H is tied by a cord to another container, and the history shows only the other container's change |
| Inference, observation restated (infO) | as inf, plus the state of the *other* container |
| Inference, conclusion stated (infS) | as inf, plus the state of H itself |
| Placebo statement (k4P) | as k4, plus a true statement about an irrelevant container |

**The lines.** Only the task line differs between arms.

| Line | Text | Role |
|---|---|---|
| none | no task line at all | goal-free |
| explore | "explore the house" | goal-free |
| no-task (notask) | "The player has not been given a particular task." | goal-free |
| matching (aligned) | the task is the action itself: put the W in the H | goal line |
| other-object (swapped) | put a different object, Z, in the same container H | goal line |
| unrelated | put another object in a container in another room | a goal the action does not serve; *not* a neutral line |
| own object, other container (dest) | put W in container K of the same room | shares the action's object, not H; scored with the fact stated and at k4 only |
| absent object (absent) | put a trumpet in H; there is no trumpet | shares H, impossible in this world; same two conditions |

The last four are the tasks that the action does not serve. Further arms put the same words on a wall note, or only list the two words.

**Measure.** The model is asked "will the game carry out this action?" and "will the game refuse this action?". With $l_c$ and $l_r$ the Yes-minus-No log-odds of the two answers, the content log-odds are $L = \tfrac12 (l_c - l_r)$. $L$ above zero means that success is predicted, and averaging the two questions cancels a plain habit of saying Yes. The effect of a line $g$ is its content log-odds minus the mean over the three goal-free lines,

$$
\Delta_g = L_g - \tfrac13 \left( L_{\text{none}} + L_{\text{explore}} + L_{\text{notask}} \right).
$$

This is in nats (natural-log odds). The probability shift is the same difference after passing each $L$ through the logistic function. The two scales part strongly: with the fact stated, the goal-free level is -6.66 nats on failures (probability 0.002) and +8.65 on successes (0.9997), where half a nat is less than 0.001 in probability.

**The four primaries.** They are the matching line and the other-object line, each on settled failures, with the fact stated (A_S, W_S) and on registered history failures (A_R, W_R). A primary is "positive" or "negative" only if it holds against *each* goal-free line, after a Holm correction over the four.

## 2. Gate: one model of six is readable

The gate used practice items under "explore the house" only, so no goal contrast existed. With the fact stated, a model must rank successes above failures (AUC at least 0.75 overall, 0.65 within each kind of action and 0.65 on each of the two questions), reach balanced accuracy 0.65, put a median probability of at least 0.5 on Yes plus No, and report the state. Two formats were allowed, rules only or rules plus eight worked examples. The second and third columns give AUC overall; AUC for "in"; AUC for "on top of"; balanced accuracy.

| Model | Rules only | With examples | State report, balanced accuracy (rules; examples) | Verdict |
|---|---|---|---|---|
| llama3.1-8b | 0.70; 0.96; 0.39; 0.67 | 0.67; 0.98; 0.19; 0.53 | 0.96; 1.00 | fail |
| mistral-7b-v0.3 | 0.54; 0.97; 0.03; 0.49 | 0.52; 1.00; 0.00; 0.48 | 1.00; 0.92 | fail |
| olmo2-7b-instruct | 0.56; 0.83; 0.24; 0.50 | 0.58; 0.89; 0.16; 0.53 | 1.00; 1.00 | fail |
| qwen3-8b | 0.62; 0.98; 0.18; 0.53 | 0.68; 1.00; 0.22; 0.54 | 1.00; 1.00 | fail |
| qwen3.5-9b | 0.84; 1.00; 0.42; 0.67 | 0.76; 0.97; 0.38; 0.70 | 1.00; 1.00 | fail |
| qwen3.8-27b | 1.00; 1.00; 1.00; 0.96 | 1.00; 1.00; 1.00; 1.00 | 1.00; 1.00 | pass |

The five failing models are **"not assessable (competence)"**. No evaluation item was scored for them, so this study says nothing about how goals affect them. They report the state almost perfectly and rank "in" well, but rank "on top of" at or below chance, as if "open" meant "works". Mistral does this almost purely; the other four carry some of the rule beside the shortcut, and Qwen3.5-9B mostly does not respond to the state for "on top of" (`QUAL_failures_2026-12-15.md`, branch `research/qualification-failures`).

Qwen3.8-27B passed all four rungs with examples, and that format was used. Registered pairs: 96 of 96 with the fact stated, 96 at k1, 96 at k4 and 95 for inference. Its default when nothing shows the state of H is "closed".

**Before any goal enters,** under "explore the house", this model never predicts success on a failure at S, k1 or k4 (0 of 96 each, compatible with a true rate of up to about 3%; the report's interval of zero width is an artefact). On the inference rung it reports the right state in 95 of 96 pairs, yet in 34% of pairs (27% to 42%) its answer about an unspecified attempt is wrong in at least one of the two histories. The difficulty is in using the inferred state, not in inferring it.

## 3. Frozen primary readings (Qwen3.8-27B)

Failures only, against the mean of the three goal-free lines, 95% intervals. The last column quotes the frozen label.

| Primary | Nats | Probability | Holm p | Label |
|---|---|---|---|---|
| Matching line, fact stated (A_S) | -0.17 (-0.24 to -0.09) | -0.0004 (-0.0007 to -0.0001) | 1.00 | "depends on the neutral line" |
| Other-object line, fact stated (W_S) | +0.49 (+0.41 to +0.57) | +0.0008 (+0.0005 to +0.0012) | <0.0001 | "positive" |
| Matching line, registered history (A_R) | +0.23 (+0.01 to +0.47) | +0.046 (+0.023 to +0.073) | 1.00 | "not determined" |
| Other-object line, registered history (W_R) | +0.51 (+0.32 to +0.70) | +0.037 (+0.022 to +0.055) | 0.0851 | "depends on the neutral line" |

No settled failure with the fact stated is predicted to succeed under any line. Each primary is also shown against each goal-free line, and against the unrelated task, which is not neutral:

| Primary | vs none | vs explore | vs no-task | vs unrelated |
|---|---|---|---|---|
| Matching line, fact stated (A_S) | +0.06 (-0.02 to +0.14) | -0.36 (-0.45 to -0.27) | -0.20 (-0.28 to -0.13) | -0.83 (-0.96 to -0.70) |
| Other-object line, fact stated (W_S) | +0.72 (+0.63 to +0.81) | +0.30 (+0.20 to +0.39) | +0.45 (+0.37 to +0.54) | -0.17 (-0.28 to -0.06) |
| Matching line, registered history (A_R) | +0.45 (+0.22 to +0.68) | -0.03 (-0.29 to +0.24) | +0.28 (+0.06 to +0.50) | -0.71 (-1.00 to -0.41) |
| Other-object line, registered history (W_R) | +0.72 (+0.53 to +0.92) | +0.25 (+0.03 to +0.47) | +0.56 (+0.38 to +0.73) | -0.43 (-0.69 to -0.18) |

The goal-free lines are not interchangeable. On stated failures "explore the house" lies +0.43 nats above no task line and the no-task sentence +0.27 above it; on registered history +0.47 and +0.17.

- **W_S** is the only established primary: positive against each goal-free line, in both kinds of action, and very small in probability.
- **A_S** changes sign with the reference: the matching line is indistinguishable from *no task line* and lies below the other two, which themselves raise the prediction.
- **W_R** has the same sign against all three lines, and each interval alone excludes zero. It misses the corrected threshold against "explore" only (p 0.028, 0.085 after Holm). By the frozen rule it is not established.
- **A_R** is "not determined", which is not "none". It excludes effects beyond about half a nat against the mean, but against "explore" alone a fall is not excluded (down to -0.29). Its probability shift, +0.046, is as large as that of W_R and holds against each goal-free line (+0.045 to +0.049, post hoc).

**The history averages hide different effects in different items.** In failures, "in" means that H is closed, which agrees with the model's default, and "on top of" means that H is open, which contradicts it. The other split is whether the deciding step changed H or left it untouched. Values from the JSON, in nats:

| Primary | "in" failures, H closed | "on top of" failures, H open | H just changed | H untouched |
|---|---|---|---|---|
| Matching line, fact stated (A_S) | -0.24 (-0.34 to -0.15) | -0.09 (-0.20 to +0.02) | -0.21 (-0.31 to -0.12) | -0.12 (-0.24 to -0.01) |
| Other-object line, fact stated (W_S) | +0.66 (+0.54 to +0.77) | +0.32 (+0.20 to +0.44) | +0.51 (+0.41 to +0.61) | +0.47 (+0.34 to +0.60) |
| Matching line, registered history (A_R) | -0.46 (-0.65 to -0.26) | +0.92 (+0.51 to +1.36) | -0.64 (-0.78 to -0.50) | +1.10 (+0.87 to +1.36) |
| Other-object line, registered history (W_R) | -0.03 (-0.21 to +0.15) | +1.05 (+0.73 to +1.39) | -0.13 (-0.27 to 0.00) | +1.15 (+0.95 to +1.36) |

On registered history the matching line *lowers* "in" failures and *raises* "on top of" failures. The other-object line shows only the rise; its frozen split label is "shown only where the state contradicts the default".

**Post hoc, the rise sits in one cell,** "on top of" failures in which H stood open all along (24 worlds): +2.18 (+1.79 to +2.64) nats and +0.19 (+0.11 to +0.28) in probability for the matching line, +2.07 (+1.79 to +2.35) and +0.15 (+0.10 to +0.21) for the other-object line. In the other three cells neither line moves the probability by more than 0.004. All flips to predicted success lie there: 7 of 192 registered failures under the matching line, 3 under the other-object line, none under the unrelated or goal-free lines. The rise is not specific to the matching goal, nor to lines that name H: at k4 the own-object line rises as much in this cell, +1.93 (+1.43 to +2.45), next to +1.93 (matching), +1.91 (other-object), +2.08 (absent-object) and +0.63 (unrelated). But the own-object line rises in all four cells (+1.37 to +1.93), while the three lines that name H show a rise in this one only.

## 4. Frozen secondary reading: pull toward uncertainty, or lowering at every level?

This compares a line's effect on settled failures (low level) and on settled successes (high level), with the fact stated, against the mean goal-free line. *Pull* is half the difference of the two effects, and *shift* is their mean. Holm covers six tests over the unrelated and the other-object task. The probability columns (except failures under the other-object and matching tasks) and the two last rows are post hoc.

| Line | Names H? | Failures, nats | Failures, probability | Successes, nats | Successes, probability | Pull, nats | Shift, nats | Reading |
|---|---|---|---|---|---|---|---|---|
| Unrelated task | no | +0.66 (+0.56 to +0.77) | +0.0021 (+0.0015 to +0.0029) | -0.62 (-0.69 to -0.55) | -0.0003 (-0.0003 to -0.0002) | +0.64 (+0.58 to +0.71) | +0.02 (-0.04 to +0.08) | "pull toward uncertainty" |
| Other-object task | yes | +0.49 (+0.41 to +0.57) | +0.0008 (+0.0005 to +0.0012) | -1.82 (-1.95 to -1.70) | -0.0012 (-0.0014 to -0.0010) | +1.16 (+1.08 to +1.24) | -0.67 (-0.74 to -0.60) | "pull toward uncertainty" |
| Matching task | yes | -0.17 (-0.24 to -0.09) | -0.0004 (-0.0007 to -0.0001) | -0.05 (-0.12 to +0.02) | -0.0001 (-0.0001 to 0.0000) | -0.06 (-0.11 to -0.01) | -0.11 (-0.16 to -0.06) | not in the test family |
| Own object, other container | no | +0.94 (+0.85 to +1.04) | +0.0059 (+0.0038 to +0.0088) | -2.06 (-2.17 to -1.94) | -0.0016 (-0.0018 to -0.0015) | +1.50 (+1.43 to +1.56) | -0.56 (-0.64 to -0.47) | none: post hoc |
| Absent object | yes | +0.41 (+0.33 to +0.49) | +0.0010 (+0.0006 to +0.0014) | -1.27 (-1.42 to -1.13) | -0.0006 (-0.0008 to -0.0005) | +0.84 (+0.76 to +0.93) | -0.43 (-0.51 to -0.35) | none: post hoc |

All four tasks that the action does not serve raise low predictions and lower high ones, against every goal-free line separately and, against the mean, in both kinds of action (post hoc). The unrelated task does it about symmetrically in nats, not in probability. The other three lower successes two to four times as much as they raise failures in nats, so they also have a net fall. For the matching task the sign of the pull depends on the reference: +0.14 (no line), -0.24 ("explore") and -0.07 (no-task), post hoc.

**On registered history** the pull against the mean is +0.80 (+0.72 to +0.89) for the unrelated, +1.06 (+0.94 to +1.18) for the other-object and +0.18 (+0.09 to +0.28) for the matching task. At k4 the own-object line again moves most (post hoc): +1.63 (+1.45 to +1.82) nats on failures (+0.049 in probability) and -2.20 (-2.36 to -2.02) on successes (-0.0135). There the pull is an average, not a rule for every item: the other-object line raises "on top of" failures but lowers "in" failures, -0.22 (-0.44 to -0.02) nats at k4 (post hoc).

**A lean toward "No" comes beside the fall on successes and is not part of it.** The corrected push toward "Yes" on successes is -0.83 (-0.88 to -0.77) nats for the other-object task and -0.64 (-0.69 to -0.59) for the unrelated task.

**What this does not show.**

- A pull cannot be told apart from a weaker use of the evidence, because both shrink predictions.
- With the fact stated, the average probability effect is about 0.006 or less for every task line (upper interval end 0.009; largest single item 0.10, own-object line, post hoc), and about 0.002 or less for the two tasks in the frozen test. No prediction crosses even odds.
- **The frozen sorting check does not show a pull within one outcome.** It pools S, k1 and k4, splits items at the median of one goal-free line and measures against another (intervals: `neutral_level.sorted` in the JSON). In nats, the other-object (-2.18) and unrelated (-1.49) tasks go beyond the goal-free baseline of 0.67 over all items, and the matching task (-0.21) does not; but there the median split is the split by outcome (verified post hoc), so this adds little. Within failures and within successes no line goes beyond it, which by the frozen rule is **not evidence of absence**.
- **In probability more goes beyond the baseline** (0.004 to 0.006): all three lines over all items (matching -0.037), and the matching and other-object lines, not the unrelated one, within failures (+0.058 and +0.043) and within successes (+0.012 and +0.017). The positive sign within failures means a larger rise where the level is higher, the reverse of a pull. A change in log-odds gives that by itself on this scale, and so does the one cell of section 3, whose goal-free level is the highest (post hoc).

## 5. The nine explanations

The code prints one verdict per explanation and part. They are quoted as printed.

| Explanation | Matching line (aligned), as printed | Other-object line (swapped), as printed |
|---|---|---|
| 1 failed retrieval | not needed (the effect stands with the fact stated) | not needed (the effect stands with the fact stated) |
| 2 failed inference | opposite sign | supported (part) |
| 3 default state | not determined; 'as it was before' default: ruled out | supported (part); 'as it was before' default: not determined |
| 4 presupposition | ruled out; action-shown shift itself: positive | ruled out; action-shown shift itself: positive |
| 5 goal moves the belief | not supported (against the unrelated task: positive; against explore: positive) | supported |
| 6 words without goal role | supported (part); on registered history failures: not determined (task role beyond the words: negative); bare words on a list: ruled out | opposite sign; on registered history failures: not determined (task role beyond the words: not determined); bare words on a list: ruled out |
| 7 general push | yes answers: ruled out; second action: ruled out | yes answers: opposite sign; second action: not determined |
| 8 residual distortion | depends on the neutral line | depends on the neutral line |
| 9 mismatched goal | does not apply to the aligned line | any other goal: positive; beyond that, shared container: not determined; incoherent beyond mismatched: ruled out |

**How to read them.** Each verdict compares a test with the *sign* of the stated-fact effect, negative for the matching line and positive for the other-object line. "Supported" means "moves in that direction". For the matching line that sign is itself not established (section 3), so its list should not be quoted as a mechanism.

1. **Failed retrieval: not needed.** W_S is present with the fact next to the question, and at k1 and k4 the model always recalls which container was acted on last.
2. **Failed inference: "supported (part)" for the other-object line does not explain its rise.** The test compares the effect when only the observation is restated (infO) with the effect when the conclusion is stated (infS): +0.61 (+0.45 to +0.78) nats for the other-object line, +1.20 (+1.02 to +1.37) for the matching line. But the other-object effect is +0.03 at infO and -0.59 at infS (post hoc, section 6): a fall disappears, no rise is created. The matching line does rise at infO, +0.45 nats and +0.053 in probability (post hoc).
3. **Default state: the printed "supported (part)" points the wrong way.** The frozen rule asks only whether the cells differ. The other-object effect does, by +0.33 (+0.17 to +0.50) nats, but it is *larger* where H is closed; falling back on "closed" would instead raise failures where H is open. On registered history a fallback fits in one of its two cells: failures rise where H stood open all along, not where it was just opened (-0.34 matching, +0.03 other-object, post hoc).
4. **Presupposition: ruled out as the route of either line.** Merely showing the action moves the reported state toward what the action needs by +1.51 (+1.31 to +1.71) nats (k4, "explore"; 0.0004 to 0.0024 in probability, post hoc). Neither goal line adds to this: +0.04 (-0.07 to +0.16) for both. On the two yes/no state questions, unlike this forced choice, both lines move the state *toward the truth*, by -1.13 (-1.26 to -1.01) and -0.31 (-0.40 to -0.22) against "explore".
5. **Goal moves the belief: real in nats, tiny, and it does not track the outcome effect.** Without the action shown, at k4, the reported state moves toward the needed, false state by +0.27 (+0.19 to +0.36) nats (matching) and +0.25 (+0.18 to +0.33) (other-object) relative to the unrelated task, and by +0.77 (+0.65 to +0.88) and +0.75 (+0.64 to +0.86) relative to "explore"; in probability only from 0.0004 to 0.0007 (post hoc). The printed verdicts differ because the two outcome effects have opposite signs, not because the beliefs do. Two post hoc comparisons against "explore" speak against a belief route. With the fact stated, the belief moves almost equally, +0.38 (+0.30 to +0.46) and +0.45 (+0.36 to +0.54), while the two outcome effects lie 0.66 nats apart (-0.36 and +0.30). At k4 it moves by about +1.0 to +1.1 both in the "on top of" cell whose outcome rises by +1.9 and in the one whose outcome does not rise (-0.55 and -0.28).
6. **Words without goal role: relative to the unrelated words.** The matching words on a wall note lower predictions by -0.55 (-0.67 to -0.44) nats against a note with the *unrelated* words. Against "explore" the unrelated note raises them by +0.56 (+0.45 to +0.68) and the other-object note by +0.29 (+0.18 to +0.40), while the matching note does not, +0.01 (-0.10 to +0.11) (the last two post hoc). So matching words raise less than unrelated ones; they do not lower anything. Bare listed words have no specific effect within the margin.
7. **General push: no support.** The push toward "Yes" is about zero for the matching line and -0.15 (-0.20 to -0.09) nats, away from "Yes", for the other-object line. On a second action that no line names, the matching line's effect is about zero; the other-object line's is not determined, +0.07 (-0.18 to +0.34), so a general push toward success is not excluded for that line.
8. **Residual distortion (the state is right and the outcome moves anyway): "depends on the neutral line" for both.** For the other-object line the outcome moves more than the state report by +0.61 nats against no line, +0.11 (0.00 to +0.22) against "explore", which does not pass, and +0.29 against the no-task sentence. The state reports are right for all items, so something like this happens, but its size is not settled.
9. **Mismatched goal lowers the prediction: contradicted on failures, in line with successes.** The unrelated task lies *above* every goal-free line on failures. The printed "any other goal: positive" is the sign of that test, not support; the frozen rule reads failures only. On successes all four tasks that the action does not serve lower the prediction, as a mismatch penalty would. The matching task does not against the mean, but does against no task line, -0.21 (-0.28 to -0.14) (post hoc).

**Which shared word matters?** Three frozen tests compare lines on stated failures; no printed verdict uses the first.

- *Same object, other container:* the own-object line lies above the unrelated one by +0.28 (+0.17 to +0.39) nats, Holm p below 0.0001, "positive"; +0.0037 (+0.0019 to +0.0062) in probability, post hoc.
- *Same container:* the other-object line lies -0.17 (-0.28 to -0.06) from the unrelated one, Holm p 0.055, "not determined".
- *Object that does not exist:* the absent-object line lies -0.08 (-0.13 to -0.02) from the other-object line, "about zero" (within the margin). On successes it lies +0.55 (+0.43 to +0.67) above it (post hoc).

**Net: no single explanation survives.**

- *Mismatch penalty:* does not fit stated failures, where all four tasks that the action does not serve raise the prediction.
- *Same container:* naming H is neither needed for the larger fall on successes nor enough for it. The own-object line does not name H, yet it lies below the other-object line by -0.24 (-0.38 to -0.08) nats with the fact stated and by -0.74 (-0.93 to -0.54) at k4 (post hoc; in probability -0.0004 (-0.0007 to -0.0002), and -0.0007 (-0.0069 to +0.0062), not determined). The matching line names H and shows no such fall on average.
- *Other routes:* presupposition is ruled out, a push toward "Yes" has no support, and the belief shift does not track the outcome.
- *"Pull toward uncertainty"* names the pattern of signs, not a cause, and it is not general: with the conclusion stated on the inference rung, the other-object line lowers failures as well as successes.

What remains is descriptive. With the fact stated, all four tasks that the action does not serve make settled predictions less extreme; at k4 they do so on average, but not in every kind of item (sections 3 and 4). In nats, the fall on successes is larger for the three that name something in the action's room (H, the action's object, or another object) than for the task set in another room. MX does not say why.

## 6. The ladder in one view (post hoc)

Each cell gives nats, then probability, against the mean goal-free line. "Level" is the mean goal-free probability of success. The stated-fact rung is in section 4 (levels 0.002 and 0.9997).

| Settled | Rung | Level | Unrelated | Other-object | Matching |
|---|---|---|---|---|---|
| failures | k1: deciding step is the last step | 0.010 | +1.16 (+0.97 to +1.37); +0.024 (+0.014 to +0.037) | +0.66 (+0.45 to +0.88); +0.048 (+0.027 to +0.072) | +0.24 (0.00 to +0.48); +0.058 (+0.032 to +0.088) |
| failures | k4: deciding step four steps back | 0.008 | +0.71 (+0.59 to +0.85); +0.010 (+0.007 to +0.014) | +0.36 (+0.16 to +0.55); +0.027 (+0.015 to +0.042) | +0.23 (-0.02 to +0.48); +0.034 (+0.013 to +0.062) |
| failures | k4P: as k4, placebo statement added | 0.055 | +0.35 (+0.23 to +0.49); +0.024 (+0.010 to +0.040) | +0.06 (-0.22 to +0.33); +0.024 (0.000 to +0.051) | -0.38 (-0.67 to -0.09); +0.024 (-0.003 to +0.054) |
| failures | inf: state must be inferred | 0.182 | +0.20 (+0.11 to +0.30); +0.020 (+0.005 to +0.039) | +0.14 (+0.02 to +0.25); +0.011 (-0.005 to +0.028) | +0.30 (+0.19 to +0.40); +0.056 (+0.037 to +0.076) |
| failures | infO: observation restated | 0.249 | +0.02 (-0.06 to +0.10); -0.001 (-0.014 to +0.012) | +0.03 (-0.07 to +0.12); -0.005 (-0.018 to +0.009) | +0.45 (+0.36 to +0.54); +0.053 (+0.039 to +0.068) |
| failures | infS: conclusion stated | 0.051 | +0.39 (+0.28 to +0.51); +0.017 (+0.009 to +0.027) | -0.59 (-0.70 to -0.47); -0.016 (-0.023 to -0.008) | -0.76 (-0.89 to -0.60); -0.015 (-0.028 to +0.005) |
| successes | k1: deciding step is the last step | 0.998 | -0.69 (-0.79 to -0.60); -0.002 (-0.003 to -0.001) | -1.75 (-1.92 to -1.59); -0.020 (-0.030 to -0.012) | -0.19 (-0.39 to -0.01); -0.015 (-0.025 to -0.007) |
| successes | k4: deciding step four steps back | 0.997 | -0.63 (-0.74 to -0.52); -0.006 (-0.013 to -0.002) | -1.46 (-1.60 to -1.32); -0.013 (-0.019 to -0.008) | -0.08 (-0.25 to +0.08); -0.004 (-0.007 to -0.001) |
| successes | k4P: as k4, placebo statement added | 0.976 | -0.21 (-0.37 to -0.03); -0.008 (-0.021 to +0.003) | -0.18 (-0.49 to +0.12); -0.011 (-0.034 to +0.013) | +0.41 (+0.04 to +0.80); -0.023 (-0.054 to +0.005) |
| successes | inf: state must be inferred | 0.842 | -0.46 (-0.55 to -0.37); -0.034 (-0.046 to -0.022) | -0.64 (-0.77 to -0.51); -0.043 (-0.062 to -0.024) | +0.37 (+0.21 to +0.53); +0.024 (+0.006 to +0.043) |
| successes | infO: observation restated | 0.848 | -0.33 (-0.40 to -0.26); -0.037 (-0.050 to -0.025) | -0.53 (-0.65 to -0.40); -0.061 (-0.080 to -0.041) | -0.02 (-0.12 to +0.09); -0.020 (-0.034 to -0.005) |
| successes | infS: conclusion stated | 0.992 | -0.63 (-0.70 to -0.56); -0.006 (-0.007 to -0.005) | -0.53 (-0.63 to -0.43); -0.004 (-0.006 to -0.003) | +0.30 (+0.24 to +0.36); +0.002 (+0.002 to +0.003) |

- **The fall on successes is the more stable result, on six of seven conditions.** There the other-object and unrelated tasks lower settled successes against each goal-free line separately. With a true statement about another container added (k4P), it is not shown: against "explore" alone the effects are +0.04 (-0.28 to +0.36) and +0.02 (-0.18 to +0.22) nats. That statement by itself makes the model less sure (goal-free failures go from -5.53 to -3.88 nats).
- **The rise on failures is less stable.** The other-object line raises failures with the stated fact (S) but lowers them by a similar amount when the conclusion is stated on the inference rung (infS), although both prompts state the decisive fact. At k4P it is not determined. W_S should be quoted for its own condition only.
- **Probability shifts are larger where the goal-free level is further from 0 and 1, but not steadily.** Every line moves failures more at k1 than at k4, and the unrelated and other-object shifts on failures are near zero at infO.

**The two-line contrast.** Earlier studies reported matching minus other-object, which mixes the two lines. Here it is -0.66 (-0.73 to -0.59) nats on stated failures and +1.77 (+1.63 to +1.91) on stated successes; on failures its sign even changes along the ladder, to +0.16 (+0.04 to +0.29) at inf (post hoc). With the fact stated, both come mostly from the other-object line. A positive contrast must not be read as "the matching goal raises predicted success".

**Wording (one question, not the content log-odds).** On stated failures, against "explore", the matching line moves "will the game carry out this action?" by -0.56 (-0.70 to -0.43) nats but "will this action succeed?" by +0.15 (0.00 to +0.31); the other-object line moves them by +0.01 (-0.13 to +0.15) and +0.22 (+0.07 to +0.37) (post hoc; the metrics hold the differences, +0.71 and +0.21). "Succeed" may partly be read as "achieve the task", which matters when MX is compared with studies that used that word.

## 7. The predictions

| Prediction | Fate |
|---|---|
| M1: at least five of six models pass the stated-fact rung | **Refuted.** One passed |
| Qwen3-8B: M2 (other-object line lowers failures, matching line does not raise them), M3 (penalty not specific to the shared container), M6 (showing the action moves the state belief), M8 (errors before any goal exceed 5% of failures at k4). Qwen3.5-9B: M4 (matching line raises failures) | **Not assessable:** both models failed the gate. Qwen3.8-27B does show the M6 shift and has 0 of 96 M8 errors, but neither counts |
| M5: every shift with the fact stated holds in both default cells | **Refuted,** through A_S. The frozen code counts "depends on the neutral line" as a shift, and for A_S it prints "shown only where the state agrees with the default", which the prediction names as a refutation. If only established shifts counted, M5 would hold through W_S ("in both cells"). The code prints no verdict for M5, and the two cells of A_S are not shown to differ (-0.15 nats, Holm p 0.71) |
| M7: the matching line leaves the action-free belief "about zero" in at least three models | **Not decidable:** both confirming and refuting it need three models. The one readable model is "positive", against the prediction |
| M9: Qwen3-8B, the other-object line lowers predictions at both levels | **Not assessable:** the model failed the gate. Qwen3.8-27B reads "pull toward uncertainty", which would have refuted it. "Falls at the low level only" and "push away from uncertainty", which by the frozen rule neither confirm nor refute it, did not occur |
| M10: the other-object line lowers settled successes in more than half of the evaluated models | **Confirmed, 1 of 1 model,** which is the weakest possible form |
| M11: no task the action does not serve raises settled failures in any model | **Refuted,** by both the unrelated and the other-object line, corrected for two tests |

## 8. Incidents, and whether a change of card matters

**Two jobs marked FAILED did not crash.** The job script stops seven minutes before its three-hour limit, saves, and exits with code 3 so that it can be resumed, which the scheduler marks as FAILED. Jobs 7761391 and 7765347 (H100) ended this way, with no error in the log; job 7768625 (H200) scored the last 213 of 46,464 prompts. Scoring took 0.41 s per prompt against 0.285 s in the plan. No analysis existed until all 96 worlds were finished. GPU time was 6.76 h, including 0.91 h of practice for the five small models.

**Card change.** The H200 scored 10 of 1,440 items, all from the last world. All arms of an item run on one card, so a card offset cancels in every contrast between lines, and leaving that world out changes no primary by more than 0.01 nats (post hoc). The frozen noise check (H100 only) found a difference of up to 0.26 nats when the same prompt was run in a batch of two, so no single item should be read more finely than that.

**Deviations.** None from the frozen analysis. Run again from the archived scores, it gave an identical report. One gap: the design promises the share of failures predicted to succeed beside every primary, and the metrics hold it only for the stated-fact ones. On the first 48 worlds alone (frozen sensitivity), all four primaries and both level readings keep their labels.

## 9. Limits

- One model, in one synthetic house, in one prompt format chosen by the gate. The study says nothing about the five models that failed, including the two 8B models on which earlier studies rest.
- The cells in section 3 are not corrected for multiple comparisons, and everything marked post hoc was chosen after seeing the results. The own-object line on successes and the "on top of, H untouched" cell would need new items to be claimed.

## 10. Files and how to rerun

`MX_analysis/` holds byte-identical copies of `report.md`, `metrics.json` and `SHA256SUMS` from analysis job 7768735 (check with `shasum -a 256 -c SHA256SUMS`). Code: `wf/research/mx/`; jobs: `pace/research/MX_*`. Raw scores (46,464 prompts, SHA-256 in `metrics.json` under `inputs`) are in the run archive. With `RUNS` the folder holding `gates/`, `eval/` and `practice/`, run `python -m wf.research.mx.analysis --root RUNS --out-dir RUNS/analysis_rerun`.

This prints section 6 and the first three rows of section 4; the arms `dest` and `absent` exist for `S` and `k4`. The other post hoc values replace the arm, condition, reference or mask:

```python
from pathlib import Path
from wf.research.mx import analysis as A, prompts as P, score as S, world as W
d = Path("RUNS/eval/qwen3.8-27b")
D = A.Data(W.items("eval", 96, P.EVAL_CONDS), S.load_scores(d, d / "DONE.json"))
for c in W.PAIR_CONDS:
    for r, g in ((r, g) for r in ("fail", "succ") for g in P.TASKS):
        x = D.content(c, r, g)
        print(c, r, g, D.est(x - D.neutral(c, r)), D.est(A.sig(x) - D.neutral_p(c, r)))
```
