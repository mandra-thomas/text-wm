<!-- Confirming methods review of F1 version 2, by the same reviewer agent; saved verbatim. Responses: f1_coherence_design.md, section 14. -->

# F1 version 2 (95ffbd4): confirming methodological review

I read the note and code, checked the 58 worlds in the partial `build_v2` (all build cleanly), and ran small simulations through the committed `analysis.py` with 300 worlds and two models. I edited nothing in the repository and built no worlds.

## 1. Earlier blockers

| Earlier blocker | Status |
|---|---|
| 1. Plan fit confounded with naming | **Resolved for object match against task relevance** (worded as not separated). A related confound returns in issue B. |
| 2. Confound's own cell missing | **Resolved in structure.** Issue D concerns how faithful that cell is. |
| 3. Floor population; gate on another population | **Resolved by design.** The object is now shown, and the gate uses the same kind of failure. All four models are reported. |
| 4. Standardized margin on differences | **Resolved** for the share. The same mistake survives for "N0 about zero" (issue A). |
| 5. Arrival in the target's room | **Resolved.** |
| 6. Take demonstration | **Resolved.** |
| 7. Opposite models pooled to zero | **Resolved for equivalence labels.** Issue F covers positive labels. |
| 8. Outcome table | **Partly resolved.** Absence is no longer read as zero, but the table ignores R and KU (issue C). |

## 2. Remaining issues

### A. BLOCKER: the "coherence" reading cannot be reached
**Location:** section 7, "N0 about zero"; `labels`, `account`.

**Problem.** The rule needs every read model's 90% interval for N0 inside ±0.10. With 300 worlds that interval is about 0.19 wide, so each estimate must be within roughly 0.005 of zero. I simulated **coherence only, exactly true**, 60 times. The code `coherence` came back **0 times**. Every run returned `coherence_material`, with the sentence "whether the effect is present without history-task fit is not determined". The author's `power_weak.txt` shows the same (1.00 `coherence_material` at a true share of 1). "Naming only" is returned in 30 of 30 runs. The design can confirm one account and cannot confirm its rival, which is a built-in bias toward the favoured answer.

**Fix.** Define "mostly removed" on the share scale: the 90% interval of the share above 0.75 in the summary and in every read model, as one equivalence-family test. Use it in place of "N0 about zero". Report the power of every code at true shares of 0 and 1.

### B. BLOCKER: the share does not isolate the history fitting the *line*
**Location:** section 6, the share; section 8, "both" and "coherence"; section 9, cue control 1.

**Problem.** S and N0 differ in two ways. In S the history fits the line **and** concerns the **action's object**, which is named three times instead of once, examined, and left behind. A naming effect that simply grows when the action's object is salient produces S > N0 with no role for line fit. This is plausible: in X2, Qwen's effect is 3.1 nats when the object was never shown and 13.5 when it was. Section 9 discloses only overlap between the *line* and the history, not between the *action* and the history.

**Scenario, simulated.** The naming effect is 1.6 times larger when the history concerns the action's object, and line fit does nothing. The code printed `both` in 20 of 20 runs: "more than a quarter of the standard effect comes from the history fitting the line". That is false there. KU was 0.01 and R was positive, so the data contain the diagnosis and the reading ignores it.

**Fix.** No new scoring is needed. KU compares two lines on one history and one action, with the action's object outside both the lines and the pursuit, so it is the clean line-fit measure. Make KU/S (nats, per model, margin 0.25) a second primary share:
- Both shares material: "history–line fit contributes".
- Share material, KU/S not material: "the effect is larger when the history concerns the action's object. General line fit does not explain it; plan fit and the object's salience are not separated".
- Either undetermined: say so.

### C. BLOCKER: "not coherence" can be printed over evidence of a strong fit effect
**Location:** section 8, rows 2 and 3; `account`.

**Problem.** Neither row consults R or KU. I simulated a large fit effect on lines that do not name the action's object, with no extra lift when the history concerns that object (a ceiling, or the cancellation in issue D). KU was +1.8 and R was −1.4, both standardized. The code printed `not_coherence` in 20 of 20 runs, with a self-contradictory sentence: "present when the history fits neither line, but **reverses** when it fits the other line; history-task fit accounts for **less than a quarter**". Section 9's "a share that is not material rules out both" fails in the same case.

**Fix.** `not_coherence` should require R positive **and** KU/S not material. If R is negative, or KU/S is material, while the share is not, use a new code `fit_matters_elsewhere`. Delete "rules out both".

### D. SHOULD-FIX: S is not "the situation of RQ2 and X1", and the pursuit is an odd one
**Location:** sections 3, 8; the report's "the usual situation" and "standard effect".

**Problem.** In RQ2 and X1 the agent is usually still searching. Here it finds its object, examines it, **leaves it behind**, then opens the target empty-handed. Under the fitting line that is half pursuit and half evidence of *not* pursuing. The two can cancel, giving a null share that says nothing about real pursuit histories. The task-inference check does not detect this, because ranking the pursued line first needs only word matching. The section 8 sentence that "RQ2's and X1's effects are unlikely to be mostly coherence" leans on an unshown equivalence.

**Fix.**
- Rename S "own-object history", and drop "standard" and "usual situation".
- Drop that inference to RQ2 and X1, or restrict it to "this kind of fit".
- Pre-specify that a null share is qualified by the **fit** question, which keeps the task line. If the fitting line is not ranked first in at least 75% of histories there, print "the model does not judge these histories to fit the stated task; the null share is uninformative". The score already exists.

### E. SHOULD-FIX: a determined negative share prints "not determined"
**Location:** `labels`, section 8.

**Problem.** If the naming effect is *smaller* when the history concerns the action's object, the share is negative. With an estimate of −0.63, the code printed "share ... is not determined" in 20 of 20 runs. Issue D makes this outcome likely.

**Fix.** Add a label "negative" (95% interval below −0.25) with its own superiority test. Its reading: "the effect is smaller, not larger, when the history fits the line".

### F. SHOULD-FIX: ratio stability and one-model positives
**Location:** `labels`, `reading_for`.

**Problem.** The share is read if the **summary** S is positive. One read model with S near zero then has an unstable ratio that enters the mean. "Share material" and "N0 positive" can also be carried by one model with no flag, because the disagreement rule fires only on opposite determined labels.

**Fix.** Read the share only if S is positive in **every** read model. Otherwise average only those models and name the rest. For each positive or material summary label, print how many read models carry it individually.

### G. MINOR
- **KU is missing from the report's labels.** The note promises KU per model as an interval label. `analysis.py` computes `KU_interval_label`, but `report.py` prints "no label" and never the per-model value.
- **Additivity.** "Anything the history does to the action alone cancels" holds only on an additive log-odds scale. Print the mean score of the unnamed line per history type beside S, N0 and R.
- **Power model.** `f1_power.py` assumes the additive account only. Add scenarios B and C above, so that the table reports wrong readings as well as power.
- **Placeholders.** Sections 10 and 11 must be filled before the tag.

## 3. Printed readings not warranted by their labels

- `not_coherence`: unwarranted when R is not positive or KU/S is material (C).
- `both`, `coherence` and `coherence_material`: the phrase "comes from the history fitting the line" is unwarranted unless KU/S is material (B).
- "Share not determined": wrong when the share is determinedly negative (E).
- `coherence`: warranted when printed, but unreachable (A).
- The remaining codes are warranted.

## Verdict

**Ready after the listed fixes.** The crossed design is sound, and the items and arms need no change. A, B and C must be fixed before the freeze, because as written the analysis can print a false answer to the study's question in either direction, and it cannot return one of the two main accounts. All three are changes to estimands, labels and wording over scores already planned, at no GPU cost. D, E and F should go in at the same time. I do not need to see it again if planted-effect tests cover five cases: coherence only, naming only, scenario B, scenario C, and a negative share, each returning the intended code.

