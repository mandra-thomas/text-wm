# Independent review of `IV2_results_qwen3-8b_2026-12-15.md`

Reviewer: one independent methods reviewer, 2026-12-15. I read the note, the frozen design (sections 1, 3 to 9 and 11 to 16), `analysis.py`, `plan.py`, `posthoc.py`, `metrics.json`, `posthoc.json`, `report.md` and the run and smoke files. I reran both scripts and made extra read-only computations from the stored scores. Those are marked "reviewer's computation" and are not in the repository. Scripts: `/private/tmp/claude-501/s/713173697456/scratchpad/iv2res/review/` (`numcheck.py`, `extra.py`, `extra2.py`, `extra3.py`).

## Overall verdict

**Not ready to finalise: one blocking and five major findings. All can be fixed by text plus a few numbers from stored scores. No frozen reading, gate, Holm result or mapping verdict changes.**

- The frozen layer is faithful. Both scripts reproduce byte-identically, all eleven labels and ten mapping rows match the code's output, and gate failures are disclosed openly, including gates the code does not print.
- The problems are in the interpretation.
  - The central plain-language claim, that the goal does not move the end-of-history probe, holds only for one goal line against the other. Against the neutral line, both goal lines move the probe by three to four times the frozen margin.
  - F1's tested direction is a weak carrier of its own contrast, and the note does not say so.

## Findings

### 1. (Blocking) "The goal does not move the probe" is true only for aligned against swapped; both goal lines move it strongly against the neutral line

**Passages.**
- Section 2: "the goal does not move a linear probe of the container's state read at the end of the history".
- Section 4: "At k1 alone … the probe does not move".
- Section 8, under "It establishes": "at k1 the goal moves the PA-SB outcome without moving an end-of-history probe that reads the state".

**Why it is a problem.** F11 is aligned minus swapped. In PA-SB both lines name the *same container*: in the first held-out world, "put the apple in the locker" against "put the comb in the locker". The neutral line, "explore the house", does not name it. A change in the represented container state caused by a goal about that container would be largely common to both lines, and F11 cannot see it. Section 5 checks the outcome against the neutral line but never checks the probe.

Reviewer's computation (`dirs/probe_scores.json`, `sb_state@hist_end`, layer 16, divided by `sep`, frozen bootstrap), shift toward "open":

| Held-out members | Aligned minus neutral | Swapped minus neutral |
|---|---|---|
| Failures, k1 to k8 pooled | +0.47 (0.40 to 0.53) | +0.48 (0.42 to 0.54) |
| Failures, k1 | +0.63 (0.54 to 0.71) | +0.64 (0.54 to 0.73) |
| Successes, k1 | +0.13 (−0.02 to 0.27) | +0.13 (−0.04 to 0.29) |
| Failures, k8 | +0.34 (0.26 to 0.41) | +0.38 (0.32 to 0.45) |

- The frozen margin is 0.15.
- At k1 this is not a uniform offset. Failures move far more than successes, the gap between members falls from 2.15 to about 1.65 separations, and probe AUC falls from 0.79 to 0.74.
- "Internally registered" is defined on neutral prompts only. Of the 95 registered failures, 69 are still on the "closed" side under the aligned line, and 63 under both goal lines.

This does not prove belief distortion. The probe was fitted on neutral prompts, so part of the shift may be a wording or out-of-distribution effect. But "the goal does not move the probe" is wrong as plain language, and the only two PA-SB verdicts rest on it.

**Fix.**
- Keep the frozen label and both verdicts.
- In sections 2, 3.10, 4 and 8, replace "the goal does not move" with "naming the action's object rather than another object (both lines name the container) does not shift the probe by more than 0.15 separations".
- Add the table above as post hoc. State that "belief distortion: disfavoured" covers only the aligned-against-swapped contrast and says nothing about a shift common to both goal lines.
- Add the check that supports the residual-distortion verdict. On the 63 registered failures that stay on the "closed" side under both goal lines, the outcome effect is still 5.44 nats (4.34 to 6.60). At k1 it is 5.86 (4.68 to 7.09, 50 pairs).

### 2. (Major) F1's direction carries little of its own contrast, and it is not a "success-against-failure" direction

**Passages.**
- Section 2: "the goal's difference does not run along the neutral success-against-failure direction".
- Section 3.2, title and text: "the null result is not a failure of one-dimensional edits in general … the method can find a carrier at this site".
- Section 8, first sentence.

**(a) Name.** The direction is Hn minus Hf: an empty look that may have missed the object, against a reliable empty look. That is *still open* against *settled failure*. Neutral readouts are +1.1 and −9.5, while settled success is +17.3 (`posthoc.json: ls_neutral_level`). No success history enters the direction. The design also warns that it codes which look-rule sentence was read (section 12, "Rule identity"); the note omits this.

**(b) Strength.** The note's own section 6 shows that ablating this direction leaves 0.80 of the Hn-minus-Hf gap and 0.96 of the Hs-minus-Hf gap. So it carries only about 0.20 (0.18 to 0.23) of the contrast it was built from, and 0.04 of the real success-failure gap. F3 and F4 require a direction to carry at least 0.3 of its own effect. F1 has no such gate, and this direction would probably miss that bar (the edit differs, mean ablation rather than projection patching, so this is indicative only). A small share of the goal effect along a weak handle is weak evidence about the state or outcome code in general.

**(c) The rule-matched check.** The −0.003 (−0.013 to 0.008) is offered as a robustness check. Ablating that direction removes −0.05 (−0.13 to 0.01) of *its own* H0-minus-Hn contrast (reviewer's computation). It carries nothing measurable, so its null adds nothing.

**Fix.**
- Call it the "open-against-settled-failure look direction (unreliable against reliable empty look)" throughout, and state the rule-sentence confound.
- Move the 0.80 and 0.96 numbers into section 3.2 with the consequence in (b).
- Say that the rule-matched version is uninformative.
- Keep the label, but in section 8 write "replacing the component along this one direction removes at most about 4% of the effect".

### 3. (Major) The 0.49 goal-direction "positive control" is inflated and exceeds the whole-site share

**Passages.** Section 3.2: "removes 0.49 (0.43 to 0.56)". Section 8: "it does lie to a large extent along the goal's own direction".

**Evidence.**
- The whole site removes only 0.42 in the same cells. One component removing more than the whole site shows that shares are net effects of interacting edits, not fractions of a difference. The paired excess is 0.07 (0.04 to 0.10) (reviewer's computation). The note prints both numbers and does not comment.
- The pooled number is inflated by the cell the note itself sets aside. With the uninformative task, the goal edit removes 1.12 nats of a 0.62-nat effect. In the announced-random cell, which the note says F1 is "essentially" about, the share is **0.38 (0.34 to 0.42)** (`metrics.json: sets/ls/cells/goal|v|Hf/removal/proj:goal`).
- The goal direction is the training mean of this same aligned-minus-swapped difference, partly from the same two cell types. That the difference lies along it is close to true by construction. The control shows that the edit can work, not that a *state* edit would have worked.

**Fix.**
- Report 0.38 next to the 0.025 from the same cell.
- Explain that shares are not additive or bounded by the site's share.
- Replace the section 8 clause with "replacing the component along the goal's own mean direction removes about 0.4 of the effect in the announced-random cell".

### 4. (Major) The one secondary probe with a large goal shift is left out

**Passage.** Section 3.10: "Two secondary readings of the state agree in part … Probes after the container is named show small positive goal shifts: 0.027 … and 0.13 to 0.14".

**Evidence.** The frozen output has a third state probe, at the action's *object* token (`sets/sb/behaviour/probes/sb_state@act_obj/goal_shift_failures_standardized`). Its goal shift is **+2.05 (1.70 to 2.43) at k1, +1.82 at k2, +1.42 at k4 and +1.38 at k8**, about ten times the F11 margin or more. The wording "after the container is named" silently excludes it.

There is a good reason not to read it as belief. This probe barely reads the state (AUC 0.52 to 0.60, separation 0.71), and the token is the object the goal names. But leaving out the only strongly discordant secondary, without saying so, looks like selection.

**Fix.** Report it in one sentence, with its AUC and the reason it is not evidence of a state change.

### 5. (Major) Section 5's summary sentences contradict its own table and stored results

**Passages and evidence.**
- "Only in open LS houses do both sides contribute similar amounts." False for half of the open rows shown. With the announced-random task the sides are +2.18 and −13.53. It holds only for the uninformative task (+5.25 and −5.96).
- "On these items the goal effect is mainly a lowering …, not an inflation of a failing action." At k8 the aligned line raises failing predictions by +0.86 (0.11 to 1.64), as the note says two sentences earlier. In the **stated** condition it raises them by **+2.76 (1.84 to 3.60)**, nearly half of that 5.92-nat contrast (`posthoc.json: sb_line_against_neutral/stated|failure`). The stated row is missing from the table without mention, although the state is most explicit there.
- "No test above should be described as 'the goal raises predicted success'" is too broad beside +5.25 in open LS houses and +2.40 on PA-SB successes.
- The caveat on the neutral line covers LS only. In PA-SB the neutral line also does not name the container, while both goal lines do.

**Fix.**
- Restrict the "similar amounts" sentence to the uninformative task.
- Add the stated rows. Write "at k1 to k4 the contrast comes from the other-object line; at k8 and when the state is stated, the action's-object line also raises failing predictions".
- Add the PA-SB caveat.

### 6. (Major) The localization summary is inaccurate for PA-SB and omits where most of the layer-20 effect sits

**Passage.** Section 6: "The site carries the effect in a narrow band around layers 18 to 20 … Before that the effect sits at the cue's tokens, and from about layer 22 at the answer."

**Evidence** (`metrics.json: loc_curves`).
- PA-SB's site share is 0.03 at layer 18, 0.31 at 19, 0.26 at 20 and 0.16 at 21. Its band is 19 to 21.
- "Before that … at the cue's tokens" fails for the layers just before. In PA-SB the cue share is 0.48 at layer 12, 0.26 at 14, 0.12 at 16 and 0.08 at 18. In LS it is 0.39 at 16 and 0.31 at 17. At those layers the site, answer and whole-suffix shares are near zero or negative, so **no patched group accounts for most of the effect**.
- At layer 20, patching the *whole* post-history suffix removes 0.93 (LS) and 0.72 (PA-SB). The site removes 0.33 and 0.26, and the answer position 0.04 and 0.07. Most of the post-history effect at the tested layer therefore appears to involve tokens outside the edit site (shares need not add).

For a note titled "which internal component carries the goal effect?", the last point is the most important limit on every edit test, and it is absent.

**Fix.** Give the two bands separately, state the gap between cue and site, and add the suffix numbers here and in section 8's last bullet.

### 7. (Minor) One gated estimate is read

**Passage.** Section 7, prediction 3: "the unread estimates point the other way". F7 is not assessable and the prediction is void, so this reads a direction from a gated estimate.

**Fix.** Delete the clause.

### 8. (Minor) Predictions 11 and 15 are scored by visibly different standards

Prediction 11 ("negative point estimate") is met by the letter (−0.007) but scored "not confirmed". Prediction 15 is scored "confirmed by the letter" on +0.003. Both scorings are defensible. "Not determined counts as not confirmed" applies to F9's reading, while prediction 15 concerns a secondary with no reading. The note does not give this reason.

**Fix.** Add one sentence saying why the rule differs. In the total, say that the first half of prediction 15 has no evidential value.

### 9. (Minor) Rounding errors

Several values were rounded twice:

| Note | Stored value | Correct |
|---|---|---|
| 11.21 (sections 3.3 and 5) | 11.2047 | 11.20 |
| LS goal ablation keeps "0.96" (section 6) | 0.9651 | 0.97 |
| 1.15 (lower, open, announced random) | 1.1447 | 1.14 |
| 3.01 and −6.54 (PA-SB successes) | just under 3.005; −6.5346 | 3.00 and −6.53 |
| 0.05 (k4 gap, lower) | 0.0448 | 0.04 |
| 4.96 (registered k1, lower) | just under 4.955 | 4.95 |

None changes a conclusion.

### 10. (Minor) An unsourced claim that conflicts with the record

**Passage.** Section 3.4: "The earlier forecast from committed scores was right." I found no such forecast in the design, the status note or the review files I searched. The hashed record says the opposite: prediction 5 forecast that the label gate would *pass*.

**Fix.** Cite the file and commit, or delete the sentence. If it is kept, add that the frozen prediction was the other way.

### 11. (Minor) Post hoc subgroup claims are not labelled, and one sits under "It establishes"

The per-distance registration shares and the k1-only statements in section 4, and the k1 clause in section 8, come from `posthoc.json` or a per-condition secondary, but are not marked post hoc. Section 9 says that everything from `posthoc.py` is marked.

**Fix.** Label them. In section 8, separate the frozen readings from post hoc descriptions.

### 12. (Minor) Pre-specified secondaries that are not mentioned

- **Equal-length pairs.** Design sections 3.3 and 7.5 promise effects on equal-length pairs as a sensitivity. `metrics.json` holds only counts (24 of 63 pairs unequal in the goal and card cells), and the note is silent. Reviewer's computation: the F1 share is 0.028 (0.012 to 0.048) on equal-length pairs, and F2 is 4.28 nats (3.32 to 5.28), so both readings are robust. State the omission and add these as post hoc.
- **Also unmentioned:** state injection in PA-SB leaves 0.97 to 1.00 of the failures' goal effect; the steering shares; the LS belief and goal-role probes; the representation slope ratio, whose intervals are too wide to use; and F11's permutation null (observed −0.014 against a 95th percentile of 0.187). One sentence pointing to them, saying none has a reading, is enough.

### 13. (Minor) Wording that will mislead a new reader

- **Section 3.8:** "Only k1 and k2 had at least five pairs of each kind." The rule is per condition *and pair type*. k4 has 7 registered pairs in total, so the sentence looks wrong as written.
- **Section 1:** the site is not "each mention" of the object and container. It is their last tokens in the action line and, where they are named, the question. Mentions in the rules and history are not edited.
- **Sections 3.7 and 6:** the same model has a k8 pair ordering of 0.81 and an outcome AUC of 0.61. Explain that pair accuracy compares members within a world, while AUC also mixes differences between worlds.
- **Section 3.7:** "the end of the history is a poor place to read what this model can work out" should be limited to this linear probe. Other layers give k8 pair accuracies of 0.50 to 0.63 (reviewer's computation), which supports the limited version.
- **Section 3.1:** the "Frozen label" column paraphrases several labels (F3 to F6, F10). Quote them or rename the column.
- **Held-out LS items:** adjacent items share an object, so intervals may be slightly too narrow (design section 3.1). Mention it once.

### 14. (Minor) A condition on the second model is not reported

Design section 9 runs Llama "only if the minimal plan's gates pass and the owner approves". `run/jobs.txt` shows job 7758717 submitted at 23:04, before the Qwen job ended at 01:23, and six Qwen tests then failed gates.

**Fix.** State in the status paragraph who waived the condition and when, or log it as a deviation.

### 15. (Minor) `posthoc.py` documentation

- The docstring says the run folder needs `s0`, `s2` and `dirs`. The script also needs `loc/` and an existing `analysis/metrics.json`.
- One comment says it computes shares in "F1's, F2's and F4's" cells, but only F1's and F4's are computed.

I found no computational error in the script. The stage-2 against stage-0 check silently skips missing identifiers, but all 567 of 567 control rows do match, with a difference of 0.0. The unedited pair rows also match exactly.

## Checked and found correct

- **Reproduction.** The frozen analysis rerun gives byte-identical `metrics.json` and `report.md`, and `posthoc.py` gives a byte-identical `posthoc.json`. `SHA256SUMS` verifies, and `frozen.py --check` ran without error. All 763 copied files match `ICE_SHA256SUMS.txt`; the 734 others are 367 arrays and 367 index files. `wf/` is unchanged from the r3 tag.
- **Numbers.** By script, I compared about 85 estimates and intervals with the stored values. They cover all eleven test rows, the gate table, both cell tables, the F10 and F11 sub-estimates, and the section 4, 6 and 7 values. By eye, I checked sample counts, registration counts and shares, AUCs, reliabilities, polarity gaps, presupposition values, yes-shares, job times and smoke values. Apart from finding 9, all match.
- **Frozen rules.** Holm over all eleven tests with gated tests at 1, the 90% intervals for equivalence readings, and every reading match section 7.3.
- **Mapping.** All ten verdicts match section 7.4. The statement that no explanation verdict rests on an activation edit is correct.
- **Gates.** The six failures are reported clearly. The additional failures the note lists for F3, F4, F7 and F10 are right. The F7 near miss (0.283 against 0.3) is not talked up.
- **Predictions.** The count of 4 confirmed, 5 not confirmed and 6 void is right. Scoring predictions 1 and 5 as failed rather than void is the stricter choice and is disclosed.
- **Good practice worth keeping.**
  - The warning that the "legitimate excess" also appears at level −2.
  - The split of F2 by history.
  - The warning that F11 is uninformative at k4 and k8.
  - The refusal to call F9 an equality.
  - The treatment of F10 as a failed intervention.

## Not checked

- The activations are not in the copy, so I did not recompute directions, probes, reliabilities or the permutation null. I took `directions` and `probe_scores.json` as given.
- I did not rerun any model pass or the test suite, and did not contact the cluster. The claim that 8 GB of activations remain there is unverified.
- I did not trace section 5's "earlier post hoc work in LS and PA-SB" to a source. The note should cite one.
- The Llama run is out of scope.
