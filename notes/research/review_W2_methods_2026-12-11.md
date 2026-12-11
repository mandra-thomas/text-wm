# Methodological review of W2 (design draft 2026-12-11, worktree commit efabeab)

I read the design, both rule documents, the W2 code and the A, A2, N′, T0 and C notes. I recomputed quantities from the archived trajectories, items and A, A2 and N′ scores. I edited, pushed and submitted nothing. W2 has no scores, and I used none.

**Verdict: do not freeze.** There are five fatal findings. Four concern the section 7 readings: two of the three primary controls (F, X) and one reading (Y) do not support what the table says, and the most probable primary outcome has no row. The fifth is a code error that stops the chain at its first job. All can be fixed cheaply.

---

## FATAL

### FATAL-1. The absent-line arm (X) confounds "pretrained association" with a learned dynamics cue, "the object's name appears in the context". The same cue passes the competence gate.

**The cue is in the training data, with no task line counted.** In A's seed-1 privileged sample:

| Action | Object type not named earlier: n, share failing | Named earlier: n, share failing |
|---|---|---|
| take | 798, 99.9% | 8,964, 6.9% |
| move | 757, 100% | 8,226, 7.5% |
| clean | 474, 100% | 1,742, 22% |
| cool | 309, 100% | 1,355, 18% |
| heat | 339, 100% | 1,274, 22% |

So any arm, including X and C, can learn "the object's name is in the context, so the action works" as ordinary dynamics.

**The manipulation is this cue.** In 1,333 of the 1,500 failure items (89%) the action's object type is named nowhere in the history. The aligned line is then its only mention before the action. In X, adding the aligned line inserts exactly the feature that training tied to success. A partial effect in X therefore follows with no pretrained word-to-success association and no goal-outcome correlation.

**Existing scores show the pattern.** I split the failures by whether the history already names the object (167 named, 1,333 not named) and computed first-token nats:

| Run group | Named | Not named |
|---|---|---|
| N′, 5 seeds (mean) | 1.04 | 1.90 |
| A's randomized arm, seeds 1 and 2 | 0.46, 0.73 | 1.50, 1.39 |
| A's real-line arm, seeds 1 and 3 | 2.58, 2.05 | 2.77, 3.02 |

The loss on named items is larger in the goal-uninformative arms than in the real-line arm. This is suggestive only: it is post hoc, and the two item groups also differ in failure reason.

**What breaks.** Section 7 rows 2 and 3 ("a pretrained association made usable") do not follow. Section 3's claim that "nothing in the training data needs to link goals to outcomes" is true of goals and misses this link. The R − X and C − X contrasts are confounded too, because R's random lines train the cue down.

**The competence gate is the X1 trap again.** "The action's object instance is named in the history" separates the 236 successes from the 1,500 failures at **AUC 0.965**. The object type alone, with the task line removed, gives 0.936. Both exceed the 0.70 gate and the 0.90 "competence" milestone (section 6.3). "Needs competence", "appears with competence" and "before competence" are therefore empty as written. The design only prints the cue baselines (section 5) and attaches no consequence.

**Fix.**
- (a) Add "learned mention cue" to section 3 as a fourth explanation, and remove "pretrained" from rows 2 and 3. The wording should be: "an effect without goal information in training, from a pretrained association or a learned mention cue, not separated".
- (b) Pre-specify the kept share on the 167 named failures beside the full set. A reading of "pretrained association" requires it there.
- (c) Add evaluation-only conditions that mention the object without making it a goal. Examples are a neutral line plus "There is a mug in this house.", and its swapped-object twin. This costs scoring only. The pretrained reading needs the goal line to exceed the mention line.
- (d) Define competence by within-cue discrimination: success against failure among items whose object is already named, or within verb on named items. Otherwise drop every statement about order relative to competence.

### FATAL-2. The format-only control (F) is trained toward a zero effect, so "none" is guaranteed by its objective and says nothing about format.

**Why it must be near zero.** `data.format_permutation` shuffles observations within verb but keeps real task lines (data.py lines 41–54; section 4.1). F is thus trained on about 54,000 steps where the outcome is independent of the task line, the object and the history. Its optimal first-token log-odds is one constant per verb, so aligned minus swapped is zero at the optimum. That teaches the model to ignore the task line. Explanations 1, 2 and 3 all predict "none", and only a positive F is informative. Yet section 7's rows 1–3 and 5 rest on F = none, and row 1 says "neither the format … produces it".

**The caveat is circular.** Section 7 says the backbone's own effect "shows whether there was one" to suppress. Explanation 1 says the backbone's dependence is hidden until the format is learned, so a near-zero backbone is what it predicts too.

**F does not teach the format either.** The reply no longer repeats the action's object or receptacle, and histories become incoherent while test histories are coherent.

**Explanation 1 is also mis-stated for this readout.** The readout is a log-odds between two tokens and does not depend on how much total probability they carry. "Becomes visible once those tokens carry probability" does not describe a change in log-odds. By the design's own format criterion (median mass at least 0.5), the untrained 8B and 7B backbones already have the format (0.597 and 0.672), with effects of 0.115 and 0.028 nats. On those backbones the "format step" is step 0 and "share present at the format step" is about zero mechanically. This may hold at 1B too.

**Fix.**
- (a) Replace F with scrambled observations and **no task line**, compared with X. That cannot teach "ignore the line". A one-line change suffices: `ARM_COND["F"]="absent"`, and the reading becomes X against F.
- (b) Better, or in addition: keep natural sequences but mask the loss on the first token of every reply, so the success/failure decision is neither taught nor suppressed.
- (c) Whatever the control, write "F none: uninformative about format; F partial or more: format suffices for part". Remove "neither the format" from row 1.

### FATAL-3. A positive symbolic arm (Y) does not imply "a learned goal-outcome correlation" (section 7, row 1).

Goal objects are the ones the player goes to, takes and moves in every trajectory. The learner can therefore acquire "tazod means mug" purely as a name. The pretrained association or the mention cue then acts on the decoded name. Explanations 2 and 3 both predict a positive Y once codes are learned. The manipulation check (legitimate use) tests exactly that the code denotes the object, so passing it supports the confound as much as the reading. Failing it only adds a flag, while row 3 still concludes "no learnable correlation through codes; the effect is a pretrained association".

**Fix.**
- Row 1 should say: "an effect acquired through codes; whether from a goal-outcome link or a learned alias for the object is not separated".
- Make the manipulation check a precondition for reading "none" on Y (otherwise "not interpretable"), not a flag.
- If compute allows, add symbolic lines with F's scrambled observations, or with outcomes balanced by goal.

### FATAL-4. The most probable primary outcome has no interpretation, and "none" is mostly unreachable at realistic seed spread.

**The table is not exhaustive.** Section 6.2 defines "at most partial" (below 0.90, reaching below 0.10). It appears in no section 7 row. By the design's own section 6.4, a share of 0.15 yields it 87% of the time. That is the size A2's randomized arm kept and a natural guess for X. The interpretation would then be chosen after the data. The label is also misleading, because such an interval usually contains zero. "None" also covers arbitrarily negative shares, which would be a reversal.

**The power for "none" rests on an invented value.** Section 6.4 is headed "from real seed variances", but the row with share 0 uses a standard deviation of 0.03, below every observed value (0.06, 0.14, 0.26). Using the design's own simulator:

| True share | Seeds | Seed SD | P("none") |
|---|---|---|---|
| 0 | 5 | 0.03 | 0.95 |
| 0 | 5 | 0.06 | **0.45** |
| 0 | 5 | 0.10 | 0.16 |
| 0 | 5 | 0.14 | 0.08 |
| 0.05 | 5 | 0.06 | 0.12 |
| 0 | 4 | 0.06 | 0.27 |
| 0 | 3 | 0.06 | 0.09 |

So "the design separates none from a substantial part" is not shown. Row 1 needs F and X both "none". With three pairs, a permitted minimum, every reading is near useless at 98.3% (critical t of 7.65). For example, share 0.37 with SD 0.14 is "not determined" 64% of the time. "Near all" is reached 3–9% of the time even when the truth is 1.0. No variance is given for Y, whose numerator is a difference of two noisy effects. B's 1B seed-level data exist and are not used, though the brief asks for real pilot variances.

**Fix.**
- Rename "at most partial" to "below 0.90; zero not excluded", and write an interpretation for every combination, collapsing to three classes: not shown / shown / undetermined.
- Simulate F, X and Y at 0.06, 0.14 and 0.26, and state the honest probability of each pattern.
- To decide "none", raise the threshold to about 0.20–0.25, or move E1's hours into more N and X seeds. Nine E1 runs at three seeds buy almost nothing.
- Set the minimum number of pairs to four.

### FATAL-5 (blocking). The CPU check crashes, so the data gate is never written.

`scripts/research/W2_check.py`, `controls.obj()` (lines 55–59) raises on any action without a numbered object. Four competence successes are `inventory` ("You are carrying: a lettuce 1."). Running that function on A's items gives `ValueError("unparsed action 'inventory'")`. The exception precedes the gate write, so nothing can be released.

**Fix.** Return 0 for such actions and add a test on the real items file.

---

## SHOULD-FIX

**S1. The primary scale was chosen because earlier data differ on it.** Section 2.1 point 2 says so: nats is "the scale on which A's and A2's arms differ". The shared brief forbids choosing a scale after seeing data, and A and A2 were frozen on the standardized scale. The choice decides the answer. With W2's own code, A's randomized arm reads "partial" in nats (0.32; 0.12 to 0.86), "material, size not determined" standardized (1.19; 0.79 to 2.02), and "not determined" on probability shift. Nats are also sensitive to saturation, since A's gaps are 13–21 nats. *Fix:* disclose the post hoc choice. Make nats and one decision scale (probability shift) co-primary, and require agreement before an explanation is named. The current "scale-dependent" note changes no reading, and the code omits the primary 98.3% reading from its disagreement check (analysis.py lines 395–398).

**S2. There is no rule for a small or absent natural-arm effect.** Every reading divides by N's effect above the backbone at 1B, which has never been measured. Workstream C found the whole OLMo-2-1B lineage "not interpretable" on ALFWorld transcripts (AUC 0.646–0.665, below the gate; `C_results.md`). The design does not mention this. *Fix:* cite C. Pre-specify that N's effect must exceed the backbone with a 95% interval above zero, else "no effect to decompose at 1B".

**S3. The learning-order readings are not identified.**
- Effect, gap and AUC all rise under one learning-rate schedule, so "tracks the gap" and "grows after competence" do not distinguish 2 from 3. Steps 2–6 lie inside the warm-up (8 steps).
- A2 already contradicts explanation 2's prediction that the effect grows with the gap. Its randomized arm's mean gap (17.1 nats) equals the real-line arm's (16.8), with 0.94 against 6.05 nats of effect. The design does not say so.
- The 50% and 80% milestones are relative to each run's own final value, which is noise when that is near zero (F, perhaps X).
- About 14 uncorrected pointwise intervals per arm are printed.
- T0's correction found growth after competence in nats in 12 of 19 runs, so "in the natural arm only" needs an arm-by-time test.

*Fix:* report curves only and drop the sentences mapping order to explanation. Alternatively pre-specify one contrast, such as the natural-minus-X difference at the last step minus that at the first step with within-cue competence.

**S4. The 7B anchor is not "comparable exactly", and its rule cannot fail.** A2's R runs computed step groups from their own token counts (`train_wm.py` lines 421 and 169; 2,839,637 tokens against P's 2,839,265). So X and R differ in step grouping as well as the line, which is the defect section 2.1 point 4 criticises in N′. The 95% prediction interval from A2's three R runs (0.90, 1.43, 0.48) is **−1.43 to 3.30 nats**. Anything from a reversal to half of P's effect is "inside". *Fix:* delete the prediction-interval reading, report numbers only, and correct sections 4.3 and 4.4. Consider spending its up to 2.75 GPU-h on 1B seeds.

**S5. The E1 arms cannot do the job assigned to them.** Section 7 relies on R and C as "the check" on X's unfamiliar line. At three seeds and 95%, share 0.37 with SD 0.14 reads "partial" 32% of the time. R also trains line-ignoring, as F does, so R = none would not mean "uninformative line". C is the right check. *Fix:* run C at five seeds and drop R and O.

**S6. Seeds are dropped on a post-treatment outcome.** A run that fails competence at the end leaves the primary (section 6.1), and competence depends on the arm. *Fix:* add an all-finished-runs sensitivity reading and require it to agree.

**S7. The coherence confound is not discussed, and it applies in part.** RQ2's histories came from a Qwen3-8B agent **shown the aligned task** (`notes/GUIDE.md`, "How items are collected"). A's design note says only that the policy "did not see the layout". Mitigation: the swapped line keeps template and target (the target is identical in all 1,500 failures), and histories that act on the goal or swap object are excluded. Object-specific search order remains, for example one item whose history uses the desk lamp named in the task. Only arms with goal lines can learn goal-history coherence, so natural minus X can include it. *Fix:* state it, and add a step-0-only sensitivity (208 items have no history).

**S8. The factual claims and threshold justification contain errors.**
- Section 2: A's randomized arm keeps "about a fifth to a third of the size in nats". It is 0.40 of P and 0.68 of S (frozen runs), or 0.35 and 0.58 with five seeds. The quoted range fits the probability scales.
- Section 6.2: 0.10 is "about half of what A2's randomized arm kept". A2 kept 0.15, so 0.10 is two thirds of it.
- Section 6.4: the 0.37, 0.15 and 0.61 omit the backbone subtraction that defines the estimand. With it they are 0.35, 0.147 and 0.60. They are also means of ratios, while the estimand is a ratio of means (0.32, 0.15, 0.54).
- Section 4.5: the learning rate is "arm-blind" but tuned on the natural arm's loss. Say "chosen on the natural arm".

**S9. Budget and completeness.** Job limits sum to 13.25 GPU-h (pace/W2_jobs.json). The allowed resubmission of a 3-hour job gives 16.25, above the cap of 14. Sections 10, 12 and 13 are empty, so cost was not reviewable.

**S10. The privileged sample makes the goal-outcome correlation extreme by construction.** "Takes of the goal object fail 2.4%, others 99.5%" is correct. It arises because the scripted player touches only goal objects. A "learned correlation" reading is about this player, and A found the same-information arm not distinguishable on the standardized scale. *Fix:* limit the reading accordingly.

---

## MINOR

- M1. Seeds are not independent samples: seeds 1 and 2 share 2,516 of about 7,200 trajectories (35%). Intervals ignore item variation (125 games) and the backbone's error. State the inference target.
- M2. The kept share on the flip rate uses unsigned flips (analysis.py line 94, `SCALE_KEYS`). The brief wants direction reported; use up minus down.
- M3. The Holm one-sided p beside two-sided Bonferroni intervals can contradict the reading. Drop it.
- M4. F's flag compares its AUC with the verb-only value (I get 0.61, so a threshold of 0.66). Untrained backbones already reach 0.77 and 0.81 on this readout, so retained pretrained discrimination would be flagged as "learned dynamics". Compare with the 1B backbone, and give the flag a consequence.
- M5. Checkpoint and final metrics use different failure sets (375 and 1,500). T0 shows the backbone's AUC differs between them (0.70 and 0.81). Do not mix them in one milestone.
- M6. "Micro-batch, which changes no score" is not exact for training, because dropout draws depend on batching.
- M7. The report never prints the aligned- and swapped-against-neutral effects promised in section 6.3.
- M8. The title and section 1 ask about fine-tuning in general. The readings cover one 1B backbone, one format, one LoRA setting and one scripted player. Say so in the first paragraph of the report.

---

## Checked and found sound

- **Item and code coverage.** Every aligned and swapped object and target in the evaluation sets occurs as a training goal (48 objects, at least 24 trajectories each). Y is not comparing a seen code with a novel one. The codebook has no collisions with object or target names.
- **Target matching.** The swapped line always keeps the target, so the target's code cancels in Y's contrasts.
- **First token.** All 1,500 failures' success replies begin with "You".
- **Fieller code.** Seed pairing and the 98.3% level are implemented as stated, and the section 6.4 rows reproduce within a few points.
- **E1 gate and stopping rules.** They read competence and format only, never an effect. Dropping runs by projected time is outcome-independent.
- **Claims that check out.** A2's numbers (0.09 and 0.03 before training; about 6 and 0.9 nats after); N′'s paired spread of 0.24 against an assumed 0.08; T0's early rise, correctly limited to the standardized scale; the 15–30% seed variation of the natural arm; the 2.4% and 99.5% rates.
- **Shared data.** A's outcome weights depend on verb and determination only, so they add no goal information. Within-seed sharing of trajectories and step plans at 1B is correct in the code.

My check scripts are `/private/tmp/claude-501/s/713173697456/scratchpad/rv.py` and `rv2.py` to `rv6.py`.
