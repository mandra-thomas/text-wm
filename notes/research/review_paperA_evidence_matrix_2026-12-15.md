# Independent review of the Paper A evidence matrix, with responses (2026-12-15)

**What this file is.** Part 1 is the review of `paperA_evidence_matrix.md` as committed at 2a52d41, by one reviewer who had not seen
the note being written. It is verbatim **except** for a few passages that quote or judge wording for a manuscript rather than
evidence. Each is marked with square brackets where it was cut or shortened, and no finding was removed. The complete verbatim text
is kept locally, outside the repository. Part 2 answers every finding.

# Part 1. The review

## Independent review of `notes/research/paperA_evidence_matrix.md` (2026-12-15)

**Reviewed:** branch `origin/research/paperA-evidence-matrix`, commit 2a52d41. **Method:** every source below was opened at the
commit the matrix's section 2 names, in a detached worktree. No model was scored, no job submitted, no other note edited.
Line numbers are lines of the named file at that commit ("matrix" = the note under review).

**Verdict: not ready; ready after fixes.** The quoted numbers are almost all right (the matrix's own checker passes, 194 of
194). The problems are what some numbers are said to show, and evidence the sources contain that the matrix leaves out.
2 blocking, 15 major, 12 minor.

Two quantities below were computed for this review and are post hoc. They are marked **[computed here]**.

### Blocking

#### B1. "Raised predicted success in all seven models" (I1) is not what the contrast shows
Matrix lines 25-26 and 244-245: under an announced-random task, "a task naming the
action's object still raised predicted success in all seven models".

LS's P2 is a contrast between a task naming object A and a task naming object B (`LS_results_2026-12-15.md` lines 102-106 and
169). The same note warns, for the settled contrast, that "the contrast alone does not say which of the two tasks moved the
prediction" (lines 323-325). [One sentence on wording omitted.]

**[computed here]** from LS's committed `evaluation/*/scores.jsonl` at 573a78c: 96 items, content log-odds, open histories H0
and Hn, announced-random cells (`goal|v`), each line minus LS's neutral line. The A-minus-B column reproduces LS's P2.

| Model | Names A, minus neutral | Names B, minus neutral | A minus B |
|---|---|---|---|
| Qwen3-8B | -0.09 (half-width 0.33) | -5.70 | 5.61 |
| Llama-3.1-8B | +0.04 (0.03) | -0.25 | 0.29 |
| Mistral-7B | -1.14 (0.50) | -2.59 | 1.45 |
| OLMo-2-7B | -0.20 (0.05) | -1.78 | 1.58 |
| Qwen3.5-9B | -0.09 (0.03) | -0.48 | 0.39 |
| Qwen3.8-27B | +0.34 (0.02) | -0.34 | 0.68 |
| Gemma-4-31B | +0.66 (0.45) | -12.37 | 13.03 |

Against neutral, the line naming the object is above zero in three models, by small amounts. It is below zero in three and
undetermined in Qwen3-8B. Most of P2 is the other-object line lowering the prediction. Caveat: LS's neutral line ("explore the
house", no generator sentence) is not matched to the goal prompts (LS lines 327-330), so this split is descriptive.

**Fix:** write "a task naming the action's object gave higher predicted success than one naming another object, in all seven",
add the split with its caveat, and change section 1 point 2 and the I1 "Positive" cell. The word "inappropriate" survives (the
exact contrast is zero); "raises" does not.

#### B2. D1 and section 1 point 4 leave out the evidence that decisions do change at natural states
The row claims "Decisions change at natural exposure" and answers "Not determined", "No, at any size costed so far". Section 1
says almost no decision of the needed kind arises. That holds only for settled-failing actions on the goal object. At the
**same natural states**, in the matrix's own sources, the task line changes executed actions in several prompted models:

- **Prework (d), D2** (`paperA_cpu_prework_results.md` lines 278-286, 301-313, 333-336). Net states per episode where the aware
  choice fails and the blind one works, common threshold: Qwen3-8B +0.60 (0.36 to 0.87), Llama +0.40 (0.13 to 0.71), Mistral
  +0.30 (0.10 to 0.53). Most of it runs through rejected working non-goal actions. That note
  keeps two goal dependences apart at the decision level. The matrix does not.
- **HC, decision level** (`harm_causal_results.md` lines 118-135). Information-gathering actions lost per episode: Qwen +0.52
  (+0.30 to +0.75), Mistral +0.31 (+0.08 to +0.60). Suppression swaps: Llama +0.16 (+0.07 to +0.25). The matrix lists D3 as
  "Scores yes" and says nothing about these decisions.
- **Stage 1b** (`decisionsim_agent_results.md`, "Qwen3-8B as the contrast"). Chosen action fails +2.29 points more often (+1.36
  to +3.33), p 0.001. The matrix cites Stage 1b for D1 without this.
- **natcons** (`natcons_results_2026-12-15.md` lines 317-334, and 293-301). Qwen3.5-9B: +1.08 failing executions per episode at
  log-odds 0 and +0.68 at natcal, p 0.0001 each. Goal-object failures under argmax: Llama +0.284, p 0.0001.
- **Option C, yes/no loop** (`optionc_results.md` line 180). +1.12 invalid actions per episode (+0.33 to +1.96), frozen label
  "harm, attribution not identifiable". This is a live loop with a prompted model. The matrix quotes only the primary run.

These are secondary, descriptive or post hoc, mostly unadjusted, and mostly an any-task effect rather than object naming (HC
section 4). They do not show a success loss. But "not determined, unfixable exposure" is the wrong summary, and the ranking of
gap 6 rests on it.

**Fix:** split D1 in two: (a) extra settled goal-object failures, bounded by exposure; (b) any executed-action change, seen in
several models, unadjusted, mostly an any-task effect, cost not determined. Correct section 1 point 4, D3, D6, gap 6 and section 8.

### Major

#### M1. Section 1 point 1 compares failures in probability with successes in nats
Failures are dismissed for the two newest large models because the **probability** shift is under 0.01. Successes are then called
positive in all seven models, in **nats**. On LS's probability scale the settled-**success** shift for the same two models is
also near zero: Qwen3.8-27B +0.007, Gemma about 2e-11 (LS lines 399-400). In nats their settled-failure shifts are not zero
(+0.097 and -1.250). Only PA-SB shows a success shift that is large in probability for Qwen3.8-27B (0.54). The matrix gives the 0.007
at line 222 but never Gemma's value. The "claim that travels best" is supported in nats only. State both outcomes on both scales.

#### M2. Gap 2 says ALFWorld splits are missing that are already committed
Matrix lines 419-425 call the two lifts uncomputed, with "RQ2's yes/no scores ... not covered", and offer only a 1,000-item probe.
On `main` at b3ad5ea:

- `notes/rq1v_v2_metrics.json`, `yes_no.aligned_vs_neutral_failures`, 4,666 items: Qwen3-8B +2.52 (2.28 to 2.77) of 2.80;
  Llama +2.44 (2.28 to 2.61) against a contrast of 2.21.
- `notes/interp_results.md` section 13.2 tabulates the same split by stratum for Qwen3-8B.
- `notes/exploratory_results.md` line 39, two-candidate: the swapped line alone lifts L by 2.56 and 1.20 nats.
- `aligned_vs_neutral` in the families, wave B and size metrics files, two-candidate, every model. The aligned line is above
  neutral in 13 of the 14 competent models; the exception is Qwen3.8-27B, -0.15 (-0.23 to -0.08).

So in ALFWorld the matching line does raise predicted success over "explore the room", on both readouts for both RQ2 models.
That part of the gap is answered. The matrix also omits that tau-bench has the opposite make-up (Qwen3-8B: +1.42 aligned, -2.56
swapped; `tau_results.md`, "Other readouts"), and that F2 reports the split too. It compares a two-candidate ALFWorld number with
a yes/no TextWorld number without saying so. The committed yes/no split shows the difference between platforms is not just readout.

The registered-item split that lines 30 and 284-285 call uncomputed has been on `origin/research/mechanism-ladder` since
e3b0d06 (06:27, after the matrix's stated cut-off and before its commit; written reading in 21cbb24). Its post hoc result: on
Qwen3-8B's registered failures "only the swapped-line penalty survives"; the aligned line does not raise the prediction. That
changes what M2 may say. The gap should be re-scoped and the M1/M2 entry updated.

#### M3. Row M2 ("one model, one platform", replication "None on failures") omits sources the matrix cites
- `exploratory_results.md` line 138: on ALFWorld items whose state question and twin are both answered correctly, the effect is
  1.11 of the overall effect for Qwen3-8B **and 1.01 (0.92 to 1.10) for Llama-3.1-8B**. The matrix quotes only Qwen's value.
- Same table, line 135: stating the deciding facts removes 25% of Qwen's effect and 2% of Llama's. Omitted, though it is the
  direct ALFWorld counterpart of W3, the matrix's best evidence for M1.
- `F3b_results.md` section 4: on failures where chat Qwen is at least 90% sure the agent is elsewhere and gives at most 10%
  success, the aligned line adds 0.49 (TextWorld, 58 failures) and 0.66 (ALFWorld, 23). The overall reading is "not supported".

All are exploratory with weak registration measures. They should be listed as such, not replaced by "None".

#### M4. Row M3 cites W3 as replication "same direction"; W3 says the opposite
The claim is "the fact is read but not applied". `W3_results.md` lines 117-120: "**Application failure** is not it: given the
evaluated condition, Qwen predicts failure on every item ... What remains is a failure between retrieval and application". W3
locates the failure in deriving the relation; PA-SB locates it in the outcome question after a stated state. Move W3 to
evidence against, or narrow the claim.

#### M5. Row M7 says a general "Yes" push was "None tested on another platform"; it was
- W3, TextWorld, Qwen3-8B (lines 73-76): with the condition stated, the task line moves a placebo question by the same amount as
  the outcome (ratio 0.99, 0.88 to 1.12), "a general push of about one nat toward 'Yes' on any question". OLMo-2's placebo moves 0.08.
- `exploratory_results.md` line 146, ALFWorld: for Qwen the task raises "Yes" equally on the state question and its twin.
- E asks both polarities in ALFWorld: generic shift 0.057 (Qwen plain, later steps), 0.994 (Qwen plain, step 0), -2.237 (think
  block), 0.747 (Llama, not separated). It disagrees across formats, which is worth reporting.

#### M6. Row B3 cites the wrong House-B slopes
The row is about matched **non-goal** evidence and gives "House-B slopes 0.21 and 0.16". Those are the **history evidence**
slopes under the neutral prompt (`bayesenv_results.md` section 4, first row: 0.207, 0.162). The matched non-goal cue there is the
house tag, with slopes **-0.043** (-0.084 to -0.002) and **-0.018** (-0.029 to -0.007). House-B therefore shows no correct use of
the matched cue. The checker cannot catch this: the numbers are right and the contrast is wrong.

#### M7. I1 presents House-B as clean support and omits its contrary comparison
Directly after the +1.41 and +0.42, `bayesenv_results.md` (line 163) says that outside the announced arm, under the
**uninformative** generator, the key task **lowers** the log-odds relative to the coin task by 0.20 nats in both models. There
the goal contrast is positive only with the announcement wording, so a wording effect is a live explanation. The note also
reads goal-minus-tag as not detected (MDE 0.59 and 0.34), which bears on M6 and "is it the goal?". Neither fact is in the matrix.

#### M8. "Is it about goals?" is answered from open histories only; the settled-failure contrasts point the other way
Line 251 says the goal moves predictions more than the label in four models. The LS metrics file also holds the contrast where
failure is settled (`S3_goal_minus_content_label_settled_failure`), the paper's core case, in the models that pass that gate:
Qwen3-8B **-1.154** (-1.600 to -0.707), Qwen3.8-27B 0.000 (-0.043 to 0.044), Gemma **-1.168** (-1.243 to -1.093). In no readable
model is the goal contrast above the label's. Qwen3-8B reverses relative to its open value (+2.583).

For M6 ("goal role adds", "5 of 7"), LS's primary P4 on settled failures is +1.649 in Qwen3-8B, not robust to card-frame
clustering (-0.175 to 3.472), and **lowers** in Qwen3.8-27B (-0.157) and Gemma (-1.040) (LS lines 238-240, 349-356). The matrix
says only that this test "is readable for three models" and withholds the signs.

#### M9. "Six of the seven use every stated frequency at under a tenth of its strength" is false
The matrix (lines 26-27) generalises from the cue slopes. LS also states a look's miss rate (6 in 20). Gate G3 measures use
of it against an exact 1.20 nats: Qwen3-8B 1.57, Mistral 2.79, Llama 0.50, Qwen3.8-27B 0.42, OLMo 0.34, Qwen3.5-9B 0.12 (LS line
137). Only Qwen3.5-9B is near a tenth. The inference at lines 248-249 (a "general failure to use stated frequencies") and gap 5's
"models that ignore all stated frequencies" need restricting to the task and label generator frequencies.

#### M10. Evidence that failures move more is left out of E2
The matrix says failure-specificity is "contradicted in LS and tau" and that X1 and X2 "cannot settle this". It never says what
they found. X2 labels a determined **discrimination cost** in TextWorld in both readable models: D +0.59 (0.48 to 0.70), failures
6.89 nats against twins 3.63 (`x2_results.md` sections 5-6). X1 has a determined narrowing for Llama on the full score (failures
move 1.18 nats more). The last-observation caveat is a reason to discount these, not to hide the direction. "More in most
comparisons" (section 8) should count them.

#### M11. The newest models: a same-scale comparison exists, and the one null is fragile
- Lines 265-266 say the standardized effects 0.25 and 0.20 are "on a scale defined differently from the older models'". Wave B
  rescored the older models on its own scale in the same table (`families_waveb_results.md` lines 144-157): Qwen3-8B 1.00,
  Mistral 0.96, Llama 0.93, Gemma-2 0.61, Qwen3-32B 0.45. The decline is visible on one scale. Hiding it weakens G1's exceptions.
- Lines 212-213 use Qwen3.8-27B's -0.02 nats as the evidence against E1. Its source calls that reading **numerically fragile** and
  **format-dependent**: without empty think blocks in the examples it moves by +0.57 and "becomes clearly positive" (lines
  189-194, 230). Its yes/no effect is +0.41 and its share test is supported. Quote these together.

#### M12. Section 9 item 4: the omission is real, the conclusion added to it is wrong
The status bullet does omit the shuffle. But "The harm comes from the spread of the values, not from which history gets which
value" drops the sign. The source says "the **size, sign and spread**" (`harm_causal_results.md` lines 262-264): reversing the sign
of the same values, with the same spread, costs 0.68 against 2.08 (lines 258-260, 309). The finding is also for rp1 only: for r0
the real assignment costs 0.23 against 0.92 shuffled, so assignment matters there. An accusation should not add a new error.

#### M13. Section 9 item 6 attributes to the claim-to-test map sentences it does not contain
The two quoted sentences are shortened from the gap audit (lines 51-53). `paperA_claim_to_test_map.md` at 6e854d0 contains
neither. The second quotation also drops the audit's conditions, "a positive control of matched strength and adequate power".
LS's positive control failed in two of seven models and is used at under a tenth of its strength in four more, so "no longer
true" is too strong for the full sentence. Say the audit is superseded in part, and remove the map or cite what is wrong in it.

#### M14. Gap 1's stake is overstated
[Quoted wording omitted: the matrix said a null in PA67 would reduce the result to a few older models on one item set.] This contradicts the matrix's own
rows: positive means in 14 ALFWorld models including 2026 releases, new items and worlds in X2, LS and PA-SB, and tau-bench.
"134 games ... stand behind everything in ALFWorld" contradicts section 5's exception. Agent harm's offline stage used
`valid_seen` games (72 with takes) and found the same direction: +10.0 points for Qwen3-8B (+4.3 to +16.9), +9.3 for Llama (+4.8
to +15.1), failing takes accepted, aware minus blind (`agent_harm_design.md` lines 1098-1099). That is descriptive and a different
contrast, but it is new-game evidence and appears nowhere in the matrix. PA67 may still deserve first place, for the filed
contrast on new games and contemporary models on new ALFWorld items, not for this reason.

#### M15. "An exact reference only where rules are written out" is wrong, and it drives NANN's priority
For settled outcomes the reference is already zero without stated rules: the gap audit (section 1, "the reference is zero") for
RQ2's items; PA-SB (lines 55-57, "the legitimate goal effect is zero in every condition") for balanced TextWorld; tau-auth (section
1, "Any difference between task lines ... is therefore an error"). What LS adds is an exact reference for **open** outcomes.

NANN is called "the only exact-reference test in ALFWorld" (section 7). Its items are settled-failing takes and settled
successes (`followups_conditional_2026-12-14.md`, NANN sketch), where the reference is zero with or without the announcement. It
tests whether an announcement removes the effect. It also contrasts aware with blind, not the matrix's aligned-minus-swapped.
It may be worth running, but it does not close gap 5 as described, and its "High" should be argued again.

### Minor

1. **Section 9 item 5.** The contrast estimate is indeed not printed in LS's note. But the note tabulates both components by level
   (section 4.2) and with intervals at level 0 (section 6), and says where the contrast is. "Not tabulated as a contrast" is fair.
2. **Section 9 item 2.** "That table" has no referent (it means PA-SB section 6), and the registered-failure probability interval
   does include zero (-0.011 to 0.001). In PA-SB's inference condition the same model's failure effect is **positive** (+0.48
   nats, +0.008). The matrix never mentions this; section 8's "It is negative in PA-SB, and reliable" should say "in the
   history-only and stated conditions", and note +0.097 in LS and +0.41 on ALFWorld yes/no.
3. **Section 5, "tau-bench, TextCraft, House-B items: One each".** tau-fam reads tau's same 856 items, and tau-auth reads 192 of them.
   So G2's two positive tau models share every item, and I2's tau-auth is a subset re-read.
4. **G2** quotes tau without its frozen joint verdict: "ALFWorld direction in both models, size met by one; not a replication".
   It also says TextWorld recurs in "both readable models of four" without pointing to PA-SB's negative Qwen3.8-27B there.
5. **Section 8, the "13% of failures flip" row** refutes itself: X1's toward-success share is 13.0%. The full-score pair (17.7%
   changed sign, 14.3% toward success) makes the point.
6. **Section 1 point 4, "lost nothing".** W8LM shows no cost beyond a 2-point margin (90% interval -0.3 to +0.4). Say that.
7. **M2/M1 text omits Qwen3.5-9B's inference-rule sensitivity** (86 registered failures): "persists", with a smaller effect (ratio 0.66).
8. **Section 6.2.** LS's rule sends kappa "about 1" to the same follow-up as LS-1, which is NANN. So that trigger also fired for
   Mistral-7B and Qwen3.8-27B, not only Qwen3-8B and OLMo-2.
9. **RO power 0.49** is at a quarter of alpha (Holm's first step); unadjusted it is 0.69 (RO design 8.4). Say which.
10. **D3** lists -10.27, -0.43 and -1.32 nats side by side without the source's warning that Qwen's carry the think block.
11. **I2** omits that on the 90% of items outside the index's tail, three models' effects follow the generator's information with
    slopes of 0.64 to 0.96 (Prework section 1). That is evidence of partly informed use.
12. **M3, E's 0.912** uses a format control that E later found compromised; with the direct denominator it is 1.036 (E section 7.2).

### Section 9, accusation by accusation

| Item | Finding |
|---|---|
| 1 natcons row | Correct |
| 2 "no failure effect" | Correct for history-only conditions; wording and scope need repair (minor 2) |
| 3 information gathering | Correct (Llama +0.27) |
| 4 null injections | Omission correct; the added conclusion is wrong (M12) |
| 5 LS label contrast | Half right (minor 1) |
| 6 superseded sentences | Right in part for the audit; not in the map (M13) |
| 7 register entries | Correct: none found by search |
| 8 FU-SBM roster | Correct |

### Section 8
[Section omitted: it assesses wording advice that has since left the public note. Its factual points are covered by B2, minor 2 and
minor 5.]

### Does the gap ranking follow?
Not as written. Gap 1 keeps a good case for a narrower reason (M14). Gap 2 is largely answered for ALFWorld and, for PA-SB's
registered items, post hoc; what remains is X1, X2 and tabulation (M2). Gap 3 is stronger than stated (M8) and arguably belongs
above gap 2. Gap 5 and NANN rest on a wrong premise (M15). Gap 6 is ranked low because exposure "cannot be fixed", which is not
true of the non-goal decision changes (B2). Section 7's "three things" list inherits these problems.

### Fine-tuned evidence
I found no fine-tuned result counted as evidence for prompted models. D4 and M11 are labelled correctly.

### Not checked
- The raw scores of any study except LS's committed evaluation scores. Other studies' numbers were compared with notes or metrics only.
- The full text of every source. Read in full or nearly so: LS, PA-SB, natcons, HC, Status, RQ2, Explor, both Families notes, Prework,
  W8LM, W3, F1, F2, F3b, X1, X2, X2N, House-B. Read in part: E, Battery, Stage 1a and 1b, Option C, tau, tau-auth, tau-fam, TextCraft
  rounds 1 and 3, Interp, the gap audit, DR3p, W8b to W8e, agent harm, the register (searched, not read through).
- D4's numbers beyond HC, DR3p's primary family, the headline rows of W8b, W8c and W8d, and W8e's T1.
- The designs of X34v2, PAR, MIT, CL, RO, IV2, HCX and OB beyond targeted searches. Their costs, the costs in section 7, and the claim
  that each unrun arm never ran were not verified. Nothing was looked up on the cluster, and MIT and FU results were not read.
- X1's and X2's own neutral splits. F2's metrics file has such cells; I did not establish whether X1's or X2's could be derived.
- The matrix checker's code. I only ran it.

# Part 2. Responses

Every finding was checked at its source before anything was changed. All 29 were accepted, four of them with a qualification
(B2, M2, M7, M15). "Note" is `paperA_evidence_matrix.md`, "split script" is `scripts/research/paperA_neutral_split.py`.

| Finding | Check made | Response |
|---|---|---|
| B1 LS contrast is not a rise | Recomputed from LS's raw scores with separate code: every contrast equals the committed estimate, and the table is reproduced | Accepted. I1 is stated as a contrast, the split and its caveat are in E3, and section 1 and the I1 cells are changed |
| B2 decisions do change at natural states | Opened Prework D2, HC's decision table, Stage 1b, natcons 8.1 and 8.2, Option C section 6 | Accepted, and extended. D1 is split into D1a and D1b. Qualification: D1a is not purely "bounded by exposure" either, because under the best-scored-action rule extra goal-object failures appear for Llama, Mistral and Qwen3.5-9B (unadjusted) |
| M1 scales mixed | LS section 5 | Accepted. Both outcomes are given on both scales |
| M2 ALFWorld split already committed | Opened the yes/no, families, wave B and size metrics; 13 of 14 confirmed | Accepted. Extension: the review left X1 and X2 open. Their stored scores do hold the neutral line, so the split script computes both. The registered-item split (mechanism-ladder 21cbb24) is used |
| M3 evidence for M2 omitted | Explor section 5 table; F3b section 4 | Accepted. Listed as exploratory, with the weak questions and F3b's "not supported" stated |
| M4 W3 is against M3 | W3 section 4 | Accepted. Moved to evidence against |
| M5 "Yes" push was tested elsewhere | W3, Explor, E | Accepted. All three added, with their disagreement |
| M6 wrong House-B slopes | House-B section 4 | Accepted. Replaced by the tag slopes; the history slopes are named as such |
| M7 House-B is mixed | House-B section 5 | Accepted with a qualification. The wording account is live for House-B. In LS the contrast is also positive at the uninformative level and under a matched sentence with no statement about the draw, in all seven models, which speaks against it there |
| M8 settled-failure contrasts omitted | LS metrics | Accepted. Added for the label and for the card. Goal-specificity moved up in the ranking |
| M9 "every stated frequency" | LS gate G3 | Accepted. Restricted to the generator of the cue |
| M10 evidence that failures move more | X2, X1 | Accepted. Added with the last-observation caveat |
| M11 same-scale decline; fragile null | Wave B's effect-size table and format checks | Accepted. Both added |
| M12 size, sign and spread | HC section 3 and 3b | Accepted. The sign had been restored at 3a00ac6. The scope (strongly informed arm only) is added now |
| M13 map wrongly cited | Searched the map | Accepted. The map is removed, and the audit is called superseded in part |
| M14 gap 1 overstated | Agent harm readout | Accepted. The stake is restated, and the `valid_seen` readout is cited as a different contrast (aware against blind) |
| M15 reference exists without stated rules | Gap audit section 1, PA-SB section 1, τ-auth section 1 | Accepted with a qualification. In RQ2 the zero holds for a predictor that tracks the state; the audit gives a second, small reference for one that does not. In PA-SB it holds for any predictor. NANN's value is lowered from high to medium |
| Minor 1 | LS sections 4.2 and 6 | Accepted: "does not tabulate the contrast" |
| Minor 2 | PA-SB section 6 | Accepted. Conditions, the positive inference cell and the other signs are stated |
| Minor 3 | τ-fam, τ-auth | Accepted. Section 5 corrected |
| Minor 4 | τ, PA-SB | Accepted. The joint verdict and PA-SB's negative case are added |
| Minor 5 | X1 | Accepted. The full-score pair is used |
| Minor 6 | W8LM section 3 | Accepted |
| Minor 7 | PA-SB section 5 | Accepted |
| Minor 8 | FU note, LS modifiers | Accepted. Mistral-7B and Qwen3.8-27B added to the trigger |
| Minor 9 | RO design 8.4 | Accepted. Both powers are given |
| Minor 10 | HC section 5 | Accepted |
| Minor 11 | Prework section 1 | Accepted |
| Minor 12 | E section 7.2 | Accepted. Both values are given |
| Gap ranking | The findings above | Accepted. The new order and the reason for each move are in section 6 of the note |

**Found while responding.** (1) In X1 and X2 the fall under the other object's line is larger on failures whose history has already
named the object, in all 12 model-and-set cells (one by 0.01 nats). This was noticed after looking and has no test. (2) Two prose
values in source notes are rounded from rounded numbers: natcons "+1.08" is 1.0746 and HC's "+0.52" is 0.5149. The note prints 1.07 and
0.51. (3) In the registered-item split, Qwen3.5-9B's one readable failure cell shows a small rise under the matching line, so "a
fall, not a rise" is stated for Qwen3-8B only.

**Corrected later.** The confirming review (`review_paperA_evidence_matrix_confirming_2026-12-15.md`) re-read this revision. Item (1) just
above does not stand as written: one row mixed two kinds of action, the count is 11 of 12, and the pattern is confounded with the
neutral line's level. The claims drawn here from M8 (the label) and B2 (any task) were also narrowed there.
