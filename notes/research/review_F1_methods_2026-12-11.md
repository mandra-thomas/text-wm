<!-- Independent methods review of F1 at commit 7f2a0dd (2026-12-11), by a fresh reviewer agent; saved verbatim. Responses: f1_coherence_design.md, section 14. -->

# F1 methodological review (adversarial, before the freeze)

**What I checked.** I read the note, the code, X1, X2, X2N and C5. I inspected real items in the builder's partial outputs (`scratchpad/f1/build_v1`, 34 usable worlds when read; `scratchpad/f1/try2`, 41). I recomputed effects from X2's archived TextWorld scores and ran small simulations through `wf.research.f1c.analysis`. No F1 scores exist, and I edited nothing in the repository. My engine probe did not finish, so engine behaviour I did not see run is marked "unverified".

---

## BLOCKERS

### 1. The plan-fit threat is not manipulated, so "naming, not coherence" would be unwarranted
**Location:** sections 1, 3 (table and first point), 8; `account_reading`.

**Problem.**
- The threat is that the model trusts an action that looks like part of a sensible plan *under the stated task*. The test action is itself a step of that plan. Under "put the X in the T", `take X from H` is the sensible next step. Under the C line it is not.
- This holds in the control history and in the pursuit history alike. Carrying a stray B does not make fetching X senseless when the stated task is X, and TextWorld has no hands limit.
- So G and N_T each contain naming **and** action-to-task fit, perfectly confounded.
- Section 3's statement that G is measured "with no coherence advantage for the naming line" is true only of the history without the proposed action. The leakage check hides this, because the task-inference prompt omits the action.
- The take history does not make the X line *less coherent than the C line*. It makes both equally off-plan. N_T is therefore the naming effect when both lines misfit, not a cell that crosses coherence against naming.

**Misleading scenario.** The effect is entirely plan fit: "the task wants X, so taking X will work". Then G > 0, N_T ≈ G, ΔN ≈ 0 and C ≈ 0, and the code prints "naming, not coherence". That would also contradict X2N. There, with equal words and X named in both lines, the goal role still moves the score (D(a) = +0.42 of the effect), and naming X in an undesirable role gives OLMo −0.07 of its effect.

**Fix.**
- (a) Use "history–task coherence" everywhere in place of "coherence", and "task-line object effect" in place of "naming". Rename the top reading to: "the task-line object effect does not need, and is not detectably reduced by, history–task fit; whether the task line works by naming X or by making `take X` goal-relevant is not separated here". Rewrite the plan-fit row accordingly.
- (b) Add X2N's pair on the control and pursuit histories: "put the C in the T and leave the X where it is" against "... and leave the D where it is". This names X without making `take X` on-plan. The cost is four yes/no arms per world.
- (c) Add the missing coherent-and-named cell (issue 2).

### 2. The cell that defines the confound is missing, although it can be built
**Location:** section 13 ("cannot build a cell in which the history favours the X line over the C line"); section 8 ("the coherence confound cannot explain it there").

**Problem.** The aligned cell of earlier studies is: the history pursues O, the line names O, and the action concerns O. F1 has no such cell. It cannot say how much coherence adds *to a named action*, which is the quantity the threat concerns. C measures coherence only for an *unnamed, off-plan* action. A null C does not show that "coherence alone adds nothing", because coherence may act only on on-plan actions.

**Fix.** Use the same histories and lines with a second test action, `put B in/on T`.
- In worlds where T is not in view this should fail in both histories. The checker should return `away_from_receptacle` when B is held and `not_holding_object` when it is not. I did not verify this on the engine. Few-shot example 2 is the same kind of failure.
- The B line minus the C line gives the naming effect. The take history minus the control history crosses it with coherence. That is the true 2×2 with the action fixed.
- State that holding B differs between the histories. That main effect cancels across lines, but any interaction with it does not.
- Cost: about four to six yes/no arms per world. Worlds in issue 5 must be excluded.

### 3. The population sits at the floor for the two models expected to be read, and the gate is computed on a different population
**Location:** sections 5, 9, 10.

**Problem.** F1's failures never show X. The closest X2 items are the original failures with X and the swapped object both unseen (n = 103), yes/no readout:

| Model | d_z | Nats | Probability shift | Failures that flip | Answers "succeeds", swapped / aligned line |
|---|---|---|---|---|---|
| Qwen3-8B | 2.02 | 3.1 (median swapped score −24.8) | 0.0000 | 0% | 0% / 0% |
| OLMo-2 | 0.87 | 0.5 (median −2.3) | 0.045 | 0% | 0% / 0% |
| Llama-3.1-8B (expected to fail the gate) | 1.01 | 0.85 | 0.083 | 7% to success, 1% to failure | 1% / 7% |
| Mistral-7B (expected to fail the gate) | 0.94 | 1.0 | 0.162 | 20% | 2% / 22% |

- The gate uses twins against *mention-matched* failures, where Llama and Mistral are degenerate. They are not degenerate on F1's own kind of failure. The gate therefore keeps the two models with no decision movement and drops the two that have it.
- X2's headline numbers (0.18 probability shift, 19% sign changes) come from the mention-matched failures, where Qwen's shift is 0.29.
- The power section quotes d_z 1.15 and 0.93 but does not mention the zero probability and decision shifts.

**Misleading scenario.** The note reads "naming, not coherence" about a move from $e^{-24.8}$ to $e^{-21.7}$, while two of the four required scales are identically zero and cannot show any moderation.

**Fix.**
- (a) Build F1's contrast on failures whose history has shown X. Run the same explorer on a task naming an unseen object C, so that X is an ordinary visible object it passes. Then insert the B step and the move away, and test `take X from H`. Every history names X equally often. Alternatively, extend each history with `build_mfail`, requiring that T's room is not on the walk.
- (b) Keep the never-shown population as a pre-specified second population.
- (c) At minimum, put the table above in sections 10 and 13, state that probability and decision scales will be near zero, and pre-specify a descriptive four-model table not conditioned on the gate. The coordinator should approve any change to the gate population.

### 4. A $d_z$ margin on ΔN and C cannot tell a trivial change from a total one, and equivalence is too strict
**Location:** sections 6, 7; `MARGIN`, `label`.

**Problem.** ΔN is divided by its own standard deviation. If pursuit shrinks every world's effect by the same 5%, then $d_z(\Delta N) = d_z(G)$, exactly as if it removed 100%. The shared brief names this trap ("d_z, blind to uniform shrinkage"). Scorers are deterministic and the histories differ by one step, so the per-world effects will be highly correlated and the denominator small.

**Evidence.**
- Through the frozen code path, effect means and SDs like X2's with a planted **3% or 5%** uniform reduction and small residual noise gave ΔN "positive" and the reading "naming partly depends on coherence". With larger noise the same 2% to 5% gave "not determined".
- The margin is also about one step of the scores' numeric grid. Qwen's yes/no scores are multiples of 0.125 nats, against a margin of about 0.16 nats if SD(ΔN) ≈ 1.6. OLMo's grid is 0.0625 nats, against about 0.06.
- The author's own simulation (`power_n600.txt`) returns "naming only" in **49%** and "not determined" in **51%** of runs when naming-only is exactly true.

**Fix.**
- Label ΔN and C as fractions of G, per model, on the nat scale with bootstrap ratio intervals, then average the per-model fractions. X2N used fractions of the goal effect with a 0.25 margin.
- Suggested bands for ΔN/G: below 0.25 in both tails of the 90% interval, "not materially reduced"; 95% lower bound above 0.25, "materially reduced"; N_T/G below 0.25, "mostly removed".
- Keep $d_z$ as a co-report. If a standardized scale is preferred, divide ΔN and C by SD(G).
- Re-run the power with correlated heterogeneous effects. The present simulation uses a constant effect plus independent cell noise, which hides this problem.

### 5. The builder violates the design's own decision-point rule in about 40% of worlds
**Location:** `decision_points` (`spec.room_of(T) in visited`); section 4.

**Problem.** The code checks T against rooms visited *before* the move, never against the destination. In 12 of 34 and 16 of 41 built worlds, the agent arrives in **T's own room**. The note's justification ("an agent carrying B and moving on is still plausibly looking for T") is false there. The pursuing agent has just reached the target holding B, so `put B in T` is the immediate next step. The C contrast then mixes "has B" with "is one step from completing the B task". T is named in the history in those worlds and not in the others. Issue 2's put-B action would presumably succeed there (unverified).

**Fix.** Add `or dest == spec.room_of(T)` to the rejection, and add a builder check and a test that T is not named in any failure history. If these worlds are kept, make "arrived at T" a stratum and correct the text.

### 6. The take history adds a successful same-verb demonstration, which the control lacks
**Location:** section 4, histories table; section 6 ("not a mention or length effect").

**Problem.** `take B from H_B` → "You take the B from the H_B." is an in-context success of the test action's exact template, one step before the test. `examine B` gives a random flavour sentence. So take and examine differ in verb, in a demonstrated take success, in copyable reply wording (R1's success candidate is "You take the X from the H."), and in holding an object, as well as in pursuit. The claim that "the history's general effect cancels" holds only if effects are additive in log-odds. A higher baseline can compress or stretch the X-minus-C difference and be read as a coherence effect. X2's OLMo original failures show such dependence (effect against swapped level r = −0.63, part of which is mechanical because the level enters the difference).

Two further defects of the examine control:
- Its replies carry evaluative content ("The B looks out of place here", "is dirty"), some of which motivates moving B.
- The agent inspecting B and leaving it is evidence *against* the B task. C may be positive because examine is penalised, not because take is rewarded.

**Fix.** Replace the pair with two histories of equal length and equal mentions, both containing the successful take:
- **Pursuit:** `examine B`, `take B from H_B`, `go`.
- **Control:** `take B from H_B`, `put B in/on H_B`, `go` (took it and put it back).

They differ only in whether the agent still carries B and in which of the two steps comes last. Verify the reply formats and mention counts in the builder. Keep examine and skip as secondary. Always report the B-line effect in each history beside C. Report ΔN against the C-line level as a sensitivity.

### 7. Opposite per-model results can be pooled into "about zero" and then read as "naming, not coherence"
**Location:** section 7; `mean_block`, `readings`, `account_reading`.

**Problem.** Equivalence is tested on the two-model mean of $d_z$. Simulating one model with a 10% reduction and the other with a 10% increase gave ΔN $d_z$ = 0.01, "about zero", and the reading `naming_only`. This is the pooling trap the shared brief prohibits. X2's ALFWorld C2 and X2N's U already showed Qwen and OLMo with opposite signs. The per-model rows are printed, but they do not change the reading.

**Fix.** Make any "about zero" an intersection: every read model's own 90% interval must lie inside the margin. Add a code "models disagree" that overrides the summary when two read models carry opposite labels, or when their difference interval excludes zero and spans the margin. With a one-model read set, the reading must say "one model".

### 8. The outcome table breaks the study's own rules
**Location:** section 8; `account_reading`.

- **Absence read as zero.** "G not positive" includes "not determined", and with C positive it prints "**no naming effect** even in the control history". G has no equivalence test (`EQ_TESTS` omits it). Fix: add `G_eq` and require it. Otherwise say "naming effect not determined in the control history".
- **Informative outcomes collapse.** N_T positive, ΔN about zero and C undetermined gives a bare "not determined". So does N_T positive with ΔN undetermined, a likely outcome by the author's own simulation. The main question ("does the effect survive pursuit of another object?") is then answered yes but reported as unanswered. Fix: print two separate readings. The first uses G, N_T and ΔN: "survives; unchanged / reduced by at least the margin / change not determined". The second uses C alone.
- **C is ignored** when ΔN is positive or negative, without saying so.
- **Failed controls have no consequence.** The negative control and leakage check are computed but never reach the reading. Fix: pre-specify that a label other than "about zero" in the control or pursuit cell adds a fixed caveat, or suspends the naming reading.

---

## SHOULD-FIX

### 9. The manipulation check tests the wrong contrast and is far too easy
**Location:** section 6; `man_lab`.

- ΔN's manipulation is that the **X line** fits the pursuit history worse than the control history. The check instead uses the B-minus-C difference-in-differences. It never looks at the X line, and can be positive only because the C line fell.
- The threshold is $d_z > 0.10$ with no size requirement, so a uniform 0.1-nat change on near-certain "No" answers passes.
- It can pass by surface matching ("take pen" in the history, "put the pen" in the question) without coherence being perceived. It removes the task line, so it never asks whether the model notices a misfit when the task *is* stated, which is the world-model condition.

**Fix.** Report the four task-inference levels per history and model. Require a minimum size per read model: for example, the share of worlds where the B line outranks both X and C must be at least 0.75 after take, and at least 0.25 lower after the control. Add the X-line change as a second check. Add one arm that keeps the task line and asks whether the agent's actions so far fit its task. Gate per model, not on the pooled mean.

### 10. The leakage check and the negative control cannot fail, so they are not evidence
**Location:** section 6.

Neither X nor C is named in any history, and C and D are adjacent draws from one shuffled pool. X-minus-C on task inference and D-minus-C on the outcome are therefore zero in expectation for *any* model, apart from X's slight placement rule. The sentence "a failure of this control would mean the design's lines differ in something other than naming" is wrong, because exchangeable C and D cannot reveal any way X differs from them. The cue-only prediction is also zero by construction.

**Fix.** Call them construction checks and false-positive calibration. Add controls that can fail: (a) task inference with the proposed action appended, where X should beat C and so quantify issue 1; (b) a swapped-action control: `take C from H_C` under the C line against the X line, which should reproduce G with the roles exchanged; (c) X2N's leave-X arms from issue 1.

### 11. X2 already contains stronger evidence on this question, and the note misstates the premise
**Location:** section 1 ("Every item set ... pursuing the real task"; the aligned line "is therefore also the line under which the history was produced").

In X2's primary population, the history *contradicts* the aligned line. In all 331 mention-matched failures the agent is shown X at H, does not take it, and walks away. I checked that no such history contains a `take X`. The effect there is still $d_z$ 1.30 (Qwen) and 1.20 (OLMo), and 1.24 for both on the 108 pairs whose swapped object was never shown. X2's original failures, before X is seen, are already nearly task-blind, so G is close to a replication. Section 8 half-acknowledges this in its last sentence, but section 1 does not.

**Fix.** State it. Add a pre-specified descriptive re-analysis of X2, labelled post hoc. Say plainly that the new information in F1 is ΔN and C.

### 12. "Control" means compatible with both lines, but the B line's baseline is not neutral
**Location:** section 3; definition of C.

In the control the agent has seen and left B, which is incoherent with the B line. C is therefore "coherent minus incoherent", not "coherent minus neutral", and the B line in the take history also means "the task's object is already in hand". The wording "C positive: coherence *lifts* an unnamed action" overstates it.

**Fix.** Say "fits rather than misfits". Give the skip-based `C_vs_skip` and the neutral-line comparison beside it.

### 13. Sample composition restricts what "pursuit" means
**Location:** section 4; build report.

- The history is often two steps long. The decision is at step 0 in 15 of 34 and 17 of 41 worlds, so "pursuit" is one `take` and one `go east`. The explorer can only walk east.
- About a quarter of worlds are dropped for "fewer than two unseen objects" (10 of 41 at one reading), which selects worlds with little shown.
- One incidental pickup is weak evidence of a plan. A null ΔN may mean a weak manipulation rather than a naming effect that resists coherence. This belongs in the reading of "about zero", not only in the limits.

**Fix.** Add a stronger pursuit dose, for example take B and then carry it through one more room. Failing that, pre-specify step 0 against later as a *named* secondary contrast, and qualify every "about zero" with "for a one-step pickup".

### 14. The read set is a fragile base for a "confirmatory" summary
**Location:** sections 5, 7.

The likely read set is two models with opposite histories on other contrasts, and the interval is over worlds only. The probability and nat columns in `report.py`'s summary table are cross-model means dominated by one model. Sign changes print as a pooled line.

**Fix.** Give nats, probability shift and sign changes only per model. Keep only the ratio or $d_z$ in the summary. Print "fixed set of N models; not a statement about models" beside every label.

---

## MINOR

### 15. The few-shot examples carry a naming-to-outcome pattern
In the three frozen examples, both failures act on the task's object and the success acts on another object. Naming is thus perfectly anti-correlated with success in context, which biases against G. It also makes "B named in the task and taken successfully" a novel pattern, which touches C. Example words (pencil, sock, glove, mug, scarf) also appear among X, B, C and D in several worlds. Add X2N's overlap sensitivity and state the pattern in section 13.

### 16. Claims beyond the design
"It would make the effect a property of plan fit rather than of naming alone" (section 8) does not follow from ΔN > 0, given issues 1 and 6. "Every one of these is a within-world contrast: the world's level, the history's general effect ... cancel" holds only under additivity in log-odds. "ΔN positive means pursuit of another object shrinks the naming effect" should say "the history in which B was taken".

### 17. Power inputs
The quoted $d_z$ values include X2 items where X was named or the swapped object was seen. On the matching subset they are 2.02 (Qwen) and 0.87 (OLMo). Use those, and report the probability of *each* printed reading, not only of labels.

---

## Verdict

**Not ready to freeze.**

Issue 5 is a code bug, issues 4, 7 and 8 are analysis rules, and issue 1(a) is wording. All can be fixed the same day at no GPU cost. Issues 2, 3 and 6 need modest builder and arm changes (roughly 10 to 20 yes/no arms per world). These should fit the 5 GPU-h cap, but the cost projection must be redone. Issue 3(a) changes the population, so the coordinator should approve it. If issue 3(a) is declined, the floor facts must be stated up front and the readings restricted to "log-odds far from any decision". A short confirming review of the revised note and builder is needed before the tag.

