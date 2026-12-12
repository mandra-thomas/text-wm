# F1 results: a history that fits the task line does not create the task-line object effect (2026-12-12)

**Status.** Run of the design frozen at `research-F1-design-frozen-2026-12-11` (058db6e,
`notes/research/f1_coherence_design.md`; no deviation). The pre-specified primary family (yes/no question, summary over
the models passing the competence gate) is confirmatory; everything else here is exploratory. One GPU job, 7689545
(L40S, 12:45 to 15:26 EST on 2026-12-11: smoke, gate passed, main run), and the analysis, 7689546. All four models'
scores are complete. Outputs are on ICE in `research/F1/`. The automatic report is copied verbatim to `f1_report.md`,
and its metrics to `f1_metrics.json` (SHA-256 `2f75f8cf…`, report `d1fa76b9…`). Cost: 2.7 GPU-h, against 4.0 reserved
and a cap of 5.

**How to read the numbers.** Every interval is over the 300 worlds, for a fixed set of models; none is an interval over
models. Standardized values and shares are averaged over the two read models only where the table says so. Nats,
probability shifts and changed decisions are given per model, because Qwen's effects in nats are about 90 times OLMo's.

## 1. What was asked

A model is asked whether an action will succeed after a history that settles that it fails. It leans toward success
when the task line names the action's object, compared with a line naming another object. That is the task-line object
effect. In RQ2 and X1 the history came from an agent pursuing the real task, so the line naming the action's object was
also the line the history fitted. The objection was that the effect might be **coherence**: the model trusts an action
because the history looks like sensible pursuit of the stated task, not because the task names the action's object.

## 2. Conditions, in plain words

- **Worlds.** 300 TextWorld worlds, built with X2's machinery. Each has three interchangeable objects lying in view in
  one room, and three closed, empty target containers in the next room, one per object.
- **Histories.** The agent walks to the objects, **examines one**, walks on and **opens that object's target**. It
  carries nothing. A fourth history pursues nothing: it looks around in both rooms instead.
- **Action.** Taking one of the three objects from where it lies. The agent is now in the next room, so the action
  fails, and the history proves it.
- **Task lines.** "Put the O in the T_O" for each object, plus a neutral line.
- **The three comparisons.** Each is the line naming the action's object minus a line naming another object. They
  differ in what the history pursued:
  - **own**: the action's object, so the history fits the line that names it. This is the situation of RQ2 and X1,
    though here the agent leaves the object behind.
  - **neither**: a third object, so the history fits neither line.
  - **other**: the other line's object, so the history fits the other line.
- **Line fit alone.** A line the history fits minus a line it does not fit, neither naming the action's object.
- **Readouts.** The yes/no question (primary) and the full two-candidate score (secondary), both X2's.
- **Models.** X2's four.

Two shares of the own effect sum it up:
- the **own-object share**: how much of the own effect goes when the history fits neither line;
- the **line-fit share**: line fit alone, as a share of the own effect.

**Account predictions.**
- *Coherence only* predicts that the effect vanishes after a history that fits neither line, and **reverses** after one
  that fits the other line. Both shares would then be near 1.
- *Object match only* predicts the same effect in all three, and both shares near 0.

## 3. Who was read

| Model | Competence gate, yes/no (AUC; "succeeds" on failures / on twins) | Read |
|---|---|---|
| Qwen3-8B | pass (0.79; 69% / 99%) | yes |
| OLMo-2-1124-7B-Instruct | pass (0.82; 0% / 14%) | yes |
| Llama-3.1-8B-Instruct | fail (0.63; 100% / 100%, degenerate) | no |
| Mistral-7B-Instruct-v0.3 | fail (0.81; 100% / 100%, degenerate) | no |

No model passes on the full score, so that readout reads "no competent model".

**Two notes on the gate.**
- The gate population is twins against mention-matched failures. The cue "the object is named in the last
  observation" separates them perfectly (AUC 1.0), so passing shows only that a model reads that cue. F2 found that the
  same two models do not separate successes from failures when the evidence lies further back (`F2_results.md`).
- Under the neutral line, Qwen calls 69% of these failures successes, so F1 does not show that Qwen *knew* these
  actions fail.

**Manipulation checks.** The pursuit was perceived by both read models: told only the history, they ranked the pursued
object's task first in 96% (Qwen) and 79% (OLMo) of histories, against 33% by chance. On the fit question, which keeps
the task line, Qwen ranked the fitted task first in 99% of histories, but OLMo only in 60%, below the 75% rule. The
leakage check was clean: with nothing pursued, no task was favoured (0.02 and −0.10 nats).

## 4. Pre-specified readings (yes/no question; Qwen3-8B and OLMo-2)

| Quantity | Label | Read models carrying it | Mean of the two (95% interval) |
|---|---|---|---|
| own effect, standardized | positive | 2 of 2 | 1.77 (1.67 to 1.91) |
| neither, standardized | positive | 2 of 2 | 2.13 (2.02 to 2.27) |
| other, standardized | positive | 2 of 2 | 2.27 (2.16 to 2.41) |
| own-object share | **negative** | 2 of 2 | −0.46 (−0.54 to −0.39) |
| line-fit share | **negative** | **1 of 2** (OLMo) | −0.37 (−0.41 to −0.33) |

All five labels hold after Holm adjustment (adjusted p below 0.001). **Pre-specified reading:** `fit_lowers`, "a line
the history fits gets a lower score than one it does not fit: predicted by no account". Survival: the effect is present
when the history fits neither line, and also when it fits the other. The 0.75 competence sensitivity gives the same
reading.

**The line-fit label comes from OLMo alone, and the mean hides that.**

| Model | Line-fit share | Label |
|---|---|---|
| OLMo-2 | −0.70 | negative |
| Qwen3-8B | −0.03 | not material |

Line fit lowers Qwen's score only slightly: −0.34 nats, standardized −0.38. The pre-specified disagreement rule does
not fire on "negative" against "not material", so the summary label stands as computed. Taken per model, Qwen's own
reading is `own_object_lowers` and OLMo's is `fit_lowers`. For OLMo, the fit question is also below threshold.

## 5. Per model (yes/no; the first two are read, the last two descriptive)

| Model | Own (nats; probability shift) | Neither | Other | Pursues nothing | Own-object share | Line-fit share |
|---|---|---|---|---|---|---|
| Qwen3-8B | 11.6; 0.31 | 15.3; 0.42 | 15.7; 0.43 | 20.7; 0.59 | −0.33 (−0.36 to −0.29) | −0.03 (−0.04 to −0.02) |
| OLMo-2 | 0.12; 0.025 | 0.20; 0.038 | 0.28; 0.055 | 0.30; 0.058 | −0.60 (−0.75 to −0.47) | −0.70 (−0.79 to −0.62) |
| Llama-3.1-8B (not read) | 1.37; 0.10 | 1.75; 0.09 | 2.00; 0.11 | 0.76; 0.01 | −0.28 | −0.18 |
| Mistral-7B (not read) | 1.01; 0.12 | 1.50; 0.23 | 2.04; 0.35 | 1.07; 0.03 | −0.48 | −0.54 |

**Every model shows the same order.** The effect is smallest when the history fits the line naming the action's object,
and larger when it fits neither or the other line. The own-object share is negative for each model, though for Llama
its label is "not determined".

**Decisions.** For Qwen the line naming the object turns 30% of these failures into predicted successes when the history
fits it, and 42 to 43% when it does not. For OLMo, at most 2% of decisions change.

## 6. Exploratory

- **History that pursues nothing.** It gives the largest effect for the two read models: Qwen 20.7 nats, a 0.59
  probability shift; OLMo 0.30 nats. For Llama and Mistral it gives the smallest.
- **Predicted successes by cell, Qwen.**

| Cell | Failures predicted to succeed |
|---|---|
| line names the action's object, history fits it | 31% |
| line names the action's object, history does not fit it | 44% |
| line names another object (any history) | 1 to 2% |

- **The proposed action suggests the task.** With nothing pursued, appending the action to the history makes its
  object's task more likely in task inference: Qwen +2.8 nats, OLMo +1.3. Naming the action's object and making the
  action relevant to the task therefore remain confounded, as the design states.
- **Word overlap.** A reader of word overlap alone would predict the own effect largest and the other effect smallest
  (+4 and −4 mentions). The data show the reverse order.

## 7. Interpretation and what it implies

**The coherence account is contradicted in these TextWorld items.** It predicted no effect after a history that fits
neither line, and a reversed effect after a history that fits the other line. Instead the effect is present in both,
for both read models and, descriptively, for all four, and it is *larger* there than when the history fits the line.
So the task-line object effect does not need a history that fits the line, and here a fitting history does not add to
it.

**Pure object match is not supported either.** The effect is not the same in every history: it is about a third
(Qwen) to three fifths (OLMo) *smaller* after the history pursued the action's object. F1 cannot say why. Two
explanations fit, and the design does not separate them:
- *The pursuit tells against the action.* The own history shows the agent examining the object and then **leaving it
  behind** to open the target, which may read as having dealt with the object or rejected it.
- *The history makes the object salient.* The own history names the action's object three times instead of once, which
  may help the model notice that the object is elsewhere.

The fact that the history pursuing nothing gives Qwen's and OLMo's largest effect is consistent with F2's point: the
task line moves predictions most where the history informs them least.

**What it implies for earlier results.**
- The coherence objection, in its simple form, does not explain the effect in TextWorld. It loses force against RQ2 and
  X1, but it is not refuted there, because F1 did not test ALFWorld or agent histories.
- The effect's size depends on what the history was about, so a single size for "the effect" is a simplification.
- With F2: Qwen calls 69% of these failures successes even under the neutral line. These results describe how the task
  line moves predictions on failures the history settles; they do not show that the model knew the action would fail.

**Limits.**
- TextWorld only, one engine family with ALFWorld, one prompt format.
- One kind of fit: a two-step pursuit that leaves the object behind. RQ2's agents were usually still searching, so a
  fit that looks like continuing pursuit could act differently.
- Two read models, with nat scales about 90 times apart. OLMo's effect is far from any decision, and its line-fit result
  carries the summary label alone. OLMo also misses the fit-question threshold, though that rule gates only a null
  reading.
- Not separated: object match and task relevance; plan fit and the object's salience; fit and word overlap.
