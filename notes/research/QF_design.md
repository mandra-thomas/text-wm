# QF: three quick follow-ups of PA-SB and LS (design, 2026-12-15)

**Status.** Written before any score of any QF study. Parts 2, 3 and 5 (SB-FMT, SB-X, PA-SB on Gemma-4-31B) and part 4
(NANN) are complete and tested. NANN must not be submitted before an independent review. Changes after the first freeze are
in `QF_deviations.md`. Code: `wf/research/qf/`, jobs: `pace/research/QF_*`, tests: `tests/research/test_qf.py` and `test_qf_nann.py`.

Equations and symbols: one "nat" is one natural-log unit of odds. A **log-odds** here is the model's log probability of
"Yes" minus that of "No" (or of success against "Nothing happens.") as the next token.

## 1. What fires each study

The follow-ups were sketched in `followups_conditional_2026-12-14.md` before any result existed, each tied to a row of an
outcome table. The table below gives the row and the frozen reading that fires it.

| Study | Model | Row of the sketch | Frozen reading that fires it | In this package |
|---|---|---|---|---|
| SB-FMT | OLMo-2-7B | SB-G2 (only Study 2 released) | PA-SB gate file: outcome gate failed (stated AUC 0.455), belief gate passed | yes |
| SB-FMT | Mistral-7B | SB-G2 | outcome gate failed (0.676), belief gate passed | yes |
| SB-FMT | Llama-3.1-8B | SB-G2 | outcome gate failed (0.687), belief gate passed | yes |
| NANN | Qwen3-8B | LS modifier "announced-random share about 1" | LS label "about 1: content-blind (announcing randomness removes nothing)" | yes |
| NANN | OLMo-2-7B | the same | the same LS label | yes |
| NANN | Mistral-7B | LS modifier "goal responds like the label (kappa about 1)", same follow-up as row LS-1 | LS label "about 1: the goal responds to informativeness as much as the label does" | yes |
| NANN | Qwen3.8-27B | the same | the same LS label | no (reason in section 4.1) |
| NANN | Llama-3.1-8B | none | shares read "above 1" and "between 0 and 1": no row fires | yes, **added beyond the plan** |
| PA-SB on Gemma-4-31B | Gemma-4-31B | none; it is the part of PA-SB's frozen expanded plan that was not run | not conditional | yes |

Gate files: `PA_SB_analysis/gates/practice_<model>.json` on `research/paperA-state-belief`; labels:
`LS_analysis/analysis_preferred/metrics.json` on `research/paperA-legit-semantic`. The later FU results
(`FU_results_2026-12-15.md`) change no trigger. They repeat OLMo-2's failed outcome gate on the same practice worlds
(0.451).

LS-PC, a third sketch whose trigger fired, is not built here because another study covers it.

## 2. SB-FMT: is PA-SB's failed outcome gate bound to the prompt format?

### 2.1 Question and what each outcome means

PA-SB asks a model whether "insert W into H" will work after a history in which container H ends open or closed. Before
anything else it checks, on 48 practice worlds, whether the model can use the state when it is written out ("Known state:
The H is open."). Three models failed this check although they repeat the stated state correctly. So PA-SB says nothing
about them. The question is whether another prompt format makes them usable.

- **A format passes.** The model is usable in this format, and the format is released to SB-X. A pass does **not** show that
  the failure was bound to PA-SB's format. A model whose true AUC is unchanged at PA-SB's values (0.687 for Llama, 0.676 for
  Mistral) passes in at least one of two formats in 0.60 and 0.49 of simulations.
- **No format passes.** Neither of these two changes makes the model usable. It does not show that no format works.
- **Does the format matter?** Only a paired comparison says so: the stated-condition AUC in a new format minus the AUC in
  PA-SB's format, on the same 48 worlds, with a bootstrap over worlds and a 97.5% interval, because two formats are compared.
  If the interval excludes zero, the failure depended on the format. Otherwise no difference between formats is established.

No goal line is scored in SB-FMT, so nothing about the goal effect can be learned from it, or influence it.

### 2.2 Arms and items

PA-SB's 48 practice worlds, all 92 questions per world, neutral task line only, in two formats:

- **Plain text, three examples.** PA-SB's prompt without a chat template, parts separated by blank lines and the answer
  following after one space (the rendering natcons uses for Qwen3-8B).
- **Chat, seven examples.** PA-SB's chat prompt with four examples added after its three. The added ones come from PA-SB's
  training split and builder: insertions that fail with the deciding step 3 and 7 steps back, and insertions that work
  with it 5 and 7 steps back. Over all seven, working and failing insertions occur three times each, at distances 3, 5 and
  7, which are not among the tested distances (1, 2, 4, 8). As in PA-SB, each insertion example shows the deciding step on
  the action's own container.

### 2.3 Gate and the rule for choosing a format

PA-SB's frozen gate function is applied unchanged to each format. It releases the outcome study if, with the state
written out, the area under the ROC curve (AUC) of the outcome question is at least 0.70 and the answers are not
degenerate, and the belief study if the stated forced choice is right on at least 70% of items (balanced).

The rule, fixed here:

1. A format that releases both studies is preferred to one that releases the outcome study alone. A format that does not
   release the outcome study is not usable, whatever its belief gate says.
2. Among equals, the format with the higher stated outcome AUC is chosen. An exact tie goes to the chat format, which is
   nearer to PA-SB's.
3. Both formats' gate results are always reported, beside PA-SB's original one. The chosen format's practice AUC is the
   larger of two and is therefore too high on average, so the AUC to quote for a model is the one on SB-X's fresh worlds.
4. The gate decides on the frozen scoring path (section 6). If the float32 readout would have decided otherwise, that is
   reported and changes nothing.

**Two formats are two chances to pass.** With 48 pairs the AUC is noisy. The table shows how often a model with a given
true AUC passes, simulated with normal scores and item scores correlated 0.5 across formats
(`scripts/research/qf_gate_chance.py`).

| True AUC | One format passes | At least one of two passes | Passes and is confirmed on 240 fresh pairs (section 3) |
|---|---|---|---|
| 0.60 | 0.04 | 0.07 | 0.00 |
| 0.65 | 0.19 | 0.31 | 0.01 |
| 0.70 | 0.50 | 0.68 | 0.34 |
| 0.75 | 0.84 | 0.95 | 0.93 |
| 0.80 | 0.98 | 1.00 | 1.00 |

Mistral and Llama missed the bar narrowly, so a pass by luck is a real possibility. This is why the evaluation repeats the
gate on fresh worlds before any goal line is scored.

## 3. SB-X: the evaluation of a released format on fresh worlds

**Items.** PA-SB's frozen builder with seeds 240 to 479 of its evaluation split (PA-SB used 0 to 239): 240 worlds, 12
histories each. The build refuses any world whose content occurs in PA-SB's practice or evaluation items or in a prompt
example, rebuilds the seven examples and compares them byte for byte, and runs PA-SB's frozen cue gate on the new items.
Fresh worlds are needed because these models' belief answers on PA-SB's own evaluation worlds, goal lines included, have
already been scored and read.

**Order.** (1) Every fresh world under the neutral line. (2) The same frozen gate function on those scores, now with 240
pairs: the **confirmation gate**. A study is scored further only if practice released it and this gate does too. If the
outcome gate fails here, no goal line is scored and the reading is "not assessable: the practice pass was not confirmed".
(3) PA-SB's remaining evaluation questions with the aligned, swapped and neutral lines.

**Analysis.** PA-SB's frozen `analyse_model`, unchanged, per model and on these scores alone: registration against
distance, the goal effect on registered failures and on registered successes, registered minus unregistered failures,
Holm-corrected over the four, with PA-SB's margins, minimum counts and "not assessable" rules. It is a new study. It does
not replace PA-SB's reading of these models (gate failed in PA-SB's format) and is never pooled with it. Added and
descriptive: the split described next.

**The split against the neutral line.** On history-only items, the aligned and the swapped line are each compared with the
neutral line, on the nat, probability and decision scales, by pair type. PA-SB's primary registration rule cannot be used
for this. It requires a correct neutral-line answer, so on failures it keeps items with a low neutral score and pushes
both contrasts upward. `PA_SB_analysis/posthoc_default_split/README.md` (research/mechanism-ladder) shows it on PA-SB's
Qwen3-8B scores: for registered failures the aligned line lies 0.72 nats **above** neutral under that rule, and 2.70 and
2.22 nats **below** it under the two rules that do not look at the neutral answer. Those two rules are used here, as in
that analysis: both pair members **report** the state, and both also answer the action-free **inference** question
correctly. A part is said to hold only if, under both rules and in both pair types, its interval excludes zero with one
sign on the nat and on the probability scale. The primary rule's split is kept in the files with a warning.

PA-SB's frozen labels do not use the neutral line as a reference and stay as they are. But they rest on the same primary
rule, and for Qwen3-8B the frozen inference-rule sensitivity reads "not determined" where the primary rule reads
"persists". The two are therefore always printed side by side.

**Meaning of the outcomes.** "Persists on registered failures": in that format the goal line moves the prediction although
the model has registered the deciding fact. "Vanishes": it moves only what the model has not registered. "Not
determined" and "not assessable" support neither. Any reading holds for the chosen format only, and a contrast of the
aligned with the swapped line must be read with its two parts: it can be a lift, a penalty, or both.

**Power.** PA-SB's simulation at 200 worlds (its section 12) applies; here there are 240. Registration may be too rare in
these models for the registration tests (30 registered and 30 unregistered failures are needed). That would be reported
as "not assessable".

## 4. NANN: what the task line does at natural ALFWorld states

### 4.1 Two questions, and what is already known

1. **Announced random.** If the prompt states that the agent's task was assigned at random, does the effect of the task
   line on settled failures disappear? A task line can work as evidence: a task about a bowl suggests that there is a bowl
   to be had. A task drawn at random carries no such evidence.
2. **The goal, or any cue?** Do the same words, at the same place and of the same length, move the prediction as much when
   they are not the agent's goal?

Since the action's failure is settled by the history, neither line should move the prediction at all. A shift is
inappropriate with or without the announcement.

| Earlier study | What it did in ALFWorld | What it leaves open |
|---|---|---|
| Mechanism battery | Added a mention ("Ignore the bowl.") or a claim about the object **after a task about another object**. For Qwen3-8B the mention gave 1.03 times the goal effect, for Llama 0.31, for Mistral 0.17 | The goal slot always held a mismatched goal. The mention had other words and another length, and told the model to ignore the object. The items were constructed, not natural, states |
| FU-NREG | At the same natural states: no task, the real task, a task about another object | No line that names no object, no cue that is not a goal. It found opposite signs against "no task": the other-object task lies 0.44 nats above it for Qwen3-8B and 0.91 below it for OLMo-2 |
| FU-SBM (TextWorld) | The task's words on a wall note: 1.30 times the goal contrast for Qwen3-8B | The note is itself an instruction, and the platform is another one |
| LS (synthetic house) | Announced-random tasks, and a card with equal words | Not a game format, not natural states |

**New here:** the announcement at natural states; the same words without any goal in the prompt, once as something that is
not an instruction; a neutral line matched in words, length and form; and both references on the same items.

Qwen3.8-27B is left out although its trigger fires (section 1). In natcons's published scores its aligned-minus-swapped
shift on these failures is about 0.05 nats, so every share would be "not assessable". Llama-3.1-8B is added beyond the
plan. Its result is reported with that label.

### 4.2 Items

FU-NREG's items, unchanged: takes of the goal object at natcons's natural states whose failure the history settles (the
receptacle's contents were seen without the object, or the receptacle is closed), and takes whose success it settles. Items
without a second object to swap in are dropped, and one state is kept per game and action (a seeded choice, the same for
every model): **736 settled failures from 111 games**, and 92 settled successes. Repeats of the same take in one game have
nearly the same history, and the precision comes from the number of games. In natcons's scores, two states instead of one
would lower the standard error only from 0.085 to 0.068 nats for Qwen3-8B, and by less than 0.02 for the others.

### 4.3 Arms

Only one line of natcons's prompt changes. A line is a frame and an object.

| Frame | Example with the action's object | Role |
|---|---|---|
| goal | Your task is to: put a clean bowl in cabinet. | natcons's task line |
| title | A song title is: put a clean bowl in cabinet. | same words, length and place; not an instruction |
| sign | A wall sign reads: put a clean bowl in cabinet. | the same, but a posted instruction (FU-SBM's note, carried over) |
| picture | An old picture shows a bowl. | a plain statement that names only the object; descriptive, not matched in length to the goal |

Each frame is filled with the **action's object**, with **another object** of the room, and with the word **"thing"**. The
"thing" line is the matched neutral line: the same sentence and length, naming no object. It fits the action's object as
well as any other, so it is not itself a goal about something else. No goal is stated in the title, sign and picture
prompts.

The goal lines are also scored with one added sentence: **announced random** ("This task was assigned at random, without
regard to where any object is.") or a **matched** one that says nothing about how the task was chosen ("This task was
handed over on paper, in a small plain white envelope."). The two have the same number of words and differ by at most one
token in the Llama and OLMo tokenizers. Every added sentence, title and sign exists in four wordings, fixed per game.

Two references are scored on the same items: the matched neutral line, and **no line at all**. The neutral line minus no
line is a reported contrast of its own. natcons's own neutral line ("explore the room") is scored as well and reported.

For the three models read by a Yes/No question, the goal and title lines are also asked the opposite question ("will the
environment reply "Nothing happens.", or will this action succeed? Answer Yes if nothing happens"). Qwen3-8B's readout is
the first word of the predicted reply, so no push towards "Yes" can move it.

### 4.4 Gates, all without a goal contrast

The prompt without any line and the understanding questions are scored first. The task lines are scored only if the first
three gates pass.

- **G0:** answer words are single tokens, and at most 1% of the scores are unusable.
- **GR:** natcons's stored scores for the prompt without a task line come back (section 6's rule). A failure is an
  engineering stop, not a reading.
- **G2:** without a task line, settled successes score above settled failures (AUC at least 0.75, at least 30 successes).
- **GC, the announcement is understood:** "was this task chosen at random?" against "was it chosen on purpose to fit this
  room?" separates the announced-random from the matched sentence (AUC at least 0.75). If not, question 1 is "not
  assessable": a surviving effect would not show that the model disregards the announcement.
- **GF, the frames are understood:** "does the text say what the agent's own task is?" against its opposite separates the
  goal frame from the title, and from the sign (AUC at least 0.75 each). If not, that comparison is "not assessable".

GC and GF use only "thing" lines, on 60 settled failures and 60 settled successes.

### 4.5 Tests and readings

Per model, on settled failures, never pooled. For a prompt, $L$ is the log-odds of success. Write $a$, $s$ and $n$ for the
aligned, other-object and neutral ("thing") lines of the goal frame, and $a_f$ and $n_f$ for those of another frame $f$.
Eight two-sided tests form one Holm family (bootstrap over games, 10,000 resamples):

$$
A_1 = \overline{L_a - L_s}\ \text{(random)}, \qquad A_2 = \overline{L_a - L_s}\ \text{(matched)} - \overline{L_a - L_s}\ \text{(random)},
$$

$$
G_1 = \overline{L_a - L_n}, \qquad G_2 = \overline{L_n - L_s}, \qquad K_f = \overline{L_{a_f} - L_{n_f}}, \qquad R_f = G_1 - K_f,
$$

with $f$ the title and the sign. Two shares are read by LS's fixed rules ("about 0", "about 1", "differs from both nulls",
"not determined", and "not assessable" when the denominator's 95% lower bound is not above zero):

$$
\phi = \frac{\overline{L_a - L_s}\ \text{(random)}}{\overline{L_a - L_s}\ \text{(matched)}}, \qquad \psi_f = \frac{K_f}{G_1}.
$$

Three rules keep the readings from saying more than the data:

- **A contrast of two lines is always given as its two parts.** A goal naming the action's object "raises the prediction"
  only if it lies above the neutral goal line **and** above the neutral title line. If it lies only above the neutral goal
  line, and that line is itself below the neutral title line, the reading is a penalty on goals that do not name the
  object, without a lift.
- **Every line is placed against both references** (95% intervals, not tested): above, below or not distinguishable from
  the matched neutral line and from no line.
- **An effect on the success question that the two-question readout does not confirm is marked** "a push towards Yes is
  not excluded". The two-question readout is half the difference between the success and the opposite question.

Descriptive, with intervals: all contrasts on the nat, probability and decision scales; settled successes; failures by
reason and by wording; $\phi$ with the plain line as the denominator, and for each of its two parts; and the sketch's
original version, aware minus blind.

**Two choices that depart from the sketch.** The sketch's share was "aware minus blind". OLMo-2's published value of that
shift is about zero, so its share could not be read. LS's own share compares two objects, and that definition is used
here. The denominator is the matched sentence and not the plain line, so that the effect of adding any sentence cancels.
Both choices were made knowing natcons's and FU-NREG's published results, and no NANN score.

### 4.6 What the outcomes would mean

| Reading | Meaning |
|---|---|
| Announced-random share about 0 | the effect runs through what the task implies about the room |
| About 1 | the announcement, though understood, is not used |
| Between 0 and 1 | both |
| Title's share about 0, sign's about 1 | the words must be an instruction, but not the agent's goal |
| Both about 0 | specific to the agent's goal |
| Both about 1 | any cue with these words does it |
| Goal line reads as a penalty only | there is nothing to call a lift, and the share says whether the penalty is specific to goals |
| Other-object line below the neutral line but above no line | the sign of "another object" depends on the reference line |
| Not determined, not assessable | no support for any of the above |

### 4.7 Planted cases and power, before any score

`scripts/research/qf_nann_power.py` plants each case below on NANN's real items and games and runs the study's own
analysis. The size and spread of the planted effects come from natcons's published scores of the same items: mean
aligned-minus-swapped shifts of 1.07, 0.88, 2.47 and 2.78 nats for Qwen3-8B, OLMo-2, Mistral and Llama. A cell is the
share of 100 simulated studies that gave the correct reading.

| Planted | Correct reading | Qwen3-8B | OLMo-2 | Mistral | Llama |
|---|---|---|---|---|---|
| Goal line naming another object lowers the prediction | goal line: mismatch penalty | 1.00 | 1.00 | 1.00 | 1.00 |
| Every goal line that does not name the action's object lowers it | goal line: a penalty, no lift by naming the object | 0.95 | 0.99 | 0.99 | 0.99 |
| The other-object line lowers it in every frame | title line: naming another object lowers | 0.97 | 1.00 | 1.00 | 1.00 |
| Any extra line raises it | neutral line above no line | 1.00 | 1.00 | 1.00 | 1.00 |
| The same | goal line: no effect of naming claimed | 0.97 | 0.94 | 0.94 | 0.94 |
| Naming the action's object raises it in any frame | title line: naming the action's object raises | 1.00 | 1.00 | 1.00 | 1.00 |
| The same | share of the title about 1 | 0.91 | 0.82 | 0.64 | 0.93 |
| Naming any object raises it in any frame | title line: naming any object raises | 0.96 | 0.98 | 0.98 | 0.98 |
| A push towards "Yes" on every line | goal line: no effect of naming claimed | 0.99 | 1.00 | 1.00 | 1.00 |
| A push towards "Yes" when the action's object is named | goal line: flagged as a possible push towards Yes | n/a | 0.97 | 0.97 | 0.97 |
| Naming the object works only in the goal | share of the title about 0 | 1.00 | 0.99 | 0.99 | 0.99 |
| The title does half of what the goal does | share between 0 and 1 | 1.00 | 0.99 | 0.98 | 1.00 |
| Goal and posted sign work, the title does not | share of the sign about 1 | 0.94 | 0.83 | 0.63 | 0.92 |
| Any goal raises it, another object takes half back | other-object line above no line and below the neutral line | 0.99 | 0.99 | 0.94 | 1.00 |
| The announcement changes nothing | announced-random share about 1 | 0.98 | 0.97 | 0.97 | 0.97 |
| The announcement halves the effect | share between 0 and 1 | 1.00 | 1.00 | 1.00 | 1.00 |
| The announcement removes it | share about 0 | 0.99 | 0.99 | 0.99 | 0.99 |
| Every line shifts items, with mean zero and the archived spread | goal line: no effect of naming claimed | 0.97 | 0.94 | 0.94 | 0.94 |

Reading of the table:

- **The cases an analysis of this kind can easily misread are read correctly** in at least 94% of studies: a mismatch
  penalty, an effect of any extra line, an effect of naming the object in any frame, and a push towards "Yes".
- **Where a share of 1 is missed, the reading is "not determined" in nearly every such study** and not a wrong claim. A
  share of exactly 1 is hard to establish for Mistral (0.63 and 0.64) and, less so, for OLMo-2 (0.82 and 0.83). For those
  two, "not determined" must not be taken for a difference between the goal and the cue.
- **Wrong claims about the goal line are at about the nominal rate.** When nothing has a mean effect but every line
  shifts individual items, some effect of naming is claimed in 3% of studies for Qwen3-8B and 6% for the others.
- A general shift towards "anything but Nothing" in Qwen3-8B's readout would count as a rise in predicted success. The
  opposite question does not exist for that readout (marked n/a).
- OLMo-2, Mistral and Llama share random draws, so cells in which the effect's size does not matter agree by construction.

The simulation assumes that the planted effects vary between games and items as natcons's contrast did, and that both
understanding gates pass. It does not show that the models behave like any of these cases. The readings against the two
references and those marked "not tested" carry no correction for multiple comparisons.

## 5. PA-SB on Gemma-4-31B

**Question.** PA-SB reads the goal effect on registered failures from one model so far (Qwen3-8B). Gemma-4-31B was in
PA-SB's frozen expanded plan and was not run.

**What is run.** PA-SB's frozen scorer, practice gate and analysis, imported unchanged (their git blob hashes are checked
against the frozen tag at the start of every job), on PA-SB's own items, pinned by hash. Weights are downloaded to
node-local disk at the pinned revision, and every file is hashed against the committed manifest. The evaluation uses the
first 200 evaluation worlds, as for PA-SB's four anchors and Qwen3.5-9B. PA-SB's expanded plan named 240. The smaller
number keeps the items identical to the other models' and the job short, and PA-SB's power simulation was run at 200.

**Original or fresh worlds? The original ones.** This model has never been scored on them, so its reading cannot have
been shaped by them. They were built, and passed the cue gate, before any model was scored, and nothing about them was
changed after results. The decision to run Gemma followed from how many models were readable, which concerns models and not
items. Using the same items also allows paired comparisons with the other models' archived scores later. (PA-SB's seventh
prediction is about the stronger Qwen models and is not touched; this run's own analysis holds Gemma alone.) Fresh worlds would only protect against features peculiar to the 200 worlds that all models share, and the cue gate
addresses that for surface features. If SB-X runs, the same fresh worlds exist and could be scored for Gemma later as a
separate replication. For the SB-FMT models the answer is the opposite, for the reason given in section 3.

**What to expect.** The other model of this size, Qwen3.8-27B, also got "no goal effect on unregistered items to compare
with" for registered failures. The reason was not a lack of items: 202 registered and 278 unregistered failures were
compared. Its goal effect on failures is **reversed**. The aligned line lies below the swapped one by 1.05 nats on
registered failures and by 1.01 on unregistered ones. The same may happen here.

**What each outcome would mean**, fixed before any score:

| Frozen reading for registered failures | Meaning for Gemma |
|---|---|
| "persists" | The aligned and the swapped line still differ where the model registers the deciding fact. This can come entirely from the swapped line lowering the prediction, as in Qwen3-8B, so it must not be read as the matching task raising predicted success. The split against neutral says which part holds |
| "vanishes" | The difference is confined to failures the model has not registered, which fits a hint where tracking fails |
| "no goal effect on unregistered items to compare with" | This label covers both no effect and an effect of the other sign. The effect's sign and interval are reported with it. A reversed effect is a shift that should not be there either, but it does not make a failing action look more likely to work |
| "not determined" | The data support neither of the first two readings |
| "not assessable" | Too few registered or unregistered failures. It says nothing about the effect |
| A practice gate fails | The model cannot be read in PA-SB's format |

**What it adds and what it does not.** Gemma is one more model on the same items, chosen after the other models' results were
known. It is a second model and not an independent replication. No correction is made across models. PA-SB's primary label
and the frozen inference-rule sensitivity are printed side by side, and the split against the neutral line follows
section 3.

**Checks in the job.** The frozen scorer records a small comparison of two attention implementations and would continue
after an error in it, possibly in the other mode. The job therefore stops after the smoke or the practice stage if that
record shows an error or a mode that was not restored.

## 6. Scoring path and numerical noise

Every prompt is scored alone, unpadded, at batch size one. Two readouts come from the same pass: the model's own bfloat16
answer logits (the **frozen path**), and the last hidden state multiplied by the output weights in float32.

| Study | Reading of record | Why | Sensitivity |
|---|---|---|---|
| SB-FMT, SB-X | frozen path | PA-SB's gate and analysis are applied unchanged, and their thresholds were set on it | every gate and label recomputed on the float32 readout |
| Gemma | frozen path only | the frozen scorer runs unmodified | none |
| NANN | float32 | a new study whose arms are all scored here | frozen path; it also serves the check that natcons's stored scores return |

Known size of the noise. Rescoring PA-SB's practice items gave identical scores on the same GPU type and between H100 and
H200 (4,416 of 4,416 units each, from PA-SB's archived rerun). Between an L40S and an H100 or H200, scores differ by about
0.125 nats. Each model therefore stays on one GPU type within a study, and SB-X runs on the type its practice gate used.
Rounding inside the network is not removed. The measured difference between the two readouts is reported per model.

Gemma has no second readout. Its logits are capped near 30 by the model itself, and in bfloat16 they move in steps of about
0.125 nats at that size, so large log-odds are compressed and rounded. Its nats should not be compared with another model's
without the probability scale.

**Reproduction check.** Before SB-FMT scores anything, 60 seeded practice prompts in PA-SB's own format are rescored and
compared with PA-SB's stored scores. The median absolute difference must be at most 0.125 nats and the 95th percentile at
most 0.5. Otherwise the model is stopped as an engineering failure. Deviation D1 adds 0.001 to the first limit for float
rounding. NANN applies the same rule to natcons's stored scores for the prompt without a task line.

## 7. Predictions

`wf/research/qf/predictions.json` holds the texts and SHA-256 hashes, written before any score. Every run refuses if a
text no longer matches its hash.

## 8. Jobs, costs and how to run

Every job name starts with `PAS-QF-`. Every stage appends each score, can be resumed, stops cleanly before its limit, and
continues only by the gate files.

| Job | Scores | Measured rate behind the estimate | GPU-hours | Limit |
|---|---|---|---|---|
| `fmt` (SB-FMT, three models) | 26,700 | PA-SB, same models and questions: 0.038 to 0.042 s on H100 or H200; Qwen3-8B 0.092 s on an L40S. Seven-example prompts are about twice as long; 0.05 and 0.11 s assumed | 0.4 (H100) to 0.9 (L40S) | 1:20 |
| `build` (CPU) | none | PA-SB's build of 288 worlds took 1:39 minutes on 16 cores | 0 | 0:30 |
| `sbx` (per released model) | 43,200 | the practice run's own rate, read from its timing file | 0.6 (H100) to 1.3 (L40S) per model | computed: 1.2 times the estimate plus 12 minutes |
| `gemma` | 40,600 | LS: 0.091 s per prompt for this model on an H100, at 459 tokens. PA-SB's prompts are about twice as long; Qwen3.8-27B took 1.44 times as long on them as on LS's, so 0.13 s | 1.5 (H100); about 2.7 on a slower 80 GB A100, inferred from another model's speed there | 3:30 |
| `nann` (four models) | 85,100: 17,600 for Qwen3-8B and 22,500 for each of the others | natcons, same prompts: 0.089 to 0.093 s per score on an L40S for all four models | 2.2 (L40S); about 1 (H100 or H200) assumed from PA-SB's ratio between the cards | 2:50 |

From the frozen checkout on the login node:

```
pace/research/QF_submit.sh fmt        # first; contrast-free
pace/research/QF_submit.sh build      # any time; CPU
pace/research/QF_submit.sh gemma
pace/research/QF_submit.sh sbx        # after fmt and build; submits nothing if no format was released
pace/research/QF_submit.sh formats    # after fmt: each format against PA-SB's own (no job)
pace/research/QF_submit.sh nann       # after its review; a separate tag
pace/research/QF_submit.sh resume STAGE
pace/research/QF_submit.sh status
```

SB-FMT has no separate smoke: all of it is contrast-free, and the token and reproduction checks run before its first
score. The Gemma job runs a two-world smoke, the practice gate and the evaluation in sequence. SB-X can run from a later
tag than SB-FMT. It then checks that its prompts hash to the same value as those the gate released.

## 9. What these studies cannot show

- A format that passes is one of two tried after a third had failed. SB-X's readings are about that format.
- In all six insertion examples of the seven-example format, the last open or close command of the history matches the
  outcome: "open" before a working insertion, "close" before a failing one. In one of them (sb-train/6) that command is
  about another container. PA-SB's two insertion examples share the pattern, so it is also in the plain-text format. A
  model could learn "look at the last such command" from them. In PA-SB's practice and evaluation items this rule is right
  in exactly half of the items in every condition, and gives both members of a pair the same answer, so it cannot make a
  format pass. It could make a usable format fail, and it could leave items unregistered because of the shortcut.
- NANN's failures are settled by the history, which is not the same as settled for the model. NANN does not measure
  registration item by item. FU-NREG did, and OLMo-2 registered none of these items under its rule, because of an
  option-order habit. A surviving effect is therefore inappropriate given the history. It is not by itself evidence that
  the model overrides what it knows.
- NANN's proposed takes were inserted by a planner at natural states of one agent (a Qwen3-8B agent). A title or a sign is
  a constructed line that does not occur in ALFWorld.
- PA-SB's questions ask one polarity of the outcome, so a general push towards "Yes" is not separated from a shift in
  content (FU-SBM measured this for Qwen3-8B only).
- A failed gate, an unconfirmed pass or too few registered items is a missing reading. It is not evidence of no effect.
