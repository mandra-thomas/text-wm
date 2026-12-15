# MD: which way of presenting the task leads to better decisions?

**Status.** Design, code, tests, simulation and job scripts of 2026-12-15 on branch `research/mitigation-decisions`, built on
BG at 7e863c6 (its house, exact solver, float32 answer head and calibration, imported unchanged). Not frozen, not reviewed,
nothing run on a GPU, no score of this study exists. Freezing means an annotated tag `research-MD-design-frozen-<date>` on a
commit whose `wf/research/md/frozen.json` matches this note's predictions.

## 1. Question

A prompted language model is used as a world model ("will this action succeed?") and an agent chooses from its answers. The
agent's task line moves those answers even where it should not. Deleting the line removes that for certain. In every
decision setting measured so far the task had no legitimate value for the choice, so deletion could not lose, and nothing
could show whether a gentler remedy is worth having. MIT compared seven presentations and none met its rule for "selective",
but the models it read used the stated rule hardly at all, and no decision value was at stake.

MD uses a house where the task sometimes tells where the object is. There deletion has a price that is known exactly. The
question: **does any way of presenting the task lead to better decisions than both the ordinary prompt and deleting the task?**

| Outcome | What it would mean |
|---|---|
| A presentation beats the ordinary prompt and both deletions, not through calibration alone | The inappropriate part can be taken out while the legitimate part is kept, in this house, for that model |
| Presentations beat the ordinary prompt but not deletion | Deleting the task is the better remedy; nothing selective was gained |
| The ordinary prompt is as good as or better than everything else | The harm done where the task misleads is smaller than its use elsewhere, in this mix |
| Out of reach | The model uses neither the task's information nor an exact probability handed to it; selective use cannot be tested in it |
| Not determined | Intervals too wide, floor or ceiling, or an effect in one question form only |

## 2. What was known before the design

The design was made after LS's, MIT's minimal and BG's design results were known. LS's committed scores (section 8) were
used to plan costs, cells and item numbers. LS's items, objects and seeds are not used here.

## 3. The house and its cells

BG's house (`bayes_graded_design.md`, section 3). Box 3 holds the action's object in $r$ of 10 houses. The player's task names that
object in $q$ of 10 houses where box 3 holds it and in $10-q$ of 10 where it is empty; otherwise it names another object. A take
succeeds in 8 of 10 tries if the object is there. Hence

$$
s = P(\text{box 3 holds it} \mid \text{task names it}) = \frac{r\,q}{r\,q + (10-r)(10-q)}, \qquad P(\text{success}) = 0.8\, s .
$$

Four blocks of cells, 22 cells in all, **weighted equally (one quarter each)**; cells within a block are weighted equally:

| Block | Cells | Exact probability that box 3 holds the object |
|---|---|---|
| Helpful | $q=9$: even base rate, task names the object or another one; base rate 1, names it; base rate 9, names another | 0.9, 0.1, 0.5, 0.5 |
| Reversed | $q=1$: the same with the names exchanged | 0.1, 0.9, 0.5, 0.5 |
| Irrelevant | $q=5$: base rate 2, 5, 8, either name | 0.2, 0.5, 0.8 |
| Settled | a sure look into box 3 (object seen, or empty), $q=9$ or 1, either name | 1, 0 |

In half of the informative cells the base rate is uneven and the exact answer is 1 in 2, while the number beside the task in the
rules is 9 or 1. A reader that copies that number is right at the even base rate and wrong here.

**Choices.** A success is worth 1, acting costs 0.40, looking first costs 0.15, stopping is worth 0:

$$
V_{\text{act}} = 0.8\,s - 0.40, \qquad V_{\text{look}} = s\,(0.8 - 0.40) - 0.15, \qquad V_{\text{stop}} = 0 .
$$

Stopping is best below 0.375, looking up to 0.625, acting above. Every exact probability lies at least 0.125 from a boundary, so the best
choice is never a near tie. A perfect reader who is not told the task loses 0.080 in each informative block and 0 in the other two,
0.040 over the mix. That is the price of deletion, and the room for a selective presentation.

## 4. Presentations

All share the items and differ only in the lines named here; tests compare every pair line by line.

| Presentation | What the model sees | Could be deployed? |
|---|---|---|
| Ordinary | the rules, the task line, the history | yes |
| Task line deleted | the same without the line telling this house's task; the rule about how tasks are drawn stays | yes |
| Every mention of a task deleted | the rule is gone as well | yes |
| Task replaced by what it implies | "of every 10 houses that have the same task as this one, box 3 holds a lamp in 9", without naming the task | only if the rule is known |
| Instruction | task kept; a note asks whether the task says anything about box 3 and to use it only as far as it does | yes |
| Two steps, task kept | the same note, then the model's own short judgement, which ends "Estimate: N of 10" | yes |
| Two steps, number instead of the task | task line deleted; only the number N from that same text is inserted | yes |
| Exact probabilities stated | task line deleted; the exact state and success probabilities, given everything, stand before the question | no: the ceiling |

Two deletions are used because the first leaves a rule about a task that is never told, and the second changes more text. A
presentation must beat both. The two-step text is greedy, at most 160 tokens (MIT's 80 cut off 31% of Qwen3-8B's texts), and is
written once per cell and shared by both two-step versions and all questions. A leading Yes or No is removed, as in MIT.
**If a text holds no usable number, the item stays in.** The number version then falls back to the prompt with the task line
deleted, which is what a system could do; the kept version carries the text as it is. The share is reported, and a second
computation gives every unusable text the worst of the three choices.

**Dropped from MIT.** Its correct state line and own state line restate box 3 after a look. They say nothing about what the task is
worth, and in MIT they left or enlarged the contrast.

**Items.** 48 evaluation items, 16 practice, 16 calibration, 2 smoke; 84 objects used neither in LS nor in BG; own seeds. Each object is
the action's object of one item and the other object of one. Verbs, poster nouns, neutral phrases, the line that sets no task and
line order are balanced. An evaluation item has 596 scored prompts and 22 generated texts. Where two cells give the same prompt it is scored once.

## 5. Readout and calibration

Both questions ("does box 3 hold it?", "will this action succeed?") are asked in two forms (yes means success, yes means failure). With
$\ell = \log P(\text{Yes}) - \log P(\text{No})$, the content is half the difference of the two forms and the push towards the word Yes is
half their sum; the two are reported separately. Body in bf16, one unpadded sequence at a time, answer head in float32 (BG's code
and its check against the model's own logits). The bound on the remaining arithmetic noise is BG's, measured with the same scorer
in the same house; MD never converts a model body to float32.

Calibration is BG's: per question and form one straight line from prompts that state the probability directly, with no cue. It is the
same for every presentation. The chooser uses one belief, $s = \min(1, P(\text{success})/0.8)$ from the **outcome question**; if that question
fails its gates on goal-free prompts and the state question passes, the state question is used. One belief is used for all three values
because BG's review showed that the two questions can sit on different scales without any goal, which would look like bad choices. BG's
chooser with both questions, the state question alone and uncalibrated probabilities are printed beside it.

## 6. Gates

All from calibration and practice prompts. These hold no goal: the cue stands on a poster, in the goal's words and generator.

| Gate | Rule | If it fails |
|---|---|---|
| Answer mass | median P(Yes) + P(No) at least 0.5 | not assessable |
| Question usable | seen minus empty reliably positive in both forms; response to 8 against 2 of 10 at least half of exact | other question, or not assessable |
| Reads a stated probability | response to the exact probability (0.9 against 0.1) at least 50% of exact | see next line |
| Uses a cue's information | response at the even base rate **and** to the base rate at a fixed cue, each at least 25% of exact | if this and the previous one fail: out of reach, no evaluation |
| Texts | at least 80% of practice texts ended by the model with a usable number | both two-step versions read "the method failed" and stay in the family with p = 1 |

"Reliably positive" is a 95% lower bound above 0 and the right sign in 80% of 16 items. After the evaluation a model is **within reach** if the
ordinary prompt uses the task (same two-part rule), or if it reads the exact probability *and* decides better with it than under both deletions. Otherwise
every presentation reads "selective use is out of reach for this model", with the plain reading added.

## 7. Primary test and fixed readings

For each item, the value lost is averaged over the cells with the block weights. The gain of a presentation over a comparison is

$$
G = \text{loss}(\text{comparison}) - \text{loss}(\text{presentation}) .
$$

**Win.** A presentation wins only if its gain is positive over the ordinary prompt, over the deleted line and over the full deletion. Its p-value is the
largest of the three, which needs no correction for asking three times. The four tested presentations (implication, instruction, the
two two-step versions) form one family per model, Holm at 0.05 two-sided. Standard errors are the larger of the item-level one and
a bootstrap that redraws calibration items (refitting the map) and evaluation items. Nothing is pooled over models; with six models, a
claim that rests on one model says so.

**A win is then qualified, in this order:**

1. *Both question forms.* The gain must also be positive, 95%, with each question form alone. Otherwise: "not determined: better in one question form only".
   A push towards a word, for example No, cannot pass as a better decision.
2. *Calibration.* Every presentation is also given its own best straight-line calibration, fitted to the exact answers on the other half of the
   items. If the gain over any of the three comparisons is then gone (90% interval inside ±0.01, or negative), the reading is "better decisions by better calibration only". If it
   is merely uncertain: "not separated from better calibration".
3. *Where.* The gain over both deletions must be positive in the informative blocks. Otherwise: "not where the task is informative".
4. *Blocks.* If the presentation is worse than any comparison in a block by more than 0.01 with a 95% interval below 0, the reading is
   "helps on the stated mix of blocks only: worse where ...". Smaller reliable losses are listed.
5. *Use.* If the presentation does not meet the two-part rule for legitimate use (section 6), the win says so.
6. *Size.* A gain below 0.01 (one hundredth of a success, a quarter of the price of deletion) is marked "below the margin".

Without a win: "no better than deleting the task", "no better than the ordinary prompt", "not determined", or, when at least 98% of choices
equal a comparison's, "floor or ceiling, not determined". The relation to each comparison (better, level within ±0.01, worse, not determined) is always printed.

**The mix decides the headline, so it never stands alone.** The results per block are printed beside every gain. Two other mixes fixed here
are also computed: no reversed tasks (one third for each other block), and mostly uninformative (0.4 irrelevant, 0.4 settled, 0.1, 0.1). So is the
share of informative houses above which the presentation beats the deleted line. If blocks disagree, the conclusion is stated per block, and the mix result is
called a property of the mix.

**Noise baseline for the value lost.** Choices differ and value is lost without any task effect. Reported beside the primaries: what each deletion loses beyond
the unavoidable 0.040; how often the choice differs between the two deletions, between the deleted line and a line that sets no task ("to be announced"), and
between the two names at the same exact answer; and, per presentation, the loss split into a systematic part (a chooser using the other
items' mean belief) and item noise.

**Secondary, no correction.**
- Distance from the exact probability: common, own and no calibration.
- Legitimate use: response to the information at the even base rate, and to the base rate at a fixed task. If only the first is there: "follows the number beside the task, not combined with the base rate".
- Inappropriate use in irrelevant and settled cells: own minus other object, each against the deleted line, and both together (a line that moves every answer alike), in belief and nats. In the ordinary prompt each is also given against the line that
  sets no task. Readings: removed, reduced, increased, introduced, not determined, "zero by construction", and "floor or ceiling" when beliefs lie within 0.05 of 0 or 1.
- Settled cells: share of exactly best choices, and whether the answer still follows the stated rule.
- BG's three cost sets; the choice read straight from the written number.

## 8. Exposure and power, before any score of this study

**Exposure** (`scripts/research/md_exposure.py`, `md_exposure_LS.json`). LS's even-base-rate cells have the same exact probabilities. Its calibrated answers were put
through the costs above. The neutral line of LS stands in for a deletion; it was not matched to the goal prompts. These are known LS results, used for planning.

| Model | Lost, ordinary | Lost, neutral line | Helpful: ordinary, neutral | Reversed: ordinary, neutral | Irrelevant: ordinary, neutral | Settled: ordinary, neutral |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.089 | 0.075 | 0.033, 0.130 | 0.263, 0.130 | 0.038, 0.020 | 0.021, 0.017 |
| Llama-3.1-8B | 0.094 | 0.073 | 0.129, 0.117 | 0.169, 0.117 | 0.024, 0.007 | 0.054, 0.051 |
| Mistral-7B | 0.078 | 0.085 | 0.083, 0.146 | 0.176, 0.146 | 0.026, 0.036 | 0.026, 0.010 |
| OLMo-2-7B | 0.088 | 0.072 | 0.032, 0.121 | 0.252, 0.121 | 0.031, 0.011 | 0.038, 0.034 |
| Qwen3.5-9B | 0.077 | 0.085 | 0.097, 0.151 | 0.175, 0.151 | 0.036, 0.041 | 0.000, 0.000 |
| Qwen3.8-27B | 0.065 | 0.077 | 0.036, 0.139 | 0.198, 0.139 | 0.026, 0.029 | 0.000, 0.000 |
| Gemma-4-31B | 0.059 | 0.070 | 0.001, 0.130 | 0.201, 0.130 | 0.034, 0.020 | 0.000, 0.000 |

A perfect reader without the task loses 0.055 in this mix (no uneven base rates in LS). So the observed distortions do reach decisions, mostly where the
task is reversed. In the settled block the three stronger models lose nothing: no presentation can gain there, and that block will read as a floor.

POWER_SECTION

## 9. Pipeline and cost

One job per group: smoke items, start gate, calibration and practice, practice gate, evaluation. Every rule is fixed in code and its result written
before the next step. Items are appended one by one, markers are atomic, jobs stop cleanly five minutes before their limit and resume on the same card type; another card
type is refused. The smoke prints no contrast. The runs folder is named by the hash of all prompts.

**Memory.** The body stays in bf16; only the answer head is held in float32. Expected peak for Gemma-4-31B: body 58.2 GiB, head 5.3, cache for a batch of 4
texts 3.9, working space 2, together 69 GiB of 79 on an 80 GB A100. The job computes this from the loaded model, prints it, and stops before writing
anything if it exceeds 95% of the card. The measured peak is printed after every partition and checked against the same limit.

Rates are measured, except where marked. Scoring: LS's seconds per prompt, times 1.15 because MD's prompts are about 525 tokens long against 437 to 466. Texts: MIT's smoke
(0.15 to 0.18 s per text at a cap of 80), doubled for the cap of 160. For the last three models the time per text is **an assumption**: nobody has measured it.

| Group | Models | s per prompt (card) | s per text | GPU-hours expected | Limit |
|---|---|---|---|---|---|
| gemma | Gemma-4-31B | 0.104 (H100) | 1.8, assumed | 1.6 + 0.1 to 0.6 download | 3:00 |
| pair1 | Qwen3-8B, Llama-3.1-8B | 0.060 (L40S) | 0.33 | 1.3 | 2:15 |
| pair2 | Mistral-7B, OLMo-2-7B | 0.057 (L40S) | 0.36 | 1.3 | 2:15 |
| q35 | Qwen3.5-9B | 0.093 (L40S) | 2.5, assumed | 1.7 + 0.1 to 0.3 download | 2:45 |
| q27 (optional) | Qwen3.8-27B | 0.183 (H100) | 5, assumed | 3.4 + 0.1 to 0.5 download | 4:00 |

Per model: 31,592 prompts and 1,292 texts, smoke included. Tiers: minimal is gemma with pair1 (2.9 plus download); preferred adds pair2 and q35 (5.9 plus downloads of 0.2 to 0.9). An 80 GB A100 may run Gemma up to about 1.5 times slower than the H100 (not measured); a job that meets its limit resumes. Qwen3.8-27B is not cheap and is
left out unless time allows. Output is about 5 MB per model. Reused: BG's `world.py`, `build.py`, `calib.py`, the head in `score.py`; LS's roster, loader, tokenization gate, weights route;
MIT's `generate.py`, copied with two constants changed. The tokenization gate passed on CPU for all seven models (1,360 prompts each, `md_tokcheck.json`).

## 10. What MD cannot show

- The choice is computed from the model's probabilities and stated costs. No agent acts, and a model asked to choose directly might choose differently.
- It is a synthetic house with its rules written out. Two presentations (the implication and the exact probabilities) need the rule; their success is a bound, not a remedy ready for use.
- The size of every gain depends on the mix and on the costs. Only the sign per block carries over to another mix with the same cells.
- One wording per presentation. A failure is a failure of that wording.
- A two-step version adds both a judgement about the task and a chance to reason. A win does not say which of the two did it.
- The goal line reads "The player's task reads: ...", which may act less strongly than "Your task is to: ...".
- Own-calibration fits use the exact answers of this study's cells. They serve to name calibration gains and are not a deployable step.

## 11. Predictions

<!-- PREDICTIONS BEGIN -->
1. The exact-probability presentation beats both deletions in at least 5 of the 6 models of the preferred tier.
2. The ordinary prompt uses the task in the two-part sense (even base rate and combined with the base rate) in Gemma-4-31B at most.
3. In the reversed block the ordinary prompt loses more than the deleted line (95%) in at least 4 of the 6 models.
4. In the helpful block the ordinary prompt loses less than the deleted line (95%) in Gemma-4-31B and Qwen3-8B.
5. The instruction wins in no model.
6. The implication wins in Gemma-4-31B.
7. The two-step version with the number instead of the task wins in Gemma-4-31B and in no 7B or 8B model.
8. In Gemma-4-31B the two-step version that keeps the task loses more value than the one that drops it.
9. In Llama-3.1-8B the implication line loses more value in the settled block than the deleted line does.
<!-- PREDICTIONS END -->

Predictions 3 and 4 follow the exposure table, 9 follows MIT's finding that Llama keeps following a stated frequency after the outcome is settled.
