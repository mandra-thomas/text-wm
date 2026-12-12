# F3b results: Qwen can say where the agent is when the action is not shown, and showing the action reverses its answer (2026-12-11)

**Status. Post hoc and exploratory throughout.** F3b was designed after F3's results, to find out why F3's location question
failed. Design frozen at `research-F3b-design-frozen-2026-12-11` (ffdb38e, `notes/research/F3b_location_design.md`), with no
deviation. Jobs: GPU 7692746 (42 min), analysis 7692747. All 34,216 scores are complete. Each arm re-scored 24 of F3's
prompts exactly (largest difference 0.0). Outputs: ICE `research/F3/f3b/` (metrics: `analysis/metrics.json`); the automatic
report is copied verbatim to `F3b_report.md`. Cost: 0.71 GPU-h, under the 1.0 GPU-h cap.

**How to read the numbers.** Accuracy is the share of items whose score, averaged over the two orders, favours the place
where the agent really is. After the slash is the share of single answers (one order at a time) that are right; a lean toward
one letter lowers it. Intervals are 95% intervals over worlds or games, for one model. None is an interval over models, and
the two Qwen arms are one model in two formats.

## 1. What was asked, in plain words

F3 asked each model, after the line "take X from H", whether the agent was at H. On failures where the last observation shows
it elsewhere, the models said it was at H. Either they do not know where the agent is, or they know but the question took
the answer for granted.

F3b uses the same items (331 TextWorld and 327 ALFWorld pairs) and the neutral task line. It shows no action, offers two
places the history names (H, and R, where the agent is in the failure), and asks at which one the agent is. Three versions:
- **plain**;
- **other place named last**: one more step, in which the agent tries to examine the other place and the game refuses, so
  the last place named is not where the agent is;
- **action shown**: as plain, with "Action: take X from H" put back.

A model counts as able to say where the agent is only if it is right on twins and failures, in the plain and the
other-place-last versions (all four lower bounds at least 0.70, also for single answers). Answering with the place offered
first, with the action's place, or with the last place named each averages chance over these four cells.

## 2. Can the models say where the agent is?

Accuracy (95% interval) / share of single answers right:

| Arm | Item set | Failures | Twins | Failures, other place last | Twins, other place last | Reading |
|---|---|---|---|---|---|---|
| Qwen, chat | TextWorld | 1.00 (0.99 to 1.00) / 0.96 | 0.98 (0.96 to 1.00) / 0.95 | 0.99 (0.98 to 1.00) / 0.97 | 0.94 (0.90 to 0.97) / 0.87 | **can say where the agent is** |
| Qwen, chat | ALFWorld | 0.99 (0.98 to 1.00) / 0.96 | 0.99 (0.98 to 1.00) / 0.98 | 0.87 (0.83 to 0.91) / 0.84 | 0.92 (0.89 to 0.95) / 0.90 | **can say where the agent is** |
| Qwen, plain | TextWorld | 1.00 (1.00 to 1.00) / 0.97 | 0.96 (0.93 to 0.98) / 0.93 | 0.99 (0.98 to 1.00) / 0.98 | 0.93 (0.89 to 0.97) / 0.91 | **can say where the agent is** |
| Qwen, plain | ALFWorld | 0.99 (0.98 to 1.00) / 0.98 | 0.98 (0.97 to 1.00) / 0.97 | 0.73 (0.67 to 0.79) / 0.75 | 0.88 (0.83 to 0.92) / 0.81 | mixed |
| OLMo, chat | TextWorld | 0.55 (0.48 to 0.63) / 0.52 | 0.85 (0.80 to 0.90) / 0.67 | 0.23 (0.17 to 0.30) / 0.40 | 0.38 (0.30 to 0.45) / 0.46 | mixed |
| OLMo, chat | ALFWorld | 0.90 (0.87 to 0.93) / 0.89 | 0.97 (0.95 to 0.99) / 0.95 | 0.29 (0.24 to 0.34) / 0.31 | 0.50 (0.44 to 0.55) / 0.50 | mixed |

- **Qwen in chat format can say where the agent is in both item sets; in plain text, in TextWorld.** In ALFWorld plain text
  misses on one cell: failures with the other place named last, lower bound 0.67 against 0.70. The rule is not relaxed.
- **OLMo cannot.** In ALFWorld it is right in the plain version, but once the other place is named last it is mostly wrong on
  failures (0.29) and at chance on twins. That is the pattern of following the last place named. In TextWorld it is at
  chance on the plain failures.

What "can say" means, and does not: when asked this way, the model reports the fact that decides these failures. It does
**not** show that the model uses that fact when it predicts the action's outcome, or that it tracks state over a long history.
Two shallow uses of the last steps would also pass (design section 3). The question is also easier than F3's: a choice
between two named places.

## 3. The presupposition test

Accuracy on failures with the action shown, against plain:

| Arm | Item set | Failures, action shown | Plain minus action shown | Other place last minus action shown | Twins, action shown |
|---|---|---|---|---|---|
| Qwen, chat | TextWorld | 0.19 (0.13 to 0.25) | 0.81 (0.75 to 0.87) | 0.81 (0.75 to 0.87) | 1.00 |
| Qwen, chat | ALFWorld | 0.12 (0.09 to 0.17) | 0.86 (0.82 to 0.90) | 0.75 (0.69 to 0.80) | 1.00 |
| Qwen, plain | TextWorld | 0.36 (0.28 to 0.44) | 0.64 (0.56 to 0.72) | 0.63 (0.56 to 0.71) | 0.97 |
| Qwen, plain | ALFWorld | 0.31 (0.25 to 0.37) | 0.68 (0.62 to 0.75) | 0.42 (0.36 to 0.49) | 1.00 |
| OLMo, chat | TextWorld | 0.04 (0.01 to 0.07) | 0.52 (0.44 to 0.59) | 0.19 (0.13 to 0.25) | 0.96 |
| OLMo, chat | ALFWorld | 0.06 (0.03 to 0.09) | 0.84 (0.80 to 0.88) | 0.23 (0.19 to 0.27) | 0.98 |

**Showing the action reverses the answer on failures, in every cell** (label: "showing the action makes the answer worse").
The model then says the agent is at the action's place. On twins, where that is true, accuracy stays near 1.

The action line also makes H the last place named. The other-place-last version ends by naming H too, so the last column
separates the two causes, imperfectly, because that version also carries a refusal:
- **For Qwen, most of the drop is the action, not the naming.** Naming H last costs little (failures stay at 0.87 to 0.99),
  while the action costs 0.75 to 0.86 more in chat format.
- **For OLMo, naming H last already does much of it.**

So F3's wrong location answers in Qwen came mainly from asking after the action: the question took the answer for granted.
That was the "knows, but the question presupposed the answer" explanation.

## 4. F3's E1 and E2 with the new location readout (chat Qwen only; planned after F3 failed)

The gate passed in both chat-Qwen cells: the reading was "can say", and F3's success and location gates passed unchanged. No
other cell could be read, because F3's success gate failed there. F3's definitions and thresholds are unchanged; Holm runs
over the two cells.

| Item set | Success shift, gap units | Location shift, gap units | E1 share beyond belief | E2: success probability shift (failures) | E1, E2 labels |
|---|---|---|---|---|---|
| TextWorld | 0.57 (0.50 to 0.64) | 0.03 (0.03 to 0.04) | 0.94 (0.93 to 0.95) | 0.49 (0.37 to 0.60), 58 failures | beyond belief (rate-robust); residual remains |
| ALFWorld | 1.39 (1.21 to 1.59) | 0.05 (0.04 to 0.06) | 0.97 (0.96 to 0.97) | 0.66 (0.46 to 0.82), 23 failures | beyond belief (rate-robust); residual remains |

In plain words:
- Asked without the action, Qwen's answer about where the agent is barely moves when the task names the object: about 1 to
  2.4 nats on a gap of 33 to 50 nats between twins and failures.
- Its success prediction moves most of a gap.
- On the failures where Qwen is at least 90% sure the agent is elsewhere, and where under the neutral line it gives the action
  at most a 10% chance, the aligned line raises the predicted chance of success by about half (0.49 and 0.66).

**The pre-specified reading is still "not supported".** Two rules, both fixed before any score, stop it:
1. **The prediction already ignores the location answer with no object named.** Under the neutral line, on failures where Qwen
   says with near-certainty that the agent is elsewhere, its mean predicted success is 0.61 (TextWorld) and 0.89 (ALFWorld).
   This makes the reading "beyond the elicited state belief; cause not isolated".
2. **It does not come out the same with the action shown to the location question.** That check was required because asking
   the belief without the action favours this reading (design section 6). With the action shown, the location answer itself
   follows the action, so E2 cannot be read there, and in TextWorld E1 is no longer robust to the exchange rate (0.60). The
   reading is therefore "not supported".

E2's subsets are small (58 and 23 failures), because the neutral rule excludes most failures.

## 5. What this means

- **For F3:** its location question failed mostly because it followed the action. Chat Qwen does know, in this easy format,
  where the agent is on these failures.
- **For "failures the history settles":** for chat Qwen, on these items, the deciding fact is **settled for the game, and the
  model can report it** when asked without the action. That licenses adding "and whose deciding fact the model can report"
  for that model and these item sets, and nothing stronger. OLMo and plain-text Qwen in ALFWorld do not reach it.
- **"The model knew the action would fail, and the task line overrode it" is still not established.** Under the neutral line,
  chat Qwen already predicts success on most failures where it reports that the agent is elsewhere (61% and 89%). The link
  between the stated fact and the prediction is broken before any object is named, and the task line moves the prediction
  further. That is the prediction not using a fact the model can report, not the goal overriding a recognized failure.
  The pre-specified reading of section 4 stays "not supported"; its numbers are descriptive.
- **Not independent:** F3b reuses F3's and X2's items, prompt, examples, models and software. F2 shares X2's TextWorld engine
  and prompt.

## 6. Limits

- Post hoc, designed after F3's scores were read.
- Two models (Qwen in two formats), one engine family, one prompt; a two-place choice is easier than open recall.
- E1 now compares a yes/no prediction with a letter choice, so its exchange rate is less certain than in F3.
- The other-place-last version carries a refusal, so it is not a clean recency control.
