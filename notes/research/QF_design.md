# QF: three quick follow-ups of PA-SB and LS (design, 2026-12-15)

**Status.** Written before any score of any QF study. Parts 2, 3 and 5 (SB-FMT, SB-X, PA-SB on Gemma-4-31B) are complete
and tested. Part 4 (NANN) is in progress and must not be submitted until its planted cases and an independent review are
recorded here. Code: `wf/research/qf/`, jobs: `pace/research/QF_*`, tests: `tests/research/test_qf.py`.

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

- **A format passes.** The failure was bound to PA-SB's format for that model. The format is released to SB-X.
- **No format passes.** The failure is not repaired by either of these two changes. It does not show that no format works.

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
3. Both formats' gate results are always reported, beside PA-SB's original one.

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
descriptive: every contrast split into aligned against neutral and swapped against neutral, on the nat, probability and
decision scales, for registered and unregistered items.

**Meaning of the outcomes.** "Persists on registered failures": in that format the goal line moves the prediction although
the model has registered the deciding fact. "Vanishes": it moves only what the model has not registered. "Not
determined" and "not assessable" support neither. Any reading holds for the chosen format only, and a contrast of the
aligned with the swapped line must be read with its two parts: it can be a lift, a penalty, or both.

**Power.** PA-SB's simulation at 200 worlds (its section 12) applies; here there are 240. Registration may be too rare in
these models for the registration tests (30 registered and 30 unregistered failures are needed). That would be reported
as "not assessable".

## 4. NANN: the task line at natural ALFWorld states

*In progress; not ready for submission.* This section will be completed before the review: items, arms, gates, the
eight tests, planted cases and power.

### 4.1 Why Qwen3.8-27B is left out

Its trigger fires, but the quantity NANN divides is too small there: in natcons's published scores its
aligned-minus-swapped shift on these settled failures is about 0.05 nats and its probability shift about 0.0002. Every
share would read "not assessable".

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
items. Using the same items also allows paired comparisons with the other models, which PA-SB's seventh prediction needs.
Fresh worlds would only protect against features peculiar to the 200 worlds that all models share, and the cue gate
addresses that for surface features. If SB-X runs, the same fresh worlds exist and could be scored for Gemma later as a
separate replication. For the SB-FMT models the answer is the opposite, for the reason given in section 3.

**What to expect.** The other model of this size, Qwen3.8-27B, registered nearly every failure, so few unregistered
failures were left, and its frozen reading was "no goal effect on unregistered items to compare with". The same may happen
here. Then the frozen family gives no "persists" or "vanishes" for Gemma, and the size of the effect on registered
failures, split against the neutral line, is descriptive. This run can therefore add a second reading of registration
against distance and a description of registered failures. It may well not add a second confirmatory reading of the effect
on registered failures.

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

**Reproduction check.** Before SB-FMT scores anything, 60 seeded practice prompts in PA-SB's own format are rescored and
compared with PA-SB's stored scores. The median absolute difference must be at most 0.125 nats and the 95th percentile at
most 0.5. Otherwise the model is stopped as an engineering failure.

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
| `gemma` | 40,600 | LS: 0.091 s per prompt for this model on an H100, at 459 tokens. PA-SB's prompts are about twice as long; Qwen3.8-27B took 1.44 times as long on them as on LS's, so 0.13 s | 1.5 (H100); up to 2.9 if an A100 is half as fast, which has not been measured | 3:30 |

From the frozen checkout on the login node:

```
pace/research/QF_submit.sh fmt        # first; contrast-free
pace/research/QF_submit.sh build      # any time; CPU
pace/research/QF_submit.sh gemma
pace/research/QF_submit.sh sbx        # after fmt and build; submits nothing if no format was released
pace/research/QF_submit.sh resume STAGE
pace/research/QF_submit.sh status
```

SB-FMT has no separate smoke: all of it is contrast-free, and the token and reproduction checks run before its first
score. The Gemma job runs a two-world smoke, the practice gate and the evaluation in sequence. SB-X can run from a later
tag than SB-FMT. It then checks that its prompts hash to the same value as those the gate released.

## 9. What these studies cannot show

- A format that passes is one of two tried after a third had failed. SB-X's readings are about that format.
- PA-SB's questions ask one polarity of the outcome, so a general push towards "Yes" is not separated from a shift in
  content (FU-SBM measured this for Qwen3-8B only).
- A failed gate, an unconfirmed pass or too few registered items is a missing reading. It is not evidence of no effect.
