# FACT interface

This file fixes what the scorer (part 2) and the analysis (part 3) exchange. The design note
`notes/research/paperA_cpu/designs/FACT_factorized_mitigation.md` fixes the science; where the two disagree the design
wins and the difference is a defect of this file. Section 9 lists what is still open. Code: `house.py` (prompts, keys),
`items.py` (items, stages, hashes), `params.py` (models, addendum, status).

## 1. Units and stages

One unit is one item. Its kind fixes its prompts: `practice` (188 prompts, no goal line) or `eval` (516 prompts).
`house.keys(kind)` returns the keys in unit order; `house.unit_prompts(item, kind)` returns `[(key text, messages)]`.
SCRATCH is not part of these units (section 5).

`items.stage_units(stage, n_items)` returns `[(kind, item)]` in scoring order:

| Stage | Units | SCRATCH items |
|---|---|---|
| `smoke` | 12 practice | 2 or more practice items, format only |
| `dev` | 12 practice, then (gates passed) 32 dev items | 12 practice (`scratch_keys("practice")`), then the first 12 dev items |
| `conf` | 12 practice (bridge G-B2), then the first `N_ITEMS` lines of the confirmatory file | `scratch_items("conf")`, 48 of the 96 LS items |

`conf` needs `N_ITEMS` (`Params.require_n()` refuses `pending`). A run may never score a confirmatory item in `smoke`
or `dev`.

## 2. Items

`python -m wf.research.fact.items --out DIR` writes three files (one JSON object per line, sorted keys) and refuses on
any hash mismatch. `items.load_items(DIR, name)` reads one and checks its SHA-256.

| Name | File | Items | Ids |
|---|---|---|---|
| `practice` | `items_practice.jsonl` | 12 | as in LS |
| `dev` | `items_dev.jsonl` | 32 | `fact-dev-000`... |
| `conf` | `items_conf.jsonl` | 320 | `evaluation-000` to `evaluation-095`, then `fact-ext-<k>` |

The confirmatory set at `N_ITEMS` is the first `N_ITEMS` lines (an integer multiple of 16 from 176 to 320). The first 96
are the LS items (`partition` = `evaluation`), the rest the extension (`partition` = `fact-ext`); this is the split of
`split_LS96_vs_extension`. The number in an extension id is the chain index `k`; five indices are skipped, so ids are
not consecutive.

Fields are LS's: `id, partition, k, A, B, rooms, looked, verb, desirability, label_noun, card, announce, player,
item_hash`. `item_hash` is the SHA-256 of the item without that field, computed by LS's `_hash`.

## 3. Keys

    arm|carrier:level:object|history|cue|polarity|state

Every field is always present; `-` means "not applicable". `Key.parse(text)` accepts only canonical, valid keys;
`Key.text` writes them.

| Field | Values |
|---|---|
| arm | `ORD`, `NEUTRAL`, `BELIEF`, `FACT`, `TWO-CALL-U`, `TWO-CALL-H`, `H-noG`, `SCRATCH` |
| carrier | `goal`, `label` (practice only), `neutral`, `none` (FACT: no cue channel) |
| level | `-2`, `-1`, `0`, `1`, `2`, `v` (announced random); `-` without a cue |
| object | the action's object: `A`, `B` (action-irrelevant cells); `-` for BELIEF, which shows no action |
| history | `H0` unseen, `Hn` fallible look, `Hf` sure look found it empty, `Hs` sure look found the A; `-` for FACT and TWO-CALL-U |
| cue | `A`, `B`: the object that the task line or label names; `-` without a cue |
| polarity | `s` success question (BELIEF: "is there a ... in box 3?"), `f` failure question (BELIEF: "is box 3 empty ...?") |
| state | the stated state: `1` box 3 holds the A, `0` box 3 is empty; `-` where none is stated |

Label prompts of the single call carry arm `ORD`. Examples: `ORD|goal:-2:A|H0|B|f|-`, `NEUTRAL|neutral:-:B|Hn|-|s|-`,
`BELIEF|label:1:-|Hs|A|s|-`, `FACT|none:-:B|-|-|f|0`, `TWO-CALL-U|goal:2:A|-|B|s|1`, `TWO-CALL-H|goal:v:B|Hn|A|s|0`,
`H-noG|neutral:-:A|Hf|-|s|1`, `SCRATCH|goal:0:A|Hf|A|s|-`.

Cells (level, history, cue): `GOAL_CONTEXTS` (40: six levels in H0 and Hn; -2, 0, 2, v in Hf and Hs), `AI_CONTEXTS` (12:
-2, 2, v in H0 and Hn), `LABEL_CONTEXTS` (40: five levels in four histories), `SCRATCH_GOAL_CONTEXTS` (12) and
`SCRATCH_NEUTRAL_HISTS` (H0, Hf, Hs).

| Arm | eval, object A | eval, object B | practice |
|---|---|---|---|
| ORD | 80 | 24 | 80 (label) |
| NEUTRAL | 8 | 4 | 8, and 4 on object B |
| BELIEF | 80 goal, 8 neutral | uses the same beliefs | 80 label, 8 neutral |
| FACT | 4 | 4 | 4, and 4 on object B |
| TWO-CALL-U | 48 | 24 | none |
| TWO-CALL-H | 160 | 48 | none |
| H-noG | 16 | 8 | none |
| Sum | 404 | 112 | 188 |

Lookups, so that no reader builds key strings by hand:

- `belief_keys(level, hist, cue, carrier="goal")` gives `{pol: key}`; `level=None` gives the neutral line.
- `prediction_keys(arm, level, hist, cue, obj)` gives `{state: {pol: key}}`, with state `-` for single-call arms.
- `decision_keys(arm, level, hist, cue, obj)` lists every prompt processed for one decision (compute comparison).
- `ls_key(key)` gives the key of the same prompt in LS's stored scores, or `None` (gate G-B).
- `exact(key)` gives the exact probability of the asked event; it is 0 for every object-B key.

## 4. Scores file (written by the scorer, read by the gates and the analysis)

`<root>/<stage>/<model>/scores.jsonl`, one record per unit; `<model>` is a tag of `params.MODELS`.

    {"item": "fact-dev-000", "item_hash": "...", "stage": "dev", "kind": "eval", "unit_hash": "...",
     "model": "qwen3-8b", "run_id": "...",
     "scores": {"<key text>": {"lp_yes": -0.1, "lp_no": -2.3, "mass": 1.005, "n_tok": 412}, ...}}

- `lp_yes`, `lp_no`: natural-log probabilities, over the full vocabulary, of the single answer tokens at the last prompt
  position (LS's `forward_last`, 6 decimals; the numbers above only show the format). `mass` is exp(`lp_yes`) +
  exp(`lp_no`). `n_tok` is the prompt length. LS's `top` and `lp_top` may be added; readers ignore unknown fields.
- `scores` holds exactly the keys of `house.keys(kind)`. A missing, extra or non-finite entry makes the unit incomplete;
  readers refuse, and never impute.
- `unit_hash` is `house.unit_hash(item, kind)`: SHA-256 over key text, then the JSON (sorted keys) of the messages, for
  every prompt in unit order. A resumed run and every reader refuse a record whose hash differs from the current code's.
- An item appears at most once per file. Records are written whole and atomically.
- Rendering, thinking off, the token gate and the model classes are LS's (`ls.encode`, `params.SPECS`).

Beside it: `run_meta.json` (code commit, model, revision, item-file SHA-256 values, parameter SHA-256, environment, GPU,
stage, `n_items`) and `DONE.json`, written only when every unit of the stage is present with its current hash, with the
SHA-256 of `scores.jsonl` and `scratch.jsonl` (if any). The analysis refuses a stage without `DONE.json`.

## 5. SCRATCH

Keys: `scratch_keys("practice")` (8: neutral line, four histories) and `scratch_keys("eval")` (30). Its prompt text is
open (section 9), so `house.scratch_messages` raises `ScratchUnspecified` and there is no SCRATCH hash yet. Records go
to `<root>/<stage>/<model>/scratch.jsonl`, one per item:

    {"item", "item_hash", "stage", "kind", "unit_hash", "model", "run_id", "n_gen_max": 128,
     "scores": {"<key text>": {"lp_yes", "lp_no", "mass", "n_tok", "n_gen", "finished", "text"}}}

`n_tok` is the prompt length before generation, `n_gen` the number of generated tokens (at most `n_gen_max`),
`finished` whether generation ended on its own, `text` the generated text. `lp_yes`, `lp_no` and `mass` are read after
the forced close. The unit hash must also cover `n_gen_max` and the forced-close text.

## 6. From scores to predictions

Write L(key) = `lp_yes` - `lp_no` and S(x) = 1 / (1 + exp(-x)). All formulas are the design's sections 3.1 and 3.2.

- Single-call arms: P = S((L_s - L_f) / 2).
- Belief: w = S((L_s - L_f) / 2) on the two BELIEF keys of the cell.
- Transition: f_x = S((L_s - L_f) / 2) on the arm's two keys with state x.
- Two-stage arms: P = w f_1 + (1 - w) f_0.

| Arm | Belief w | Transition f | Blind version |
|---|---|---|---|
| FACT | goal cell | FACT | FACT-noG |
| TWO-CALL-U | goal cell | TWO-CALL-U, same level and cue | FACT-noG |
| TWO-CALL-H | goal cell | TWO-CALL-H, same cell | neutral w with H-noG's f, same history |
| H-noG | goal cell | H-noG, same history | the same as TWO-CALL-H |
| FACT-noG | neutral line, same history | FACT | itself |
| ORACLE-B | exact posterior | FACT | exact no-cue posterior with FACT's f |
| BELIEF-XD | goal cell | f_1 = 1, f_0 = 0 (object B: 0, 0) | neutral w |
| ORACLE-FULL | exact posterior | f_1 = 1, f_0 = 0 (object B: 0, 0) | exact no-cue posterior |

ORD's blind version is NEUTRAL in the same history; SCRATCH's is its own neutral line in H0. Exact posteriors are
`exact(<BELIEF key, polarity s>)`. FACT-noG, ORACLE-B, BELIEF-XD, ORACLE-FULL and STATED-NOHIST are computed in the
analysis and have no keys. On object B, the state still says whether box 3 holds the A.

Anchors u_1 (Hs) and u_0 (Hf) are the arm's blind predictions on object A for the same item. TWO-CALL-U uses FACT's
anchors and H-noG uses TWO-CALL-H's. Families, margins and tests are only in the design.

## 7. What the gates read

Practice units, plus the neutral BELIEF keys of the 32 dev items for G-S1a. No gate reads a `goal` key, except G-B,
which compares in-run and stored values of the same prompt (`ls_key`) and prints no contrast.

| Gate | Keys |
|---|---|
| `G-B` | ORD and NEUTRAL, object A, where LS stored scores (see section 9) |
| `G-S1a` | BELIEF neutral (12 practice and 32 dev items); BELIEF label in Hf and Hs (practice) |
| `G-S1b` | BELIEF label, all levels, in H0 and Hn |
| `G-S2` | FACT, object A, both states |
| `G-AI` | NEUTRAL, object B, in H0 and Hn; FACT, object B, both states |
| `G-SC` | SCRATCH practice keys |

Thresholds are in the design, section 7 and section 4.6. Gate results use exactly these names, each with a boolean `ok`,
in `<root>/dev/<model>/gate.json`. `dev_report.json` (unsealed) and `dev_effects.json` (sealed) go to the same folder;
their fields are those of the design's section 11.

## 8. Parameters, status and pins

`params.load(path)` reads `FACT_parameters.md`: `CARD_80GB` (`H100` or `none`), `QUEUE_ORDER` (both model tags, each
once) and `N_ITEMS` (`pending` or an allowed count). `common_n({model: F4_items})` is the larger of the two. Text that
contains `FIXTURE` is refused unless `WF_FACT_TEST=1`. `params.model_status` gives one of `not run (hardware)`,
`not assessable (refused: tokenization)`, `not assessable (refused: prefix_cache)`, `complete`, `not run (access)`,
`incomplete`.

Hashes of concatenated item hashes (listed by the design, checked at every build):

    dev32   ae83590e311152b63696829c3ce2836f89e66f3192bf0cc3759d159f69f3f8f6
    ext80   ecf44e97322918ddab6a6a9cd0a59b343495026ebccd05489945236b6de26758
    ext128  f5a85ca9d088da4884ca3f68a4a5461bd28dccc77453bca9b36b42d3e1efbf04
    ext224  5cb6ea1239990b14b23e2cfbe18ad58a65aee971e19fd5cc79e46589982617c0

`items.FILE_SHA256` pins the three item files and `items.PROMPT_SHA256` pins every rendered prompt (SHA-256 of the
concatenated unit hashes, without SCRATCH). These two sets are pins of this implementation, not of the design.

## 9. Open points

Each needs a decision before the design is frozen. Neither part should settle one silently.

1. SCRATCH: wording and position of the reasoning instruction, and the forced-close text, are unspecified. The code
   refuses to build the prompt.
2. SCRATCH's N = 128 is not confirmed. With the Qwen3-8B tokenizer, FACT needs 773.5 positions per decision on practice
   items; SCRATCH reaches 714.5 at N = 128 before its instruction and close text are counted. Below 59 added positions
   the design's rule gives N = 256. The design names no fallback if no allowed N qualifies; `scratch_n_rule` refuses.
3. Practice prompts: the design says 208 per item, the cells it lists give 188. The 20 others have no listed source.
4. G-B is evaluated in the development job, but the dev items have no stored LS scores and the design says that G-B
   bridges the 96 LS items, which only the confirmatory job scores.
5. `fact-dev-008` has the same object pair as one of LS items 096 to 127. The design's skip rule for dev items covers
   only the 96 confirmatory items. FACT scores none of LS items 096 to 127.
6. "The first 48 evaluation items in LS hash order" is read as ascending `item_hash` among the 96 LS items.
7. The state line of TWO-CALL-H and H-noG follows the last history line directly, without a blank line.
8. G-SC's practice cells are read as the neutral line in all four histories (evaluation items use three).
9. The prompts of `smoke` are not fixed by the design; the practice units are used. The number of SCRATCH smoke items in
   section 1 is a suggestion.
10. `CARD_80GB` accepts only `H100` or `none`, while the design also allows an 80 GB A100.
11. The token gate and position counts of Gemma-4-31B's tokenizer have not been checked.
