# FACT interface

This file fixes what the scorer (part 2) and the analysis (part 3) exchange. The design note
`notes/research/paperA_cpu/designs/FACT_factorized_mitigation.md` fixes the science; where the two disagree the design
wins and the difference is a defect of this file. Section 9 records how the questions that part 1 left open were decided (design v8.2). Code: `house.py` (prompts, keys),
`items.py` (items, stages, hashes), `params.py` (models, addendum, status).

## 1. Units and stages

One unit is one item. Its kind fixes its prompts: `practice` (188 prompts, no goal line), `eval` (516 prompts) or
`belief-neutral` (the 8 neutral BELIEF prompts of a dev item, for the gate pre-pass).
`house.keys(kind)` returns the keys in unit order; `house.unit_prompts(item, kind)` returns `[(key text, messages)]`.
SCRATCH is not part of these units (section 5).

`items.stage_units(stage, n_items)` returns `[(kind, item)]` in scoring order:

| Stage | Units | SCRATCH items |
|---|---|---|
| `smoke` | 12 practice | the first 2 practice items (`scratch_keys("practice")`), format only |
| `dev` | 12 practice; pre-pass `items.gate_units()`; gates; 32 dev items | 12 practice (`scratch_keys("practice")`), before the gates; then the first 12 dev items |
| `conf` | 12 practice (bridge G-B2); 96 LS items (bridge G-B-LS96); the first `N_ITEMS` - 96 extension items | `scratch_items("conf")`, 48 of the 96 LS items |

Order of the dev job: practice units, practice SCRATCH, pre-pass, gate script, then (only if every model gate of
section 7 passed) the 32 dev items, SCRATCH on 12 of them (only if G-SC passed), and the dev report. The pre-pass scores
`keys("belief-neutral")` of the 32 dev items and writes them to `scores_gate.jsonl` (the record of section 4, kind
`belief-neutral`). The dev unit of an item takes these 8 values over unchanged instead of scoring the prompts again, so
`scores.jsonl` holds exactly the values that the gate read.

Order of the conf job: practice units, G-B2, the 96 LS items, G-B-LS96, SCRATCH, the extension items. A run is one job
chain on one GPU type: Qwen3-8B on L40S, Gemma-4-31B on H100 80 GB, in every stage. A device, code, item-file or
parameter mismatch refuses the start; it is not a gate failure.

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
  position (LS's `forward_last`: one unpadded sequence, full pass, no prefix cache; 6 decimals; the numbers above only show the format). `mass` is exp(`lp_yes`) +
  exp(`lp_no`). `n_tok` is the prompt length. LS's `top` and `lp_top` may be added; readers ignore unknown fields.
- `scores` holds exactly the keys of `house.keys(kind)`, also for an evaluation unit of a model whose G-S1b, G-AI or
  G-SC failed: units are always scored whole, and the analysis leaves out what a component gate removes. A missing, extra or non-finite entry makes the unit incomplete;
  readers refuse, and never impute.
- `unit_hash` is `house.unit_hash(item, kind)`: SHA-256 over key text, then the JSON (sorted keys) of the messages, for
  every prompt in unit order. A resumed run and every reader refuse a record whose hash differs from the current code's.
- An item appears at most once per file. Records are written whole and atomically.
- Rendering, thinking off, the token gate and the model classes are LS's (`ls.encode`, `params.SPECS`).

Beside it: `run_meta.json` (code commit, model, revision, item-file SHA-256 values, parameter SHA-256, environment, GPU,
stage, `n_items`) and `DONE.json`, written only when every unit of the stage is present with its current hash, with the
SHA-256 of every score file of the stage (`{"sha256": {file name: digest}}`: `scores.jsonl`, `scores_gate.jsonl` in `dev`,
`scratch.jsonl` if SCRATCH was run). The analysis refuses a stage without `DONE.json`.

## 5. SCRATCH

Keys: `scratch_keys("practice")` (8: neutral line, four histories) and `scratch_keys("eval")` (30). The prompt is the
single-call prompt of the same cell with its last line, "Answer:", replaced by `house.SCRATCH_INSTRUCTION`
(`house.messages` builds it). For each key separately:

1. Render as every other prompt (thinking off) and generate greedily, one unpadded sequence, at most `n_gen_max` =
   `params.SCRATCH_N` = 256 new tokens; the stop tokens are those of `wf.research.lsq.encode.stop_ids`.
2. `house.scratch_cut(generated, stop, n_gen_max)` drops the first stop token and everything after it. The rest is not
   edited, also if it already states an answer.
3. `house.scratch_close_ids(encode)` gives the token ids of the forced close ("\n\nAnswer:") and of " Yes" and " No".
   Append the close to prompt ids plus kept ids, and read `lp_yes` and `lp_no` with one full `forward_last` pass.

Records go to `<root>/<stage>/<model>/scratch.jsonl`, one per item:

    {"item", "item_hash", "stage", "kind", "unit_hash", "model", "run_id", "n_gen_max": 256,
     "scores": {"<key text>": {"lp_yes", "lp_no", "mass", "n_tok", "n_gen", "finished", "text"}}}

`n_tok` is the prompt length before generation, `n_gen` the number of kept tokens, `finished` whether a stop token came
within the budget, `text` the decoded kept tokens. `unit_hash` is
`house.scratch_unit_hash(item, kind, params.SCRATCH_N)`; it covers the budget, the close, the answers, the keys and the
prompts. `run_meta.json` also holds `scratch_realised`, over the goal decisions of the stage's SCRATCH items:
`share_finished`; `mean_positions`, the positions actually processed (`shared_positions` of the two prompts, plus `n_gen`
and the close of each); and `mean_positions_FACT` on the same decisions. If the second is below the third, every C reading
carries "(equal allowance; positions used below FACT's)". This is a label and changes no test.

`scratch.jsonl` is absent from a stage if G-SC failed or no allowed budget qualifies in that model. Readers then treat
the C tests as "not tested"; the SCRATCH fields of the dev report are null.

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

## 7. Gates

No gate reads a `goal` key, except G-B-LS96, which compares each LS item's scores with LS's stored scores of the same
prompts (`ls_key`) and prints differences only, no contrast. `params.GATES` lists the names.

| Gate | Keys | If it fails |
|---|---|---|
| `G-B` | ORD (label) and NEUTRAL, object A, of the 12 practice items: 88 prompts each | model gate |
| `G-S1a` | BELIEF neutral (12 practice items and the pre-pass of the 32 dev items); BELIEF label in Hf and Hs (practice) | model gate |
| `G-S2` | FACT, object A, both states (practice) | model gate |
| `G-S1b` | BELIEF label, all levels, in H0 and Hn (practice) | the slope readings only |
| `G-AI` | NEUTRAL, object B, in H0 and Hn; FACT, object B, both states (practice) | AI-M and AI-S only |
| `G-SC` | SCRATCH practice keys | the C tests only; SCRATCH is not run on dev or confirmatory items |
| `G-B2` | all 188 keys of the 12 practice items, conf job against dev job | model not assessable |
| `G-B-LS96` | the 88 ORD and NEUTRAL object-A keys with stored scores of each of the 96 LS items | model not assessable |

A failed model gate ends the model: the dev items are not scored and no confirmatory job runs. The bridge rule of G-B,
G-B2 and G-B-LS96 is that `lp_yes` and `lp_no` each differ by at most `params.BRIDGE_TOL` = 0.02 nats on every prompt.
Thresholds of the other gates are in the design, sections 7 and 4.6.

The dev gates are written to `<root>/dev/<model>/gate.json`: under each of `G-B`, `G-S1a`, `G-S1b`, `G-S2`, `G-AI` and
`G-SC` an object with a boolean `ok` and the quantities it was decided on. `G-B2` and `G-B-LS96` go to
`<root>/conf/<model>/gate.json` in the same form. If one of them fails, the scorer also calls
`params.mark_refused(root, model, <gate name>, detail, params)`, stops, and writes no `DONE.json`; `params.model_status`
then returns `not assessable (refused: G-B2)` or `not assessable (refused: G-B-LS96)`, which is all the analysis needs.
`dev_report.json` (unsealed) and `dev_effects.json` (sealed) go to the dev folder; their fields are those of the
design's section 11.

## 8. Parameters, status and pins

`params.load(path)` reads `FACT_parameters.md`: `CARD_80GB` (`H100` or `none`), `QUEUE_ORDER` (both model tags, each
once) and `N_ITEMS` (`pending` or an allowed count). `common_n({model: F4_items})` is the larger of the two; `None` marks a model that has no
`F4_items`. Text that
contains `FIXTURE` is refused unless `WF_FACT_TEST=1`. `params.model_status` gives one of `not run (hardware)`,
`not assessable (refused: <check>)` with a check of `params.REFUSED_CHECKS`, `complete`, `not run (access)`,
`incomplete`.

Hashes of concatenated item hashes (listed by the design, checked at every build):

    dev32   ae83590e311152b63696829c3ce2836f89e66f3192bf0cc3759d159f69f3f8f6
    ext80   ecf44e97322918ddab6a6a9cd0a59b343495026ebccd05489945236b6de26758
    ext128  f5a85ca9d088da4884ca3f68a4a5461bd28dccc77453bca9b36b42d3e1efbf04
    ext224  5cb6ea1239990b14b23e2cfbe18ad58a65aee971e19fd5cc79e46589982617c0

`items.FILE_SHA256` pins the three item files and `items.PROMPT_SHA256` pins every rendered prompt (SHA-256 of the
concatenated unit hashes, without SCRATCH). These two sets are pins of this implementation, not of the design.

## 9. Questions left open by part 1, and how design v8.2 decided them

1. SCRATCH text: fixed in `house.py` (section 5 above), before its tokens were counted.
2. SCRATCH budget: 256 for both models. Counted with both tokenizers; the rule gives 256 in each. A model without a
   qualifying budget would not run SCRATCH (`scratch_n_rule` returns `None`).
3. Practice prompts: 188 is right. The 208 was a cost figure, 200 (never itemised) plus G-AI's 8.
4. G-B: practice prompts in the dev job; the 96 LS items are bridged in the confirmatory job as `G-B-LS96`.
5. `fact-dev-008`: item and hash kept. The dev rule covers the pairs that FACT scores; LS items 096 to 127 are never
   scored by FACT.
6. SCRATCH's 48 confirmatory items: ascending `item_hash` among the 96 LS items, confirmed.
7. State line of TWO-CALL-H and H-noG: directly after the last history line, confirmed.
8. G-SC's practice cells: the neutral line in all four histories, confirmed.
9. Smoke: the 12 practice units, and SCRATCH on the first 2 practice items.
10. Card of Gemma-4-31B: H100 80 GB only, the GPU type of LS's stored scores.
11. Gemma's tokenizer: positions counted, answers after the forced close are single tokens. The token gate still runs in
    the cluster preflight.

Also added by v8.2: the gate pre-pass (section 1), the split into model and component gates (section 7),
`params.BOOT_SEED` for the resamples of the frozen analysis (`numpy.random.default_rng(BOOT_SEED)`, the same for each
model, also in the sealed dev effects), and `params.common_n` with `None` for a model without dev effects.
