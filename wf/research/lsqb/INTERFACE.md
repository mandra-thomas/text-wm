# EXP1b package interface (part 1: items, prompts, controls, run condition, parameters)

Design: `notes/research/paperA_cpu/designs/EXP1b_state_posterior.md` (sections 3.2, 4.2, 14, 15). Parts 2 (scorer,
gates, mock, job scripts) and 3 (analysis) are written against the names below. Everything here is CPU-only and pure
unless stated.

## Items

`build.items(partition)`: `"evaluation"` gives the first 96 LS evaluation items (`lsq.build.items("evaluation", 96)`),
`"practice"` the 12 LS practice items. Items are the LS dicts, unchanged: `id`, `partition`, `k`, `A`, `B`, `rooms`,
`looked` (two boxes from 1, 2, 4, 5, 6), `verb`, `label_noun`, `card`, `announce`, `player`, `item_hash`, and so on.
Smoke prompt selection is not fixed here (part 2 picks smoke items and types from the sets below).

## Readouts

`build.READOUTS = ("YN0", "ST0", "STP", "YNP")`.

| Readout | System line | User text |
|---|---|---|
| YN0 | LS `SYSTEM` | `lsq.build.messages(item, pt)`: the LS bytes; for the card at level "v", EXP1's rendering |
| ST0 | `SYSTEM_STATE` | LS user text cut after the last history line, then `STATE_QUESTIONS[pol]` |
| STP | `SYSTEM_STATE` | ST0 with the posterior paragraph inserted after the history block |
| YNP | LS `SYSTEM` | YN0 with the posterior paragraph inserted after the history block (before "Action:") |

`build.messages(item, pt, readout)` returns the two chat messages. Polarity `"s"` is the positive question (YN: "will
this action succeed"; state: "is there a A in box 3"), `"f"` the negative one (YN: "will this action fail"; state: "is
box 3 empty, with no A in it"). In both readouts Yes on `"s"` means success/present and Yes on `"f"` means
failure/absent, so the LS gates read state scores re-keyed with the same pol codes.

## Conditions (prompt types)

A prompt type is `ls.build.PType(arm, level, hist, cue, pol)`.

- `build.contexts("evaluation")`: 64 contexts with pol `"-"`, in this order: neutral (4 histories); goal at -2, 0, 2,
  "v" x H0, Hn, Hf, Hs x cue A, B (32); label at -2, 0, 2 x 4 x 2 (24); card at "v" x H0, Hn x 2 (4).
- `build.contexts("practice")`: 44 contexts: neutral (4); label at -2, -1, 0, 1, 2 x 4 x 2 (40). Same order as
  `lsq.build.practice_reply_contexts()`.
- Number controls, on STP and YNP only and on both partitions: arm `"ctl"`, the control name in the level slot, cue
  `"-"`. `build.CONTROLS[name] = (hist, N, M, kind)`:
  `wrong9` (H0, 9 in 10), `wrong1` (H0, 1 in 10), `settled1` (Hs, 1 in 10), `settled9` (Hf, 9 in 10) about box 3 and A;
  `irr9` (H0, 9 in 10), `irr1` (H0, 1 in 10) about box j and object C. A control prompt is the neutral-line prompt of
  its history with the control sentence in place of the posterior sentence. Controls are manipulation checks, not
  posteriors (`build.CONTROL_LABEL`); `build.exact(pt)` is None for them.
- `build.types(partition, readout)`: every scored type of one item: contexts x (s, f), plus the 12 control types on STP
  and YNP. Per item: evaluation 128 (YN0, ST0) or 140 (STP, YNP); practice 88 or 100. Per model:
  96 x 536 + 12 x 376 = 55,968 prompts.

## Keys

- LS-style key: `pt.key` = `"arm|level|hist|cue|pol"` (level `-` for neutral), e.g. `goal|v|Hn|B|f`; controls
  `ctl|wrong9|H0|-|s`. `PType.parse` cannot read control keys: use `build.parse_ls_key`.
- Flat key: `build.key(readout, pt)` = `"READOUT:arm|level|hist|cue|pol"`, e.g. `STP:label|2|H0|A|s`;
  `build.parse_key(k) -> (readout, PType)`.
- Gate input for one readout: `{"item": id, "scores": {pt.key: {"lp_yes", "lp_no"}}}` with only that readout's
  non-control keys, so `lsq.gate.yn_gates` reads it under the LS key scheme.
- `build.prompt_hash(item, readout, pts)` and `build.unit_hash(item, partition)` (all four readouts) for resumable
  scoring that refuses changed prompts.

## Posterior and control sentences

- `POSTERIOR_TEMPLATE = "Given the rules and the history above, the chance that box {box} holds a {obj} is {n} in {m}."`
- `build.posterior_fraction(level, cue_names_a, hist) -> (N, M)` and `posterior_text(...) -> "N in M"`: the exact
  `world.posterior` in lowest terms; 0 and 1 are written "0 in 20" and "20 in 20". Neutral line: level None.
- `build.posterior_sentence(item, pt)`: box 3, the item's A, the context's posterior (the B-cue prompt still names A,
  with the B-cue posterior).
- `build.control_text(item, name)`; `build.irrelevant_box(item)` = the lowest box of 1, 2, 4, 5, 6 not in
  `item["looked"]`; `build.irrelevant_object(item)` = the first object of `ls.build.POOLS[partition]` that is neither A
  nor B and occurs as no word in either system line or the ST0 and YN0 neutral H0 user texts (both polarities).
- `build.sentence_for(item, pt)` gives the inserted sentence for any STP/YNP type.

## Run condition (rule W) and its record

`trigger.decide_model(metrics, model)` and `trigger.run_condition(metrics, exp1_sha256)` are pure functions of EXP1's
metrics.json (`{"status": {m: ...}, "models": {m: ...}}`). Decisions: `trigger.RUN` = "run", `trigger.RUN_ABSENT` =
"run (EXP1 yes/no status absent)", `trigger.NOT_RUN` = "not run (run condition not met)". A model is run if
`models[m].estimands.Q1.reading.yn_status` or `...Q2...` equals "shifts"; Q3 never triggers. A model whose EXP1 status
is "not run (budget|access|hardware)", "not assessable (refused: <check>)", or absent, is `RUN_ABSENT`. Malformed input
raises ValueError.

Record (`trigger.write_record(exp1_metrics, out)`, CLI
`python -m wf.research.lsqb.trigger --exp1-metrics <file> --out <record>`), JSON:

```
{"design": "EXP1b", "rule": "W", "record_version": 1, "exp1_metrics_sha256": <hex>, "exp1_metrics_file": <name>,
 "models": {m: {"decision", "trigger_families": [...], "exp1_status",
                "exp1_categories": {"announced_random", "settled_success"},
                "exp1_yn_status": {"announced_random", "settled_success"}}}}
```

Consumers: `trigger.load_record(path, exp1_metrics=None)` (refuses missing, invalid, or hash-mismatched records),
`trigger.is_run(record, m)`, `trigger.require_run(record_path, m, exp1_metrics)` (SystemExit for "not run"). The
committed-in-git check (`git ls-files --error-unmatch`) belongs to the job scripts (part 2).

## Parameters and status

`params.load(path)` parses `EXP1b_parameters.md` (`CARD_80GB` H100|none, `BUDGET_GPUH` > 0, `QUEUE_ORDER` = the three
models of `params.MODELS = ("qwen3-8b", "qwen3.5-9b", "gemma4-31b-it")`). `Params.not_run_hardware()` gives
gemma4-31b-it when CARD_80GB is none. Status markers in `<root>/status/<model>.json` via `params.mark_not_run`
(budget, access) and `params.mark_refused` (checks `params.REFUSED_CHECKS`); `params.model_status(root, m, params,
complete, run_condition)` resolves the reported status, "not run (run condition not met)" first.
