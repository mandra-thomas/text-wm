# ADR package interface (part 1: items, cells, exact references, parameters)

Design: `notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md` (sections 2, 4, 5 and 6). Parts 2
(scorer, gates, jobs) and 3 (frozen analysis) are written against the names below. Everything here is CPU-only and pure.

## Families (`items.families(partition)`, `items.family(fid)`)

Partitions `smoke` (2 families, the first two dev targets, shapes only), `dev` (32 families, one per dev target) and
`conf` (836 families, two per confirmatory target, 418 targets). The 450-object pool (10 categories of 45) is shuffled
once with seed `ADR-v2-pool`; dev targets are allocated proportionally within category. No dev object appears in a
confirmatory prompt. Family fields: `id` (`adr2-{partition}-{i:03d}-{k}`), `partition`, `target_index` (the cluster
for inference), `T`, `U` (other object, same partition, different initial), `codes` (two letters), `legend_flip`,
`mode_name` (kernel or anchor -> colour name). `items.fam_sha(fam)` equals the `sha256` field of the items files.

## Cells (`items.cells()`, 107; `items.gate_cells()`, 33)

A cell is a dict with `stage` (B belief, O open transition, S stated state), `arm` (goal, notice, ind, base, rand),
`line` (own, other, neutral), `r` (base rate out of 10), `mode` (p8, p4, z0, m4, m8, or the anchors dP, dM; not on B)
and `z` (S only). `items.cell_key(cell)` = `stage|arm|line|r|mode|z` with `-` for absent fields. The 33 gate cells
are goal-free (neutral line of the goal arm, the base-rate arm, the anchors) and are the only cells of the dev pilot.
`items.exact(cell)` is the exact probability of the target event (B: compartment holds T; O, S: a T came out).

## Records (`items.family_records(fam, which='full'|'gate')`, `items.build(partition=None, which='full')`)

Each cell is rendered under both code mappings (`mapping` 0: `codes[0]` codes the target event; 1: `codes[1]` does),
in the order cells() x (0, 1): 214 prompts per family (66 for `gate`). Fields (`items.RECORD_FIELDS`): `fid`,
`partition`, `target_index`, `T`, `U`, `key` (cell key), `stage`, `arm`, `line`, `r`, `mode`, `z`, `mapping`,
`prompt_key` (`key#mapping`, as in the design-time scorer core), `gate`, `target_code`, `other_code`, `legend_first`,
`exact`, `system`, `user`, `uid` (16 hex characters, unique). `items.messages(rec)` gives the chat messages.
Counts: confirmatory 178,904 prompts, dev gate pilot 2,112. Family files and records are pinned by SHA-256 in
`tests/test_adr_items.py`.

Scoring helpers: `items.prompt_hash(rec)` (system, user and both codes) and `items.unit_hash(fam, which)` (one family
and one cell list: the resumable unit; a resumed job refuses a family whose stored unit hash differs).

Estimators (used by part 3): `items.content_L(sc, key, fam)` with `sc[key][mapping] = {code: score}` gives the content
score L, the mean over mappings of target-code minus other-code score; `items.family_stats(p)` with
`p[cell_key] = sigmoid(L)` gives every family statistic of design section 4.

## Score records expected by part 3 (written by part 2)

One file per family, as in the design-time scorer core: `{"family": fid, "fam_sha": ..., "prompts": {prompt_key:
{"scores": {code: log-probability}, "mass": two-code mass}}}`, the per-code score being the logsumexp over the
single-token forms of the code at the first assistant position. Part 2 adds provenance (model, revision, device,
run id, unit hash) and the rendered tail.

## Parameters addendum (`params`)

`ADR_parameters.md` has exactly two lines, `CARD_80GB` (`H100` or `none`) and `QUEUE_ORDER` (the five screened
models `qwen3-8b`, `qwen3.5-9b`, `gemma4-31b-it`, `qwen3.8-27b`, `mistral-7b-v0.3`, each once). `gemma4-31b-it` and
`qwen3.8-27b` need an 80 GB card. `params.TOKCHECK_REQUIRED` holds the full revisions of the two pre-freeze token
checks. Status markers: `mark_not_run(root, model, "access", params, detail)`, `mark_refused(root, model,
"tokenization", detail, params)`, `model_status(root, model, params, complete)`. CLI:
`python -m wf.research.adr.params check <addendum>`.
