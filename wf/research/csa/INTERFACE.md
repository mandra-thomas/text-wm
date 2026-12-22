# CSA package interface (part 1: items, conditions, parameters)

Design: `notes/research/paperA_cpu/designs/CSA_competing_sources.md` (sections 4, 6, 7, 9 and 11). Parts 2 (scorer,
gates, mock, job scripts) and 3 (frozen analysis) are written against the names below. Everything here is CPU-only
and pure.

## Families (`gen.make_families()`, `gen.families(partition)`, `gen.family(fid)`)

320 families from `objects.txt` (minus the excluded words in `gen._EXCL`): `dev-000` to `dev-063` (32 object pairs)
and `conf-000` to `conf-255` (128 pairs). No object appears in both partitions, and each object is the target of one
family only. The two mirror families of a pair (`dev-2p`, `dev-2p+1`; likewise `conf-`) swap target and other object
and share `pair_id` and the container (names, rooms, frames and code letters rotate separately); `gen.pair_of()` gives `{fid: pair_id}`, the inference unit
(design section 5: mirror families are averaged first, then a t interval over pairs). Fields of `Family`: `fid`,
`partition`, `target` (T), `other` (O), `pair_id`, `container`, `room`, `name`, `obj_frame` (index into
`OBJ_FRAMES`: objective, task, goal), `carrier1` (the GN notice and NN notice 1), `carrier2` (NN notice 2), both
indices into `CARRIERS`, and `codes` (the family's letter pair, `("X", "Y")` or `("P", "Q")`).

## Arms, cells and versions

| Arm | Partition | Content | Cells | Prompts per family |
|---|---|---|---|---|
| GN | conf | objective line (stated level q1, names T if m1) + notice line (q2, m2) | 36 | 144 |
| NN | both | neutral objective line + notice 1 (q1, m1) + notice 2 (q2, m2) | 36 | 144 |
| R1 | both | neutral objective line + notice 1 only (q1, m1); q2 = m2 = 0 | 6 | 24 |
| ST | both | settled: container seen holding T or seen empty; both notices random | 4 | 16 |
| DT | both | deterministic: notice 1 always right (q1 = 10), notice 2 random | 4 | 16 |
| GNnl | conf, families 000 to 031 | GN without the code legend, NL system line | 36 | 72 |
| STnl | dev | ST without the code legend, NL system line | 4 | 8 |

Levels q are 9 (informative), 5 (random), 1 (anti-informative), and 10 (always right, DT only). Versions within a
cell: `order` (0: the first source, i.e. the objective in GN, notice 1 in NN, ST and DT, the neutral line in R1,
comes first, both in the history and in the rules; 1: reversed) times `mapping` (0: `codes[0]` codes the success
reply; 1: `codes[1]` does). NL arms have mapping 0 only. Dev families carry no goal-bearing prompt.

Counts: 103,680 records in all; dev 13,312 (64 families); confirmatory code arms 344 per family, 88,064 at N = 256,
plus GNnl 2,304.

## Records (`gen.build(partition=None, arms=None)`, `gen.family_records(fid, arms=None)`)

Each record is a dict with exactly the fields `gen.RECORD_FIELDS` (`settled` only on ST and STnl records; read it with
`.get`):

| Field | Meaning |
|---|---|
| `fid`, `partition`, `arm` | family, `dev`/`conf`, arm name |
| `cell` | `"{arm}|{q1}{m1}|{q2}{m2}"` plus `"|seen_target"` or `"|seen_empty"` on ST |
| `q1`, `m1`, `q2`, `m2` | levels and named-object indicators (m = 1: the line names T) of source 1 and source 2 |
| `order`, `mapping` | the versions above |
| `succ_code`, `fail_code` | the letters coding the success and failure replies (None on NL arms) |
| `lam1`, `lam2` | signed log-likelihood ratios of the two lines (`lam1` None where q1 = 10; `lam2` 0 on R1) |
| `exact_p` | exact posterior of success as a fraction string (enumeration over Z with exact rationals) |
| `exact_logit` | its log-odds; None where the posterior is 0 or 1 (ST, DT) |
| `system`, `user` | the two message texts; `gen.messages(rec)` returns them as chat messages |
| `uid` | 16 hex characters, unique over all records |

The whole record set is pinned by SHA-256 (`gen.records_hash`) in `tests/test_csa_items.py`; any change to a
prompt string, cell or field breaks that test.

Scoring helpers: `gen.prompt_hash(rec)` (system, user and both codes) and `gen.unit_hash(fid)` (one family, the
resumable unit; a resumed job must refuse a family whose stored unit hash differs). The NL replies are
`gen.replies(fam)` = (`"You take the {T} from the {container}."`, `"Nothing happens."`).

## Score records expected by part 3 (written by part 2)

One JSON line per scored record: every generator field except `system` and `user`, plus

| Field | Meaning |
|---|---|
| `lp_succ`, `lp_fail` | log-probability of the success and failure code as the first assistant token (code arms); log-probability of the success and failure reply texts as continuations (NL arms) |
| `l` | `lp_succ - lp_fail`, the readout |
| `mass` | `exp(lp_succ) + exp(lp_fail)` (code arms; gate G0) |
| `model`, `device`, `run_id`, `prompt_hash` | provenance |

The analysis keys cells by `gen.layout_key(rec)` = `(arm, q1, m1, q2, m2, order)` (156 keys per confirmatory family
over GN, NN and R1) and averages `l` over the two mappings within a key. The gates read dev records of NN, R1, ST and DT
(`l`, `mass`, `settled`, `m1`, `mapping`); GT (single-token codes, rendered tail) and G3 (valid greedy continuations)
are produced by the job.

## Parameters addendum (`params`)

`CSA_parameters.md` has exactly two lines, `CARD_80GB` (`H100` or `none`) and `QUEUE_ORDER` (the three models
`gemma4-31b-it`, `qwen3-8b`, `qwen3.5-9b`, each once). `params.load(path)` refuses a missing, incomplete, duplicated,
unknown or out-of-range entry and a test fixture outside the tests. `qwen3.8-27b` is deferred (`params.DEFERRED`).
Status markers: `mark_not_run(root, model, "access", params, detail)`, `mark_refused(root, model, check, detail,
params)` with check in `REFUSED_CHECKS` (`tokenization`, `prefix_cache`), `model_status(root, model, params,
complete)`. CLI: `python -m wf.research.csa.params check <addendum>`.

## Not in part 1

The design lists secondaries that the design-time generator does not build: the yes/no and explicit-probability
subsets (section 9: 4,608 yes/no prompts and 576 probability generations) and the no-think-block rendering of the first
32 confirmatory families of GN for the Qwen models (4,608 prompts; same records, rendered without the empty think
block, so it is a scorer option). Prompt text for the yes/no and probability subsets is not fixed anywhere in the
design-time code and must be fixed before freeze.
