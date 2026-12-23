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
32 confirmatory families of GN for the Qwen models (4,608 prompts). All three were dropped before the freeze (design
note section 9): the yes/no and probability wording was never specified, and the no-think-block rendering is not run.

# Part 2: scorer, gates, mock, job scripts

Files: `score.py` (scorer and `TorchBackend`), `gate.py` (gates from dev records only), `mock.py` (synthetic backend
keyed by `gen.prompt_hash`), `pace/CSA_gpu.sbatch` (one model per job), `pace/CSA_submit.sh` (launch). Tests:
`tests/test_csa_score.py` (mock end to end, resume, refusals, gates by value and equal to the reference `gates()`),
`tests/test_csa_backend.py` (`TorchBackend` on CPU with a tiny random Qwen3 and the cached Qwen3 tokenizer),
`tests/test_csa_jobs.py` (job scripts, simulated sbatch).

## Run folder (`RUN/scores/<model>/`)

| Path | Written by | Content |
|---|---|---|
| `smoke/run_meta.json`, `smoke/tokenization.json` | smoke | the smoke's own run id and meta; GT record (refusing) |
| `smoke/fam/<fid>.json`, `smoke/smoke.json` | smoke | `dev-000`, `dev-001` with G3; timing, counts, projected scoring GPU-hours (last) |
| `run_meta.json` | main | run id drawn once, kept across resumes; revision, commit, params SHA-256, GPU, stack |
| `dev/tokenization.json` | main | GT again; code token ids must equal the smoke's |
| `dev/fam/<fid>.json` | main | one atomic file per family: unit hash, run id, device, G3 spec, score and G3 records |
| `dev/scores.jsonl`, `dev/g3.jsonl`, `dev/DONE.json` | main | the 64 dev families in family order; DONE.json last, with file SHA-256s and unit hashes |
| `gates.json` | main | `gate.compute` on the dev files, atomic, before any confirmatory prompt; carries the dev file SHA-256s |
| `conf/fam/<fid>.json`, `conf/scores.jsonl`, `conf/DONE.json` | main | the 256 confirmatory families (code arms and GNnl), DONE.json last with the gates file's SHA-256 |
| `../status/<model>.json` | scorer, params CLI | "not run (access)" or "not assessable (refused: tokenization)"; a refused marker is never overwritten |

Score records: INTERFACE part 1, "Score records expected by part 3". G3 records: `fid`, `partition`, `arm`, `cell`,
`uid`, `order`, `mapping`, `succ_code`, `fail_code`, `first_id`, `first_text`, `text`, `n_new`, `valid`, `which`,
`prompt_hash`, `model`, `run_id`, `device` (NN, ST, DT at order 0 and mapping 0: 44 per dev family, 2,816).

## gates.json

`GT`, `GT_detail`, `G0`, `G0_mass_median`, `G1`, `G1_detail` (keys "0", "1": code mapping), `G2`, `G2_detail`, `G3`,
`G3_detail`, `GC`, `GC_detail`, `GC_Rplus_by_family`, `margin_nats`, `margin_weight`, `n_dev_families`, `readout_ok`,
plus `params_sha256`, `model`, `run_id`, `device`, `dev_scores_sha256`, `dev_g3_sha256`. The values equal the
design-time `gates()` on the same rows with GT and G3 given; `readout_ok` needs GT and G3 explicitly true (the
reference passed a missing verdict). `NN_reference` (descriptive) is not in the gates file; `analysis.nn_reference` computes it from the dev NN records.
Confirmatory prompts are scored whatever the gates say.

## Exit codes and jobs

Scorer: 0 stage done; 3 clean stop between families (SIGUSR1 five minutes before the limit, or SIGTERM), resumable;
any other non-zero is an error. `pace/CSA_submit.sh smoke|main [model...]` submits one job per model with no
dependency between models, on `--exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0` always (`EXCLUDE_NODES` adds nodes, never replaces these two); it skips (or, for a
named model, refuses) a model that is not run (hardware), has a status marker or has a CSA job still queued. Main
limit 1.5 x (smoke projection + 0.35 h), rounded up to 15 min, at least 60 min. Tags: smoke at a
`research-CSA-competing-sources-(smoke|params|deviation)-*` tag; main at a `(params|deviation)` tag with a
`design-frozen` and a `params` tag among the ancestors. The addendum is `notes/research/paperA_cpu/designs/CSA_parameters.md`.

# Part 3: analysis inputs and descriptive outputs

`analysis.analyze_model(rows, gate, dev_rows, expected_fids=None, sensitivities=True, expected_dev_fids=None)`:
`rows` are one model's confirmatory score records (`conf/scores.jsonl`: GN, NN, R1 and GNnl), `gate` the gates file,
`dev_rows` the same model's dev score records (`dev/scores.jsonl`). `report_models` takes `{model: (rows, gate,
dev_rows)}` or a status string. Besides the readings, every result carries two descriptive outputs (design note
section 9, decisions of 22 Dec):

- `NN_reference`: on the dev NN records (every dev family complete, every mirror pair whole), the summaries over
  mirror pairs of `Iagree_NN`, `Iconf_NN`, `C6_NN`, `C7_NN`, `Rplus_nn1`, `Rplus_nn2`: the lines of the design-time
  `gates()`' `NN_reference`, unchanged (`analysis.nn_reference`). Not an entry condition.
- `NL_cell_means`: `{"GNnl": ..., "STnl": ...}`, keyed by the record's `cell`: the mean over families of each family's
  mean of `l` over the two orders, the two per-order means, and the numbers of families and records
  (`analysis.nl_cell_means`). GNnl on the confirmatory families numbered below 32 among the expected ones, STnl on the
  dev families; every family must carry every cell at both orders exactly once. No contrast and no inference.

# Review round 1 fixes (23 Dec, before any score)

## The analysis runner (`wf.research.csa.run_analysis`)

`python -m wf.research.csa.run_analysis --root RUN/scores --params CSA_parameters.md --out RUN/CSA_analysis
[--models ...]` is the only entry point of the frozen analysis. Models: all CSA models unless named. A model with a
status marker or "not run (hardware)" is reported as its status string; any other status but "complete" refuses the
whole analysis. For a complete model, before any analysis: `dev/DONE.json` and `conf/DONE.json` verify
(`score.check_done`); `gates.json` names the dev scores and G3 SHA-256s of `dev/DONE.json`; `conf/DONE.json` names the
SHA-256 of `gates.json`; `run_meta.json`, `gates.json`, both DONE files and every dev, G3 and confirmatory record carry
one model, one run id and one device; the gates and DONE files carry the SHA-256 of the addendum given. Output:
`metrics.json` (results per model, provenance per model, addendum SHA-256, analysis commit, module SHA-256s, BLAS
thread settings, pinned to 1), `report.md`, `SHA256SUMS` (last). Refused: an existing `metrics.json` in the output
folder, a dirty checkout, any mismatch (exit 2, nothing written). numpy types are converted to plain JSON types
(`run_analysis.to_jsonable`); NaN stays NaN.

Checkout (review round 1, R1): unless `--allow-dirty` (tests only), the runner refuses unless HEAD of its own
checkout is at a `research-CSA-competing-sources-(params|deviation)-*` tag with a `...-design-frozen-*` and a
`...-params-*` tag among its ancestors; the tag is recorded in `metrics.json` under `analysis_git.analysis_tag`.
`report.md` is built before any file is written (L2).

### Running the analysis (procedure, fixed before any score)

- Where: an ICE CPU job, `pace/CSA_analysis.sbatch` (2 cores, 16 GB, 2 h, no requeue, one BLAS thread), submitted
  only by `pace/CSA_submit.sh analysis [model...]` from the exec checkout at the params (or a deviation) tag, the same
  `CSA_ROOT` as the scoring jobs. Both the submit script and the job repeat the tag and clean-checkout checks.
- Primary analysis: `pace/CSA_submit.sh analysis` (no model named) writes `RUN/CSA_analysis`. It runs once, as soon as
  the operator submits it, on every model whose status is not "incomplete" when the job runs (`--finished`: complete,
  a status marker, or not run (hardware)); it does not wait for the other models, which `metrics.json` lists under
  `models_pending`. At least one model must be complete.
- Addendum: a model that finishes later (for example after a deviation rerun) gets the identical analysis with
  `pace/CSA_submit.sh analysis <model...>`, which writes `RUN/CSA_analysis_addendum_<models>` (refused before the
  primary `metrics.json` exists). The runner (`--primary`) verifies the primary `metrics.json` against its
  `SHA256SUMS` and requires the module SHA-256s recorded there to equal this checkout's (byte-identical analysis
  code), the same addendum SHA-256, named models that are complete and that the primary did not analyse as complete;
  it records the primary's SHA-256 and the equality under `addendum_to`. An addendum is reported as a pre-declared
  addendum.
- No pooling: every model is analysed and reported alone, in the primary and in every addendum.

## Decisions recorded for the analysis

- `NL_cell_means` reports the NL readout without the end-of-turn token (EXP1 convention); `lp_succ_eot` and
  `lp_fail_eot` are stored, not reported.
- The yes/no subset, the explicit-probability subset and the no-think-block rendering are dropped by decision of
  22 Dec (before any score); `analysis.NOT_COMPUTED` lists them.

## Jobs: clean stop and resume

- `#SBATCH --signal=B:USR1@300`: five minutes before the limit.
- A clean stop exits 0 (EXP1b/ADR convention), writes `RUN/logs/chain/<job id>.clean_stop` and sets the job's Slurm
  comment to "CSA clean stop (resumable)" (`sacct -j <id> -o JobID,State,Comment`). A finished stage is shown only by
  `scores/<model>/conf/DONE.json` (main) or `smoke/smoke.json` (smoke); watchers read those files.
- `pace/CSA_submit.sh main <model>` (or `smoke <model>`) resubmits a stopped model once no CSA job of it is queued;
  the scorer resumes from the saved families.
- Resume at another commit (`score.commit_change_ok`): allowed only when HEAD is at a
  `research-CSA-competing-sources-deviation-*` tag, the checkout is clean, the saved commit is an ancestor of HEAD
  and nothing under `wf/` differs except `analysis.py`, `run_analysis.py` and `*.md` (`score.SCORE_PATHS`); every
  accepted change is appended to `run_meta.json`'s `commit_history`. Otherwise the deviation run uses a new run
  folder and does not reuse the old dev or gates files.
