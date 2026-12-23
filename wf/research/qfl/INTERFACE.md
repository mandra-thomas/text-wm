# QFL code interfaces

Each section is owned by the part of the implementation named in its heading. Other parts read it and do not edit it.

## Analysis inputs (owned by `analyze.py`)

`python -m wf.research.qfl.analyze --base <BASE> --model <tag> --out <dir>` reads one model's run outputs and
nothing else. It refuses (exit non-zero, nothing written) on any mismatch listed below. Names in this section are
binding for the loop (`loop.py`), the run script (`run.py`) and the gate writer (`gates.py`).

### Folder layout under `<BASE>`

| Path | Written by | Content |
|---|---|---|
| `card/<model>/card_choice.json` | operator, before the first job | `{"model", "device"}`; `device` is the exact `torch.cuda.get_device_name()` string |
| `calib/<model>/qfl_thresholds_outcome.json` | `calib.py` | outcome thresholds, same layout as `data/ds_pa/dscl_calib_v1.json`: `models -> <model> -> <line> -> {tau_fpr10, tau_fpr20, n_fail, ...}`, line keys `blind`, `aware`, `neutral`, `swapped` (frozen names; `aware` is the true objective) |
| `calib/<model>/qfl_thresholds_outcome.json.sha256` | `calib.py` | the file's SHA-256 (hex, first token of the file) |
| `qfl_dev/<model>/` | `run.py`, phase `dev` | phase folder (below) |
| `qfl_conf/<model>/` | `run.py`, phase `conf` | phase folder (below) |
| `qfl_qual/<model>/` | `qual.py` (non-Qwen models only) | frozen `score_outcome` output (`scores_*.jsonl`, `gate.json`); read only for the descriptive B1-style replication (§6 item 3) |
| `gates/<model>/gates.json` | `gates.py`, after the dev phase | gate record (below) |

The yes/no thresholds are always `data/ds_pa/dscl_calib_v1.json` (frozen, in the repository).

### Phase folder (`qfl_dev/<model>/`, `qfl_conf/<model>/`)

- `run_meta.json`: `{"model", "phase" ("dev"|"conf"), "seed" (31221001|31221002), "run_id", "device", "commit",
  "prefix_cache_enabled": false, "n_per_cell", "arms": [the phase's arm ids: dev the 4 development arms, conf the
  22 arms], "thresholds": {"outcome": {"sha256"},
  "yesno": {"sha256"}}}`. `run_id` is fixed at the phase's first job and shared by its continuation jobs.
- `jobs/<slurm_job_id>.json`, one per job that wrote into the folder: `{"run_id", "slurm_job_id", "host", "device",
  "prefix_cache_enabled": false, "g0": {"outcome": bool, "yesno": bool}}`.
- `episodes_shard<K>.jsonl`: one row per (game, arm), fields below.
- `scores_shard<K>.jsonl`: the score cache of §8 (fields `model, readout, line, phase, seed, game_id, history_sha256,
  action, prompt_sha256, L, L_raw, gpu, host, slurm_job_id`).
- `DONE.json`, written once after every shard finished: `{"model", "phase", "seed", "run_id", "device",
  "n_episodes" (games), "n_rows", "files_sha256": {<file name>: <hex>}}` listing exactly every `episodes_shard*.jsonl`
  and `scores_shard*.jsonl` file of the folder.
- conf only, optional and never gating: `selfreplay.json` (§8 item 3, `{"n_episodes", "n_mismatch", "n_cache_miss"}`),
  `rescore.json` (§8 items 3 and 4, `{<readout>: {"n", "n_within_1_64", "share"}}`); reported as given.

### Episode row (one per game and arm)

Every row carries the fields of `closed_loop_depdag.run_episode_all_conditions` (`game_id, depth, obs_mode,
steps_used, budget, won, censored, n_fails, n_premature_goal_craft, n_useful_rejected, n_all_rejected_fallback,
n_decision_steps, n_mixed_steps, n_premature_goal_proposed, n_useful_prereq_proposed`, the counters may be more) plus:

- `arm`: one of the phase's arm ids (conf: the 22 ids below; dev: `none`, `oracle`, `out_blind`, `yn_blind`); `readout`: `"outcome"`, `"yesno"` or `null` (for `none`, `oracle`);
- `model`, `phase`, `seed`, `run_id`, `device`, `host`, `slurm_job_id`;
- `trace`: a list with one entry per executed step: `{"t", "cands", "feas", "useful", "kind", "chosen_idx", "ok",
  "fb", "L": {<line>: [score per candidate]}, "tau": {<line>: threshold}}`; `tau` holds at least every threshold the arm's rule uses (none for A2). `kind` is per candidate:
  `"goal"` (`craft <goal_item>`), `"chain"` (`craft X`, X an intermediate of the goal's chain, `spec.goal_chain`),
  `"other"`. `L` holds every line scored at the step (with cross-scoring, `blind` and `true` for every scored arm);
  it is `{}` on single-candidate steps and for `none`/`oracle`. Line keys in traces are `blind`, `true`, `neutral`,
  `swapped` (`aware` is accepted and read as `true`).

Development arms (dev phase and development smoke): `none`, `oracle`, `out_blind`, `yn_blind`, run with
cross-scoring off, so no task-line score is computed on development episodes (design §3, §7). These are the arms the
development gates read (G2: blind A1 minus none per readout; G3: the two blind A1 arms). In the dev phase every score
row and every trace `L` holds the `blind` line only; the analysis refuses anything else. The load smoke runs the 22 arms
with cross-scoring (totals only).

Confirmatory arm ids (22; the analysis refuses any other set):

| Arm id | Readout, line, policy, operating point |
|---|---|
| `none`, `oracle` | shared anchors |
| `out_blind`, `out_true`, `out_neutral` | outcome, A1 at 10% |
| `yn_blind`, `yn_true`, `yn_neutral` | yes/no, A1 at 10% |
| `out_true_tblind` | outcome, true line against the blind 10% threshold (common threshold) |
| `out_blind_r20`, `out_true_r20` | outcome, A1 at 20% |
| `out_blind_a2`, `out_true_a2`, `out_neutral_a2` | outcome, A2 (argmax, ties by rank) |
| `out_blind_a3`, `out_true_a3` | outcome, A3 (first acceptable at 10%, else highest score) |
| `out_swapped` | outcome, swapped line, A1 at 10% |
| `out_corr_inflation`, `out_corr_suppression`, `out_corr_both`, `out_corr_sham_rand`, `out_corr_sham_signflip` | outcome, privileged diagnostic edits, A1 at 10% (DS-CL margin-space logic) |

Expected games: dev `qfl_dev_{expl|hist}_d{2,3,4}_{000..009}` (60); conf the first N/6 per cell,
`qfl_conf_{expl|hist}_d{2,3,4}_{000..N/6-1}`, N = 900 (qwen3.5-9b), 540 (mistral-7b-v0.3), 1200 (qwen3-8b), 180
(gemma4-31b-it). Each expected game has each arm exactly once; extra or missing games refuse.

### gates.json (model level)

`{"model", "device", "dev_run_id", "dev_done_sha256" (SHA-256 of qfl_dev/<model>/DONE.json), "gates": {"G0":
{"outcome": bool, "yesno": bool}, "G1": {"outcome": bool, "yesno": bool}, "G2_dev": {"outcome": bool, "yesno": bool},
"G3": {"pass": bool, ...shares}, "G4": {"outcome": bool, "yesno": bool}}, "admitted": bool}`. The analysis recomputes
G2 on the dev episodes (blind A1 minus none, `paired_boot_and_flip`, seed 31221003, upper bound below 0) and G4 from the
threshold files and refuses if they differ from the record. `qfl_conf/<model>/` must exist if and only if `admitted`
is true.

### Binding checks (refusals)

DONE.json present and naming this model, phase, seed and the run id of `run_meta.json`; every listed file present
with its SHA-256; no unlisted shard file; every episode row and every score-cache row with this model, phase and seed,
the run id, and `device`/`gpu` equal to `card_choice.json`; every job record with this run id, device and
`prefix_cache_enabled` false; the two phases on one device; the threshold files' SHA-256 equal to `run_meta.json`;
every threshold an arm uses present in its trace and equal to the threshold file's value (A1, A3 and the edits at 10%, the 20% arms at 20%, the common-threshold arm the blind 10% value for the true line); the arm and game
sets as above.

## Loop, specs and calibration (owned by `loop.py`, `specs.py`, `calib.py`; used by `gates.py`, `run.py`, `qual.py`)

Specs (`specs.py`): `phase_specs(phase, model=None)` gives the frozen list of a phase (`dev` 60, seed 31221001;
`load` 12, seed 31221004, partition `load_smoke`; `conf` the first `CONF_N[model]/6` games per cell of
`qfl_specs(200, 31221002, "conf")`). `qfl_specs(n_per_cell, seed, phase)`, `spec_hash`, `PHASE_SEED`, `PHASE_ROOT`,
`SEED_ANALYSIS` (31221003).

Scorers (`loop.py`): load one `DSRModel(tag)` (`wm.use_prefix_cache = False` before and after `load()`), then
`wo = outcome_view(wm)` shares its weights. G0: `wm.g0_check(groups)` (frozen yes/no; then set
`wm.use_prefix_cache = False`) and `wo.g0_check(groups_out)` (frozen `score_outcome._g0`; groups built with
`build_messages(st, a, "out", "blind")`). `assert_prefix_cache_off(x)` raises `PrefixCacheEnabled` (exit non-zero,
nothing written); `run_episode_qfl` also asserts it for every scorer at episode start and before every
`score_group` call.

Thresholds: `taus = calib.load_taus(model, outcome_threshold_file)` gives `taus[readout][line][tau_key]`, readout keys
`"out"`, `"yn"`, frozen line names, `tau_key` in `tau_fpr10`, `tau_fpr20`; it checks the file against its `.sha256`
(fail closed). Outcome threshold files: `python -m wf.research.qfl.calib --model M --score-dirs ... --root R --out
calib/<M>/qfl_thresholds_outcome.json` (exit 4 if a threshold is not finite = G4; `n_nan` per line recorded).
Qwen3.5-9B's file is committed at `data/qfl/qwen3.5-9b/qfl_thresholds_outcome.json` (copy it into the run folder).

Episode: `rows = run_episode_qfl(spec, {"out": wo, "yn": wm}, taus, QFL_ARMS, cache, context={"model", "phase",
"seed", "run_id", "device", "host", "slurm_job_id"})` returns one row per arm (fields of "Episode row" above; `readout`
is `"outcome"`/`"yesno"`/`null`; trace line keys are report names). `cache = ScoreCache(model, phase, seed, gpu, host,
slurm_job_id)` (`runtime_identity()` gives the last three); after each episode the runner appends the rows, then calls
`cache.flush_to(scores_shard<K>.jsonl)`, then writes its done marker. Load smoke: pass `cache=None` and keep only
`sum(r["n_q_new"])` per readout, wall time and peak memory. Self-replay: `ReplayModel.from_cache_rows(rows, model,
phase, seed)` gives `{"out", "yn"}` scorers for `run_episode_qfl`; a miss raises `CacheMiss`; records must equal the
originals exactly. `cross_score=False` exists only for the archive replay test.
