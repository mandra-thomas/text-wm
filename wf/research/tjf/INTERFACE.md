# TJF interface (part 1 owns this file; parts 2 and 3 code against it)

Design: `notes/research/paperA_cpu/designs/TJF_trajectory_judge_filtering.md` (the "note"). Every text, seed and
rule that the note leaves to code is in `params.py`, documented in `notes/research/paperA_cpu/designs/TJF_parameters.md`.

## Modules (part 1)

- `recon_v2_frozen.py`: byte-identical copy of the frozen parser (`TJF_recon_v2.py`); `recon.FROZEN_SHA` is its sha256.
- `recon.py`: `reconstruct(steps, g) -> dict(sat, ever_held, ever_put_goal, refusal, two_diff_instances)` (frozen),
  `CASES`, `strata(steps, g) -> dict[str, bool]` (keys: `refusal`, `goal_engaged`, `near_miss`, `never_held`,
  `two_diff_instances`, `lamp`, `loop`, `criterion_vs_env`, `len_le8`), `fz_truth(steps, g)` (facts for G-FACT).
- `goal.py`: `GoalSpec(kind, obj, rec, lamp, pddl_goal, source)`; `kind` in pick, clean, heat, cool, two, light;
  `from_task_line(line)` (offline, source "taskline"), `from_traj_data(traj_data: dict, pddl_goal: str)` (ICE, source
  "pddl"), `check_i10(spec_pddl, task_line) -> bool`; `spec.as_g()` gives the parser's goal dict.
- `sources.py`: `traj_hash(game_id, steps)`, `load_stage_a(arch_root) -> list[dict]` (rows below, minus goal-file
  fields), `room_descriptions(arch_root) -> dict[game_id, str]`, `load_stage_b(paths) -> list[dict]`.
- `splits.py`: `is_dev`, `audit_sample`, `gnum_sample`, `pilot_games`, `stage_b_games`, `t1_slice`, `s2r_order`,
  `s2_tiebreak_key`, `excluded_games_i7`, `check_i13`.
- `cut.py`: `length_pools(successes)`, `event_cut(row, pools) -> int`, `is_action_result(obs)`.
- `render.py`: `state_sentence(spec)`, `raw_task(task_line)`, `task_line_block(row, arm)`, `other_object(row,
  room_objects)`, `transcript(row, pres, arm)`, `question(arm, template, pol, row)`, `ARMS`, `passes(row, pres)`,
  `written_verdict_messages(row, arm)`, `parse_written_verdict(reply)`, `fz_stage1_messages(row, arm)`,
  `fz_stage2_messages(statement, row, template, pol)`, `parse_fz_statement(text)`.
- `audit_prompt.py`: `AUDIT_PROMPT` (note 4.2 verbatim), `AUDIT_PROMPT_SHA`, `audit_messages(row)`, `parse_audit(reply)`.
- `build.py` (CLI): `python -m wf.research.tjf.build --arch <archive root> --out <dir>` writes
  `trajectories_A.jsonl.gz`, `manifest_A.json`, `SHA256SUMS`.

## `trajectories_<pop>.jsonl.gz` (pop = A or B), one row per unique trajectory

`traj_hash` (64 hex), `game_id` ("<split>/<index>"), `split`, `agent` (Stage A "qwen3-8b"), `variant` (P/F/null),
`sources` (sorted list "src|arm"), `n_records`, `verifier_free` (bool), `task_line` (full line "Your task is to: ..."),
`room` (first observation without its task line), `steps` ([[action, observation], ...], no thoughts), `success`
(environment), `ended_by` (null in Stage A), `goal` (GoalSpec dict incl. `pddl_goal`, `source`), `recon` (parser dict on
the full transcript), `settled_failure`, `text_settled_success`, `strata` (full transcript), `strata_cut` (event-cut
transcript; failures only, else null), `dev` (bool), `cut_len` (int; null for successes, which are never cut),
`other_object` (str or null until the ICE object lists exist), `i10_ok` (bool or null until ICE).

Scored population: settled failures and all successes. The two successes not settled by text keep
`text_settled_success = false`; they are scored, excluded from calibration only.

## `Pass` (in memory, from `render.passes(row, pres)`)

`pass_id = "<traj_hash[:16]>|<pres>|<arm>|t<1|2>|<s|f>"`, `traj_hash`, `pres` ("event"|"full"), `arm` ("A1".."A8"),
`template` (1|2), `pol` ("s"|"f": success or failure polarity; a "Yes" under "f" means failure), `messages`
(list of {"role", "content"}; one user message, the question last so that the 4 passes of an arm share the transcript
prefix), `share_key` = (traj_hash, pres, arm). Event: 8 arms x 2 templates x 2 polarities = 32 passes (A8 dropped for
the two-object different-instance failures: 28); full: A1, A2, A8 = 12 (8 for those failures). Successes: the event
presentation shows the full transcript.

## Files written by parts 2 and 3 (unchanged from the plan)

- `scores_<model>_<pop>_<pres>.jsonl`: pass fields plus `lp_yes`, `lp_no`, `mass_yn`, `n_tokens`, `shared`, `precision`,
  `device`, `model_rev`, `code_commit`, `params_sha`, `phase` ("dev"|"eval").
- `gnum_<...>.jsonl` (`T`, `k_pad`, padded and unpadded `lp_yes`/`lp_no`), `i11_<...>.json`, `written_<...>.jsonl`
  (`reply`, `verdict` from `render.parse_written_verdict`), `fz1_<...>.jsonl` (`statement`), `fz2_<...>.jsonl` (as scores),
  `audit_model_<pop>.jsonl` (`traj_hash`, `reply`, `answer` from `audit_prompt.parse_audit`), `audit_human_<pop>.csv`.
- `gates_<model>_<pop>_<pres>.json`, `agents_<pop>.json`, `run_record.json` per job.
