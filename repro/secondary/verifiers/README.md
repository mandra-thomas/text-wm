# Agent-decision (verifier) studies: per-step data and CPU recompute

Backs report Section 8 and Figure 5 (the verifier rows): the closed-loop verifier (Option C: task-aware verifier
accepted 67.1% vs 39.6% of failing goal-object proposals; success -1.2 points [-3.0, 0.0], p = 0.23, 3 of 134 games
differ; working proposals 96.8% vs 90.0%; yes/no verifier +1.12 invalid actions per episode), its step-0 check, Stage 1a
fixed menus (Qwen3-8B and Llama-3.1-8B) and Stage 1b (the agent's own candidates; exposure 4.3%, never at step 0).

## Command

From the top level of the extracted ZIP:

    python repro/secondary/verifiers/recompute.py

It prints one line per compared quantity (`MATCH ...` or `MISMATCH ...: committed x recomputed y`), one
`NOT COMPARED` line per excluded leaf, a summary per metrics file, and finally

    verifiers: 28774 compared, 28774 match (max relative difference 0); <seconds> s

and exits 1 on any mismatch. Comparison is exact (equal floats, NaN equals NaN), no tolerance. CPU only, no network,
standard library plus this repository's code (environment of `repro/requirements-rq2.txt`). About 7 minutes on a
laptop CPU (399 s measured; Option C 0.5 min, Stage 1a about 1 min, Stage 1b and its exposure note about 5 min). To
run one study: `python repro/secondary/verifiers/recompute.py optionc` (names: optionc, optionc_step0, decisionsim,
decisionsim_agent, decisionsim_agent_exposure).

Per file: optionc_metrics.json 3844 leaves, optionc_step0_metrics.json 451, decisionsim_metrics.json 10986,
decisionsim_agent_metrics.json 4673, decisionsim_agent_exposure_metrics.json 8820; all match exactly.

## What it reruns

Each study is recomputed by its own analysis code, in a subprocess, from the numeric records in `data/`:

| Committed file | Code run | Entry point reproduced |
|---|---|---|
| `notes/optionc_metrics.json` | snapshot `repro/snapshots/optionc-01cad81.tar.gz` | `wf.optionc.run_optionc_analysis` (run_report, primary block, drift) |
| `notes/optionc_step0_metrics.json` | same snapshot | `wf.optionc.run_optionc_step0_analysis` (step0_report) |
| `notes/decisionsim_metrics.json` | main (`wf/decisionsim.py` unchanged since eeeb7dd) | `run_decisionsim_analysis` |
| `notes/decisionsim_agent_metrics.json` | main (`wf/decisionsim_agent.py` unchanged since 2a05707) | `run_decisionsim_agent_analysis` |
| `notes/decisionsim_agent_exposure_metrics.json` | main | `scripts/decisionsim_agent_exposure.py` main() (its `frozen` input: the committed `notes/decisionsim_agent_metrics.json`, as originally) |

Only file I/O, run-folder checks and provenance are left out. Bootstrap intervals and permutation p-values use the
original seeds, resample counts and record order, so they are compared exactly.

## Data (no text)

Action strings, observations, task lines and prompts are not included. Where the analysis reads a property of an
action, the property is stored instead and the text helper is replaced by a reader of it:

- Option C episodes: each action is an opaque per-game token `<k><G|N>` (G: names the game's real goal object, from
  the study's `names_object` at extraction). `parse_task_line`/`names_object` in `matched_states` read that flag.
  Identity of actions within a game (divergence, drift) is preserved. Episode summaries are recomputed from the
  per-step flags with the study's `episode_summary` (extract.py checks them against the stored ones).
- Step-0 and Stage 1a states: candidates carry flags (worked, "go to" verb, targets the goal object, context
  determined, is the agent's proposal) and, for Stage 1a, the rank of the original seeded tie-break hash within the
  state (`tie_key` returns that rank; ties are only broken within a state). The swap object is a flag.
- Stage 1b: candidate keys and list entries are per-game tokens `a<n>` (so an action keeps its identity across a
  game's states, which the loop sensitivity needs); `akey` is the identity on them; score transition ids are
  rewritten with the same tokens. `action_type` (verb class) is kept.
- Scores: transition id, condition/arm, readout, rounded-input log-odds `L` (and `L_raw` where read), full precision.

`data/SOURCES.json` lists every source run folder, its `git_sha` and the SHA-256 of each file read. `extract.py`
(run by the authors, not needed by graders) rebuilds `data/` from the run archive.

## Coverage and exclusions

- Models: Qwen3-8B (Option C agent and verifier; step-0, Stage 1a, Stage 1b), Llama-3.1-8B (step-0, Stage 1a,
  Stage 1b), Mistral-7B-v0.3 (Stage 1b). No Word2World checkpoint is involved in these studies, so nothing is dropped
  for licence reasons.
- `notes/decisionsim_metrics.json` was written when only Qwen3-8B and Llama-3.1-8B had finished; Gemma-2-9B-it,
  Llama-3.2-3B and Mistral-7B-v0.3 are listed there as "waiting" and have no numbers in that file, so none of their
  Stage 1a scores is included or recomputed here.
- Not compared (not recomputable from per-item data, printed as `NOT COMPARED`): run provenance blocks (paths, hosts,
  job ids, input file hashes; the input hashes can be checked against `data/SOURCES.json`), Stage 1a's `waiting` list
  and `states/sample_digest` (it hashes the swap-object names; extract.py asserts it equals the committed digest),
  and in `notes/decisionsim_agent_metrics.json` the `aware`/`blind` fields of each `disagreements` entry, which hold
  the chosen actions' text (every other field of those entries, and the `stage2_feed` counts built from them, is
  compared).
- Option C drift compares the no-verifier episodes with RQ3's archived ones; the RQ3 no-foresight episodes are
  included as action tokens only.
