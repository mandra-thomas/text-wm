# Paper A, ALFWorld studies 6 and 7: deviation D1 (2026-12-15)

**Frozen design:** `research-paperA-alfworld-validity-frozen-2026-12-14` (538cd83). **This deviation:** to be tagged
`research-paperA-alfworld-validity-deviation-2026-12-14-D1` by the coordinator. It was written while the frozen build
job (7751458) was running. When it was written no score or generation existed, and no contrast had been computed. The
only data read were the build's per-game item counts (`items/build_raw_eval.jsonl`).

## What changes, and why

### 1. Scored games: the first 120 instead of the first 100, for every tier that uses the frozen items

**Trigger: counts only.** Of the first 100 games in the seeded order, 75 can be built in both goal-assignment strata.
Each gives about 6 composition failures (C items), not the planned 8. That makes 444 C items against the data gate's
minimum of 500. Every other gate criterion passes at 100 games:

- 75 success twins;
- 63 cue-balanced pairs;
- 73 irrelevant-object pairs;
- 75 games with items;
- RQ2 composition covered: 0.92;
- effective sample size of the composition weights: 376.

| Games scored | C items | Cue-balanced pairs | Games with items | Effective n |
|---|---|---|---|---|
| 100 | 444 | 63 | 75 | 376 |
| 120 | 548 | 78 | 91 | 466 |

The frozen design said adding games would be a logged deviation; this is that deviation. The order of games, the
items and every gate threshold are unchanged.

**Code changes.**
- `wf/paperA/common.py` sets `N_SCORED_EVAL_GAMES` to 120 for the minimal, preferred and new strong tiers.
- The data gate is recomputed by `pace/paperA_submit.sh gate`. The frozen gate's failed record is kept as
  `gates/data_gate_frozen_k100.json`, and the new record carries `"deviation": "D1"`.
- Every GPU job now refuses a data gate computed on a different number of games.

### 2. A new tier, `strong`: contemporary models and a reasoning condition on the same frozen items

**Trigger: owner instruction (2026-12-15).** "Expand the fresh ALFWorld replication and predictive-validity
experiments to stronger contemporary models. Prioritize actual generated predictions and reasoning-enabled conditions
over simply increasing the older-model sample size."

**Models.** Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B-it, with thinking off. They load as in wave B, from the merged wave
B specs and loaders. They run on the same 120 games and the same items; no older model's sample grows.

**Reasoning condition.** Qwen3.8-27B with thinking on. It produces four samples per item and task line (aligned and
swapped), with the model's default sampling settings and up to 1,536 new tokens. It covers the C, S2 and M2 items of
the first 12 games (64 items, 128 units). The full reasoning trace is kept in each record. The frozen classifier
(`wf/paperA/classify.py`) parses the final answer after the closed think block; an unclosed block counts as "other".

**One job per model, generated predictions first** (`pace/paperA_strong.sbatch`):

1. Download the pinned snapshot to node-local disk and hash it against the committed manifest. This follows
   `research/paperA-legit-semantic` `pace/LS_gpu.sbatch` and wave B route A.
2. Practice partition and gates.
3. The gen stage: greedy generations under the aligned and swapped lines on every item, then the validity subset's
   neutral greedy generations and its samples. It ends with a `GEN_DONE` marker.
4. For Qwen3.8-27B only, the reasoning condition, in the same job on the same download.
5. The Study 6 scores, ending with `DONE`. With `PA_STRONG_SCOPE=gen` the job stops after step 4.

**Analysis.** The frozen definitions are unchanged.
- Each strong model is reported on its own with the frozen Study 6 and Study 7 blocks, alongside the minimal tier.
  The co-primary tests do not apply, because the co-primary pair is not in this tier.
- If a strong model's scores are incomplete (for example under the gen scope), `generation_only` reports the frozen
  Study 7 readouts that need no score: the greedy and sampled shifts and greedy accuracy by task line. These are
  descriptive, with the frozen definitions.
- The reasoning condition is reported by the frozen `think_summary`.

**Parser audit.**
- Each tier exports and certifies its own blind sample (`audit_strong/`, `gates/parser_audit_strong.json`).
- The reasoning condition's sample is its final answers, with the task line hidden: up to 40 per classifier class.
  The labeller sees the whole text, trace included.
- A model's Study 7 is read only if an audit that sampled that model passed.

### 3. Execution from an immutable per-tag directory

Jobs from `code/` (the frozen tag) may still be queued or running. The deviation therefore runs only from
`/storage/ice1/2/1/gmat3/research/PA67/exec/<tag>/`.

- `pace/paperA_submit.sh` derives its code directory from its own location. At a deviation tag it refuses to run from
  anywhere other than `exec/<tag>`; at the frozen tag it refuses anywhere other than `code/`. It passes
  `PA_CODE=<that dir>` to every job.
- Outputs share the PA67 root, under `runs/<model>/`. The strong models have their own folders.
- A folder written at another commit or tier is refused, through the resume check in `run_meta`. A `DONE` marker
  written for another tier is refused too.

### 4. Hardware and scheduling

- All jobs run on `-p ice-gpu` only, with bracketed constraints: `(gpu-l40s)` for 7-9B models, and
  `(A100-80GB|gpu-h100|gpu-h200)` with 128 GB of job memory for 27-31B.
- Time limits come from `cost.json`: 1.2 times the projected upper GPU-h. The Qwen3.8-27B job includes the reasoning
  condition, and strong-tier limits are capped at 16 h.
- The strong chain is four jobs (three GPU and one CPU analysis), in line with ICE's per-user submit limit.

## Cost (GPU-h, central with upper in brackets)

**Inputs.** Built counts at 120 games: 1,157 items, 293 of them in the validity subset; 454 practice items, 168 of
them sampled.

**Rates.**
- Scoring rates for the strong models are measured on the same checkpoints, prompts and software stack in wave B:
  0.126 s per pass for Qwen3.5-9B on one L40S (job 7306811), and 0.411 s for Qwen3.8-27B on one A100-80GB (7306816).
- Gemma-4-31B's rate is the 27B rate scaled by parameter count. Its only complete run (7350401) used two cards and
  included a float32 check, so it is not a usable single-card measurement.
- Generation is estimated as 4.1 passes per greedy generation, with a 4-sample unit at 1.5 times a greedy one.
- A 4-sample reasoning unit is estimated at 45 s.
- Download times are measured: 12, 42 and 2.5 minutes.
- The smoke and each job's practice stage replace these estimates.

| Tier, scope | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B | Qwen3.8-27B thinking on | Total |
|---|---|---|---|---|---|
| strong, full (Study 6 + 7) | 1.28 (2.22) | 4.13 (7.17) | 3.95 (7.42) | 1.60 (3.04) | 11.0 (19.8) |
| strong, gen only (Study 7 + reasoning) | 0.95 (1.54) | 2.93 (4.84) | 2.57 (4.75) | 1.60 (3.04) | 8.1 (14.2) |

The minimal tier at 120 games is 0.95 (1.76) per model at the gap audit's default rates, 1.9 (3.5) for the pair, plus
the smoke.

## What does not change

- The items, the seeded order and the policy.
- The arms and readouts.
- The classifier and the gates and their thresholds.
- Every frozen analysis definition and the hashed predictions (`paperA_alfworld_validity_predictions.md`, unchanged).
- The co-primary tests of the minimal tier.

## Independent review of the D1 diff (2026-12-15) and fixes

The review is saved verbatim in `review_paperA_alfworld_validity_D1_2026-12-15.md`. Its verdict was "not ready to tag",
with three major and six minor findings. All three major findings and the minor code findings are fixed:

1. A strong-tier audit no longer certifies the minimal tier: the tier-level `parser_ok` now asks for the tier's own
   audit.
2. A gen-scope strong model is now audited. The strong audit export accepts `GEN_DONE` with tier `strong`, so the
   generation-only readout can be reached.
3. A strong-tier resubmission no longer runs the reasoning condition twice. `resubmit` skips the reasoning tag, treats
   Qwen3.8 27B as finished only if the reasoning condition is also done, and checks `GEN_DONE` under the gen scope;
   `paperA_strong.sbatch` refuses the reasoning tag.
4. The `gate` stage waits until no PA67-build job is active and needs the frozen gate file. A failing 120-game gate is
   logged.
6. A symlinked `exec/<tag>`, or one that resolves to `code/`, is refused.
7. In the strong tier each model is certified on its own rows: at least 80 rows, agreement of 0.95 or more, and
   reversals of 1% or less. The tier-level checks (known ids and labels, enough rows of each label) still apply. The
   frozen minimal tier keeps its all-models rule. The labeller of reasoning answers sees the trace, which may restate
   the goal, so "line hidden" is weaker for that stratum.
8. `generation_only` now also reports the irrelevant-object twins and greedy accuracy under the neutral line.

Two findings are procedural:

- **Finding 5.** After the frozen build ends, make `code/` unable to submit, for example by `chmod -R a-w` on
  `code/pace/paperA_submit.sh`. Run `chmod -R a-w exec/<tag>` after cloning, so the frozen helper cannot use the D1
  gate and the exec dir stays immutable. Frozen jobs check neither `n_games` nor the deviation key.
- **Finding 9.** Gemma-4-31B on one 80 GB card is not yet proven: wave B's complete run used two cards because of a
  float32 check. Any out-of-memory failure would show early, in the gate or practice stage. The fallback is one
  resubmission of that model with `--gres=gpu:2`, which would be a logged deviation. The 27B job's limit is about 13
  hours, so with the deadline of 2026-12-16 21:00 it must start by about 08:00 on 12-16.

## Limitation logged before data: the 27B reasoning condition also adds an instruction (2026-12-15)

Logged while job 7755846 (Qwen3.8-27B and its thinking-on condition) was still pending, so before any of its data.
Nothing in the frozen code, items, gates or analysis changes.

Qwen3.8-27B's chat template (snapshot 37561816, `chat_template.jinja` lines 47-54) sets `reasoning_effort` to `xhigh`
when thinking is on and no value is given. It then writes into the system message: "Reasoning effort is set to xhigh.
Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize
correctness, consistency, and clarity in the final answer." With thinking off it writes nothing. The condition here
(`wf/paperA/models.py`, THINK) passes only `enable_thinking=True`, so its prompts contain that text.

- Still valid: comparisons of the aligned, swapped and neutral task lines within the thinking-on condition. All three
  carry the same added text.
- Not valid: reading a difference between thinking on and thinking off as an effect of reasoning alone. It is the
  joint effect of reasoning and the added instruction, and must be reported that way.

Found by another session of the project and checked here against the template and the code.
