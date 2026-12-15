# Independent review of deviation D1 (diff 538cd83..e6e8d40), 2026-12-15, saved verbatim

One fresh reviewer, read-only. Fixes: `paperA_alfworld_validity_deviation_D1.md`, last section.

---

## Verdict: not ready to tag

The fixes needed are small, each one to five lines. Three of the findings below need fixing before the tag, because tagged code is immutable once it runs from `exec/<tag>`, so any later fix would mean another deviation. Nothing in D1 can overwrite the frozen run's outputs while the frozen build job finishes normally. The weak spots are one race window in the `gate` stage and the fact that the frozen `code/` checkout would accept the new D1 data gate.

**Checks run:**
- 22 of 22 tests in `tests/test_paperA_alfworld.py` pass (one process).
- The committed weight manifests load for qwen3.5-9b (13 files), qwen3.8-27b (28) and gemma4-31b-it (9).
- I reproduced finding 1 in a scratch root under /private/tmp/claude-501/s/713173697456/scratchpad/pa_d1_review/r1. With only `gates/parser_audit_strong.json` passing, `certified(root)` returns True while `certified(root, tier="minimal")` returns False.
- The worktree is unchanged. Nothing was edited, committed or pushed, and the cluster was not contacted.

## Findings

### 1. MAJOR (fix before tag): a passing strong-tier audit counts as certification for the frozen minimal tier

- **Where:** `wf/paperA/analysis.py:598` (`parser_ok = certified(root)`) together with `wf/paperA/parser_audit.py:149-160`.
- **What happens:** with no tier given, `certified()` now accepts any tier's audit gate. So if `gates/parser_audit_strong.json` passes before the minimal tier's audit:
  - the minimal report shows `parser_certified: True`;
  - `study7_primary` is computed instead of reading "pending parser certification";
  - each co-primary model's per-model `study7` is still a "pending" string, so `study7_primary` sets every p to 1.0 and reports a non-positive reading.
- **Why it matters:** this changes the frozen gating, against requirement 5.
- **Fix:** `parser_ok = certified(root, tier=tier)`. Keeping the per-model `certified(root, tag)` cross-tier is fine, since each model is in only one tier's audit.

### 2. MAJOR (fix before tag): the generation-only readout can never be reached, so a gen-scope run has no readout

- **Where:** `wf/paperA/parser_audit.py:177-178`. The audit export waits until `runs/<m>/DONE` exists for every model in the tier.
- **Why it blocks:**
  - Under `PA_STRONG_SCOPE=gen`, the three base strong models only ever write `GEN_DONE`, so the strong audit is never exported or certified.
  - `study7_generation_only` (`analysis.py:620-624`) requires `certified(root, tag)`, so it never appears.
  - It cannot appear under full scope either: `DONE` is only written after Study 6 is complete, or after a failed scoring gate, in which case no generations exist.
- **Effect:** the readout D1 adds for incomplete scores is dead code. A gen-scope run, which the owner made the priority output, produces generations that are never audited or read. The data are still safe on disk.
- **Fix:** for `tier == "strong"`, let export accept `GEN_DONE` (with `tier == "strong"`) in place of `DONE` for non-think models, and add a test covering gen scope.

### 3. MAJOR (fix before tag): a strong-tier resubmit can run the reasoning condition in two jobs at once

- **Where:** `pace/paperA_submit.sh:119-124`.
- **What happens:** `resubmit` loops over every model in `M.TIERS[strong]`, including `qwen3.8-27b-think`, while `chain` skips it (line 84). The most likely resubmission is the 13 h 27B job timing out in the think or score step. In that case neither the 27B model nor the think condition has `DONE`, so resubmit sends:
  - the 27B job, with `PA_WITH_THINK=1`, which runs the think condition;
  - a separate think job, through `paperA_strong.sbatch` with `M=think`, where `--stage gen` on THINK runs the think branch.
- **Effect:** both append to `runs/qwen3.8-27b-think/validity_gens.jsonl` at the same time (duplicate or interleaved records) and both write `DONE`. It also downloads the 27B weights twice.
- **Fix:** in `resubmit`, for the strong tier:
  - skip THINK as `chain` does, and submit the 27B job if either `runs/qwen3.8-27b/DONE` or `runs/qwen3.8-27b-think/DONE` is missing;
  - check `GEN_DONE` rather than `DONE` when `PA_STRONG_SCOPE=gen`. Otherwise every model is resubmitted with a 42-minute download for nothing.
  - Optionally, make `paperA_strong.sbatch` refuse `M=qwen3.8-27b-think`.

### 4. MINOR: race between the `gate` stage and the frozen build job

- **Where:** `pace/paperA_submit.sh:99-108`.
- **What happens:** the stage only checks for the `BUILD_DONE_*` markers. The frozen `paperA_build.sbatch` writes `BUILD_DONE_eval` and then runs `build gate`. If D1's `gate` runs in that window, or the frozen job died between the two steps:
  - D1 writes its gate, and the frozen job then overwrites it with the failed 100-game gate, which has no `deviation` key; or
  - no `data_gate_frozen_k100.json` is ever saved, even though the note says one is kept.
- **Effect:** GPU jobs would refuse to start (they check `n_games` and the `deviation` key), so the cost is confusion, not corruption.
- **Fix:** require that no PA67-build job is in `squeue` (or that the frozen build job id from `jobs.txt` is no longer active), and that the frozen `data_gate.json` exists before moving it.
- **Also:** if the 120-game gate fails, `py -m wf.paperA.build gate` exits 1 and `set -e` stops the script before the `jobs.txt` line is written. A failed gate goes unlogged; use `|| true` and log the result.

### 5. MINOR: the frozen `code/` checkout accepts the D1 gate

- **What happens:** once the D1 gate passes, the frozen helper in `code/` (538cd83) passes `gate_ok`. The frozen `run.py` does not check `n_games` or the `deviation` key. So someone running `code/pace/paperA_submit.sh smoke` or `chain` would score 100 games against a 120-game gate and could take over `smoke/qwen3-8b/` or `runs/qwen3-8b/`. Whichever commit writes `run_meta` first wins, and the other is refused.
- **Partial protection already in place:** `n_chain` shares `jobs.txt`, so once D1's minimal chain is submitted, a frozen chain is refused. Nothing protects the window before that, and nothing protects the smoke.
- **Fix (procedural, no code):** after the frozen build ends, make `code/` read-only or move its `pace/paperA_submit.sh` aside, and record that in the deviation note. Also apply `chmod -R a-w exec/<tag>`; nothing currently enforces the "immutable" in "immutable per-tag dir".

### 6. MINOR: the exec-dir check can be satisfied by a symlink to `code/`

- **Where:** `pace/paperA_submit.sh:58-62`.
- **What happens:** `pwd -P` resolves symlinks on both sides. If `exec/<tag>` is a symlink to `code/` (or `code/` is checked out at the D1 tag behind such a link), the check passes and the deviation runs from `code/`.
- **Fix:** in the deviation branch, also refuse when `CODE == $(cd "${ROOT}/code" && pwd -P)`, and refuse when `${ROOT}/exec/${TAG}` is itself a symlink (`[[ -L ... ]]`).

### 7. MINOR: the think condition's audit is coupled to the other strong models

- **Where:** `parser_audit.py` export and certify.
- **What happens:** the reasoning condition's answers are in the same strong-tier audit as the three base models. `certify` fails the whole audit if any one model misses `MIN_PER_MODEL` or the agreement threshold. Reasoning outputs are the most likely to miss it, and that would leave Study 7 uncertified for Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B as well.
- **Conflict with the note:** the note says "a model's Study 7 is read only if an audit that sampled that model passed", which implies certification per model.
- **Fix:** either certify per model in the strong tier (pass if that model's rows meet the thresholds and the tier-level checks pass on the remaining rows), or say explicitly in the note that the coupling is intended.
- **Related:** the labeller sees the full reasoning trace, which very likely restates the goal, so "line hidden" is weaker for this stratum. Say so in the note.

### 8. MINOR: the generation-only readout omits one frozen readout

- **Where:** `analysis.py:394-399`.
- **What happens:** `generation_only` drops `greedy_shift_irrelevant_twins_WS`, which the frozen `study7_model` reports (lines 462-464), and its accuracy covers only the aligned and swapped lines. Every definition it does keep matches `unit_table`/`study7_model` exactly.
- **Fix:** add the WS greedy shift so the subset is the frozen block minus the score-based parts only.

### 9. MINOR (operational): single-card Gemma-4-31B is not proven, and the 13 h job has a start deadline

- **Gemma:** its only complete wave B run used two cards. In bf16 it needs about 62.5 GB on an 80 GB card, and the families gate's eager-attention agreement check adds memory. An out-of-memory failure would show up early in the gate and practice stage, so little is lost, but a fallback (two cards) is worth planning.
- **Deadline:** the 27B job's limit is 1.2 times (7.17 + 3.04) upper GPU-h, which rounds up to 13 h. With `--deadline=2026-12-16T21:00`, it must start by about 08:00 on 12-16 or it is never scheduled. Also confirm that coc-ice allows a 13 to 16 h walltime on ice-gpu.

## Checked and found fine

- **Strong job script and stage order:**
  - `paperA_strong.sbatch` gets `set -euo pipefail` through `paperA_env.sh`, so a failed gen stage stops the think and score steps.
  - Gen, think, score ordering and the markers are correct: score refuses without this tier's `GEN_DONE`; `DONE` is checked before loading the model; a failed scoring gate gives `DONE` with status `scoring_gate_failed`, then think gets `DONE` with `base_model_gates_not_passed`, then score reports "already DONE".
  - Prefetch with `HF_HUB_OFFLINE=0` set for that one command, and `weights_tag(think)` maps to the 27B download.
- **Submission:**
  - The `sub()` environment passes `PA_CODE`, `PA_WITH_THINK` and `PA_STRONG_SCOPE` through `--export=ALL` with no commas.
  - The time-limit calculation and the 16 h cap: `cost.json` includes the strong tier because `project` loops over `M.TIERS`.
  - The strong chain is four jobs (three GPU, one CPU analysis), each with `-A coc -q coc-ice --nice --deadline`.
  - The `active()`/`n_chain` parsing of `jobs.txt` is not upset by the new gate line.
- **Frozen definitions and paths:**
  - The `data_gate_ok` check that the gate covers the same number of games as the code (`n_games`); the gate written with 120 games and `deviation: D1`.
  - Per-tier audit and gate paths leave the minimal tier on `audit/` and `gates/parser_audit.json`.
  - The strong models' folders and `gates/<tag>.json` files cannot collide with the minimal tier's.
  - The cost rates match the note: 5520/43746, 17999/43746, and the parameter-scaled Gemma rate.
  - No tag is created anywhere.