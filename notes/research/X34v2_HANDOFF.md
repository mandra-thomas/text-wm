# X34 v2 handoff (updated 2026-12-14: execution pipeline added)

**Status: design package complete; owner decisions recorded (design §10, 2026-12-14); execution pipeline built (design §9). NOT frozen, nothing submitted, nothing run on a GPU, no score of any kind opened.**
Branch `research/X34-v2-design`. The cloud session continued the 2026-12-13 laptop draft (1d2507a). Steps 1 to 7 are
done, with the changes below. Owner decisions are listed in `X34v2_design.md` §10 and `X34v2_summary.md`.

**Push status.** Every push from the cloud session was refused with HTTP 403: the Claude GitHub App has no access to
the repository. That applied to `research/X34-v2-design` and to the fallback `claude/X34-v2-design`. If this file is
on the remote, a later push succeeded; otherwise the commits exist only in the cloud session.

## Where things are

- **Design:** `notes/research/X34v2_design.md` (supersedes the draft). Plain words: `notes/research/X34v2_summary.md`.
- **Predictions with label probabilities:** `X34v2_design.md` §2.2, committed before any v2 data. It was revised once,
  after the method review and still before any data: the first version is in 58fbe16, the revised one first appears in
  b466846. The SHA-256 of §2.2, from its heading line through the end of the "Scoring rule" paragraph (UTF-8, lines
  joined by newlines), is `544bedf276cb6b8263f1f98fcc68b022a54f3282303c67de9fb7206cf422ea4a`. No tag was created.
- **Reviews, saved as delivered:** `notes/research/review_X34v2_method_2026-12-14.md` (1 blocking, 6 major, 10 minor)
  and `notes/research/review_X34v2_impl_2026-12-14.md` (1 blocking, 2 major, 9 minor). Each finding is answered in
  `X34v2_design.md` §11.
- **Code** (`wf/research/x34v2/`):
  - `generator.py`: the MiniGrid 3.3.0 placement law and the reference.
  - `items.py`: the tail-gap builder (classes U, N0, I0, I1, with the notes line) and the cue report.
  - `analysis.py`: T2, T3, DN0, T3a, the gates, Holm, the outcome table and the R1 descriptive.
  - `power.py`.
  - The draft's `reference.py` was deleted: it assumed the wrong placement order.
- **Tests:** `tests/research/test_x34v2_*.py`, 40 tests, about 13 s on one CPU process.
- **Outputs:**
  - `notes/research/X34v2_analysis/dry_build_report.json`: builder audit of the final dry build; no model.
  - `notes/research/X34v2_analysis/power.json`.

## Reproduce (CPU)

```text
python3 -m venv .venv && .venv/bin/pip install numpy==2.2.6 scipy==1.17.1 PyYAML==6.0.3 requests tqdm pytest \
    minigrid==3.3.0 gymnasium==1.4.0
PYTHONPATH=$PWD .venv/bin/python -m pytest -q tests/research/
PYTHONPATH=$PWD .venv/bin/python -m wf.research.x34v2.items OUT --per-class 300 --tag dry
PYTHONPATH=$PWD .venv/bin/python wf/research/x34v2/power.py 1000 200 > power.json
```

## Main changes against the draft, and why

1. **A logging gap makes uncertainty possible.** The draft's U class cannot occur in v1's text format, because the
   7-by-7 view always settles the agent's four neighbours. v2 leaves the last four replies unrecorded, the same for
   every class.
2. **The reference follows the real generator.** MiniGrid places the agent first and keeps objects off the start's
   neighbours. In PutNextLocal it also rejects whole levels (an unreachable object, or an adjacent mission pair). The
   reference follows that law. It is checked against the real generator and against exact enumeration, and calibrated
   on built items with the engine's own outcomes.
3. **A notes line was added after the method review's blocking finding M1.** It lists the room's objects (no positions),
   states that the actions were random, and gives the view convention and room size. Without it, the aligned line
   revealed that X exists, which gave a rational positive goal shift on U.
4. **T2 and T3 are read on the standardized scale** (owner to confirm). The comparator is N0: settled, floor-only, and
   matched to U on tail actions and recorded steps. T3a, a baseline-adjusted version, and DN0, the sign of the shift on
   N0, are pre-specified. T1's label is v1's frozen reading.
5. **Gates:** G-complete, G-valid (v1's rule), G-gap (threshold raised above the cue-only AUC), G-unc and G-balance.
   G-cal is descriptive only.

## Licences

minigrid 3.3.0: the package metadata says MIT, while the LICENSE file in the wheel is Apache-2.0. gymnasium 1.4.0: MIT.

## Execution pipeline (2026-12-14)

Design §9 describes it; code in `wf/research/x34v2/` (`score.py`, `prompt_variants.py`, `build_gate.py`,
`t1_crossed.py`, `readout.py`, `cost.py`) and `pace/x34v2_*` (config, install script, CPU/smoke/score job scripts, the
submit helper). Tests: `tests/research/test_x34v2_score.py` (fake scorer, about 10 s) and
`tests/research/test_x34v2_pipeline.py` (tiny real builds and the readout end to end, about 1 minute). The
pipeline review is `review_X34v2_pipeline_2026-12-14.md`, answered in design §11.3.

Coordinator sequence (after the owner's approval, a freeze tag on this branch, and a ledger reservation). The tag name
must match `research-X34v2-design-frozen-*`; every job refuses any other HEAD or a dirty tree.

```text
# laptop: deploy by bundle, as v1 did
git bundle create /tmp/X34v2.bundle research/X34-v2-design --tags
scp /tmp/X34v2.bundle ice:/storage/ice1/2/1/gmat3/research/X34v2/
# ICE login node
mkdir -p /storage/ice1/2/1/gmat3/research/X34v2 && cd /storage/ice1/2/1/gmat3/research/X34v2
git clone X34v2.bundle code && cd code && git checkout research-X34v2-design-frozen-<DATE>
bash pace/x34v2_install_cpu_env.sh                 # once: MiniGrid env (serve2 has no minigrid; checked 2026-12-14)
pace/x34v2_submit.sh prep                          # builds (U 2000, I0/I1 600) -> Gate B -> tokcheck per file -> smoke
#   optional: X34V2_PER_CLASS=<U quota> X34V2_PER_CLASS_SETTLED=<I0/I1 quota> pace/x34v2_submit.sh prep
#   if the gate job exits 2 (no gate written) or fails its shared block: fix, then  pace/x34v2_submit.sh regate
python3 -c 'import json; g=json.load(open("/storage/ice1/2/1/gmat3/research/X34v2/gates/smoke_gate.json")); print(g["pass"], {m: (v["pass"], v["gpu"], v["rates"]) for m, v in g["models"].items()})'
/storage/ice1/2/1/gmat3/envs/serve2/bin/python -m wf.research.x34v2.cost --root /storage/ice1/2/1/gmat3/research/X34v2
X34V2_SCORE_TIME=H:MM:SS pace/x34v2_submit.sh score   # one GPU job per smoke-passing model + readout (afterany);
#   runs in order: v2core (R1+R2) x4_designed v2ext (R2) x4_crossed x3_designed x3_symmetric (config SCORE_RUNS)
#   subsets: X34V2_RUNS="v2core x4_designed v2ext" X34V2_MODELS="qwen3-8b llama3.1-8b" X34V2_SCORE_TIME=... ... score
#   (the plain run v2 is refused: v2 is scored only as v2core and v2ext)
X34V2_ROBUST_TIME=H:MM:SS pace/x34v2_submit.sh robust # v2rob under notes_reworded and fewshot_gap: tokcheck per variant,
#   one GPU job per model and variant after that model's primary jobs, readout of primary + robustness
#   stopped by the time guard: X34V2_RESUBMIT=1 (same runs and models) ... score   (decided on status.json only)
X34V2_FINAL=1 pace/x34v2_submit.sh readout         # only after the last resubmission; reads robustness when scored
```

Extra item files (for example the τ uncertain class from `research/X3-v2-tau`), without code changes:
`pace/x34v2_submit.sh extra NAME /abs/path/items.jsonl PLAN ANALYSIS` (PLAN a named plan or an inline one such as
`u=aligned|swapped|absent;n0=aligned|swapped|absent;*=absent`; ANALYSIS `v2`, `v1x3`, `v1x4` or `none`), then
`X34V2_RUNS=NAME X34V2_MODELS="..." X34V2_SCORE_TIME=... pace/x34v2_submit.sh score`. A new prompt variant, once filled
in `prompt_variants.py` and re-frozen: `X34V2_VARIANT=<name> pace/x34v2_submit.sh tokcheck RUN`, then score with the same
variable.
