# EXP2 (NGC4666) runbook: from the freeze to the committed results

Design: `EXP2_nongoal_controls_4666.md` (this folder; "the note"). Implementation: `wf/research/ngc/`, `scripts/ngc_*.py`,
`pace/NGC4666_{smoke,core,bracket}.sbatch` with the shared body `pace/_ngc4666.sh`, its guard `pace/_ngc4666_guard.sh`
and the job chain (`wf/research/ngc/chain.py`, called by `pace/ngc4666_chain_submit.sh`). Implementation report and
the owner decisions still open: `EXP2_IMPLEMENTATION_REPORT.md`. The note's implementation clarifications 20 to 26
state the rules the chain, the guard and the rescore follow.

Paths below are written relative to placeholders, never to a user's home:
- `$ARCHIVE`: the local run archive (`text-wm-runs-archive/`).
- `$SCR`: the study's folder on the cluster's scratch storage.
- `$NGC_OUT`: the study's output root on the cluster (for example `$SCR/NGC4666`). **One folder for the whole study**:
  the runner's budget stop sums every job log under it, smoke included.

Every step that produces a score runs from a clean checkout at an annotated tag named `research-paperA-EXP2-<label>`
(A1, A2 and every logged-deviation tag follow this pattern). The guard refuses a job unless the tag's name matches it,
the tag is annotated, HEAD is its commit with no tracked change, and A1 (and for core and bracket jobs A2) lies inside the
checkout, is tracked at the tag and has its SHA-256 written in the note at the tag. Never check out another commit in a
checkout that has queued or running jobs; use a separate worktree.

---

## 0. Before the freeze tag (owner and main session)

1. **Owner decisions** (listed in `EXP2_IMPLEMENTATION_REPORT.md`): section 12 item 2 (cached routine offered or plain
   only), section 12 item 3 (zones ±0.25 and level 98.33%), and the response to "Mock-score reading rates (2026-12-20,
   calibrated mock): met in the three core models, not in Ministral-3-8B" in the note (Ministral-3-8B only). Write the decisions into the note (and its revision record if any rule changes);
   if a rule changes, rerun `scripts/ngc_mock_rates.py` and the test suite and replace the rates section.
2. **Cluster-only checks** (section 11 "Builder equality"; CPU is enough, but the serve2 stack and the pinned tokenizers
   are needed, so they run on the cluster). They must all pass before the freeze tag.
   - Make a wave B checkout in a separate worktree:
     `git worktree add $SCR/waveb de8312fdaf63f74bef290cefc8d7586f03545494`.
   - Download the four pinned tokenizers (and, to save GPU time later, the weights; step 2) into `$NGC_HF_CACHE`.
   - For each model tag (`qwen3.5-9b`, `qwen3-8b`, `llama3.1-8b`, `ministral3-8b-it`; Ministral is checked even though
     M4 is decided later, because the check must precede the freeze):
     ```
     RUNS_DIR=$SCR/fix12_runs HF_HUB_CACHE=$NGC_HF_CACHE HF_HUB_OFFLINE=1 \
       python scripts/ngc_builder_equality.py --waveb-root $SCR/waveb --level tokens --model <tag> \
       --hf-cache $NGC_HF_CACHE --stored-tokens $SCR/rescore_tokens --out builder_equality_tokens_<tag>.json
     ```
     `$SCR/fix12_runs` holds `rq12_transitions_s0..s2` (archive `text-wm-fix12/runs`); `$SCR/rescore_tokens` holds
     `serve2_qwen3-8b.json` and `serve2_llama3.1-8b.json` (archive `ice_scratch_mirror/text-wm-fix52/runs/rescore_tokens`).
     Exit 0 is required. What each run checks:
     - **Token-level builder equality**: prompt, candidate and Yes/No token-id lists of conditions 1 to 3 (both readouts)
       and of the competence set, NGC4666 encoder against the wave B encoder at `de8312f`, identical for every item.
     - **Stored token-id comparison** (Qwen3-8B and Llama-3.1-8B): the same lists against the digests the wave B
       rescoring check stored.
     - **Ministral two-date render** (Ministral-3-8B): every NGC4666 prompt (14 conditions, both readouts) rendered with
       the template date fixed to two dates must give identical token ids, and no prompt may contain "The current date"
       or "Le Chat". The date is fixed by patching `datetime` in `transformers.utils.chat_template_utils`; because a
       patch that silently stopped working would make the two renders identical and pass vacuously, the check also
       renders a probe template that prints `strftime_now` under both dates and requires each date to appear
       (`two_date_patch_positive_control` in the output). If that control fails on transformers 5.23, fix the patch
       before the freeze.
   - Copy the four JSON outputs into `EXP2_cluster_checks/` beside the note with a `SHA256SUMS`, and add one line per
     model to the note's builder-equality record. Remove the wave B worktree afterwards (ask before deleting anything
     else on the cluster).
3. **Tests** on CPU: `python -m pytest -q tests/test_ngc_*.py tests/test_sizes.py tests/test_rq1v.py tests/test_rq1.py`
   (with `NGC_RUNS_DIR=$ARCHIVE/text-wm-fix12/runs` so the whole-sample builder test runs). Expected: all pass except the
   one strict expected failure that names the reading-rate shortfall (unless the owner's decision changed it).
4. **Freeze**: in the freeze commit, set section 12 items 2 and 3 as decided in `wf/research/ngc/params.py`:
   `FROZEN_G5_CACHED_ROUTINE` (`"offered"` or `"plain_only"`), `FROZEN_ZONE_BOUNDS` (e.g. `(-0.25, 0.25, 0.75, 1.25)`)
   and `FROZEN_DECISION_LEVEL` (one number, e.g. `1 - 0.05/3`). While they are `None` every job and the analysis
   refuse to start. Rerun the tests of step 3 with them set (the tests set their own values, so they must still pass),
   commit and push, then the annotated tag the note names. From here on the design, gates, margins and analysis do
   not change.

## 1. Addendum A1 (after the freeze, before any smoke job)

1. The owner fixes B (GPU-hours) and M4 (`included` or `excluded`).
2. Write the parameter file, e.g. `EXP2_addenda/NGC4666_A1.json` beside the note:
   ```json
   {"study": "NGC4666", "B_gpu_hours": <B>, "M4": "<included|excluded>"}
   ```
   Nothing else: section 12 items 2 and 3 live in `params.py` since the freeze, and a file that carries
   `g5_cached_routine`, `zone_bounds` or `decision_level` is refused. Check it loads:
   `python -c "from wf.research.ngc.params import load_params; print(load_params('<file>'))"`.
3. Append "Addendum A1" to the note (B, M4, date, and the file's SHA-256 from `shasum -a 256 <file>`, written out in
   full: the guard looks for it in the note at the tag), commit the note and the file together, push, annotated tag
   (e.g. `research-paperA-EXP2-A1-<date>`). Reserve B in the GPU ledger (`ledger.py reserve NGC4666 <B>`).

## 2. Weights (CPU, no GPU time)

On a login or data-transfer node, download each needed model at its pinned revision into `$NGC_HF_CACHE`
(revisions in `wf/research/ngc/params.py::MODELS`), e.g.
`huggingface-cli download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --cache-dir $NGC_HF_CACHE`.
Jobs run offline. Set `NGC_NODE_LOCAL=1` to copy the model's folder to node-local disk at job start (recommended when
the shared storage is slow or near its quota; the copy is charged to the job's time).

## 3. Smoke run and addendum A2

Common variables (export once per shell; pass to sbatch with `--export=ALL`, never `--export=ALL,VAR="a,b"`):
```
export NGC_PARAMS=<checkout>/notes/research/paperA_cpu/designs/EXP2_addenda/NGC4666_A1.json
export NGC_OUT=$SCR/NGC4666 NGC_RUNS_DIR=$SCR/fix12_runs NGC_HF_CACHE=$SCR/hub SERVE_ENV=$SCR/serve2
export NGC_TAG=<A1 tag>
```
1. Smoke every model of the largest tier of the A1 ladder (three core models, plus `ministral3-8b-it` if M4 is
   `included`), one after another, through the chain (from the checkout, on a login node, with the variables above):
   `python -m wf.research.ngc.chain start --phase smoke`.
   The chain submits the first smoke; each job, at its end, calls the chain, which submits the next (see "How the
   chain proceeds" in section 4). `python -m wf.research.ngc.chain status --phase smoke` prints every step's status.
   Each scores 50 items × 14 conditions × 2 readouts plus 20 successes: 2,160 sequences, plus 840 if the cached routine
   is offered (G5). At the 0.6 s budget pace that is about 0.36 to 0.5 GPU-h plus 0.25 h loading per model: about
   1.8 GPU-h for three models and 2.4 for four (0.9 and 1.2 at 0.08 s).
   Exit 2 = G0 failed before any score: the chain stops; fix the cause (a logged deviation if code changes) and smoke
   again.
2. Summarise (CPU, prints no contrast):
   `python -m wf.research.ngc.runner --job smoke-summary --params $NGC_PARAMS --out $NGC_OUT > NGC4666_smoke_summary.json`.
   It reports, per model, the smoke status (G0), the median yes/no mass per condition, the plain and cached paces (mean
   and per-item median), G5 if offered, and then the tier chosen by the tier rule with every tier's projected cost.
   Look at nothing else in the smoke scores.
3. **Tier.** If `tier` is null (tier 1 exceeds B) or any model's smoke failed G0, nothing is queued and the design
   returns for a decision. Otherwise compare the summary's `smoke_gpu_hours` (from the job logs) with the GPU ledger's
   record of the smoke jobs; the ledger is the record of B, and a disagreement is resolved before going on.
4. Write A2: the summary's fields `study`, `tier`, `pace_s`, `g5_pass`, `smoke_gpu_hours`, `g0_pass` into
   `EXP2_addenda/NGC4666_A2.json` (the full-run jobs refuse an A2 whose tier differs from the tier rule's), append
   "Addendum A2" to the note (G0, median masses and any mass flags, paces, G5, tier and projected cost, and the A2
   file's SHA-256 written out in full, which the guard checks: nothing else), commit the note and the file together,
   push, annotated tag (e.g. `research-paperA-EXP2-A2-<date>`). Set `NGC_TAG` to this tag and `NGC_A2` to the file.

## 4. Full run

Order fixed by section 7: core jobs one after another in the order Qwen3.5-9B, Qwen3-8B, Llama-3.1-8B, then
Ministral-3-8B if the tier includes it; then, in a bracket tier, the bracket jobs in the same order. The chain enforces
it (no `--dependency` chains, no parallel jobs):
```
export NGC_A2=<checkout>/notes/research/paperA_cpu/designs/EXP2_addenda/NGC4666_A2.json NGC_TAG=<A2 tag>
python -m wf.research.ngc.chain start --phase full
python -m wf.research.ngc.chain status --phase full      # any time; reads the status files, submits nothing
```

**How the chain proceeds** (clarification 22). Exactly one NGC4666 job runs at a time; each holds a lock file
(`active.json`) in `$NGC_OUT`, and a second job refuses to start (exit 6). A background thread refreshes the lock every
minute, model loading included, and before every item the job checks that the lock is still its own; a job whose lock
was taken over stops at once (exit 6) without writing a status. `chain start` (every phase) refuses while `squeue`
lists any NGC4666 job of yours (job names `ngc4666-*`, pending or running) or when `squeue` cannot be read: wait for
the queued job (its hook continues the chain) or cancel it first. Never run `chain start` beside a live chain. Each job's wall time is the script's default
or `floor(60 x (B - study GPU-hours))` minutes, whichever is smaller; the job stops cleanly before it, leaving
min(600 s, 10% of the wall time). At its end the job calls the chain with its exit code:
- 0 (complete): the next step is submitted. Record the job's GPU-hours in the ledger
  (`ledger.py actual NGC4666 <h> --jobs <id>`) from the scripted monitoring, not an agent polling the queue.
- 5 (clean stop before the wall time): the same step is resubmitted; it resumes from its per-item checkpoint.
- 3 (budget cap B reached): every remaining step is marked "not run (budget)" and nothing more is submitted. The
  scope rule of section 7 applies at analysis.
- 2 (G0 failed): the chain stops; the run is over.
- 4 (job over 1.5 times its projection): the chain stops. Read the job's `.out`/`.err` and `job_log.jsonl` for an
  infrastructure fault, **without opening `scores.jsonl`**, then `chain start --phase full` resubmits the step (it
  resumes; there is no second overrun stop, clarification 21; B stays a hard cap).
- 6 (lock held by another job), any other exit, or a job killed at its wall time or by a node failure (which never
  reaches the chain hook): the chain stops. Check that no NGC4666 job is running (`squeue`), inspect, then
  `chain start --phase full`; a killed job's lock expires 30 minutes after its last refresh (`chain start` refuses anyway while a job is queued).

**Minimum budget for a step.** The chain submits a step only if the remaining budget covers the step's load time
(0.25 h) plus one scoring unit (one item under all the job's conditions, at the model's smoke pace) plus the clean-stop
margin, rounded up to whole minutes (for example 17 minutes for a core or bracket step at 0.5 s per sequence; a smoke
step needs the load time plus the margin, also 17 minutes). Otherwise that step and every later step of the phase are
marked "not run (budget)" (the chain log names the step, the remaining and the needed hours) and nothing is
submitted.

**GPU-hour estimates** (projected study cost = smoke + full run + rescore reserve + 25% overrun allowance, the tier
rule of section 7; the measured smoke pace replaces these):

| Ladder | Tier | Full run at 0.6 s per sequence | Study cost at 0.6 s | Full run at 0.08 s | Study cost at 0.08 s |
|---|---|---|---|---|---|
| M4 included | 1: 3 core models, sample, conditions 1-11 | 27.5 | 46.0 | 4.3 | 8.0 |
| M4 included | 2: + Ministral-3-8B | 36.7 | 57.4 | 5.8 | 9.8 |
| M4 included | 3: 4 models, sample, 1-14 | 47.2 | 73.3 | 8.0 | 13.2 |
| M4 included | 4: 4 models, all items, 1-14 | 133.2 | 202.3 | 19.5 | 30.4 |
| M4 excluded | 1: 3 core, sample, 1-11 | 27.5 | 45.4 | 4.3 | 7.7 |
| M4 excluded | 2: 3 core, sample, 1-14 | 35.4 | 57.9 | 6.0 | 10.4 |
| M4 excluded | 3: 3 core, all items, 1-14 | 99.9 | 160.0 | 14.6 | 24.0 |

The full-run column includes 0.25 h of loading per job, so it is slightly above the note's section 7 table, which
excludes loading. Per job at 0.6 s: core 8.9 h on the sample (53,478 sequences) and 25.8 h on all items (154,854);
bracket 2.4 h and 7.0 h (14,346 and 41,994). The core script asks for 12 h and the bracket script for 8 h; a job that
stops cleanly before its wall time and the chain resubmits it; it resumes from its per-item checkpoint (it remains the
same job; its extra loading is covered by the overrun allowance).

**G2 rescore** (section 6 G2 end point; clarification 23), at most once per model:
1. After the main phase is finished (every step complete, budget-stopped or not run), on the CPU, compute the gates
   and G2 only, without any estimand: `python -m wf.research.ngc.analysis --g2-only --params <A1> --a2 <A2> --out
   <copy of $NGC_OUT> --stored-root ... --metrics g2_only.json` (the other arguments as in section 6). A rescore is
   considered only for a model whose G2 failed in a way the design attributes to a fault.
2. Fix the fault under the re-tag rule: a logged deviation in the note, committed under its own annotated tag (named
   `research-paperA-EXP2-<label>`, e.g. `research-paperA-EXP2-D1-<date>`, or the guard refuses it); set `NGC_TAG` to it.
3. `python -m wf.research.ngc.chain start --phase rescore --model <m> --deviation <that tag or note anchor>`. It writes
   the rescore record `$NGC_OUT/rescore_<m>.json` (model, deviation, projection, hours spent before) and queues
   `core_<m>_r1` and, in a bracket tier, `bracket_<m>_r1` under the same root, so their hours count against B. It is
   refused while a main step is unfinished, without `--deviation`, and for a second rescore of a model. A rescore job
   whose projection exceeds the remaining budget is marked "not run (budget)" before scoring (the model is then not
   assessable). The analysis reads that model from its `_r1` jobs only and reports it as `rescored`; the first
   scoring stays on disk, unanalysed. Copy `rescore_<m>.json` off with the rest of `$NGC_OUT`.

## 5. Copy-off and SHA256SUMS

1. On the cluster, after the last job:
   `cd $NGC_OUT && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS`.
2. Copy the whole folder to `$ARCHIVE/paperA_gpu/NGC4666/` with the archive's checksum copy-off script (or `rsync -a`
   followed by the next step), and copy the `.out`/`.err` logs of every NGC4666 job beside it (`logs/`).
3. Locally: `cd $ARCHIVE/paperA_gpu/NGC4666 && shasum -a 256 -c SHA256SUMS` must report every file OK. Keep the
   verification output beside it. Do not delete anything on the cluster without asking.

## 6. Analysis and recompute (CPU)

From a checkout at the A2 tag:
```
mkdir -p notes/research/paperA_cpu/NGC4666_analysis
RUNS_DIR=$ARCHIVE/text-wm-fix12/runs python -m wf.research.ngc.analysis \
  --params <A1 file> --a2 <A2 file> --out $ARCHIVE/paperA_gpu/NGC4666 \
  --stored-root $ARCHIVE/ice_scratch_mirror/text-wm-fix52/runs \
  --rq1-score $ARCHIVE/text-wm-fix12/runs/rq1_score \
  --metrics notes/research/paperA_cpu/NGC4666_analysis/NGC4666_metrics.json \
  --per-item notes/research/paperA_cpu/NGC4666_analysis/NGC4666_per_item.jsonl
python scripts/ngc_recompute.py --per-item .../NGC4666_per_item.jsonl --metrics .../NGC4666_metrics.json --with-ci \
  > notes/research/paperA_cpu/NGC4666_analysis/NGC4666_recompute.txt
```
The analysis applies every gate first (G0 whole run; fingerprint, G1, G2 and an incomplete core job per model; G1b
per two-candidate readout; G4 per yes/no contrast; an incomplete bracket job per model's bracket readings) and gives
"not assessable" for exactly that scope. The recompute must exit 0 (every primary estimate and interval agrees).
`--rq1-score` is the run the frozen sample was drawn from (`EXP2_sample/draw_items.py`); the reproduction check it
feeds is descriptive and changes no reading.

## 7. What to commit (one results commit, by the main session)

The results note reports, besides the readings:
- **Every model separately**, every contrast with its reference named, failed gates as "not assessable" with the
  scope of section 6, and any rescored model marked as rescored with the deviation's reference.
- **The predictions of section 9 set against the readings** (tier-1 reference effect and neutral split; the
  uncontrolled assertion share of Qwen3-8B "full" and Llama-3.1-8B "partial"; the balanced role residual; no prediction
  for Qwen3.5-9B and Ministral-3-8B), each marked met, not met or not assessable.
- **Known, partly known and new** (section 9): every re-measurement labelled as such, with the stored value beside it,
  never presented as confirmatory or independent evidence; partly known estimands as secondary.
- **"About zero"** always as "within ±0.25 of the reference effect (±… nats)" with the model's own nats bound and the
  standardized effect (section 8), never as "no difference".
- **The order breakdown** of the role residual (X first against Y first; section 3), as a secondary breakdown.
- **Compute** (section 7): the tier chosen and its projected cost, the smoke paces (mean and per-item median; routine
  used), every job's GPU-hours from the ledger and the in-job total, the study total against B, and any job stopped
  (overrun, time, budget) or not run.

- The results note (every model reported separately; every contrast names its reference; failed gates reported as
  "not assessable").
- `NGC4666_analysis/`: the metrics JSON, the per-item file (the recompute reads it; compress it if it is large and
  say so), the recompute output, the smoke summary, a copy of the run's `SHA256SUMS`, and a `SHA256SUMS` of the
  analysis folder itself.
- Addenda A1 and A2 and their JSON files were committed at their own tags; the cluster-check outputs at the freeze.
- Then rebuild the registry (`scripts/registry.py`) and commit it.
- Never stage `CLAUDE.md`; no usernames or absolute paths in any committed file.
