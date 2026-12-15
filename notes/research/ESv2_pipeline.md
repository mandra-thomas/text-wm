# ES-v2 on PACE ICE: the operational pipeline

**Status (2026-12-14).** Implemented, unit-tested on CPU, reviewed once by an independent reviewer ("ready after
fixes"), and fixed (section 12). **Not frozen; nothing has
been submitted or run on a GPU.** The scientific design is [ESv2_design.md](ESv2_design.md); this note describes
how it runs. Its hypotheses, estimands, margins, gates, outcome rows and planted-learner acceptance rule are
unchanged by this pass, except for the decisions listed in section 9, each of which is recorded with its reason.
Submission is the coordinator's job. It starts at a `research-ESv2-design-frozen-*` tag, after the owner's approval
and a ledger reservation.

## 1. What runs, in order

The design's order (section 8) becomes six kinds of jobs. Each job reads the gate files written by the jobs before
it. If an upstream gate is absent or failed, the job refuses to work.

| Step | Job | Hardware | What it does | Gate written (under `$R/gates/`) |
|---|---|---|---|---|
| 1 | `ESv2_prep.sbatch`, `STAGE=pilot` | CPU, 16 cores | runs the unit tests; builds the probe file and checks its hash against the committed `ESv2_probes.sha256`; generates the pilot data (null arm, 4 seeds, 80,000 episodes each) | `data_pilot.json` |
| 2 | `ESv2_pilot.sbatch`, `SIZE=40000` | 1 GPU | **the smoke**: 4 null-arm runs at 40,000 episodes, scored on the neutral line only, adapters deleted; applies the pilot rule | `pilot_n40000.json`, `timing_pilot_n40000.json`, `pilot.json` |
| 2b | `ESv2_pilot.sbatch`, `SIZE=80000` | 1 GPU | only if step 2 failed its rule: the same at 80,000 episodes | `pilot_n80000.json`, `pilot.json` |
| 3 | `ESv2_prep.sbatch`, `STAGE=main` | CPU | only after a passing pilot decision: runs the tests again, checks the probe file, generates the version's data at the chosen size | `data_main.json` |
| 4 | `ESv2_main.sbatch` × shards | 1 GPU each | trains every planned (seed, arm) run, scores it on the neutral line, and keeps its bfloat16 adapter with a SHA-256 | (run folders, `runs/END_shard*.json`) |
| 5 | `ESv2_gateE.sbatch` | CPU | computes Gate E from the null arm's neutral scores; writes its hash, then the file, once; writes the adapter manifest; exits 10 if part 1 failed, which cancels step 6 | `gate_E.json`, `gate_E.json.sha256` (or `gate_E_status.json`) |
| 6 | `ESv2_score.sbatch` | 1 GPU | scores the aligned and other lines. It refuses unless Gate E exists, matches its hash and passed part 1; it re-checks each adapter's hash and re-scores all 204 neutral probes per run against the stored ones | (`goal/` folders) |
| 7 | `ESv2_analysis.sbatch` | CPU | reads the gates first, then routes the outcome rows of every block with their qualifiers, nulls included, using the frozen Gate E | `analysis/job_<id>/ESv2_metrics.json`, `ESv2_report.md`, `SHA256SUMS` |

The output root is `$R = /storage/ice1/2/1/gmat3/research/ESv2`. Under it:
- the code is a clean checkout at the freeze tag, in `$R/code`;
- the probe file is `$R/probes/ESv2_probes.jsonl`;
- the data files are under `$R/data/<arm>/`, listed in `MANIFEST_pilot.json` and `MANIFEST_main.json`;
- the pilot runs are in `$R/pilot/n<size>/null/seed<s>/`;
- the main runs are in `$R/runs/n<size>/<arm>/seed<s>/`;
- the goal-line scores are in `$R/goal/<arm>/seed<s>/`;
- each analysis is in `$R/analysis/job_<id>/` (a continuation never overwrites the first chain's analysis);
- the logs are in `$R/logs/`, and `$R/jobs.txt` is the one submission log.

## 2. Data

`wf/research/esv2/gendata.py` writes one file per (arm, seed, size). Each line holds the text and the supervised
character spans of one episode. The episodes come from `data.episodes`, the cloud design's generator, unchanged, and
are rendered with the seed's sensor names (`data.render`). Arms with the same generator share task lines, layouts and
the player's random numbers up to the step-6 draw: null with coupled, legitimate with both. Arms with different
generators do not, because the layout draw depends on the generator (review finding 9). No primary test pairs arms
across generators; all arms of a seed share the sensor weights, names, decisive object, LoRA initialisation and batch
order.

The validation set has 1,000 episodes per run. They come from the stream `10,000 + seed` but use the same seed
design: the same sensor names, weights and decisive object.

A run uses the first `n` lines of its file. So the pilot's 80,000-episode files also serve its 40,000-episode runs.

Every file is plain text, so its bytes and SHA-256 depend only on its content. The manifest records:
- the SHA-256 of every file;
- the seed's design, including the log weights of the primary sensors that the exposure test reads;
- the matched-pattern support counts (`data.support`), which the report summarises.

The GPU runner refuses a file whose hash differs from the manifest's. Generating the data on CPU before any GPU job
starts saves about 40 seconds of GPU time per run. The cloud draft had measured 19 seconds for 20,000 episodes.

## 3. Training

The training uses DR3's certified recipe D3, run by **DR3's own training loop**:
- the loop is `wf.research.dr3.run.train`, imported unchanged together with `dr2`, `dr3` and `fam`, which were copied
  byte for byte from `origin/research/DR3`;
- each arm is trained directly from Qwen3-1.7B-Base, at FAM's pinned revision, fetched per job to node-local disk and
  SHA-256 checked, as in DR3 and DR3p;
- LoRA has rank 32 on every linear layer; the learning rate is 3e-4; the batch is 64; there are two epochs, with a
  cosine schedule and 3% warm-up;
- the batch order comes from the stream `[seed, 5, 1]`, and the LoRA initialisation uses `torch.manual_seed(seed)`. So
  the arms of a seed share the starting weights and the batch order.

At 40,000 episodes a run has 1,250 steps; at 80,000 it has 2,500.

`wf/research/esv2/run.py` differs from `dr3.run.main` in four ways, and only these. It reads the pre-generated data
file and checks its hash. It does no checkpoint scoring. It converts the final adapter to its kept bfloat16 copy
first, reloads the base model with that copy, and scores THAT model on the neutral line only, on its own seed's 204
probes; so the neutral levels used by Gate E and the goal lines scored later come from the same artifact (review
finding 1). The in-memory float32 model is also scored on the neutral line as a diagnostic of the bfloat16 rounding
(`scores_neutral_f32.jsonl`; the agreement is in `run_meta.json`, `bf16_roundtrip`; never analysed). It writes
`adapter.sha256` for the kept bfloat16 adapter (pilot runs delete their adapters after scoring).

Resume is checked before the data are read or the model is loaded. A run resumes at three points:
- after a saved adapter, where it goes straight to scoring;
- after complete scores, where it only finishes;
- otherwise from the start. A run takes about 9 to 17 minutes, so checkpointing inside a run is not worth it.

Each run is a separate process, which isolates runs from each other, as in DR3. A job's loop runs seeds in the
pre-listed order and the arms of a seed in one block. It starts a seed only if all of that seed's runs fit before the
job's end, with a factor of 1.3 (DR3 used 1.15; main runs may land on another GPU type than the pilot's, review
finding 13) and two minutes of margin. The time estimate starts from the pilot's longest measured
run. A failed run gets one in-place retry; three failed runs stop the job.

## 4. Scoring order and Gate E (design section 5, review finding 10 of the method review)

The probe file is built by `python -m wf.research.esv2.study probes`, and its hash is committed in
`notes/research/ESv2_probes.sha256`. It holds, for every pilot and main seed, the 204 probes rendered under the three
task lines: aligned, other and neutral. Each probe carries the exact success probability under every arm and line.
These are written with nine significant digits, so that the bytes do not depend on the machine's floating-point
summation order.

The sequence of scoring and gating is as follows:
1. At the end of training, every model is scored on the **neutral line only**.
2. `study gate-e` computes Gate E from the null arm's neutral files alone. It writes `gate_E.json`, then its SHA-256.
   It records the hashes of the neutral files it read, and the seeds it used. It never recomputes the gate.
3. Only then does `score goal` score the aligned and other lines, and only if part 1 passed. If part 1 failed, Blocks I
   and II are "not testable" and no goal line is ever scored. If part 2 or 3 failed, the goal lines are still scored,
   because the attenuation and exposure tests are still read. The settlement contrast then reads "not testable".
4. The goal-line job re-scores all 204 neutral probes per run with the same bfloat16 adapter and compares them with
   `scores_neutral.jsonl` (median absolute difference at most 0.25, 95th percentile at most 1.0, mean at most 0.15;
   W8's tolerance without its Pearson criterion, which ESp showed fails from bfloat16 grid steps alone on low-spread
   probe sets; review finding 1). Only batch composition differs between the two scorings, so a failure means a wrong
   adapter or a broken load. A failed run is marked `repro_failed`, and only that arm's record for that seed is left
   out; the per-arm tests are one-sample over seeds, and Block III uses the seeds common to its three arms.

The scorer, `score.score_rows`, does the computation of B's frozen scorer on the pre-rendered prompts: the
log-probability of the success reply minus that of the failure reply, each summed over the reply's tokens. A CPU test
with a tiny model checks it against a direct computation; that test runs where torch is installed, that is, in the ICE
prep job.

## 5. Analysis

`study analysis` reads every gate. A stopped pilot reads E.0. An absent Gate E, or a failed part 1, writes that state
and no test. Testability always comes from the frozen, hashed Gate E; a recomputation on the analysed null records is
reported only as descriptive (review finding 2). Otherwise the analysis does the following:
- It builds per-seed records from the neutral and goal files: the goal effect $G$ and the neutral level $N$ per cell,
  and the seed's log weights.
- It routes the outcome rows with the design's own code (`analysis.route`). This covers K1, Gate E, K3, K4, the
  four-test family with Holm and the equivalence tests, the adjusted contrast and the curvature qualifier, Block II and
  the joint statement.
- It routes Block III (the both arm, secondary) in the full version.
- It adds secondary quantities: retention per arm, per-cell means of the goal effect, level and probability shift
  against the exact values, the attenuation slope and settlement contrast per layout, the evidence-use slope per arm,
  and the median data support.
- It scores predictions P1 to P6 mechanically.

It states any reduction in seeds per arm. It writes `ESv2_metrics.json`,
`ESv2_report.md` and `SHA256SUMS`. Per the archive rule, they are to be committed as `notes/research/ESv2_analysis/`.

## 6. Commands (coordinator only)

```bash
# once, on the ICE login node, after the freeze tag exists on GitHub:
mkdir -p /storage/ice1/2/1/gmat3/research/ESv2 && cd /storage/ice1/2/1/gmat3/research/ESv2
git clone <repository URL> code && cd code && git checkout research-ESv2-design-frozen-<date>
# the timing and competence smoke (section 7):
pace/research/ESv2_submit.sh smoke
pace/research/ESv2_submit.sh status                    # read the gates; submits nothing
# only if the 40,000 pilot failed its rule:
pace/research/ESv2_submit.sh pilot80
# a pilot step that ended without a verdict (infrastructure, failed prep, time guard): its one continuation
pace/research/ESv2_submit.sh pilot-retry 40000          # or 80000
# the main study, ONLY after the owner has seen the smoke's readout and chosen a version (no default; section 8):
ESV2_PLAN=<detection|minimal|full> ESV2_SHARDS=<1-8> pace/research/ESv2_submit.sh main
# the one continuation (infrastructure failure or the time guard), after every earlier job has ended:
ESV2_SHARDS=3 pace/research/ESv2_submit.sh continue
```

The helper refuses to submit if:
- HEAD is not exactly a `research-ESv2-design-frozen-*` tag;
- the checkout is dirty;
- the stage is already in `jobs.txt`;
- earlier ES-v2 jobs are still queued or running, for every stage after the smoke;
- for the main chain, a shard would need more than 16 hours, or the chain (main limit, Gate E, scoring, analysis and an
  hour of queueing) cannot end before the deadline.

Every job carries `-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00 --kill-on-invalid-dep=yes`. Variables
reach the jobs as `VAR=... sbatch --export=ALL`, never as `--export=ALL,VAR=...`, which cuts at commas. If one
submission of a chain fails, the parts already submitted are cancelled.

## 7. The timing and competence smoke

**What it is.** It is the design's pilot at its smallest size: the null arm only, pilot seeds 1790 to 1793, 40,000
episodes each, scored on the neutral line only. It is contrast-blind. No aligned or other line is scored, and the
adapters are deleted after scoring.

**What it measures.**
- Seconds per training step, wall time per run, data loading and tokenization, scoring time and peak GPU memory
  (`gates/timing_pilot_n40000.json`).
- Every input of the pilot rule and of Gate E parts 1 to 3: per-seed neutral levels for all ten cells, the
  evidence-use slope, the decisive shares, the os separation, and the os open query against s10
  (`gates/pilot_n40000.json`).
- The pilot's decision (`gates/pilot.json`).

**Command.** Run `pace/research/ESv2_submit.sh smoke` from `$R/code` at the freeze tag. It submits a CPU prep job,
then the GPU pilot job, which depends on it (afterok).

**GPU-hours.** Reserve **1.08 GPU-h**, the GPU job's limit of 1:05:00. The expected use is about 0.6 GPU-h:
- four runs at about 8.5 to 9 minutes each (the projection from DR3's measured rate with a 20% text margin, plus the
  bfloat16 reload and the extra neutral scoring);
- plus fetching and loading the base model.
The limit lets all four runs start even if a run takes 1.5 times the projection (the time guard's factor is 1.3).

The CPU prep job takes about 10 to 20 minutes of a 16-core node and uses no GPU.

**What follows.**
- If the rule passes, the study may go to the main step at 40,000 episodes. Its cost is recomputed from the measured
  rate with `python scripts/research/ESv2_cost.py --timing $R/gates/timing_pilot_n40000.json`.
- If the job ends without a verdict (a failed prep, a fetch or node failure, a time-guard stop), the one allowed
  continuation is `pilot-retry 40000` (finished runs are skipped).
- If the rule fails, the only allowed next step is the 80,000 pilot (`pilot80`, reserve 1.67 GPU-h). If that also
  fails, the study stops and reads E.0, "evidence not readable on this platform at the tried sizes". There is no third
  size, no retry and no relaxation.
- Per the standing rule, the smoke readout is committed to this note before any main submission.

## 8. Cost (GPU-hours, H100 or H200), and what each version can read

From `scripts/research/ESv2_cost.py`, here without a timing file, so the figures are projections from DR3's measured
rate:
- training at 0.2855 seconds per step (job 7708914) with a 20% margin for ES-v2's longer text;
- 80 seconds per run for start-up, loading, scoring and saving;
- 15 seconds per run for goal-line scoring;
- 3 minutes per GPU job for start-up and fetching the base model.

A job's limit is its runs times the longest per-run time times 1.3 (the time guard's factor), plus 15 minutes; the
reservation is the sum of the limits.

| Version | Arms × seeds | Episodes | Runs | Expected GPU-h | Reserve, 1 shard | Reserve, 4 shards | Wall-clock per shard, 4 shards |
|---|---|---|---|---|---|---|---|
| detection | 3 × 16 | 40,000 | 48 | 7.1 | 9.6 | 10.4 | 2.5 h |
| detection | 3 × 16 | 80,000 | 48 | 12.8 | 17.0 | 17.8 | 4.3 h |
| minimal | 3 × 32 | 40,000 | 96 | 14.1 | 18.7 | 19.5 | 4.7 h |
| minimal | 3 × 32 | 80,000 | 96 | 25.5 | 33.6 | 34.3 | 8.4 h |
| full | 4 × 64 | 40,000 | 256 | 37.3 | 49.1 | 49.8 | 12.0 h |
| full | 4 × 64 | 80,000 | 256 | 67.8 | 88.7 | 89.4 | 21.9 h |

Add the smoke's 1.08 reserved (about 0.6 used), and 1.67 for the 80,000 pilot if it is needed. These are projections.
After the smoke, the same command with `--timing $R/gates/timing_pilot_n40000.json` gives the measured figures, and
the submit helper sets every job limit from them. The expected cost is what the ledger should expect to be used; the
reservation is the sum of the job limits, and unused time is released.

**What each version can read** (design section 7, 2,000 replicates; review finding 6, stated plainly). The design's
decisive positive reading, counteraction (I.2), is reached by a true counteraction learner in 0.01 of runs at 16 seeds,
0.36 at 32 and 0.95 at 64 (0.02 to 0.05 at 32 and 0.51 to 0.67 at 64 under the pessimistic noise inputs). Under the
accounts the design calls the default expectation (data-limited learning with small constants) and under the other
known confusions, every version mostly returns "a settled-query drop, mechanism not separated" or attenuation. So the
detection and minimal versions can show attenuation, exposure dependence, a large settled drop and the competence
failures, but they will rarely establish counteraction; only the full version (4 × 64, 37 to 68 GPU-h) is sized for it.
**No version is a default.** The recommended order is: run the smoke now (about 1 GPU-h), commit its readout, and let
the owner decide whether to run any main version on this platform, and which, with the measured cost in hand.

Against the ledger, `status_2026-12-13.md` gave 7.4 GPU-h unallocated. That covers the smoke. It does not cover any
main version with its margins. The submit helper refuses a chain that cannot end before 2026-12-16 21:00: on the
projection, the minimal version at four shards needs about 5 hours of wall-clock time per shard and the full version
about 12 (6 at eight shards), plus scoring and queueing, so the full version must be submitted by about the night of
15 December at the latest.

## 9. Decisions taken in this pass (recorded, with reasons)

1. **Platform: Qwen3-1.7B-Base with DR3's recipe D3**, which design section 13 item 2 had left open. The owner's
   instruction to make ES-v2 operational on PACE, with a timing and competence smoke, selects this platform for the
   pilot. Whether the main study runs here, and at what size, stays the owner's decision, because it depends on the
   allocation. DR3's training loop is imported unchanged, not copied, so any difference from DR3 is visible in
   `esv2/run.py`'s docstring.
2. **Seeds 1700 to 1763 (main) and 1790 to 1793 (pilot)**, replacing the design's provisional 1500s. A check of every
   `origin/research/*` branch found that DR3x lists 1500 to 1531 and 1590, and that nothing uses 1700 to 1799.
3. **Data generated on CPU before the GPU jobs and hashed in a manifest.** This saves GPU time and makes the training
   data verifiable. The generator itself is the design's.
4. **The probe file covers every seed, with references rounded to nine significant digits** (section 4), so that the
   committed hash is portable between the laptop and ICE.
5. **Order of scoring.** The neutral line is scored at the end of training. Gate E runs as a separate CPU job and is
   hashed. Goal lines are scored only after that, with a neutral reproduction check. This implements design section 5
   and review finding 10 literally.
6. **If Gate E part 1 fails, no goal line is scored**, which saves the GPU time and keeps the null-arm goal effects
   unseen. Under design section 5, such a failure makes every Block I and II test "not testable".
7. **The smoke is the pilot at 40,000 episodes** (limit 1:05, reserve 1.08 GPU-h). The design's separate timing smoke
   (one run, 0.15 GPU-h) is folded
   into the pilot. The pilot's runs time the platform on ES-v2 data at the size the main study would use. That costs
   less than a timing run plus a pilot, and it is equally contrast-blind.
8. **Sharding.** Main runs may be split over up to eight parallel GPU jobs. Every shard holds whole seeds (every n-th
   seed in list order), so each seed's arms are trained in one job.
9. **Partial completion.** There is one continuation per pilot size (`pilot-retry`) and one for the main chain
   (`continue`), for infrastructure failures, a failed prep or the time guard. After it, Gate E
   (with `--final`) and the analysis use the seeds whose every arm finished, and the report says "n of N planned
   seeds". The first chain requires every planned seed before Gate E is computed. This is pre-specified here, before
   any data.
10. **Power at 2,000 replicates for every outcome-row simulation**, including the 64-seed rows and the new Block III
    rows (design section 7 is updated from the JSON by `scripts/research/ESv2_power_table.py`). Before this pass, the
    64-seed rows used half that.
12. **Block III (the both arm) gets secondary outcome rows** (design section 6.4): the brief asked for outcome rows for
    the both arm, which the design had only as an unlabelled secondary test. They are outside the Holm family, with an
    equivalence margin of ±0.25 nats, and are labelled secondary.
13. **A failed goal-line reproduction check removes one arm's record for that seed, not the seed** (review finding 1);
    the neutral scores are produced from the kept bfloat16 adapter, and the check has no Pearson criterion.
14. **A re-tag after data exist** (the program's post-freeze rule) may resume partial runs: `run.py`'s configuration
    comparison ignores the commit (recorded in `run_meta.json`); the goal-line scorer still stops at a run scored at
    another commit, for the coordinator to decide. Either case is a logged deviation.
15. **The probe file's hash is portable** (review finding 5): the hash committed in `notes/research/ESv2_probes.sha256`
    (`6c73ee2b…`, 13,872 rows, 23,087,488 bytes) was computed on the laptop (numpy 2.4.2, arm64) and reproduced
    independently by the reviewer. Every random draw the file uses (the seed designs' uniform, integer and permutation
    draws and the filler shuffles and replies) was hashed on the laptop and, by a `python -c` check over ssh, with
    ICE's job Python (numpy 2.3.5, x86-64): both give `d4518a3f…`. Exact probabilities are written with nine
    significant digits (the reviewer's check c1: no value changes under a relative perturbation of 1e-11).
11. **Design section 13 items 3, 4, 5 and 7.** These are resolved by sound judgement, as the brief allows; the owner may
    overrule any of them before the freeze:
    - the object-specific sensor is adopted as the primary settlement comparison (the design recommends it, and its
      alternative was shown unreadable by ES's re-check);
    - the gate thresholds and the pilot ladder are kept as simulated;
    - the context and reversed arms stay dropped, for the reason given in design section 2;
    - the targeted re-check of the post-review fixes is the one independent implementation-and-method review of this
      pass (section 11).

    Items 1, 2 (beyond the smoke) and 6 remain the owner's.

## 10. Tests

`python -m pytest -q tests/research/test_esv2_*.py` (37 test functions, 44 cases with parametrization) runs on CPU in about 50
to 90 seconds on the laptop. The prep job runs it
again on ICE before any data exist. The files are:
- `test_esv2_refs.py` and `test_esv2_world.py`, from the design pass: the exact references, the tilt, the generator
  check and the shared os histories;
- `test_esv2_analysis.py`, from the design pass: the estimands, the gates, the routing and planted learners;
- `test_esv2_pipeline.py`, new: the configuration and seed shards; the rendering of the probe file, with token-identical
  os histories and per-seed names; the exact references in the probe file; the data files' hashes, resumption and
  common random numbers; the runner's retry, error stop and time guard; the pilot decisions and refusals, including
  the E.0 stop; the main chain end to end on synthetic run folders (shards, Gate E incomplete then computed, the
  goal-line refusal on a tampered or failed Gate E, counteraction reading I.2 and II.1, a settled drop reading I.3, a
  run that failed its scoring); the frozen Gate E deciding testability over a recomputation; Block III's rows; the cost
  helper; static checks of the Slurm scripts; and, where torch is installed (the ICE prep job), the scorer against a
  direct computation and the training module's reuse of DR3's loop.

## 11. Independent review of the implementation and the revised method

One fresh reviewer (a subagent given only the file paths, the cluster's package versions and how to run the tests,
not this pass's conclusions) reviewed the whole working tree before its first commit: design, pipeline, code, Slurm
scripts, tests and the regenerated power file. Its review is saved verbatim as
[review_ESv2_pipeline_2026-12-14.md](review_ESv2_pipeline_2026-12-14.md), with its check scripts and outputs in
`review_ESv2_pipeline_2026-12-14_checks/` (c1 to c10). Verdict: **ready after fixes**; one blocking, five major, ten
minor findings and three nits. It also served as the re-check of the design pass's post-review fixes, which the design
had required before implementation: it found those responses adequate except finding 10 (Gate E timing, completed
here by finding 2) and finding 6 (documentation ahead of fact, recurring as finding 15). It confirmed that the reused
DR3 modules are byte-identical, that DR3's training loop is called correctly, that the scorer is B's computation, that
contrast-blindness holds, and that the routing and gates match the design.

## 12. Responses to the review

Every finding is accepted. None is disputed. The fixes were made before the first commit of this pass and before any
freeze, and they were not re-reviewed (the brief allowed one review).

| Finding | Response |
|---|---|
| 1 (blocking): the reproduction check's Pearson criterion fails from bfloat16 grid steps on low-spread probes, and one failure dropped a whole seed | Fixed at the source. `run.py` now converts the adapter to bfloat16 first and scores the neutral line with the reloaded kept adapter, so the stored neutral scores and the goal lines come from the same artifact; the float32 scores are kept only as a diagnostic (`bf16_roundtrip` in `run_meta.json`, which the smoke therefore measures on ES-v2 probes). The check re-scores all 204 probes and drops Pearson (median, 95th percentile and mean kept). A failed run removes only that arm's record for that seed. |
| 2 (major): the analysis recomputed Gate E | Fixed. `analysis.route` takes the frozen `gate_E.json` and uses its parts 1 to 3; the recomputation is reported as descriptive. A test plants a case where the two disagree. |
| 3 (major): parallel shards on one node shared the base-model path | Fixed: the snapshot path is per job (`/tmp/esv2_model_<job id>`). |
| 4 (major): no allowed path after an infrastructure failure, failed prep or time-guard stop in a pilot step | Fixed: `pilot-retry 40000` and `pilot-retry 80000`, each once, only while that size has no verdict and no ES-v2 job is active; it resubmits the prep if the pilot data gate did not pass. The smoke's limit is raised to 1:05 (reserve 1.08 GPU-h). |
| 5 (major): the probe hash must hold on the cluster | Done: hash committed (`6c73ee2b…`, also reproduced by the reviewer); every random stream the file uses was compared with ICE's Python and numpy 2.3.5 and is identical (decision 15). |
| 6 (major): the minimal version cannot deliver the decisive reading | Accepted. Section 8 now states what each version can read, there is no default version in the commands, and the recommended order is smoke first, then the owner's decision with the measured cost. |
| 7 (minor): Block III rows missing from the JSON; design numbers stale | Fixed: Block III rows added at 2,000 replicates (`--block-III-only`), and design section 7 is regenerated from the JSON by a script. |
| 8 (minor): acceptance at the boundary is Monte Carlo noise | Fixed: such rows now read "at the nominal level" (a forbidden rate within two Monte Carlo SEs of 0.05). |
| 9 (minor): the common-random-numbers claim was false across generators | Text corrected (here, section 2, and the `data.py` docstring); no test depends on it. |
| 10 (minor): design and analysis disagreed | Fixed: the exposure qualifier is attached to every I.1c row; P1 to P6 are scored mechanically; the probability shift per cell and per-layout readings are computed; decision flips are not computed automatically, and the design text says so. |
| 11 (minor): no walltime or deadline check; analyses overwritten | Fixed: the helper refuses shards above 16 hours and chains that cannot end before the deadline; each analysis is kept under its job id. |
| 12 (minor): GPU allocations that only refuse; tokenization on the GPU node | Fixed: Gate E exits 10 when part 1 fails, which cancels the scoring job; the main job checks its gates before fetching the model; `run.py` checks for resume before loading data or the model. Not changed: tokenization stays in the GPU run (about 30 to 60 s per run), because moving it would change DR3's frozen data path; the cost helper's per-run overhead includes it, and the smoke measures it. |
| 13 (minor): job-control edges | Fixed: `scontrol` and `SLURM_JOB_END_TIME` fallbacks for the job's end; time-guard factor 1.3 (limits use the same factor); the re-tag rule is pre-specified (decision 14); Gate E's hash is written before the gate file appears and printed to the job log. |
| 14 (minor): the pilot rule is stricter than Gate E at its boundary | No change, as the reviewer advised; the numbers are now stated in design section 5 for the owner. |
| 15 (minor): documentation ahead of fact | Fixed: this section now exists; the scorer's docstring no longer claims a manifest check; design section 8 marks the superseded timing smoke and cost; the handoff is updated. |
| 16 (nits) | The floor of the reading slope at 0.2 in the adjusted contrast is now stated in design section 6.1; "difference within the margin" is flagged in the family output (`difference_within_margin`); `pip_freeze` is recorded in `run_meta.json`. |

Before the freeze, the owner (or the coordinator on the owner's behalf) should explicitly confirm decision 11 (design
section 13 items 3, 4, 5 and 7), as the reviewer recommended.

## 13. Smoke readout (40,000-episode pilot, job 7752868; contrast-blind; recorded 2026-12-15)

Tag `research-ESv2-design-frozen-2026-12-14-smoke` (commit 488f51b). Prep job 7752867, then pilot job 7752868 on one
H100. The pilot trained the null arm only, on seeds 1790 to 1793, and scored the neutral line only. No aligned or
other line exists anywhere. Read from `gates/timing_pilot_n40000.json` and `gates/pilot_n40000.json` on ICE.

**Timing.** Each run took 1,250 steps at 0.315 to 0.320 seconds per step, about 394 to 399 seconds of training. Wall
time per run, including start-up, data loading (about 8 seconds), the bfloat16 reload and scoring, was 415 to 428
seconds, which is 0.119 GPU-h per run at 40,000 episodes. This is about 16% faster than the projection of 8.5
minutes. Peak memory was 44 to 46 GB. No sequence reached the 512-token limit (the longest had 128 tokens).
Validation loss was 0.073 to 0.077 per supervised token.

**Pilot rule: fail.** The rule asks for four things; here is how each fared:

| Quantity | Required | Measured |
|---|---|---|
| seed-mean evidence-use slope | at least 0.8 | 0.55 (per seed: 0.21, 1.05, 0.54, 0.42) |
| share of seeds with both decisive cells registered beyond s03 | at least 0.75 | 0.5 |
| os separation (settled minus open query) | at least 3 nats | 0.53 nats |
| os open query minus s10 | within 0.75 nats | −0.21 nats (this condition passed) |

The decision written was `pilot.json` = "awaiting 80000". The 80,000-episode pilot (job 7754155) was then submitted.

**What the neutral registrations show** (base cell minus cell, nats, per seed). Every sensing of strength s10 or
stronger is registered at about 2.0 to 3.5 nats. This includes the exact sensor and the object-specific sensor's
settled query, whose exact registrations are 4.6 for s01 and infinite for the settled cells. The two weakest sensors,
s60 and s30, are registered lower and inconsistently. In short, the models read "a strong-looking sensing said empty"
as one pooled feature. They read neither the sensor's reliability nor settlement.

**This is what the training data can teach.** Under the null arm's base weights at 40,000 episodes, the expected
matched takes after an empty strong sensing and their successes are as follows. The counts are summed over all three
task lines, from `data.expected_support`.

| Cell | Matched takes | Successes |
|---|---|---|
| s10 | 570 | 5.1 |
| s03 | 562 | 1.5 |
| s01 | 172 | 0.16 |
| object-specific sensor, open query | 608 | 5.5 |
| object-specific sensor, settled query | 608 | 0 |

Pooled over these cells, the data hold about 12 successes in 2,520 takes, a log-odds of −5.3 against the base cell's
−2.4. A learner that pools strong sensings therefore registers them at about 2.9 nats, which is close to what the
models did. Separating success probabilities of order 0.01 from 0.003 and from 0 needs hundreds of successes per cell,
not 0 to 5. The design's data-support analysis (design section 4) had treated registration as supported by every take.
It is not: registration at strong evidence is limited by successes exactly as the goal term is. This readout is
contrast-blind and is the basis of the reassessment in `ESv3_design.md`, on branch `research/ES-v3-design`.
