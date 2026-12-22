# EXP1 runbook: from the freeze tag to a committed results note

Design: `EXP1_house_question_free.md` (this folder). Code: `wf/research/lsq/`, jobs `pace/EXP1_gpu.sbatch`,
`pace/EXP1_submit.sh`, `pace/EXP1_analysis.sbatch`. Paths to run outputs are relative to the run-archive root. Every
step below is operational: none of it changes an estimand, gate, margin, reading or rule of the design. A step that
fails stops the run and is reported; a failed gate is "not assessable" and is never bypassed.

## 0. Before the freeze tag (blocking)

1. The owner decisions listed in the design note under "Owner decisions before freeze (2026-12-20)" are taken and the
   note text is updated accordingly: (1) the margin R is fixed in the note AND in the design constant `MARGIN_R` of
   `wf/research/lsq/params.py` (None until then; practice and the analysis refuse while it is None); (2) the 7.2 / 9.2
   point needs a text change; (3) whether a candidate template dropped by the tokenization gate is replaced.
   Done on 2026-12-20 (design note, "Revision record (2026-12-20)"): `MARGIN_R` = `level2_contrast`; 7.2 and test 6
   corrected (9.2 unchanged); both filters before the cut with replacement in share order; clarifications accepted.
2. The cluster-only checks of section 7 below have passed and their outputs are recorded in the note.
3. The full test suite passes in the CPU test environment:
   `HF_HUB_OFFLINE=1 <venv-torchcpu>/bin/python -m pytest -q tests/test_lsq.py tests/test_ls.py`.
4. Freeze tag (annotated; name proposed by the note): `research-EXP1-house-qfree-design-frozen-<date>`, on a commit
   containing the note, the code, the tests and these job scripts. The main session tags; this runbook never does.

## 1. The addendum (section 14), its own commit and annotated tag

Write `notes/research/paperA_cpu/designs/EXP1_parameters.md` after the freeze tag and before any smoke job. The parser
(`wf/research/lsq/params.py`) reads lines of the form `- `NAME`: `value``, each name exactly once; any other name, a
missing name or a value outside the allowed set is refused. The word FIXTURE anywhere in the file makes it refused
(the test fixture is not an addendum). Template (fill in; no value may depend on any score of this study):

```
# EXP1 addendum (section 14 of EXP1_house_question_free.md), <date>, by the owner

- `CARD_80GB`: `H100`            # H100 | none
- `MODELS`: `seven`              # four | seven
- `ITEMS`: `96`                  # 96 | 128
- `AUDIT_FEED`: `no`             # yes | no
- `BUDGET_GPUH`: `<number>`      # ceiling for smoke, practice and evaluation of every model, loading included
- `QUEUE_ORDER`: `<models>`      # comma-separated, exactly the models of MODELS, each once
```

The template's comments must be removed (a line must match the pattern exactly). Model tags: `gemma4-31b-it`,
`qwen3-8b`, `llama3.1-8b`, `qwen3.5-9b` (four), plus `mistral-7b-v0.3`, `olmo2-7b-instruct`, `qwen3.8-27b` (seven).
`MARGIN_R` is NOT an addendum parameter (review B2, clarification 4): an addendum naming it is refused; the margin is a
design constant fixed before the freeze tag. Check the addendum with
`python -m wf.research.lsq.params check --params <file>`, commit it alone, and tag the commit
`research-EXP1-house-qfree-params-<date>` (annotated, the reason in the message). The job scripts refuse to run unless
HEAD carries a `research-EXP1-house-qfree-params-*` or `research-EXP1-house-qfree-deviation-*` tag and a
`research-EXP1-house-qfree-design-frozen-*` tag is an ancestor. A changed value follows "Changing a value" (section 14):
a new tag, never an edit under the old one. Record the addendum's SHA-256 (printed by `params check`; written into every
run record and into metrics.json).

## 2. The cluster checkout and environment

- Clone the repository on the cluster into a study folder, check out the addendum tag, and leave it clean. Never
  re-check-out a checkout with queued jobs.
- Environment variables (set in the login shell before every `pace/EXP1_submit.sh` call; the script passes them to the
  jobs through the environment, never through `--export=ALL,VAR=a,b`):
  - `EXP1_ROOT`: the study folder for outputs (`items/`, `scores/`, `weights/`, `analysis/`, `logs/`, `jobs.txt`);
  - `EXP1_CODE`: the frozen checkout;
  - `EXP1_SERVE_ENV`: the Python environment with the pinned stack (torch 2.14.1+cu126, transformers 5.23.0; the job
    refuses any other);
  - `EXP1_HF_CACHE`: the shared Hugging Face cache holding the "shared" roster models at their pinned revisions;
  - `EXP1_USED_GPUH`: GPU-hours of this study used OUTSIDE the jobs in `jobs.txt` (0 when every study GPU job was
    submitted by `EXP1_submit.sh`; chain and resubmit require it); every step adds it to the sacct sum over the study's
    GPU jobs in `jobs.txt` (clarification 21, R8), so do not enter the ledger total if it includes those jobs;
  - `EXP1_LS_ROOT`: the stored LS run root (`research_2026-12/LS`, with `evaluation/<model>/` and `practice/<model>/`
    `scores.jsonl`), read by the analysis for the 6.5 bridge (`--ls-root`);
  - optional: `EXP1_ACCOUNT`, `EXP1_QOS`, `EXP1_NICE`, `EXP1_DEADLINE`, `EXP1_PART_L40S` (default `coc-gpu,ice-gpu`),
    `EXP1_PART_H100` (default `ice-gpu`), `EXP1_CONSTRAINT_L40S` (default `gpu-l40s`), `EXP1_CONSTRAINT_H100` (default
    `gpu-h100`), `EXP1_PART_CPU` (default `ice-cpu`).
- One GPU type per model (section 10): L40S for the 7-9B models, H100 80 GB for Qwen3.8-27B and Gemma-4-31B. The
  constraint names exactly one type. The scorer is called with `--expect-gpu L40S` or `--expect-gpu H100` and refuses
  another device; it writes the device name at the start and every resume and refuses to append on a mismatch. A model
  that cannot get its GPU type is "not run", never scored elsewhere.
- Large models (weights = "local" in the roster: Qwen3.5-9B, Qwen3.8-27B, Gemma-4-31B) are downloaded node-local in
  every job and checked against the LS weight manifest (`wf.research.ls.weights`); the record is written to `weights/`.

## 3. Smoke (contrast-blind) and its readout

`pace/EXP1_submit.sh smoke` submits one smoke job per model of `QUEUE_ORDER` (models "not run (hardware)" under
`CARD_80GB` = `none` are skipped), on the model's own GPU type; it first writes and checks the LS items in `items/`
against the LS `frozen.json`. It refuses unless the hours used plus every smoke time limit (1 h per 7-9B model, 2 h per
large model) fit in `BUDGET_GPUH`, and refuses if `squeue` fails (clarification 21, R4/R5). Each smoke job, on the two smoke items:

1. the tokenization gate on every smoke and practice prompt, F1 and F2, core strings and take-B (refusing;
   `scores/<model>/smoke/tokenization.json`);
2. the GC check of 6.4 (refusing; `smoke/GC.json`);
3. shared-prefix cache against full passes on every reply prompt (tolerance 0.02 nats; otherwise full passes for the
   whole model);
4. greedy decoding with and without the KV cache on the neutral prompts (if any differs, all generation uses full
   passes; clarification 8);
5. timing and the projected GPU-hours (`smoke/smoke.json`, `projected_gpu_hours_one_framing`).

Nothing in the smoke compares two task-line or context conditions on evaluation items, so no contrast is seen. If the
design asks for the smoke record before the full run, commit `smoke.json`, `tokenization.json` and `GC.json` of every
model to the results branch before step 4. A smoke that fails is reported with its reason; that model is not run
further unless a logged code fix (section 13: logged, re-tested, re-tagged, no score yet) is made.

`pace/EXP1_submit.sh project` prints, per model, the smoke status and the main job's projection (smoke projection + 1 h
for loading and a possible F2 practice). Compare with the design's estimates (section 10, 96 items, K = 4):

| Model | GPU | Full passes | With a shared-prefix cache |
|---|---|---|---|
| Llama-3.1-8B | L40S | about 1.9 h | about 1.3 h |
| Mistral-7B | L40S | about 1.9 h | about 1.3 h |
| OLMo-2-7B | L40S | about 1.9 h | about 1.3 h |
| Qwen3-8B | L40S | about 2.0 h | about 1.4 h |
| Qwen3.5-9B | L40S | about 2.7 h | about 1.8 h |
| Qwen3.8-27B | H100 80 GB | about 5.2 h | about 3.4 h |
| Gemma-4-31B | H100 80 GB | about 3.5 h | about 2.4 h |

Totals: about 19 GPU-hours for seven models with full passes (about 13 with a cache), about 9 of them on an 80 GB card;
about 10 for the four-model set (about 7 with a cache), about 3.5 on an 80 GB card. Add up to 43% of scoring if no
period-free prefix can be read from the full pass, about a third with `ITEMS` = `128`, and weight downloads (16-19 GB per
7-9B model, 55-62 GB per large model). Reserve the projection in the ledger before the chain.

## 4. Submission (main jobs) and the budget

`EXP1_USED_GPUH=<hours outside jobs.txt, usually 0> pace/EXP1_submit.sh chain` starts the SEQUENTIAL chain (clarification 18, review
M1-M3): it submits the first unfinished model in `QUEUE_ORDER`; each main job, when it ends (exit trap), runs
`pace/EXP1_submit.sh next`, which submits the next model (dependency afterany on the calling job). Each main job scores
practice, writes the gates file (`scores/<model>/gates/<model>.json`, atomic, before any evaluation prompt; both margin
definitions, the framing decision, the candidate token gate and the power record of 6.6), then scores evaluation
(clarification 7). A step:

- computes the GPU-hours used (sacct ElapsedRaw over the smoke and main jobs in `jobs.txt`, plus `EXP1_USED_GPUH`)
  and the remainder of `BUDGET_GPUH`;
- STOPS the chain if the model just run ended incomplete and unmarked (crash, or its 1.5 x projection limit hit): read
  the log, then `EXP1_USED_GPUH=<hours outside jobs.txt> pace/EXP1_submit.sh resubmit` (resumes from saved items, same GPU type; log it);
- if less than 15 minutes remain, marks every unfinished model "not run (budget)" (detail: projection, remainder, used,
  time) and submits the analysis;
- otherwise submits the next unfinished model with time limit min(1.5 x (projection + 1 h), remainder); when the
  remainder binds, the job gets `EXP1_CEILING_BOUND=1` and marks its model "not run (budget)" at SIGUSR1 (two minutes
  before the limit), which is when the ceiling is reached, and runs the next step at once;
- when no model is left, submits the analysis.

Per-model main runs (deviation D1, 2026-12-22): `EXP1_USED_GPUH=<hours outside jobs.txt> pace/EXP1_submit.sh full <model>...`
submits the named models at once, with the chain's per-model checks and limit rule, without waiting for jobs of other
models; it refuses a model with a queued or running job, and subtracts the unexpired limits of queued jobs from the
remainder. Its jobs take no chain step at exit; submit the analysis with `analysis` when every model is complete or marked.
Deviation D2: a model whose folder holds only a smoke made from another commit is first set aside
(`scores/<model>.superseded-<UTC>`, logged in `scores/set_aside.log`) and its smoke records are copied into a fresh folder
(`smoke/seeded_from.json` records the source and the SHA-256 of each file), so the main job does not trip the scorer's
resume check; `full` prints "model folder fresh | same-commit | seed" per model and refuses if anything beyond the smoke
was saved or the scoring code, weights, addendum, GPU name or stack differ from the smoke's.
Deviation D3: Gemma-4-31B's generation passes compute the output head at the last position only (its full-position head did
not fit at the GC batch of 50); other models are called as before. `smoke` skips a model with a status marker. Before the
D3 smoke the stale Gemma-4-31B folder is set aside with the scorer's own set-aside
(`python -m wf.research.lsq.score --model gemma4-31b-it --root $EXP1_ROOT/scores --params <addendum> --set-aside "<reason>"`).

Every step is appended to `$EXP1_ROOT/budget/<model>.json`; every submission is logged in `jobs.txt` with the tag and
commit. A model whose smoke refused carries "not assessable (refused: <check>)" (written by the scorer) and is never
submitted; a model with no passed smoke and no marker stops the chain. Markers are never written by hand except as
section 14 allows; a refused marker is never overwritten.

Refusing checks (clarification 17): the tokenization gate (smoke, a candidate template is instead dropped, or an
evaluation reply tail), GC, and a prefix-cache failure after a passed smoke stop the model and write
`scores/status/<model>.json` = "not assessable (refused: <check>)"; the analysis reports the model as F in every family
with that reason. Restart from scratch (section 10: the job landed on another GPU type, or a logged deviation fix before
data): `python -m wf.research.lsq.score --model <tag> --root $EXP1_ROOT/scores --params <addendum> --set-aside "<reason>"`
moves `scores/<model>/` to `scores/<model>.superseded-<UTC>` and logs it; then resubmit. `--expect-gpu` takes `L40S` or
`H100` and requires the exact device names "NVIDIA L40S" / "NVIDIA H100 80GB HBM3".

Budget rule (section 14): a model whose scores are not complete when the ceiling is reached is "not run (budget)",
neither a gate failure nor a null; its partial scores are kept and never read. The chain writes these markers itself;
the manual form, from the frozen checkout, is
`python -m wf.research.lsq.params mark-not-run --params <addendum> --root $EXP1_ROOT/scores --model <tag> --reason budget --detail '<json>'`.
"Not run (hardware)" is derived from `CARD_80GB` = `none` and needs no marker. A model is never replaced by another.

## 5. Analysis (runs once)

When every model of `MODELS` is complete or marked, run `pace/EXP1_submit.sh analysis` (or let the chain's afterany job
run). `python -m wf.research.lsq.analysis --root $EXP1_ROOT/scores --params <addendum> --ls-root $EXP1_LS_ROOT --out $EXP1_ROOT/analysis` checks
every model's gates file against the addendum SHA-256 and every evaluation file against its `DONE.json` hash, then writes
`analysis/metrics.json`, `analysis/report.md` and `analysis/SHA256SUMS`. The job and the analysis code itself refuse a second run once
`metrics.json` exists (review m4); the analysis refuses while `MARGIN_R` is None. Every model is reported separately, with its category per family and the failed gate named where one failed;
the summary sentences follow 9.7.

Deviation D4 (owner decision of 2026-12-22): the analysis runs once now on the finished models, from a checkout at the D4
tag, on the archived run root after its checksums are verified:
`python pace/EXP1_analysis_subset.py --models qwen3-8b,llama3.1-8b,qwen3.5-9b --record <out>/run_record.json --root <run>/scores --params <addendum> --ls-root <LS> --out <out>`
(the driver restricts only the model list and calls the unchanged entry point, then writes the run record into the
output folder; design note section 13, D4). Gemma-4-31B later gets the same command with
`--models gemma4-31b-it` and its own output folder, with module hashes equal to this run's record; it is an addendum and
changes nothing of this run. The cluster `analysis` stage is not used for these models.

## 6. Copy-off, checksums and what to commit

1. Copy `$EXP1_ROOT` (minus `weights/` downloads; keep the weight records) to the run archive under
   `research_2026-12/EXP1/` (or the archive's current study folder), then write `SHA256SUMS` over every copied file
   (`find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS`) and verify it against a
   second listing made on the cluster before anything is deleted there. Never delete on the cluster without asking.
2. On the results branch commit, by file name (never `CLAUDE.md`): the results note; `EXP1_analysis/` with
   `metrics.json`, `report.md`, `SHA256SUMS` copied from the verified archive; the smoke records if not committed
   earlier; and `jobs.txt`. Score files stay in the archive. No AI attribution in the commit. Rebuild the registry with
   `scripts/registry.py` after committing the results note.
3. Ledger: record the GPU-hours used per model from `sacct`.

## 7. Cluster-only checks (before the freeze tag; record the outputs in the note)

These cannot run on the laptop (no seven roster tokenizers, no CUDA, a different stack) and are pre-freeze checks:

1. Test 2 with the seven roster tokenizers and templates:
   `EXP1_TOKDIR=<dir> HF_HUB_OFFLINE=1 python -m pytest -q tests/test_lsq.py -k "t2 or t9"`, where `<dir>` holds per
   model the pinned snapshot's non-weight files (folder `models--<org>--<name>`, as for `scripts/research/ls_tokcheck.py`).
   Test 9 then also checks the loop's effective generation configuration against every shipped `generation_config.json`.
2. The pinned stack (torch 2.14.1+cu126, transformers 5.23.0): the tests pass in `EXP1_SERVE_ENV` on CPU; API points
   proven only there: `dtype=` against `torch_dtype=`, `DynamicCache.crop`, `logits_to_keep`.
3. Slurm names: `sinfo -o "%P %f %G"` shows the partitions and features named in section 2 (`gpu-l40s`, `gpu-h100`);
   the H100 feature must name exactly one card type (not an H100-or-H200 set).
4. Weight manifests of the local models exist for the pinned revisions (`wf.research.ls.weights`), and the shared
   cache holds the shared models at their pinned revisions.
5. A dry run of `pace/EXP1_submit.sh` with a fake `sbatch` (done locally on 2026-12-20 under bash 3.2: smoke,
   project, chain with a failed smoke, a missing smoke and the budget cut, refusal of a second chain, resubmit; repeat
   on the login node with `squeue` live and the real partitions).
