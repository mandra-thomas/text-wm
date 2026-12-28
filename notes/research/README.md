# Post-course extension studies (from 2026-12-03)

This folder holds the design notes, deviation logs and run records of the extension studies started after the course
submission. Nothing here changes a frozen study: every earlier design, tag, metrics file and result note stays as it
was. Code for these studies lives on branch `research/post-course-2026-12` (and per-workstream branches cut from it).

For the current synthesis, see the [tentative research agenda on main](https://github.com/mandra-thomas/text-wm/blob/main/notes/research/AGENDA.md).
It links each question to released evidence and proposed follow-ups. The letters in the historical workstream
table below identify studies independently of the paper labels in the agenda.

## Workstreams

| Code | Question | Design note |
|---|---|---|
| A | Does the information available to the policy that generated world-model training trajectories (privileged vs same-information) determine the goal dependence a fine-tuned ALFWorld world model learns? Do goal randomization and provenance tags remove it, and at what cost? | `A_natural_trajectories_design.md`; results: `A_results.md` (branch `research/A-natural`) |
| B | In the controlled house environment with exact posteriors, which training distributions and supervision signals produce, amplify or remove inappropriate goal dependence, while keeping legitimate goal use? | `B_house_training_design.md` |
| C | Which post-training stage changes goal dependence, in a checkpoint lineage with documented ancestry (OLMo 2 base → SFT → DPO → RLVR), in formats a base model can read? | `C_ladder_design.md`; results: `C_results.md` (branch `research/C-ladder`) |
| D | Without the admissible-action list, how often does a world-model verifier face a goal-biased decision, and does best-of-k selection amplify goal-dependent errors? | `D_exposure_design.md` (gate result section; branch `research/D-exposure`) |
| E | When a response first states the deciding fact and then predicts the outcome, does the goal move the stated fact (retrieval), the prediction given the stated fact (application), or both? | `E_mechanism_design.md`; results: `E_results.md` (branch `research/E-mechanism`) |

**Synthesis of all findings so far:** [synthesis_2026-12.md](synthesis_2026-12.md) (2026-12-05; corrected 2026-12-06
after an audit, see its section 5).

**Framing and novelty boundary (2026-12-22):** the claims register's section "Update of 2026-12-22" states the
program's framing (conditional evidence use in language-model world models), compares it with the six closest papers,
and sorts existing claims into established phenomena, robustness and constraints, distinguishing findings, and
unconfirmed ones. The order of new experiments that follows is in
`research/paperA-cpu-2026-12-19:notes/research/paperA_cpu/BACKLOG_unrun_designs.md`, section 00.

## Rules shared by every workstream

**Compute.** PACE ICE only (`--account coc --qos coc-ice`), until course access ends on 2026-12-17. GPU partitions
`ice-gpu` / `coc-gpu`; a job may run at most 16 h; the per-user limit on reserved running GPU-minutes is about 1,920,
so short jobs run more in parallel than long ones. Planning ceiling for all workstreams together: about 200 GPU-hours
(raised from about 100 to about 160 by the project owner on 2026-12-06, to about 170 on 2026-12-07 to fund the
harmonized TextWorld stage X2, and to about 175 on 2026-12-08 to fund X2's raw-transcript format arm and the
object-name test, and to about 200 on 2026-12-08 so that the agent-harm result is carried by two models from different
developers; see the GPU ledger below). *(Corrected 2026-12-06 after
audit: this line still said about 100.)*

**Storage.** ICE scratch (`/storage/ice1/2/1/gmat3`, 300 GB) is nearly full. Outputs go under
`/storage/ice1/2/1/gmat3/research/<workstream>/`. Public base weights are cached once in
`/storage/ice1/2/1/gmat3/hfcache`; never store copies of base weights with outputs. Trained models are saved as
LoRA adapters where LoRA is used; full fine-tunes keep only the final checkpoint plus whatever the design names.
Everything is copied to durable storage off ICE before 2026-12-17 and verified by checksum.

**Environments.** Scoring uses the frozen `serve2` stack (`repro/environments/serve2_freeze.txt`): Python 3.11.18,
torch 2.14.1+cu126, transformers 5.23.0. Training uses `envs/train`, which is `serve2` plus `peft==0.22.0` (installed
with `--no-deps`; nothing in `serve2` changed). Generation with vLLM uses the older `serve` stack named in
`pace/_common.sh`.

**Every job records** the commit, a clean-tree check, the GPU type (`nvidia-smi`), the environment's package list
hash, the seed, model revisions, and SHA-256 hashes of its input files, in a `run_meta.json` beside its outputs.

**Every long job saves each finished unit** (item, run, epoch) as it goes and resumes without redoing finished work.

**Before a new family of runs:** a design note with the question, competing hypotheses, estimands, comparisons,
competence gates, exclusion rules, minimum design and planned expansions, and what each outcome would mean; committed
before any of its evaluation scores are read. Studies are labelled exploratory unless the note says confirmatory.
One independent review of the design and of the load-bearing code. Changes after the freeze go in a deviation log
with the reason and the time, written before the affected results are read.

**Collection and interpretation.** For new work use the [qualification procedure and launcher](qualification/README.md). Record behavioral failures as outcomes. Restrict only the interpretation that depends on the failed check. Report independently measurable endpoints, including rankings when a classification cutoff fails. The [two-pickup analysis](action_rankings_2026-12-28/REPORT.md) illustrates the distinction.

Preserve each original registration, stopping decision and verdict. A failed qualification leaves the affected original claim not assessable. It does not prohibit a separate analysis of valid observations or a new, authorized collection. Scope instructions such as “do not run” to the study and endpoint they govern. For example, failing to update after an inspection cannot settle how a model ranks uninspected cases. A classification error at one cutoff cannot settle whether it orders two predictions correctly.

For existing scores, label the new comparison retrospective and record the selection history. Before new collection, specify the separate question, sample, analysis, measurement checks and resource basis. Keep identifiers and outputs distinct. Report which requested observations were collected, missing, tied or unusable and why. Stop only the affected acquisition for a concrete measurement, infrastructure, authorization or resource constraint. Check existing records and queued work before scheduling. Preserve any original failed result alongside the new evidence.

**Dependent jobs** check the registered collection decision before requesting resources and again at worker entry. Save the measured checks and receipts. Review the actual predicates in the scheduler, worker and analysis code. A historical whole-stage stop still governs its own frozen stage. Never substitute a model performance threshold for a collection requirement.

**Selection and reporting (project owner, 2026-12-08).** Models, environments and conditions for a confirmatory test are
chosen by a rule fixed in advance that does not depend on earlier effect sizes; they are never chosen because an
exploratory result was large. Null results are kept and reported with the same prominence as positive ones. Every
reading is labelled exploratory or confirmatory. Mechanism studies within one environment and replication across
environments answer different questions; neither substitutes for the other. A replication confined to one or two
model families is reported as a boundary condition of the phenomenon, not as a failure.

**Synthetic and planted-data outputs** are written only under `runs_mock/` or a `planted/` subfolder and carry
`"synthetic": true` in their metadata.

## Deviations shared by every workstream

**D-ENV-1 (found 2026-12-04, before any primary result was read): the recorded `pip freeze` hash is empty.** The ICE
environments (`envs/serve2`, and `envs/train` layered on it) were built with uv and contain no pip, so `python -m pip
freeze` prints nothing and every `pip_freeze_sha`/`pip_freeze_sha256` field written by workstreams A, B and E equals
`e3b0c442...b855`, the SHA-256 of the empty string. The torch, transformers and peft versions recorded per run are
correct. The full environment is recorded instead by a one-time snapshot taken with `importlib.metadata`:
`/storage/ice1/2/1/gmat3/research/ENV_SNAPSHOT_2026-12-04/` (`train.packages.txt`, `serve2.packages.txt`, `sys.path`
of each, the build-time `serve2_freeze.txt`, site-packages modification times, `SHA256SUMS`). The site-packages
directories were last modified 2026-11-20 (serve2) and 2026-12-03 23:12 (train, when peft was added), before the first
training run of this push (2026-12-04 01:22), and are not modified again while runs are in flight, so the snapshot
describes the environment of every run. Frozen code is not changed for this.

**OPS-1 (2026-12-05 ~04:40): ICE scratch quota reached; duplicate model cache deleted.** Scratch hit 299.8 of 300 GB,
and two Workstream A jobs failed while saving (A's deviation D-A11). All queued B and C jobs were held before any
started. `hfcache/hub/` (51 GB) was deleted. It held second physical copies of Qwen/Qwen3-8B,
X1AOX1A/WorldModel-Alfworld-Llama3.1-8B and X1AOX1A/WorldModel-Alfworld-Qwen2.5-7B, which also exist in the top-level
cache, plus the public dataset X1AOX1A/LLMasWorldModels (not used by any job of this push; re-downloadable). Only the
course-era `posttrain_*` scripts point at `hfcache/hub`. Scratch is then at 249 GB, and the holds were released. All
research outputs were copied off ICE and checksum-verified on 2026-12-05 03:15, before the deletion; the deletion
touched no research output.

## GPU ledger (single source; updated by the coordinator)

GPU-hours on ICE (GPU count × elapsed, from `sacct`), jobs started after 2026-12-03 12:00 EST. Each workstream's notes
cite this table rather than computing their own past use. Ceiling: about 200 GPU-hours post-course (raised from about
100 to about 160 by the project owner on 2026-12-06, when the fuller versions of the agent-harm and generalization studies were
approved, and to about 170 on 2026-12-07, when the owner approved Stage X2 of `xenv_harmonized_design.md`, the
harmonized TextWorld test with the same estimands, controls and matched success twins as X1, and to about 175 on
2026-12-08, when the owner approved the review-recommended X2 raw-transcript format arm and the object-name test
within TextWorld, with the τ-bench and BabyAI stages (X3/X4) revised and deferred past 2026-12-17; and to about 200 the same day, when the
owner decided that the agent-harm result is carried by two models from different developers (deviation D-AH5), adding
about 15–25 GPU-hours).

**Updated 2026-12-12 12:40 EST.** Post-course GPU use is about 162.1 GPU-h (107.9 before 2026-12-11 plus 54.2 recorded
in the shared ledger from `sacct`). Unused reservations of finished or stopped studies have been returned; 23.3 GPU-h
remain unallocated below the ceiling, beyond the 5 GPU-h reserve, and none of it is committed. Completed since the
08:10 table:

| Study | Outcome | Results note |
|---|---|---|
| FAM other model family (Qwen3-1.7B) | replicated: settled-retry spread against both comparators; PRm keeps 0.83 | research/FAM-family (a682095) |
| W2s shortcut break and CPU follow-up | shortcut on takes, take-specific; the follow-up finds the residual mention effect is mostly plain mention, not decisiveness | research/W2-format-acq (09a097b) |
| W6c, W6d (from scratch, CPU) | W6c: no reading; W6d written up as a milestone, not run | research/W6-scratch (3d66deb) |
| X34 practice scoring | practice infrastructure passed on items disjoint from evaluation; competence stays sealed until the primary construction is chosen | research/X34-design (231c07f) |
| B7Bt (OLMo-2 7B, learning rate 1e-4, 6 seeds) | B2's settled-retry result holds in nats: P − PR +2.30 (+2.01 to +2.59), P − S +2.29 (+2.11 to +2.48), PRm keeps 0.97 (4 seeds); much smaller in probability (+0.05 to +0.08 against +0.26 to +0.35 at 1B) and decisions (3–6% flipped against 29–37%), because 7B registers failures more strongly; no 7B-against-1B test; locked: no claim (registration fails); Q out of scope by design; 6.99 GPU-h | research/B7Bt (aef930c) |
| DR2 (dose and reversal in a pretrained LM) | stopped at its calibration gate: 4 of 6 stage-A starts competent, 5 required; no treatment contrast computed; failing seeds learn essentially nothing (registration about 0 nats), and one competent start lost the skill in stage B; the original DR OLMo failure is retained; 1.82 GPU-h | research/DR2 (e091016) |
| SIcal (competence calibration, post hoc) | not certified: twice the training leaves 2 of 6 fresh seeds collapsed (AUC 0.57; others 0.93–0.97); SI2's recipe 2 of 4 seeds at or above 0.90; doubled learning rate collapses all 3; 2.24 GPU-h | research/SIcal (fc91b93) |

Running: W8c planning extension (prep timed out on a CPU smoke; one infrastructure resubmission under deviation W8c-D1,
re-tag `research-W8c-design-frozen-2026-12-12-r1`, jobs 7705319 to 7705321) and W6e (CPU). All finished studies are
copied off ICE with SHA-256 verification.

**Updated 2026-12-12 08:10 EST.** Post-course GPU use is about 152.2 GPU-h by `sacct` (including time so far on jobs
still running: B7Bt main, FAM main, W2s). Completed since the 05:30 table:

| Study | Outcome | Results note |
|---|---|---|
| W8b planner attribution | the task line's cost to the planner is +5.3 points larger for privileged-trained models than same-information ones (4.4 to 6.3); attributable to privileged training | research/W8-planner (89ee91c) |
| W8LM language-model planner | only Qwen3-8B is competent; with the rules stated, no difference (+0.1 points) | research/W8LM (50c33bb) |
| W8LMb rules-free variant | Qwen is not competent without the rules (settled AUC 0.742 against 0.75) | research/W8LM (50c33bb) |
| DR dose and reversal | from-scratch platform (30 seeds): dose slope 0.86, anti-informed arm reverses (−1.93 against an exact −1.94), uncoupled 0; OLMo arm stopped at its competence gate | research/DR-dose (0fa8294) |
| SI2c support levels | not testable (unchanged skill gate); descriptively, dependence on supported twins falls 0.171 → 0.007 while held-out stays about 0.27 | research/SI2c (1fe47e5) |
| DK dissociation and timing | exploratory, post hoc: 23.7% of failed-retry probes dissociated per privileged 1B model (0 in comparison arms); distortion precedes registration in training | research/DK-dissociation (1e8e78e) |
| W6b skill kept | balanced: uninformative; no object named: shift persists, partial transfer; post hoc 16–23% dissociated | research/W6-scratch (da7dd9d) |

Running or queued: B7Bt main (research/B7Bt), FAM main (research/FAM-family), W2s (research/W2-format-acq); W6c (CPU) in
design. All finished studies are copied off ICE with SHA-256 verification.

**Updated 2026-12-12 05:30 EST** (actual use from `sacct`; the shared ledger holds the detail). Post-course use is about 139.5
GPU-h: 107.9 before 2026-12-11 and 31.5 since.

Completed since the 2026-12-11 table, with actual GPU-h and results note:

| Study | Actual GPU-h | Outcome | Results note |
|---|---|---|---|
| B 7B expansion | 2.75 | 10 of 12 runs diverged at the 1B learning rate; says nothing about scale | research/B-house B_runs.md (b93babe) |
| B2 replication | 5.57 | settled retries: spread against both comparators, retry exposure does not explain it; locked boxes not read | research/B2-replication B2_results.md (0c51768) |
| W2 format acquisition | 6.37 | format-only share 0.00; absent task line 0.31; symbolic 0.03 | research/W2-format-acq (fb193bb) |
| W3 oracle information | 1.34 | Qwen: stating the deciding condition leaves 0.14 of the effect | research/W3-oracle-info (11eb7db) |
| W5 cross-policy | 0.56 | exploratory; the broader mixture is better by about what pooling predicts | research/W5-crosspolicy (f7ea562) |
| W6 from-scratch | 0 (CPU) | four primary tests "difference"; the settled effect comes with lost recognition | research/W6-scratch (7fb549d) |
| W8 planner | 0.21 | task line costs a privileged-trained planner 5.6 points; not yet attributed | research/W8-planner (8691dd5) |
| F1 coherence | 2.68 | coherence-only contradicted (TextWorld) | research/F1-coherence (ecbe222) |
| F2 cue-free | 1.69 | no model competent on cue-free pairs | research/F2-cuefree (1d25575) |
| F3 and F3b belief | 3.20 | F3 not assessable; F3b: Qwen can report the location but its prediction ignores it | research/F3-belief (7232930) |
| FM observation format | 1.46 | no model competent in all formats; exploratory only | research/FM-format (7c0d9a6) |
| T training stages | 4.47 | no checkpoint competent on cue-balanced pairs; competence tests only | research/T-stages (f43c345) |
| SYN pilot | 0.32 | gate failed: no model handles a printed state change | research/synthetic-tsys (da2fdf3) |
| SI2 | 0.80 | stopped at its stage-1 gate (seed 1 competence 0.898 against 0.90) | research/SI2 (9781476) |

Approved by the owner on 2026-12-12 (all post hoc), with caps: W8b 0.6, SI2c 2.5, B7Bt 12, W8LM 5, W2s 5, DR 6, FAM 7, DK 2;
W6b runs on CPU. If every cap were spent the program would reach about 181.6 of the ~200 ceiling; 13.4 GPU-h stay
unallocated as contingency for calibration failures and reruns, beyond the owner's 5.

**Updated 2026-12-11 08:00 EST.** The owner widened the program on 2026-12-11; from here the single source of commitments is
the shared ledger (kept with the local run archive), where every study has a hard cap and reserves the worst case of each
job before submitting it. Used before this ledger: 107.9 GPU-h. Contingency held back: 5. Every workstream with a GPU run
is now frozen and queued. Figures below are caps and worst-case reservations, not use.

| Study | Branch | Cap | Reserved | Jobs (first, or whole chain) |
|---|---|---|---|---|
| B 7B expansion | research/B-house | 9.0 | 9.0 | 7687623, 7688327 (H200 retries after out-of-memory on H100) |
| B2 replication | research/B2-replication | 17.5 | 15.42 | 7689232 to 7689237 |
| W2 format acquisition | research/W2-format-acq | 14.0 | 12.29 | 7688787 to 7688792 |
| SI2 selective invariance | research/SI2 | 10.0 | 9.83 | 7690448, 7690449 |
| T training stages | research/T-stages | 7.0 | 7.0 | 7689842 to 7689844 |
| F1 coherence control | research/F1-coherence | 5.0 | 4.0 | 7689545, 7689546 |
| F2 cue-free discrimination | research/F2-cuefree | 4.0 | 3.0 | 7688994 to 7688999 |
| F3 belief consistency | research/F3-belief | 4.0 | 3.5 | 7689419 to 7689424 |
| W3 oracle information | research/W3-oracle-info | 3.0 | 2.74 | 7689000 to 7689004 |
| FM observation format | research/FM-format | 3.0 | 2.47 | 7689628, 7689629 |
| W5 cross-policy | research/W5-crosspolicy | 2.0 | 1.99 | 7689340 to 7689344 |
| SYN synthetic-world pilot | research/synthetic-tsys | 1.5 | 0.75 | 7688584 |
| W8 planner | research/W8-planner | 1.0 | 0.84 | 7689405 to 7689410 |
| X34 foundations | research/X34-design | 1.0 | 0 | identity smoke cancelled before start to free queue slots |
| W6 from-scratch Transformer | research/W6-scratch | 0 | 0 | 7690021, 7690022 (CPU) |
| W7 theory validation | research/theory-validation | 0 | 0 | complete (CPU) |
| W9 iterated learning | research/W9-iterated | 0 | 0 | specification and code skeleton (CPU) |

Caps total 82.0, so the program would reach 189.9 of the ~200 ceiling if every cap were spent; 5.1 GPU-h are unallocated.

**Updated 2026-12-10 14:50 EST.** The owner approved B's pre-specified 7B expansion: 12 runs, jobs 7684028 and 7684029,
about 6 GPU-h estimated, inside B's 20 GPU-h cap. Post-course used: 107.8 GPU-h. Committed: about 6 more, so about
114 in all, about 86 below the ~200 ceiling, none of it allocated.

**Updated 2026-12-10 13:00 EST** (from `sacct`, every job started after 2026-12-03 12:00, GPU count × elapsed). Supersedes the
2026-12-09 18:45 table below. Only B changed: its grid finished (7528621 completed 11:05) and was analysed (results note
`B_results.md`, d9d596a on research/B-house). B's measured total is 7.2 GPU-h (smoke 0.14, learning-rate runs and gate
0.18, grid 6.89), against 6.4 in the earlier table. **Post-course total 107.8 GPU-h. Nothing is queued or committed.**
About 92 GPU-h remain below the ~200 ceiling, none of it allocated. The B 7B expansion (12 runs, about 6 GPU-h,
pre-specified in the B design) has not been submitted and needs the owner's decision.

**Updated 2026-12-09 18:45 EST** (from `sacct`, every job started after 2026-12-03 12:00, GPU count × elapsed). This supersedes the
13:45 table below, which is kept for the record.

| Workstream | Used by 2026-12-09 18:45 EST | Status and remaining |
|---|---|---|
| A | 33.6 | complete |
| A2 (OLMo-2-7B) | 17.4 | **complete**: training 7591929–31, finishing 7591932, analysis 7591933 (all COMPLETED 16:06); the multi-scale co-report (D-A2-2) run on the login node 18:32, CPU only; results note pending |
| B (house training) | 6.4 | grid job 7528621 pending on priority (expected start about 23:30): about 1–2; 7B expansion not submitted |
| C, D, E | 5.3, 4.1, 4.1 | complete |
| Agent harm | 18.1 | complete, no further jobs (G2 failed; see the 13:45 table). 44–49 GPU-h released, unallocated |
| Generalization ranks 1–5 (X-probe, N′) | 7.8 | complete, analyses included |
| X1 | 1.7 | complete |
| X2 (harmonized TextWorld) | 1.6 | complete |
| X2-D1 (raw transcripts) | 0.5 | complete |
| X2N | 1.9 | **complete**: first smoke 7636307 (output set aside unread, X2N-D1), smoke rerun 7662625, full runs 7663154–57, analysis 7663158; results note e257cc5 on research/X2N-names |
| Selective-invariance pilot | 4.6 | complete |
| **Total** | **107.0** | **about 1–2 more committed (B grid only)** → post-course total about 108–109; about 91–92 below the ~200 ceiling, none of it allocated |

**Updated 2026-12-09 13:45 EST** (from `sacct`, every job started after 2026-12-03 12:00, GPU count × elapsed). This supersedes the
02:10 table below, which is kept for the record.

| Workstream | Used by 2026-12-09 13:45 EST | Status and remaining |
|---|---|---|
| A | 33.6 | complete |
| A2 (OLMo-2-7B) | 15.3 | three training runs running, then finishing and analysis jobs: about 3–4 more (cap 25) |
| B (house training) | 6.4 | grid job 7528621 pending on priority: about 1–2; 7B expansion not submitted |
| C, D, E | 5.3, 4.1, 4.1 | complete |
| Agent harm | 18.1 | **complete, no further jobs.** Exposure gate G2 failed on both splits (games with any strict visit 41% and 39% against 50%), so by the frozen rule (design §6) no world-model loop runs and Stages 2–3 are reported alone (83c2b4a, 7e8a153). The 44–49 GPU-h still reserved for it are released; spending any of it needs the owner's approval |
| Generalization ranks 1–5 (X-probe, N′) | 7.8 | X-probe and N′ GPU jobs complete; analyses outstanding (CPU) |
| X1 | 1.7 | complete (full run and analysis) |
| X2 (harmonized TextWorld) | 1.6 | complete (full run and analysis) |
| X2-D1 (raw transcripts) | 0.5 | complete (full run and analysis) |
| X2N | 0.1 | smoke rerun at a new tag after fix X2N-D1 (approved by the owner 2026-12-09), then the full run if its gate and cost rule pass: about 1–5 (X2-D1 + X2N cap 9) |
| Selective-invariance pilot | 4.6 | complete (29 runs; cap 15) |
| **Total** | **103.2** | **about 6–11 more committed** → post-course total about 109–114; about 85–90 below the ~200 ceiling, none of it allocated |

**Reconciled 2026-12-09 02:10 EST** (from `sacct`, jobs started after 2026-12-03 12:00; details and per-job verification in
[status_2026-12-09.md](status_2026-12-09.md)). This table superseded the 2026-12-06 table below, which is kept for the record.

| Workstream | Used by 2026-12-09 02:00 EST | Remaining, central (cap), from each design's own costing |
|---|---|---|
| A (natural trajectories) | 33.6 | 0 (complete) |
| A2 (OLMo-2-7B) | 0.4 | about 15–17 (cap 25) |
| B (house training) | 6.4 | about 1–2 for the 17 remaining grid runs; about 6 more if the 7B expansion runs (not submitted) |
| C, D, E | 5.3, 4.1, 4.1 | 0 (complete) |
| Agent harm (minimal two-model tier, D-AH5 item 5 as amended by D-AH6; supersedes "55, cap 73, plus 15–25") | 3.6 (2.85 of it the invalid smoke, D-AH7) | about 58–64 more (total 62–67 central, range 49–92, cap 85); the fuller tier (total about 120) runs only with ledger headroom and owner approval, and is dropped first |
| Generalization ranks 1–5 (X1, X-probe, N′) | 0.2 | about 18 |
| X2 (harmonized TextWorld) | 0 | about 8–11 (cap 11) |
| X2-D1 and X2N | 0 | about 5–8 (cap 9) |
| Selective-invariance pilot (approved by the owner 2026-12-09 with conditions: frozen design `research-SI-design-frozen-2026-12-09-r1`, nice 2500, `--deadline` 2026-12-15 12:00, budget guard; descriptive pilot only) | 0 | about 5.3 central (1.1 if stage 1 stops it; 2.7–11 by GPU type), hard cap 15 |
| **Total** | **57.5** (of which 2.9 lost to failed jobs) | **about 105–118 central** → post-course total about 163–175 central (about 229 if every study hit its cap); headroom to the ~200 ceiling about 25–37 at central estimates, none at the caps |

Earlier table (2026-12-06):

| Workstream | Used by 2026-12-06 03:00 EST | Approved, not yet used (planning figure, cap) |
|---|---|---|
| A (natural trajectories, incl. R seeds 4–5 running) | 32.1 | about 2 to finish R4/R5 |
| A2 (second backbone, OLMo-2-7B) | 0 | about 15–17 (cap 25) |
| B (house training) | 2.2 | grid remainder, about 18 |
| C (checkpoint ladder) | 5.3 | 0 (complete) |
| D (exposure) | 4.1 | 0 (complete) |
| E (mechanism) | 4.1 | 0 (complete) |
| Agent harm (fuller version; two developers per D-AH5, 2026-12-08) | 0 | about 55 central (cap 73), plus about 15–25 for the second developer's model (costed in D-AH5) |
| Generalization / training origin, ranks 1–5 (O′ dropped, its budget moved to N′) | 0 | about 18 |
| Generalization stage X2 (harmonized TextWorld; approved 2026-12-07, only if frozen by 2026-12-11) | 0 | about 8–11 (cap 11) |
| X2 raw-transcript format arm and object-name test in TextWorld (approved 2026-12-08; only if frozen by 2026-12-11) | 0 | about 5–8 (cap 9) |
| **Total** | **47.8** | **about 144 central, 181 at the caps** → post-course total about 192 central, about 229 if every study hit its cap |

The used column's rows are rounded to 0.1 GPU-hour and sum to 47.8; the total was given as 47.7 before 2026-12-06
(corrected after audit; the 0.1 difference is rounding and changes no planning figure). Course-era use (jobs from
2026-09-22 to 2026-12-03): about 412 GPU-hours. The caps are hard stops per study; if the
central estimates are exceeded, the studies' own pre-specified drop orders apply.
At the caps the total would exceed the ceiling; the coordinator will tell the project owner before any study is
allowed past its central estimate in a way that would take the total above about 200.
