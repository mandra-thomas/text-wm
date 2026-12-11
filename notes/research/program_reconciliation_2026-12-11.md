# Program reconciliation: what exists for each workstream of the expanded program (2026-12-11)

**What this note is.** On 2026-12-11 the research was widened into a program on learning predictive models from
agent-generated experience, with nine new workstreams (W1 to W9 below) added to eight studies already in progress
(F1, F2, F3, T, SYN, FM, X34 and the queued 7B expansion of B). This note maps, for each of them, what already exists
(completed, queued or partly implemented, with the code that can be reused), what would duplicate earlier work, and
what is genuinely new. It also lists every completed post-course result with its branch and commit, and every Slurm
job since 2026-12-03 with its state and GPU-hours. It is a factual map only. It designs nothing, changes no frozen
study, and does not edit the claims register (`claims_register_2026-12.md`), which stays the authority for every
result's wording and numbers.

**Sources read, and when.** Everything was read on 2026-12-11 between about 04:50 and 05:30 EST.

- Git: every `origin/research/*` branch after `git fetch` (tips listed in section 1), `origin/main` at 485c012, and the
  local branches and worktrees of the running studies, which were **not yet on origin** at that time (F1, F2, F3, T,
  FM, and the newer local tips of SYN and X34). For those, the descriptions below come from their committed code
  docstrings and commit messages and from uncommitted files in their worktrees; none of them had a committed design
  note, so every statement about them is provisional and their own design notes, once committed, govern.
- Slurm: `sacct -u gmat3 -S 2026-12-03 -X` on ICE (272 job records), `squeue -u gmat3`, and every
  `/storage/ice1/2/1/gmat3/research/*/jobs.txt` (only `A2/jobs.txt` and `B/jobs.txt` exist).
- Ledgers: the GPU ledger table in `notes/research/README.md` on this branch (last updated 2026-12-10 14:50 EST) and
  the shared compute ledger `text-wm-runs-archive/ledger/ledger.tsv` (via `ledger.py status`, 2026-12-11 05:08 EST),
  which is the single source of current commitments from 2026-12-11 on.

**Terms used throughout.** The *task-line object effect* (historically "goal effect") is the change in a world model's
predicted success for an action when only the episode's one-line task changes from one naming the action's object
(*aligned*) to one naming another object (*swapped*). A *settled* (or *determined*) failure is an action whose failure
the visible history already proves, so any such change there is unwarranted. *Privileged* (P) trajectories come from a
scripted player that sees the hidden layout; *same-information* (S) trajectories from one that sees only what the world
model sees; *replayed* (PR) trajectories repeat P's actions on freshly drawn layouts, so the actions carry no
information about the state; *randomized-goal* (R) trajectories are P's with the task line redrawn at random. The
*house environment* is the small simulated house of Workstream B (six boxes, a key and a coin, locks, noisy looks), in
which the exact success probability of every action can be computed.

## 1. Branch tips at the time of reading

| Branch | Tip on origin | Content relevant here |
|---|---|---|
| `research/post-course-2026-12` | 565d226 | README with rules and the GPU ledger table; claims register (last change a03b3a7); status notes; synthesis |
| `research/A-natural` | b54382a | A design and results; trajectory generation, LoRA training and scoring code (`wf/research/*`) |
| `research/A2-backbone` | 351a11b | A2 design and results; `wf/research/backbone.py` |
| `research/B-house` | e740aae | B design, deviations D-B1 to D-B5, results, runs; house environment `wf/research/house/`; analysis scripts |
| `research/C-ladder` | 49e9b70 | C design, runs, results; `wf/c_ladder.py`, `wf/c_ladder_score.py` |
| `research/D-exposure` | e480d39 | D design with its gate result; `wf/d_exposure.py` |
| `research/E-mechanism` | d86ebff | E design and results; `wf/e_chain.py` |
| `research/X-items` | b09ea53 | X1, probes P2 to P4, N′, T0 learning curves, C5 cue-only baseline |
| `research/X2-textworld` | ff4e461 | X2 design, runs and results; X2 TextWorld generator, policy, prompts and scorer (`wf/research/x2/`) |
| `research/X2-D1-tx` | 86c75bb | X2-D1 (raw-transcript format) results |
| `research/X2N-names` | e257cc5 | X2N (object names and goal role) results |
| `research/X34-design` | 86096bf (local tip a78b8d1) | X3/X4 design, frozen cross-environment rules and predictions |
| `research/synthetic-tsys` | 155c2df (local tip 36b6d4b) | synthetic transition-system design v2; v3 code (local, work in progress) |
| `research/agent-harm` | 7e8a153 | agent-harm design, deviations, Stage 2/3 readout; `wf/agent_harm/` |
| `research/generalization` | 2fb71d4 | harmonized re-analysis of stored scores across environments |
| `research/selective-invariance` | 31901a9 | SI design (frozen), pilot run record; `wf/research/si/` |
| `research/theory-invariance` | 8d2bb8e | theory note with predictions for B (§8) and the proposed tests (§9); `scripts/research/theory_sim.py` |

Local only at the time of reading (not on origin): `research/F1-coherence` (610f049), `research/F2-cuefree` (f8133fd),
`research/F3-belief` (ff9056a), `research/T-stages` (256fd70), `research/FM-format` (86c75bb, no own commit yet).
Program branches created locally with no commit of their own yet: `research/W2-format-acq` (at A2's tip),
`research/W5-crosspolicy`, `research/W6-scratch`, `research/W8-planner` (at B's tip), `research/theory-validation` (at
the theory tip). `research/B2-replication`, `research/W3-oracle-info` and `research/SI2` did not exist yet. *(Added later on
2026-12-11: all eight program branches have since been pushed with design notes. Those notes govern; the entries in
section 6 describe what existed before them.)*

## 2. Current commitments (shared ledger, 2026-12-11 05:08 EST)

The shared ledger is the single source of current commitments. Its status output at the time of reading:

| Study | Cap (GPU-h) | Reserved | Actual (since ledger start) | Headroom |
|---|---|---|---|---|
| B2 (W1) | 14.0 | 0 | 0 | 14.0 |
| B7B (B's 7B expansion) | 9.0 | 9.0 | 0 | 0 |
| F1 | 5.0 | 0 | 0 | 5.0 |
| F2 | 4.0 | 0 | 0 | 4.0 |
| F3 | 4.0 | 0 | 0 | 4.0 |
| FM | 3.0 | 0 | 0 | 3.0 |
| SI2 (W4) | 10.0 | 0 | 0 | 10.0 |
| SYN | 1.5 | 0 | 0 | 1.5 |
| T | 7.0 | 0 | 0 | 7.0 |
| W2 | 14.0 | 0 | 0 | 14.0 |
| W3 | 3.0 | 0 | 0 | 3.0 |
| W5 | 2.0 | 0 | 0 | 2.0 |
| W6 | 2.0 | 0 | 0 | 2.0 |
| W7 (theory validation) | 0 | 0 | 0 | 0 |
| W8 | 1.0 | 0 | 0 | 1.0 |
| W9 | 0 | 0 | 0 | 0 |
| X34 | 1.0 | 0 | 0 | 1.0 |

The ledger records a ceiling of 200 GPU-h, a contingency of 5, and 107.9 GPU-h used before the ledger started. It
gives 80.5 GPU-h allocated as caps, a program total of 188.4 if every cap is spent, and 6.6 GPU-h unallocated below the
ceiling minus the contingency. The only reservation is B's 7B expansion: jobs 7687623 and 7684029, 2 jobs × 4.5 h on
H200, both PENDING on priority (squeue at 05:05 gave 7684029 an estimated start of 2026-12-12 01:40).

The older ledger table in `README.md` (2026-12-10 14:50 EST) gives 107.8 GPU-h used post-course and about 6 committed
for the 7B expansion. The difference from the shared ledger's 107.9 is the 0.12 GPU-h of the failed 7B job 7684028
(section 7), counted in the shared ledger's "used before ledger" and not yet in the README table.

## 3. Completed post-course results, with branch and commit

Each row names the result note and the last commit that touched it. The verdict column repeats the study's own label in
short form; the claims register entry named in brackets carries the full wording, numbers and caveats.

| Study | What it asked, in plain words | Result note (branch, commit) | Verdict in short (register entry) |
|---|---|---|---|
| A, natural trajectories (Llama-3.1-8B base, LoRA) | Does the information available to the policy that generated ALFWorld training trajectories (privileged, same-information, more exploration, randomized task line, provenance tags) shape the effect a fine-tuned world model learns? | `A_results.md` (`research/A-natural`, b289931) | fine-tuning raises the effect in every arm; privileged minus same-information not determined; randomizing the task line removes about 70 to 80% on probability scales but no standardized difference was detected (PC-1 to PC-12) |
| T0 learning curves (CPU, on A's runs) | How the effect and competence develop over fine-tuning, at six checkpoints per run | `T0_curves_results.md` (`research/X-items`, 2fb71d4) | post hoc; effect appears early on the standardized scale and keeps growing in nats (PC-11, PC-12) |
| A2, second backbone (OLMo-2-7B base) | The same as A on another backbone, arms S, P, R, 3 seeds | `A2_results.md` (`research/A2-backbone`, 351a11b) | frozen reading "mixed": every arm above the backbone, the randomized arm less than S (PC-13 is still marked pending in the register, which predates this note) |
| B, house environment (OLMo-2-1B, 102 runs) | Which training distributions and supervision signals produce, spread or remove excess task dependence, against exact probabilities | `B_results.md` (`research/B-house`, d9d596a) | privileged minus replayed excess a difference at both generators; privileged minus same-information on settled probes a difference at the informative generator; five of eight primary tests not determined (PC-38, PC-39, the latter still pending in the register) |
| C, checkpoint ladder (transcript formats) | Which post-training stage changes the effect, in formats a base model can read | `C_results.md` (`research/C-ladder`, b09b125) | frozen gate failed for every checkpoint; under rule C-D2, OLMo-2-7B negative at every stage, Tülu DPO and RL above zero (PC-14 to PC-22) |
| D, exposure without the admissible list | How often a verifier faces a goal-biased decision without the action list | gate section of `D_exposure_design.md` (`research/D-exposure`, e480d39) | gate failed (4.5% exposed against 10% needed); no verifier scored (PC-23, PC-24) |
| E, retrieval against application | Does the task line move the stated deciding fact, the prediction given that fact, or both? | `E_results.md` (`research/E-mechanism`, d86ebff) | Qwen plain: most of the effect survives a forced correct fact; joint account undecided; Llama fails the gates (PC-25 to PC-31) |
| Generalization re-analysis | Harmonized re-analysis of stored TextCraft and τ-bench scores | `xenv_reanalysis_results.md` (`research/generalization`, 2fb71d4) | shift on failures recurs; matched discrimination cost not determined (PC-32, PC-33) |
| X1 | ALFWorld failures against matched success twins in four chat models, plus a transcript arm | `x1_results.md` (`research/X-items`, 3b10f64) | shift on failures positive on both readouts; discrimination cost not determined on average, with a determined narrowing for Llama-3.1-8B (PC-48 to PC-51) |
| Probes P2 to P4 and N′ | Which checkpoints can read transcripts; does the fine-tuned effect need object information in the training task line? | `entries_P2_P3_P4_Np_results.md` (`research/X-items`, e779978) | probes: gate readings only; N′ not determined (PC-55, PC-56) |
| C5 cue-only baseline | Do surface cues alone separate X1's and X2's twins from failures? | `c5_cue_baseline.md` (`research/X-items`, b09ea53) | yes, area under the curve 0.97 to 1.00 (PC-61) |
| X2 | The same estimands in TextWorld against an ALFWorld stratum built with the same policy | `x2_results.md` (`research/X2-textworld`, ff4e461) | shift in both item sets for both competent models; discrimination cost not determined across environments (PC-52, PC-53) |
| X2-D1 | X2's items as raw transcripts | `x2_d1_tx_results.md` (`research/X2-D1-tx`, 86c75bb) | descriptive; sign differs by model (PC-54) |
| X2N | Object names × goal desirability within TextWorld | `x2n_results.md` (`research/X2N-names`, e257cc5) | "not separated"; lexical, semantic and verb-frame accounts contradicted; goal-dependent distortion untested (PC-45 is still marked pending in the register) |
| Agent harm | Does giving the world model the task harm a planner without the admissible list? | `agent_harm_stage23_readout.json` (`research/agent-harm`, 83c2b4a; branch tip 7e8a153) | exposure gate G2 failed (41% and 39% of games against 50%); no loop ran; harm not determined; offline Stage 2 descriptive (PC-57, PC-58) |
| Selective-invariance pilot | Can training remove task dependence where the history settles the outcome and keep it where it does not? | `SI_pilot_runs.md` (`research/selective-invariance`, 31901a9) | descriptive pilot; H1 not testable; the selective arm was not selective; copy arms lost the task gain (PC-59) |
| Theory note | A minimal model of task invariance; predictions for B | `theory_task_invariance.md` (`research/theory-invariance`, 8d2bb8e; predictions tag `research-theory-B-predictions-2026-12-09`) | analytic, exploratory, not reviewed (PC-60); compared with B in `B_results.md` §8 |

Course-era results are on `main` (485c012) and in Part 1 of the claims register; the ones that matter for the new
workstreams are named where they apply below.

## 4. Reusable assets

**Environments and exact oracles.**

- `wf/research/house/world.py` (`research/B-house`): the house environment, the three behaviour policies (random
  tester, same-information, privileged, each with an exploration rate), and exact interventional and observational
  success probabilities by enumeration of the 3,136 hidden states, including the mixture, tagged and randomized-goal
  conditionals and the settle-type classifier. `wf/research/house/data.py`: training sequences for every B arm and the
  probe builder. `wf/research/house/run.py`: LoRA training and probe scoring on a language model.
- `wf/research/si/world.py` (`research/selective-invariance`): a variant of the house world with its own oracle,
  settle types and policies; `wf/research/si/toy.py`: a penalised logistic-regression learner of known capacity
  (additive or interactive in the task features), which is not a language model.
- `scripts/research/theory_sim.py` (`research/theory-invariance`): a finite world with logging arms U, S, P, P5, PR,
  R, RS, Rsel, C and Q, exact logged and interventional conditionals, and four simple learners (a noisy verdict reader,
  a window count model, logistic regressions with and without the verdict feature).
- X2's TextWorld generator, informed explorer policy, prompts and scorer (`wf/research/x2/`, `research/X2-textworld`),
  reused by F1, F2, F3, T and FM.
- ALFWorld trajectory generation with privileged and same-information scripted policies (`wf/research/gen_trajectories.py`,
  `policies.py`, `arms.py`, `research/A-natural`).

**Trained models and data on ICE** (sizes at 05:15 EST).

- A: 147 adapter files under `research/A/runs/` (19 runs: P and S five seeds, P′, R and T three seeds, plus learning-curve
  checkpoints) and the trajectories in `research/A/traj/`; 13 GB in all.
- A2: 11 adapter files (nine final adapters of S, P, R × 3 seeds, plus sweep), 1.1 GB.
- SI: 58 adapter files from the pilot, 5.8 GB.
- X: N′ runs (five seeds) and the probe outputs, 3.1 GB.
- B: **no adapters on ICE**. The 1B adapters were removed on 2026-12-11 after a hash-verified copy to
  `text-wm-runs-archive/research_2026-12/B/`; configs, seeds and the probe file remain on ICE (648 MB). Any reuse of
  B's 102 trained models needs a restore from the archive through the coordinator.

**Analysis and statistics.** B's frozen `B_analysis.py` and `B_postprocess.py` (seed-paired t tests, Holm, the ±0.25
nat equivalence margin, settled-probe subsets); the seed-level values in `B_postprocess.json` and `B_metrics.json` in the
archive, which are the real pilot variances for power calculations in the house environment; X1's estimands,
bootstrap and reading rules (`wf/research/x1.py`), reused by F2; A's and A2's frozen analyses and A2's multi-scale
co-report.

**Agent loops.** `wf/agent_harm/` (planner, loop, world-model wrapper, policies, gates, statistics, offline readout),
`wf/agent/` on `main` (ReAct agent and foresight), `wf/decisionsim_agent.py` (course-era decision simulation),
`wf/d_exposure.py`.

## 5. The running studies

Each entry gives what the study is (from its code and commits; see the caveat in the preamble), what it builds on,
where it would duplicate earlier work, what is new, and its boundary with the new workstreams.

**F1, coherence control** (`research/F1-coherence`, local; code `wf/research/f1c/build.py`, uncommitted; cap 5).
Minimal-pair histories in X2's TextWorld worlds that share a prefix and differ in one inserted step before the agent
leaves a room: nothing inserted, `examine B`, or `take B` (visible pursuit of another object B). The test action, a take
of the task's object X away from its receptacle, fails in all three, provably from the history. *Builds on* X2's
generator, explorer policy and checker. *Earlier work on the same question:* the counterfactual-task arm of the course
era (CE-16), which left the point estimate close and did not rule out the coherence confound. *New:* a direct
manipulation of which object the history's own policy visibly pursued. *Boundary:* this is an inference-time
manipulation of the history's apparent policy; W5 (cross-policy) is about the policy that generated training data.

**F2, cue-free discrimination items** (`research/F2-cuefree`, local; builder committed at f8133fd, analysis and
scoring uncommitted; cap 4). Pairs of scripted TextWorld histories differing only in two pivot steps, so that the last
observation no longer gives the answer away, scored with X1's estimands (shift on failures, discrimination cost) and a
cue-only control. *Builds on* X1 and X2. *Would duplicate* X1/X2's discrimination test if the pairs kept the surface cue
that C5 found (AUC 0.97 to 1.00); removing that cue is its purpose. *New:* a discrimination test in which cue and outcome
come apart, the condition named under K-4 and K-6 of the register.

**F3, belief consistency** (`research/F3-belief`, local; `wf/research/f3/`, uncommitted; cap 4). Elicits, under each
task line, the model's yes/no beliefs about each precondition of the failing take (location, containment, openness,
empty hands), a foil and a dynamics rule, and compares the shift in predicted success with the shift implied by the
belief changes. *Builds on* X2's items and prompts (byte-identical success question). *Earlier work:* E forced a correct
statement of the deciding fact (forced-fact mediation, almost no power in Qwen's regime, PC-28). *New:* the elicited
(not forced) belief test proposed under K-12. *Boundary with W3:* F3 measures beliefs without supplying information;
W3 supplies information.

**T, training stages** (`research/T-stages`, local; `wf/research/T/`, uncommitted; cap 7). Scores three checkpoint
lineages (OLMo-2-7B base, SFT, DPO, Instruct; OLMo-2-1B the same four; Llama-3.1-8B base and Tülu 3 SFT, DPO, RL) and
**A2's nine fine-tuned adapters (S, P, R × 3 seeds)** on X2's TextWorld and ALFWorld items and a new delayed-success
twin set, in raw transcript, chat (post-trained checkpoints only) and A's training format, with one primary family per
lineage. *Builds on* C's checkpoint pins and items, X2's items and scorer, A2's adapters. *Would duplicate* C if it
re-scored C's ALFWorld transcript items at C's checkpoints; it uses X2's items and the delayed twins instead. *New:* the
same lineages on TextWorld and on cue-balanced successes, and A2's fine-tunes in several formats. *Boundary with W2:* T
already scores A2's controlled fine-tunes (natural and randomized task lines, final checkpoints) in several formats.
Scoring those again under W2 would duplicate T.

**SYN, synthetic transition systems** (`research/synthetic-tsys`; design v2 at 155c2df on origin, reviewed
2026-12-08; v3 code at 36b6d4b, local, "before review; no score exists"; cap 1.5, pilot only). Pretrained models read
printed rules of generated transition systems and predict outcomes; the confirmatory family is limited to rule-family
and depth contrasts; naming and desirability replicate X2N. *Boundary with W6:* SYN tests inference in pretrained models
with printed rules; W6 trains models from initialization. *Boundary with W2:* SYN's events are not task lines learned
in training.

**FM, observation format at inference** (`research/FM-format`, local; `wf/research/fm/`, uncommitted; cap 3). A
half-fraction factorial (eight cells) over four two-level format factors on X2's items: chat against plain text, full
sentences against terse room blocks, TextWorld banner or not, task line at the top or at the end; plus exploratory
cells, and Qwen without the empty think block. *Earlier work:* X2-D1 (raw transcripts), C (transcript formats), the
course-era think-block audit (CE-2). *New:* a controlled factorial of format at inference. *Boundary with W2:* FM varies
format at inference in fixed models; W2 concerns what training on a format teaches.

**X34, foundations of X3 and X4** (`research/X34-design`; cross-environment rules and predictions frozen 2026-12-08,
tags `research-X34-*`; τ-bench item and BabyAI-as-text code uncommitted in `wf/research/x34/`; cap 1, validation smoke
only). X3 (harmonized τ-bench) and X4 (BabyAI as text) mains were deferred past 2026-12-17 on 2026-12-08. No overlap with
the nine workstreams beyond shared cross-environment rules.

**B's 7B expansion** (`research/B-house`, e740aae; ledger study B7B). Pre-specified in B's design (§7) and approved
2026-12-10: OLMo-2-7B base, arms S, P, PR, T, Q and M50 (half privileged), informative generator only, seeds 0 and 1,
12 runs, descriptive only. Job 7684028 (seed 0) failed on an H100 with out-of-memory in the first training step (0.12
GPU-h); seed 0 was resubmitted once as 7687623 on H200 only; 7684029 (seed 1) was moved to H200. Both pending. If H200
also fails, the run is reported as not run (no automatic code change). **Any 7B house run of these arms and seeds in
another study would duplicate it.**

## 6. The nine workstreams

### W1. B expansion and targeted replication (`research/B2-replication`, cap 14)

*What exists.* The full 1B grid of B: 102 runs (12 arms × 2 generators × 3 seeds on OLMo-2-1B base; 5 arms × 2 × 3 on
1B Instruct), frozen analysis, post-processing, and seed-level values in the archive. Of the eight Holm-corrected
primary tests, three are differences and five are not determined (B_results §5). The not-determined tests closest to
the threshold are privileged minus replayed on settled probes at both generators (unadjusted p 0.050 and 0.051, every
seed difference positive) and privileged minus same-information on settled probes at the uninformative generator
(p 0.080). The 7B expansion is queued (section 5).

*What would duplicate.* Rerunning seeds 0 to 2 of any 1B arm (those exist); any 7B run of S, P, PR, T, Q or M50 at the
informative generator, seeds 0 or 1 (queued); re-deriving the theory-prediction comparison (B_results §8).

*Facts a replication design needs, from B's own notes.* The settled mean pools settle types of opposite sign for the
privileged arm (retry +2.22, locked +3.19, carried −4.95 nats at the informative generator; retry is 237 of the 297
probability-zero settled probes), so the pooled settled quantity mostly measures retries (B_results §6.2). Every P, R, T
and C run is flagged by the own-reference rule, so the "without flagged runs" family could not be computed (§4). The
locked-type test (test 8) has only 15 probes per run at the informative generator (D-B2). The 1B adapters are off ICE
(section 4). Seed-level variances for power are in `B_postprocess.json`.

*Genuinely new.* More independent seeds of the 1B contrasts whose three-seed estimates were not determined, with a
fresh seed range, and any per-settle-type primary quantity fixed in advance.

### W2. Format acquisition against learned goal dependence (`research/W2-format-acq`, cap 14)

The workstream separates learning to read the training format from learning a distortion, across task lines that are
natural, randomized, absent, neutral, object-free or symbolic, with checkpoints along training.

*What exists, by task line.*

- Natural task lines: A (Llama-3.1-8B, arms P, S, P′), A2 (OLMo-2-7B, S and P), B (OLMo-2-1B, house).
- Randomized task lines: A's R (3 seeds plus 2 post hoc), A2's R (3 seeds), B's R (3 seeds × 2 generators).
- Object-free task line: N′ (a constant object-free training task line on A's backbone, five seeds; not determined).
- Neutral task line: B's training data include "explore the house" episodes (one of three tasks), and every B probe is
  also scored under the neutral line. A and A2 have no neutral training line.
- Absent task line (no task line in training): **no run found** in A, A2, B, N′ or SI.
- Symbolic task line (a code instead of words): **no training run found**. SYN uses symbolic material only at inference.
- Checkpoints along training: A's T0 learning curves (six evaluation points per run for all 19 A runs, first-token
  readout, CPU re-analysis in `T0_curves_results.md`). B saved final adapters only. A2's per-checkpoint evaluations were
  not found in its notes.
- Format reading in pretrained and post-trained checkpoints: C (OLMo and Tülu lineages, transcripts), probes P2 to P4
  (OLMo pretraining checkpoints, Qwen base and post-trained), X2-D1, and the running T and FM studies.

*Reusable code.* A's trajectory generation, LoRA training (`train_wm.py`, `wmformat.py`, `wmscore.py`) and curve
evaluation; A2's backbone switch; B's house data and training; T0's curve analysis (`scripts/research/T0_curves.py`).

*What would duplicate.* Training more natural or randomized arms on A's or A2's backbones in A's format without a new
factor; re-scoring A2's final adapters across formats (T does this); re-analysing A's curves (T0).

*Genuinely new.* Absent and symbolic training task lines; matched checkpoint series for every task-line condition with
a competence (format-reading) measure and the effect measured at the same checkpoints in one design; neutral task lines
outside the house.

### W3. Oracle-information interventions (`research/W3-oracle-info`, cap 3)

*What exists (giving the model information it would otherwise have to infer).*

- At inference, course era: the full state in the prompt cuts the effect by about two thirds (CE-13); stating the
  deciding facts removes 25% of Qwen's and 2% of Llama's nats, and stating the environment's rules increases it
  (CE-18); existence statements (natural bridge, CE-21); claims in the prompt are read as evidence (CE-17); τ-bench
  authorization, where stating the backend rule removes none of Qwen's effect (CE-24).
- At inference, post-course: E's forced correct statement of the deciding fact (PC-25 to PC-27); X34's frozen
  rules-stated arm (designed, not run); F3 elicits beliefs (running, no information supplied).
- In training: B's soft-target arm Q supervises each take with the exact interventional probability (excess removed,
  legitimate use 0.34 against an exact 0.48 nats); B's and A's provenance tags (T); Word2World world models trained with
  the full state show no or a reversed effect (CE-13).

*Reusable assets.* A's 147 and A2's 11 adapter files on ICE; B's adapters in the archive (restore needed); E's chain
code (`wf/e_chain.py`); the house oracle for any exact-information arm.

*What would duplicate.* Full-state or stated-fact prompts on the course-era ALFWorld items in the same models (CE-13,
CE-18); forced-fact chains (E, which the owner asked not to duplicate); a Q-type training arm in the house at 1B (B).

*Genuinely new.* Oracle information supplied at inference to models whose training policy is known (A, A2, B fine-tunes),
so the effect of the information can be read against the training-data conditional; graded or partial oracle
information; oracle information on the cue-free items of F2.

### W4. Selective-invariance successor (`research/SI2`, cap 10)

*What exists.* The SI design (frozen at `research-SI-design-frozen-2026-12-09-r1`), its toy logistic learner, oracle
demonstration, CPU tests, and the GPU pilot (29 runs, 4.64 GPU-h): H1 not testable, because the natural arm showed no
dependence where training gave support (0.0068 total variation on the well-supported settled family against a 0.03
threshold) and 0.19 on the thinly supported twins; the selective arm was not selective; the copy arms lost the task
gain. In B: R (randomized), Q (soft interventional targets), C (counterfactual copies, which did not remove the settled
effect), T (tags, which overshoot). The theory note (§3.4, §9.3) argues that data-side remedies acting only on
determined transitions cannot fix a coarse reader, and names reading-side remedies (auxiliary supervision of the
verdict; invariance conditional on a supervised verdict) as untested.

*What would duplicate.* Another data-side selective arm in SI's world without a change that gives the lock family
training support (the pilot's stated blocker); re-running B's Q, C or R at 1B as if new; the SI toy pilot.

*Genuinely new.* Objective-side interventions: a loss term or auxiliary target that acts on the model's reading of the
history (verdict supervision, conditional-invariance penalties), none of which has been implemented on any branch.
Q is an objective-side intervention already measured in B and is the natural comparator.

### W5. Cross-policy generalization matrix (`research/W5-crosspolicy`, cap 2)

*What exists.* B already evaluated every arm on three evaluation-history distributions: random-tester histories (`int`
and its variants) and held-out privileged and same-information episodes at one of their own takes (`onpol_P`,
`onpol_S`), with KL divergence to each arm's own exact reference (B_results §6.6: every arm within 0.002 to 0.019 nats of
its own reference on held-out P episodes; shortfalls arise on tester histories). A evaluated on held-out trajectories and
a doubting-reader check (PC-10). That is a partial training-policy × evaluation-policy matrix in the house, three
evaluation columns wide.

*Reusable assets.* B's probe builder can produce held-out episodes from any policy; B's adapters (archive, restore
needed) or retraining (1B runs are cheap: B's grid jobs ran 17 runs each in about 0.9 to 1.0 GPU-h on H100 or H200 and 2.2 GPU-h on an L40S, about 0.05 to 0.13 GPU-h per run); A's and
A2's adapters and A's trajectories on ICE.

*What would duplicate.* Re-scoring B's arms on `int`, `onpol_P` and `onpol_S` (stored).

*Genuinely new.* Evaluation columns for every training policy (rand, PR, P5, the mixtures), the full square matrix with
exact references for each cell, and the ALFWorld version with A's and A2's adapters on trajectories from the other
policy.

### W6. From-scratch symbolic transformer (`research/W6-scratch`, cap 2, ice-cpu preferred)

*What exists.* No transformer trained from initialization on any branch. From-scratch learners that are not
transformers exist: SI's logistic toy (`wf/research/si/toy.py`), the four learners of `theory_sim.py`. All language-model
training so far starts from pretrained weights (A, A2, B, SI, N′).

*Reusable assets.* The house world and its exact oracle (symbolic tokenization is straightforward: 24 actions, a
handful of observations, three tasks); B's arms and data builder; SI's arms; theory_sim's arms.

*What would duplicate.* Nothing at the transformer level. Re-running SI's toy or theory_sim learners would.

*Genuinely new.* Separating effects induced entirely by the training distribution from pretrained tendencies, by
training the same arms from initialization.

### W7. Quantitative theory validation (`research/theory-validation`, cap 0, CPU only)

*What exists.* The theory note with qualitative predictions for B fixed before B's outputs were read (§8, tag
`research-theory-B-predictions-2026-12-09`), and their comparison with B's results (B_results §8). The simulation
`theory_sim.py` and its output. §9.1 proposes a CPU test: measure the cell-level quantities of the note's one-cell
formula on A's actual training trajectories and test whether they predict A's arm ordering and per-cell effects; this
has not been done.

*Reusable assets.* A's trajectories (`research/A/traj` on ICE and in the archive); B's exact references and stored
model scores (archive); theory_sim.

*What would duplicate.* Re-deriving the §8 comparison with B.

*Genuinely new.* The §9.1 quantitative test on A's trajectories; quantitative (not qualitative) predictions for B's
cells from B's own exact references; any learning-dynamics result (§9.2).

### W8. Functional planner, successor of agent harm (`research/W8-planner`, cap 1)

*What exists.* Agent harm: a planner using a world model in ALFWorld without the admissible list; its exposure gate G2
failed (strict failing-take visits in 41% and 39% of games against 50%), no world-model loop ran, and its power analysis
showed that even with G2 passed no null could have been bounded (minimum detectable difference about 2.0 and 1.4 decision
errors per episode against an expected 0.2 to 1.2); the no-list agent succeeded in 0 of 134 and 1 of 140 episodes.
Earlier: D (exposure 4.5%), Option C closed loop (CE-41), decision simulation Stages 1a and 1b (CE-38, CE-39), forced
ranking on encounter states (CE-40), RQ3 (CE-37), and the finding that a natural world model in the loop makes mostly
false-success errors (CE-42).

*Reusable code.* `wf/agent_harm/` (planner, loop, world-model wrapper, gates, statistics), `wf/agent/`,
`wf/decisionsim_agent.py`; the house world, where a planner's decisions can be scored against exact success probabilities
and the needed states occur by construction.

*What would duplicate.* Another ALFWorld loop with natural candidates and no admissible list, where exposure fell
short each time it was measured (D: 4.5% of states against the 10% its gate needed; agent harm: 41% and 39% of games
against 50%; *corrected 2026-12-11: an earlier version of this sentence misstated these figures*); offline acceptance of fixed failing strings (PC-58), which is a
string-likelihood shift and not harm.

*Genuinely new.* A planner whose decisions the world model demonstrably controls, in an environment where the states the
effect needs occur by construction and the consequence of each decision is known exactly.

### W9. Iterated learning (`research/W9-iterated`, cap 0, CPU only)

*What exists.* No iterated study on any branch. Every training study is single-round: a fixed logging policy produces
data, a model is trained once and evaluated (A, A2, B, SI, N′). The closed loops that exist put a world model in an agent
without retraining it (agent harm, Option C, RQ3).

*Reusable assets.* The house world's exact interventional and observational conditionals (which give exact references
for every round), B's policies and arms, SI's toy learner.

*What would duplicate.* Nothing at the multi-round level. A single round of W9 with a fixed policy is a B arm, so W9's
round-one controls must be computed against B's stored values rather than re-run.

*Genuinely new.* Repeated rounds in which the trained predictor shapes the next round's policy and data.

## 7. Duplication risks found

These are overlaps between planned or running work and work that exists or is queued. Each is a fact about overlap, not
a design recommendation.

1. **W1 (B2) and the queued 7B expansion.** Any 7B house run of arms S, P, PR, T, Q or M50 at the informative generator,
   seeds 0 or 1, duplicates jobs 7687623 and 7684029. Any 1B run at seeds 0 to 2 of an existing arm and generator
   duplicates B's grid. B2's seed range must therefore start above 2.
2. **W2 and T.** T scores A2's nine final adapters (natural and randomized task lines) in transcript, chat and A formats,
   and the OLMo and Tülu lineages. W2 scoring the same adapters or lineages across formats would duplicate T.
3. **W2 and A, A2, N′ and T0.** Natural and randomized training lines exist on three backbones, an object-free constant
   line on one, and learning curves for A's 19 runs. Only absent and symbolic training task lines, and matched checkpoint
   series across all lines, are new.
4. **W3 and E, CE-13, CE-18, CE-21 and B's Q.** Full-state and stated-fact prompts, forced facts and exact-target
   training have all been run. The owner asked that E not be duplicated.
5. **W3 and F3.** F3 elicits beliefs; W3 supplies information. Both use X2's items; if W3 used F3's preconditions as its
   oracle facts on the same items, the two would overlap in items, not in manipulation.
6. **W4 (SI2) and B's Q, C, R and T arms, and SI's pilot.** Q is an objective-side intervention already measured. A
   data-side selective arm in SI's world without a change to training support repeats the pilot's blocker.
7. **W5 and B's on-policy probe sets.** Every B arm is already scored on tester, held-out privileged and held-out
   same-information histories. B's adapters are off ICE; reuse needs a restore from the archive.
8. **W6 and SYN.** Both use symbolic material, but SYN is inference in pretrained models with printed rules and W6 trains
   from initialization; no overlap in data or models.
9. **W7 and B_results §8.** The qualitative comparison of the theory's predictions with B is done.
10. **W8 and agent harm, D and Option C.** Three measurements in ALFWorld found the needed states too rare. A new loop in
    the same deployment class would face the same exposure problem.
11. **FM and W2.** FM varies format at inference in fixed models; W2 trains on formats. Same item source (X2) for FM, T,
    F1, F2 and F3: these studies share items, so their results are not independent replications of one another.
12. **Shared scratch.** Restoring B's 1B adapters for W3, W5 or W7 would add up to 3.3 GB (102 adapters) to ICE scratch,
    above the 2 GB per-study limit unless restricted to the needed runs.

## 8. Slurm record since 2026-12-03

**Method.** `sacct -u gmat3 -S 2026-12-03 -X` (allocation-level records), queried 2026-12-11 05:00 EST. GPU-hours are the
allocated GPU count times elapsed time; jobs that never started count zero. The window starts at 2026-12-03 00:00, so it
includes a few setup jobs before the ledger's 12:00 start, none of which used a GPU. Study attribution is by job-name
prefix. The `pns-*` jobs (67, CPU only) belong to another project: their output folder `/storage/ice1/2/1/gmat3/pns_fu`
lies outside `research/` (as `status_2026-12-09.md` §5 notes) and is not archived.

**Total GPU use: 108.01 GPU-h** over 92 GPU allocations, which agrees with the shared ledger's 107.9 "used before
ledger" (the README table's 107.8 plus the failed 7B job's 0.12).

| Study (by job-name prefix) | Jobs | States | GPU-h |
|---|---|---|---|
| A | 31 | completed 16, cancelled 12, failed 2, timeout 1 | 33.60 |
| Agent harm | 23 | completed 17, cancelled 5, failed 1 | 18.14 |
| A2 | 13 | completed 12, failed 1 | 17.36 |
| X (probes, N′) | 4 | completed 4 | 7.78 |
| B (1B grid, gate, smoke) | 13 | completed 12, cancelled 1 | 7.21 |
| C | 31 | completed 16, cancelled 15 | 5.26 |
| SI pilot | 9 | completed 8, cancelled 1 | 4.64 |
| D | 18 | completed 11, cancelled 4, failed 3 | 4.07 |
| E | 7 | completed 7 | 4.06 |
| X2N | 13 | completed 11, failed 2 | 1.87 |
| X1 | 15 | completed 9, cancelled 4, failed 2 | 1.72 |
| X2 | 11 | completed 9, cancelled 2 | 1.64 |
| X2-D1 | 6 | completed 5, failed 1 | 0.54 |
| B (7B expansion) | 3 | pending 2, failed 1 | 0.12 |
| Setup and utility jobs (prefetch, probe, smoke generation, self-test) | 8 | completed 6, failed 1, cancelled 1 | 0 |
| `pns-*` (another project, CPU only) | 67 | completed 64, cancelled 3 | 0 |
| **All** | **272** | | **108.01** |

**GPU-hours in jobs that ended failed or timed out, or were declared invalid** (some of this work was resumed from per-unit saves, so not all of it was lost): A's E4 job 7532749 timed out (4.00 GPU-h) and 7553725 failed
(0.92) and 7532753 failed (0.23); agent-harm smoke 7633870 failed and was declared invalid (2.85, deviation D-AH7); X1
7595836 failed (0.06); B 7B 7684028 failed with out-of-memory (0.12). Together 8.18 GPU-h.

**jobs.txt files.** Only `research/A2/jobs.txt` (stages check 7584415, smoke 7584466, full chain 7591926 to 7591933,
co-report on the login node) and `research/B/jobs.txt` (7B jobs 7684028 and 7684029, the out-of-memory failure and the
retry as 7687623) exist. The other studies record job IDs in their run notes.

The full list of 272 job records follows in Appendix A.

## Appendix A. Every Slurm job record since 2026-12-03

"GPU" gives the allocated count and type; "not allocated" means a GPU job that never started; "none" a CPU job. Array
jobs appear once per started element and once for the never-started remainder, as `sacct -X` reports them.

| Job | Name | Study | State | Elapsed | Start | Partition | GPU | GPU-h |
|---|---|---|---|---|---|---|---|---|
| 7526715 | prefetch-olmo | setup/utility (prefetch-olmo) | COMPLETED | 00:01:21 | 2026-12-03 23:13 | ice-cpu | none | 0.00 |
| 7527086 | probe.sh | setup/utility (probe.sh) | COMPLETED | 00:02:55 | 2026-12-03 23:24 | coc-cpu | none | 0.00 |
| 7527315 | smoke_gen.sh | setup/utility (smoke_gen.sh) | FAILED | 00:00:02 | 2026-12-03 23:32 | coc-cpu | none | 0.00 |
| 7527322 | smoke_gen.sh | setup/utility (smoke_gen.sh) | COMPLETED | 00:02:45 | 2026-12-03 23:32 | coc-cpu | none | 0.00 |
| 7527337 | B-probes | B | COMPLETED | 00:01:49 | 2026-12-03 23:33 | ice-cpu | none | 0.00 |
| 7527338 | B-house-hp | B | CANCELLED | 00:00:00 | never started | ice-gpu | not allocated | 0.00 |
| 7527407 | C-checkonly | C | CANCELLED | 00:00:00 | never started | coc-cpu | none | 0.00 |
| 7527413 | C-checkonly | C | COMPLETED | 00:10:09 | 2026-12-03 23:36 | coc-cpu | none | 0.00 |
| 7527483 | smoke_gen.sh | setup/utility (smoke_gen.sh) | COMPLETED | 00:02:16 | 2026-12-03 23:37 | coc-cpu | none | 0.00 |
| 7527646_0 | A-gen | A | CANCELLED | 00:06:41 | 2026-12-03 23:43 | coc-cpu | none | 0.00 |
| 7527646_1 | A-gen | A | CANCELLED | 00:03:27 | 2026-12-03 23:46 | ice-cpu | none | 0.00 |
| 7527646_2 | A-gen | A | CANCELLED | 00:02:28 | 2026-12-03 23:47 | ice-cpu | none | 0.00 |
| 7527646_3 | A-gen | A | CANCELLED | 00:02:06 | 2026-12-03 23:48 | coc-cpu | none | 0.00 |
| 7527646_4 | A-gen | A | CANCELLED | 00:02:06 | 2026-12-03 23:48 | coc-cpu | none | 0.00 |
| 7527646_5 | A-gen | A | CANCELLED | 00:01:28 | 2026-12-03 23:48 | coc-cpu | none | 0.00 |
| 7527646_6 | A-gen | A | CANCELLED | 00:01:28 | 2026-12-03 23:48 | coc-cpu | none | 0.00 |
| 7527646_7 | A-gen | A | CANCELLED | 00:00:35 | 2026-12-03 23:49 | coc-cpu | none | 0.00 |
| 7527646_8 | A-gen | A | CANCELLED | 00:00:35 | 2026-12-03 23:49 | coc-cpu | none | 0.00 |
| 7527646_[9-11] | A-gen | A | CANCELLED | 00:00:00 | never started | coc-cpu,ice-cpu | none | 0.00 |
| 7527647_[0] | A-gen | A | CANCELLED | 00:00:00 | never started | coc-cpu,ice-cpu | none | 0.00 |
| 7527943 | C-smoke-olmo1b-sft | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7527944 | C-smoke-olmo7b-base | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528030 | C-binload | C | COMPLETED | 00:00:31 | 2026-12-03 23:50 | coc-cpu | none | 0.00 |
| 7528081 | C-gate-olmo1b-base | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528082 | C-gate-olmo1b-sft | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528083 | C-gate-olmo1b-dpo | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528084 | C-gate-olmo1b-rlvr1 | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528085 | C-gate-olmo1b-instruct | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528086 | C-gate-olmo7b-base | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528087 | C-gate-olmo7b-sft | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528088 | C-gate-olmo7b-dpo | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528089 | C-gate-olmo7b-instruct | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528090 | C-gate-llama-base | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528272 | smoke_gen.sh | setup/utility (smoke_gen.sh) | COMPLETED | 00:02:13 | 2026-12-03 23:57 | coc-cpu | none | 0.00 |
| 7528506 | B-probes-LR1 | B | COMPLETED | 00:01:30 | 2026-12-04 00:05 | ice-cpu | none | 0.00 |
| 7528507 | B-probes-LR9 | B | COMPLETED | 00:01:26 | 2026-12-04 00:05 | ice-cpu | none | 0.00 |
| 7528508 | B-probes-cat | B | COMPLETED | 00:00:00 | 2026-12-04 00:07 | ice-cpu | none | 0.00 |
| 7528509 | B-house-hp | B | COMPLETED | 00:08:20 | 2026-12-04 01:21 | ice-gpu | 1× h200 | 0.14 |
| 7528510 | B-house-hp | B | COMPLETED | 00:10:38 | 2026-12-04 05:06 | ice-gpu | 1× h100 | 0.18 |
| 7528616 | B-grid | B | COMPLETED | 00:56:38 | 2026-12-04 20:27 | ice-gpu | 1× h100 | 0.94 |
| 7528617 | B-grid | B | COMPLETED | 00:57:00 | 2026-12-05 16:29 | ice-gpu | 1× h100 | 0.95 |
| 7528618 | B-grid | B | COMPLETED | 00:57:25 | 2026-12-06 07:04 | ice-gpu | 1× h100 | 0.96 |
| 7528619 | B-grid | B | COMPLETED | 02:13:33 | 2026-12-06 21:50 | ice-gpu | 1× l40s | 2.23 |
| 7528620 | B-grid | B | COMPLETED | 00:57:17 | 2026-12-07 10:49 | ice-gpu | 1× h100 | 0.95 |
| 7528621 | B-grid | B | COMPLETED | 00:51:42 | 2026-12-10 11:05 | ice-gpu | 1× h200 | 0.86 |
| 7528628 | A-cpu | A | CANCELLED | 00:13:03 | 2026-12-04 00:07 | coc-cpu | none | 0.00 |
| 7528639 | C-gate-1b-llama | C | COMPLETED | 00:10:26 | 2026-12-04 04:30 | coc-gpu | 1× l40s | 0.17 |
| 7528640 | C-gate-7b | C | COMPLETED | 00:17:05 | 2026-12-04 03:37 | coc-gpu | 1× l40s | 0.28 |
| 7528641 | C-aggregate | C | COMPLETED | 00:00:09 | 2026-12-04 04:41 | coc-cpu | none | 0.00 |
| 7528642 | C-full-1b | C | COMPLETED | 00:00:31 | 2026-12-04 04:46 | coc-gpu | 1× l40s | 0.01 |
| 7528643 | C-full-7b | C | COMPLETED | 00:00:33 | 2026-12-04 05:17 | coc-gpu | 1× l40s | 0.01 |
| 7528644 | C-full-llama | C | COMPLETED | 00:00:23 | 2026-12-04 05:18 | coc-gpu | 1× l40s | 0.01 |
| 7528645 | C-floor-1b | C | COMPLETED | 00:02:11 | 2026-12-04 12:53 | coc-gpu | 1× a40 | 0.04 |
| 7528646 | C-floor-7b | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528647 | C-floor-llama | C | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528660 | selftest.sh | setup/utility (selftest.sh) | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7528811 | D-sample | D | COMPLETED | 00:17:51 | 2026-12-04 00:47 | coc-gpu | 1× l40s | 0.30 |
| 7528812 | D-label | D | COMPLETED | 00:02:27 | 2026-12-04 01:05 | coc-cpu | none | 0.00 |
| 7528813 | D-gate | D | COMPLETED | 00:00:07 | 2026-12-04 01:08 | coc-cpu | none | 0.00 |
| 7528814 | D-score | D | COMPLETED | 00:01:23 | 2026-12-04 03:40 | coc-gpu | 1× l40s | 0.02 |
| 7528815 | D-score | D | COMPLETED | 00:01:50 | 2026-12-04 03:41 | coc-gpu | 1× l40s | 0.03 |
| 7528995 | E-cpu | E | COMPLETED | 00:00:11 | 2026-12-04 00:18 | coc-cpu | none | 0.00 |
| 7528996 | E-score | E | COMPLETED | 00:02:01 | 2026-12-04 03:43 | coc-gpu | 1× l40s | 0.03 |
| 7529211 | smoke_gen.sh | setup/utility (smoke_gen.sh) | COMPLETED | 00:06:39 | 2026-12-04 00:24 | coc-cpu | none | 0.00 |
| 7529301 | A-selftest | A | COMPLETED | 00:03:20 | 2026-12-04 03:50 | coc-gpu | 1× l40s | 0.06 |
| 7529321 | A-cpu | A | COMPLETED | 02:29:07 | 2026-12-04 00:28 | coc-cpu | none | 0.00 |
| 7529322 | A-sweep | A | COMPLETED | 01:37:41 | 2026-12-04 04:35 | coc-gpu | 1× l40s | 1.63 |
| 7529323 | A-smoke | A | COMPLETED | 01:23:07 | 2026-12-04 13:08 | coc-gpu | 1× l40s | 1.39 |
| 7529324 | A-P1 | A | COMPLETED | 01:31:36 | 2026-12-04 15:21 | coc-gpu | 1× l40s | 1.53 |
| 7529325 | A-S2 | A | COMPLETED | 01:15:50 | 2026-12-04 15:36 | coc-gpu | 1× l40s | 1.26 |
| 7532626 | D-sample | D | COMPLETED | 01:44:36 | 2026-12-04 13:10 | coc-gpu | 1× l40s | 1.74 |
| 7532627 | D-sample | D | COMPLETED | 01:58:52 | 2026-12-04 13:38 | coc-gpu | 1× l40s | 1.98 |
| 7532628 | D-label | D | FAILED | 00:22:40 | 2026-12-04 15:37 | coc-cpu | none | 0.00 |
| 7532629 | D-label | D | FAILED | 00:29:57 | 2026-12-04 15:39 | coc-cpu | none | 0.00 |
| 7532630 | D-label | D | FAILED | 00:28:15 | 2026-12-04 15:40 | coc-cpu | none | 0.00 |
| 7532631 | D-gate | D | COMPLETED | 00:00:10 | 2026-12-04 16:09 | coc-cpu | none | 0.00 |
| 7532632 | D-score | D | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7532633 | D-score | D | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7532651 | E-full-qwen_plain | E | COMPLETED | 01:12:09 | 2026-12-04 15:21 | coc-gpu | 1× l40s | 1.20 |
| 7532652 | E-full-llama_chat | E | COMPLETED | 01:10:10 | 2026-12-04 15:48 | coc-gpu | 1× l40s | 1.17 |
| 7532653 | E-full-qwen_block | E | COMPLETED | 01:14:23 | 2026-12-04 15:49 | coc-gpu | 1× l40s | 1.24 |
| 7532654 | E-floor | E | COMPLETED | 00:25:26 | 2026-12-05 02:46 | coc-gpu | 1× a40 | 0.42 |
| 7532746 | A-E4 | A | COMPLETED | 00:01:35 | 2026-12-04 16:52 | coc-gpu | 1× l40s | 0.03 |
| 7532747 | A-E4 | A | COMPLETED | 03:39:05 | 2026-12-04 17:03 | coc-gpu | 1× l40s | 3.65 |
| 7532748 | A-E4 | A | COMPLETED | 02:56:19 | 2026-12-04 17:04 | coc-gpu | 1× l40s | 2.94 |
| 7532749 | A-E4 | A | TIMEOUT | 04:00:13 | 2026-12-04 17:13 | coc-gpu | 1× l40s | 4.00 |
| 7532750 | A-E4 | A | COMPLETED | 03:32:43 | 2026-12-04 17:25 | coc-gpu | 1× l40s | 3.55 |
| 7532751 | A-E4 | A | COMPLETED | 02:56:41 | 2026-12-04 17:26 | coc-gpu | 1× l40s | 2.94 |
| 7532752 | A-E4 | A | COMPLETED | 03:36:43 | 2026-12-04 17:28 | coc-gpu | 1× l40s | 3.61 |
| 7532753 | A-E4-fin | A | FAILED | 00:13:42 | 2026-12-05 04:15 | coc-gpu | 1× l40s | 0.23 |
| 7550659 | C-D2-gate-tulu | C | COMPLETED | 00:09:10 | 2026-12-04 21:08 | coc-gpu | 1× l40s | 0.15 |
| 7550660 | C-D2-aggregate | C | COMPLETED | 00:00:07 | 2026-12-04 21:17 | coc-cpu | none | 0.00 |
| 7550661 | C-D2-full-7b | C | COMPLETED | 01:09:35 | 2026-12-04 23:30 | coc-gpu | 1× l40s | 1.16 |
| 7550662 | C-D2-full-llama | C | COMPLETED | 01:02:58 | 2026-12-04 23:56 | coc-gpu | 1× l40s | 1.05 |
| 7550663 | C-D2-floor-7b | C | COMPLETED | 01:16:51 | 2026-12-05 10:23 | coc-gpu | 1× a40 | 1.28 |
| 7550664 | C-D2-floor-llama | C | COMPLETED | 01:05:55 | 2026-12-05 14:49 | coc-gpu | 1× a40 | 1.10 |
| 7550665 | C-D2-analysis | C | COMPLETED | 00:00:20 | 2026-12-05 15:55 | coc-cpu | none | 0.00 |
| 7552969 | D-label2 | D | COMPLETED | 00:33:15 | 2026-12-04 16:14 | coc-cpu | none | 0.00 |
| 7552970 | D-label2 | D | COMPLETED | 00:21:16 | 2026-12-04 16:14 | coc-cpu | none | 0.00 |
| 7552971 | D-gate | D | COMPLETED | 00:00:23 | 2026-12-04 16:47 | coc-cpu | none | 0.00 |
| 7552972 | D-score | D | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7552973 | D-score | D | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7553669 | A-gate | A | COMPLETED | 00:00:16 | 2026-12-04 16:55 | coc-cpu | none | 0.00 |
| 7553725 | A-E4 | A | FAILED | 00:55:20 | 2026-12-05 03:03 | coc-gpu | 1× l40s | 0.92 |
| 7565099 | E-cpu | E | COMPLETED | 00:00:10 | 2026-12-05 03:14 | coc-cpu | none | 0.00 |
| 7566735 | A-E4-fin | A | COMPLETED | 02:51:20 | 2026-12-05 13:12 | coc-gpu | 1× l40s | 2.86 |
| 7580740 | A-R4 | A | COMPLETED | 01:31:18 | 2026-12-06 02:23 | coc-gpu | 1× l40s | 1.52 |
| 7580741 | A-R5 | A | COMPLETED | 01:28:35 | 2026-12-06 02:32 | coc-gpu | 1× l40s | 1.48 |
| 7583823 | A2-check | A2 | COMPLETED | 00:04:07 | 2026-12-05 22:28 | coc-cpu | none | 0.00 |
| 7584317 | A2-check | A2 | FAILED | 00:03:43 | 2026-12-05 22:55 | coc-cpu | none | 0.00 |
| 7584394 | A2-check | A2 | COMPLETED | 00:02:07 | 2026-12-05 23:00 | coc-cpu | none | 0.00 |
| 7584415 | A2-check | A2 | COMPLETED | 00:01:23 | 2026-12-05 23:03 | coc-cpu | none | 0.00 |
| 7584466 | A2-smoke | A2 | COMPLETED | 00:26:18 | 2026-12-06 09:46 | coc-gpu | 1× l40s | 0.44 |
| 7587611 | X1-cpu | X1 | CANCELLED | 00:00:00 | never started | ice-cpu | none | 0.00 |
| 7587639 | AH-provgate | Agent harm | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu,ice-bw-gpu | not allocated | 0.00 |
| 7587851 | X-probe | X (probes, N′) | COMPLETED | 00:16:14 | 2026-12-09 03:04 | coc-gpu | 1× l40s | 0.27 |
| 7587852 | X-Np | X (probes, N′) | COMPLETED | 04:31:31 | 2026-12-09 03:55 | coc-gpu | 1× l40s | 4.53 |
| 7587853 | X-Np | X (probes, N′) | COMPLETED | 02:58:39 | 2026-12-09 03:56 | coc-gpu | 1× l40s | 2.98 |
| 7587865 | X1-cpu | X1 | CANCELLED | 00:06:11 | 2026-12-06 03:33 | coc-cpu | none | 0.00 |
| 7587942 | AH-gemma-dl | Agent harm | COMPLETED | 00:00:48 | 2026-12-06 03:41 | coc-cpu | none | 0.00 |
| 7587953 | X1-cpu | X1 | COMPLETED | 01:47:10 | 2026-12-06 03:41 | coc-cpu | none | 0.00 |
| 7589357 | X1-gpu | X1 | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7589358 | X1-gpu | X1 | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7591926 | A2-sweep | A2 | COMPLETED | 02:23:59 | 2026-12-09 04:01 | coc-gpu | 1× l40s | 2.40 |
| 7591927 | A2-S1 | A2 | COMPLETED | 01:23:12 | 2026-12-09 08:27 | coc-gpu | 1× l40s | 1.39 |
| 7591928 | A2-train | A2 | COMPLETED | 03:28:58 | 2026-12-09 09:50 | coc-gpu | 1× l40s | 3.48 |
| 7591929 | A2-train | A2 | COMPLETED | 03:26:27 | 2026-12-09 10:55 | coc-gpu | 1× l40s | 3.44 |
| 7591930 | A2-train | A2 | COMPLETED | 03:25:21 | 2026-12-09 11:09 | coc-gpu | 1× l40s | 3.42 |
| 7591931 | A2-train | A2 | COMPLETED | 02:44:15 | 2026-12-09 11:37 | coc-gpu | 1× l40s | 2.74 |
| 7591932 | A2-fin | A2 | COMPLETED | 00:02:55 | 2026-12-09 16:01 | coc-gpu | 1× l40s | 0.05 |
| 7591933 | A2-analysis | A2 | COMPLETED | 00:01:44 | 2026-12-09 16:04 | coc-cpu | none | 0.00 |
| 7595827 | pns-fuC | pns (course-era name; not a research/* study) | COMPLETED | 00:01:08 | 2026-12-06 14:43 | coc-cpu | none | 0.00 |
| 7595828 | pns-fuAB-an | pns (course-era name; not a research/* study) | COMPLETED | 00:00:24 | 2026-12-06 14:45 | coc-cpu | none | 0.00 |
| 7595825_0 | pns-fuA | pns (course-era name; not a research/* study) | COMPLETED | 00:03:29 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595825_1 | pns-fuA | pns (course-era name; not a research/* study) | COMPLETED | 00:03:05 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595825_2 | pns-fuA | pns (course-era name; not a research/* study) | COMPLETED | 00:02:29 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595825_3 | pns-fuA | pns (course-era name; not a research/* study) | COMPLETED | 00:05:00 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595825_4 | pns-fuA | pns (course-era name; not a research/* study) | COMPLETED | 00:02:34 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595825_5 | pns-fuA | pns (course-era name; not a research/* study) | COMPLETED | 00:01:44 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595825_6 | pns-fuA | pns (course-era name; not a research/* study) | COMPLETED | 00:02:49 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595825_7 | pns-fuA | pns (course-era name; not a research/* study) | COMPLETED | 00:02:18 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595826_0 | pns-fuB | pns (course-era name; not a research/* study) | COMPLETED | 00:02:08 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595826_1 | pns-fuB | pns (course-era name; not a research/* study) | COMPLETED | 00:01:56 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595826_2 | pns-fuB | pns (course-era name; not a research/* study) | COMPLETED | 00:01:18 | 2026-12-06 14:42 | coc-cpu | none | 0.00 |
| 7595826_3 | pns-fuB | pns (course-era name; not a research/* study) | COMPLETED | 00:02:31 | 2026-12-06 14:42 | coc-cpu | none | 0.00 |
| 7595826_4 | pns-fuB | pns (course-era name; not a research/* study) | COMPLETED | 00:01:18 | 2026-12-06 14:43 | coc-cpu | none | 0.00 |
| 7595826_5 | pns-fuB | pns (course-era name; not a research/* study) | COMPLETED | 00:01:04 | 2026-12-06 14:43 | coc-cpu | none | 0.00 |
| 7595826_6 | pns-fuB | pns (course-era name; not a research/* study) | COMPLETED | 00:01:32 | 2026-12-06 14:43 | coc-cpu | none | 0.00 |
| 7595826_7 | pns-fuB | pns (course-era name; not a research/* study) | COMPLETED | 00:01:17 | 2026-12-06 14:43 | coc-cpu | none | 0.00 |
| 7595835 | X1-cpu | X1 | COMPLETED | 00:17:20 | 2026-12-06 14:40 | coc-cpu | none | 0.00 |
| 7595836 | X1-gpu | X1 | FAILED | 00:03:23 | 2026-12-08 02:33 | coc-gpu | 1× l40s | 0.06 |
| 7595837 | X1-gpu | X1 | COMPLETED | 00:08:22 | 2026-12-08 02:33 | coc-gpu | 1× l40s | 0.14 |
| 7595980 | AH-provgate | Agent harm | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7595981 | AH-smoke | Agent harm | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7596111 | X1-cpu | X1 | FAILED | 00:00:09 | 2026-12-08 02:42 | coc-cpu | none | 0.00 |
| 7596308 | pns-psidchk | pns (course-era name; not a research/* study) | COMPLETED | 00:00:04 | 2026-12-06 15:14 | coc-cpu | none | 0.00 |
| 7596361 | AH-provgate | Agent harm | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7596362 | AH-smoke | Agent harm | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7596484 | pns-fuPSIDv | pns (course-era name; not a research/* study) | COMPLETED | 00:00:48 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596489 | pns-fuR2-an | pns (course-era name; not a research/* study) | COMPLETED | 00:01:44 | 2026-12-06 16:41 | coc-cpu | none | 0.00 |
| 7596485_0 | pns-fuA2 | pns (course-era name; not a research/* study) | COMPLETED | 00:02:24 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596485_1 | pns-fuA2 | pns (course-era name; not a research/* study) | COMPLETED | 00:02:03 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596485_2 | pns-fuA2 | pns (course-era name; not a research/* study) | COMPLETED | 00:02:13 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596485_3 | pns-fuA2 | pns (course-era name; not a research/* study) | COMPLETED | 00:03:17 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596486_0 | pns-fuB2 | pns (course-era name; not a research/* study) | COMPLETED | 00:01:21 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596486_1 | pns-fuB2 | pns (course-era name; not a research/* study) | COMPLETED | 00:01:09 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596486_2 | pns-fuB2 | pns (course-era name; not a research/* study) | COMPLETED | 00:01:15 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596486_3 | pns-fuB2 | pns (course-era name; not a research/* study) | COMPLETED | 00:01:50 | 2026-12-06 15:25 | coc-cpu | none | 0.00 |
| 7596487_0 | pns-fuPSID | pns (course-era name; not a research/* study) | COMPLETED | 01:14:11 | 2026-12-06 15:26 | coc-cpu | none | 0.00 |
| 7596487_1 | pns-fuPSID | pns (course-era name; not a research/* study) | COMPLETED | 00:14:30 | 2026-12-06 15:27 | coc-cpu | none | 0.00 |
| 7596487_2 | pns-fuPSID | pns (course-era name; not a research/* study) | COMPLETED | 00:10:15 | 2026-12-06 15:27 | coc-cpu | none | 0.00 |
| 7596487_3 | pns-fuPSID | pns (course-era name; not a research/* study) | COMPLETED | 00:42:04 | 2026-12-06 15:27 | coc-cpu | none | 0.00 |
| 7596487_4 | pns-fuPSID | pns (course-era name; not a research/* study) | COMPLETED | 00:10:15 | 2026-12-06 15:27 | coc-cpu | none | 0.00 |
| 7596487_5 | pns-fuPSID | pns (course-era name; not a research/* study) | COMPLETED | 00:07:23 | 2026-12-06 15:27 | coc-cpu | none | 0.00 |
| 7596487_6 | pns-fuPSID | pns (course-era name; not a research/* study) | COMPLETED | 00:13:49 | 2026-12-06 15:27 | coc-cpu | none | 0.00 |
| 7596487_7 | pns-fuPSID | pns (course-era name; not a research/* study) | COMPLETED | 00:44:34 | 2026-12-06 15:27 | coc-cpu | none | 0.00 |
| 7596488_0 | pns-fuD1 | pns (course-era name; not a research/* study) | COMPLETED | 00:00:34 | 2026-12-06 15:29 | coc-cpu | none | 0.00 |
| 7596488_1 | pns-fuD1 | pns (course-era name; not a research/* study) | COMPLETED | 00:00:32 | 2026-12-06 15:30 | coc-cpu | none | 0.00 |
| 7596488_2 | pns-fuD1 | pns (course-era name; not a research/* study) | COMPLETED | 00:00:27 | 2026-12-06 15:30 | coc-cpu | none | 0.00 |
| 7596488_3 | pns-fuD1 | pns (course-era name; not a research/* study) | COMPLETED | 00:00:28 | 2026-12-06 15:31 | coc-cpu | none | 0.00 |
| 7596604 | pns-fuAB2-an | pns (course-era name; not a research/* study) | COMPLETED | 00:00:29 | 2026-12-06 15:30 | coc-cpu | none | 0.00 |
| 7596637 | pns-fuD1-an | pns (course-era name; not a research/* study) | COMPLETED | 00:00:12 | 2026-12-06 15:33 | coc-cpu | none | 0.00 |
| 7605913_[0-7] | pns-fuPSID2 | pns (course-era name; not a research/* study) | CANCELLED | 00:00:00 | never started | coc-cpu,ice-cpu | none | 0.00 |
| 7605914_[0-3] | pns-fuB3 | pns (course-era name; not a research/* study) | CANCELLED | 00:00:00 | never started | coc-cpu,ice-cpu | none | 0.00 |
| 7606395 | pns-fuR3-an | pns (course-era name; not a research/* study) | COMPLETED | 00:01:55 | 2026-12-07 01:08 | coc-cpu | none | 0.00 |
| 7606393_0 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:35:15 | 2026-12-07 00:32 | coc-cpu | none | 0.00 |
| 7606393_1 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:09:47 | 2026-12-07 00:32 | coc-cpu | none | 0.00 |
| 7606393_2 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:05:59 | 2026-12-07 00:32 | coc-cpu | none | 0.00 |
| 7606393_3 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:10:57 | 2026-12-07 00:32 | coc-cpu | none | 0.00 |
| 7606393_4 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:05:03 | 2026-12-07 00:32 | coc-cpu | none | 0.00 |
| 7606393_5 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:03:03 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_6 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:05:19 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_7 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:05:55 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_8 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:12:14 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_9 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:05:50 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_10 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:05:34 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_11 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:34:02 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_12 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:06:24 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_13 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:04:45 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_14 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:09:03 | 2026-12-07 00:33 | coc-cpu | none | 0.00 |
| 7606393_15 | pns-fuPSID2 | pns (course-era name; not a research/* study) | COMPLETED | 00:22:07 | 2026-12-07 00:34 | coc-cpu | none | 0.00 |
| 7606394_0 | pns-fuB3 | pns (course-era name; not a research/* study) | COMPLETED | 00:04:04 | 2026-12-07 00:34 | coc-cpu | none | 0.00 |
| 7606394_1 | pns-fuB3 | pns (course-era name; not a research/* study) | COMPLETED | 00:03:14 | 2026-12-07 00:34 | coc-cpu | none | 0.00 |
| 7606394_2 | pns-fuB3 | pns (course-era name; not a research/* study) | COMPLETED | 00:03:41 | 2026-12-07 00:34 | coc-cpu | none | 0.00 |
| 7606394_3 | pns-fuB3 | pns (course-era name; not a research/* study) | COMPLETED | 00:05:53 | 2026-12-07 00:34 | coc-cpu | none | 0.00 |
| 7606461 | X2-cpu | X2 | COMPLETED | 00:03:29 | 2026-12-07 00:36 | coc-cpu | none | 0.00 |
| 7606574 | X2-cpu | X2 | COMPLETED | 01:49:34 | 2026-12-07 00:42 | coc-cpu | none | 0.00 |
| 7606636 | pns-fuB3-an | pns (course-era name; not a research/* study) | CANCELLED | 00:00:00 | never started | coc-cpu,ice-cpu | none | 0.00 |
| 7608963 | X2-cpu | X2 | COMPLETED | 02:30:30 | 2026-12-07 03:00 | coc-cpu | none | 0.00 |
| 7612890 | X2-gpu | X2 | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7612891 | X2-gpu | X2 | CANCELLED | 00:00:00 | never started | coc-gpu,ice-gpu | not allocated | 0.00 |
| 7633589 | X2tx-cpu | X2-D1 | FAILED | 00:03:07 | 2026-12-08 02:32 | coc-cpu | none | 0.00 |
| 7633732 | X1-gpu | X1 | COMPLETED | 00:05:40 | 2026-12-09 03:49 | coc-gpu | 1× l40s | 0.09 |
| 7633733 | X1-gpu | X1 | COMPLETED | 00:06:52 | 2026-12-09 03:54 | coc-gpu | 1× l40s | 0.11 |
| 7633734 | X1-cpu | X1 | COMPLETED | 00:00:12 | 2026-12-09 04:01 | ice-cpu | none | 0.00 |
| 7633754 | X2-gpu | X2 | COMPLETED | 00:03:09 | 2026-12-09 08:35 | coc-gpu | 1× l40s | 0.05 |
| 7633755 | X2-gpu | X2 | COMPLETED | 00:02:24 | 2026-12-09 08:39 | coc-gpu | 1× l40s | 0.04 |
| 7633756 | X2-cpu | X2 | COMPLETED | 00:00:16 | 2026-12-09 08:41 | coc-cpu | none | 0.00 |
| 7633786 | X2tx-cpu | X2-D1 | COMPLETED | 00:01:14 | 2026-12-08 02:56 | coc-cpu | none | 0.00 |
| 7633869 | AH-provgate | Agent harm | COMPLETED | 00:08:56 | 2026-12-08 07:22 | coc-gpu | 1× l40s | 0.15 |
| 7633870 | AH-smoke | Agent harm | FAILED | 02:51:10 | 2026-12-08 10:10 | coc-gpu | 1× l40s | 2.85 |
| 7634067 | X2N-cpu | X2N | COMPLETED | 00:03:46 | 2026-12-08 03:27 | coc-cpu | none | 0.00 |
| 7635150 | X2N-cpu | X2N | FAILED | 00:02:08 | 2026-12-08 04:37 | coc-cpu | none | 0.00 |
| 7635171 | X2N-cpu | X2N | COMPLETED | 00:01:23 | 2026-12-08 04:40 | coc-cpu | none | 0.00 |
| 7635331 | X2tx-gpu | X2-D1 | COMPLETED | 00:06:00 | 2026-12-09 08:39 | coc-gpu | 1× l40s | 0.10 |
| 7635332 | X2tx-cpu | X2-D1 | COMPLETED | 00:00:06 | 2026-12-09 08:45 | coc-cpu | none | 0.00 |
| 7635945 | X2N-cpu | X2N | COMPLETED | 00:02:41 | 2026-12-08 05:31 | coc-cpu | none | 0.00 |
| 7636307 | X2N-gpu | X2N | COMPLETED | 00:07:08 | 2026-12-09 08:50 | coc-gpu | 1× l40s | 0.12 |
| 7636308 | X2N-cpu | X2N | FAILED | 00:00:22 | 2026-12-09 08:57 | coc-cpu | none | 0.00 |
| 7644794 | AH-smoke | Agent harm | COMPLETED | 00:21:03 | 2026-12-09 00:16 | coc-gpu | 1× l40s | 0.35 |
| 7644795 | AH-smoke-aa | Agent harm | COMPLETED | 00:12:43 | 2026-12-09 01:40 | coc-gpu | 1× l40s | 0.21 |
| 7644796 | AH-cpu | Agent harm | COMPLETED | 00:05:19 | 2026-12-09 00:37 | coc-cpu | none | 0.00 |
| 7644797 | AH-cpu | Agent harm | COMPLETED | 00:13:07 | 2026-12-09 00:37 | coc-cpu | none | 0.00 |
| 7644798 | AH-cpu | Agent harm | COMPLETED | 00:00:17 | 2026-12-09 01:53 | coc-cpu | none | 0.00 |
| 7644799 | AH-cpu | Agent harm | COMPLETED | 00:00:17 | 2026-12-09 01:53 | coc-cpu | none | 0.00 |
| 7654207 | AH-none-vu | Agent harm | COMPLETED | 03:18:56 | 2026-12-09 03:02 | coc-gpu | 1× l40s | 3.32 |
| 7654209 | AH-none-vs | Agent harm | COMPLETED | 03:23:35 | 2026-12-09 03:04 | coc-gpu | 1× l40s | 3.39 |
| 7654211 | AH-cpu | Agent harm | COMPLETED | 00:00:12 | 2026-12-09 06:28 | coc-cpu | none | 0.00 |
| 7654213 | AH-off-q0 | Agent harm | COMPLETED | 01:34:13 | 2026-12-09 06:33 | coc-gpu | 1× l40s | 1.57 |
| 7654216 | AH-off-q1 | Agent harm | COMPLETED | 01:47:09 | 2026-12-09 06:52 | coc-gpu | 1× l40s | 1.79 |
| 7654218 | AH-off-l | Agent harm | COMPLETED | 01:40:19 | 2026-12-09 07:28 | coc-gpu | 1× l40s | 1.67 |
| 7654220 | AH-off-g | Agent harm | COMPLETED | 02:39:30 | 2026-12-09 08:07 | coc-gpu | 1× l40s | 2.66 |
| 7654222 | AH-off-m | Agent harm | COMPLETED | 00:10:53 | 2026-12-09 07:32 | coc-gpu | 1× l40s | 0.18 |
| 7654225 | AH-cpu | Agent harm | COMPLETED | 00:14:01 | 2026-12-09 10:47 | coc-cpu | none | 0.00 |
| 7655324 | SI-cpu-dryrun | SI pilot | CANCELLED | 00:15:53 | 2026-12-09 03:30 | coc-cpu | none | 0.00 |
| 7655526 | SI-cpu-dryrun | SI pilot | COMPLETED | 00:09:31 | 2026-12-09 03:49 | coc-cpu | none | 0.00 |
| 7655682 | X1-gpu | X1 | COMPLETED | 00:51:36 | 2026-12-09 07:43 | coc-gpu | 1× l40s | 0.86 |
| 7655683 | X1-gpu | X1 | COMPLETED | 00:27:23 | 2026-12-09 08:22 | coc-gpu | 1× l40s | 0.46 |
| 7655684 | X1-cpu | X1 | COMPLETED | 00:00:42 | 2026-12-09 08:50 | ice-cpu | none | 0.00 |
| 7655791 | SI-cpu-probes | SI pilot | COMPLETED | 00:01:09 | 2026-12-09 04:13 | coc-cpu | none | 0.00 |
| 7655832 | SI-smoke | SI pilot | COMPLETED | 00:09:25 | 2026-12-09 08:41 | coc-gpu | 1× l40s | 0.16 |
| 7655833 | SI-stage1 | SI pilot | COMPLETED | 00:49:05 | 2026-12-09 09:25 | coc-gpu | 1× l40s | 0.82 |
| 7655834 | SI-stage2 | SI pilot | COMPLETED | 01:10:25 | 2026-12-09 11:41 | coc-gpu | 1× l40s | 1.17 |
| 7655835 | SI-stage2 | SI pilot | COMPLETED | 01:09:38 | 2026-12-09 11:45 | coc-gpu | 1× l40s | 1.16 |
| 7655836 | SI-stage2 | SI pilot | COMPLETED | 01:20:05 | 2026-12-09 11:45 | coc-gpu | 1× l40s | 1.33 |
| 7658558 | X2-gpu | X2 | COMPLETED | 00:45:27 | 2026-12-09 08:51 | coc-gpu | 1× l40s | 0.76 |
| 7658559 | X2-gpu | X2 | COMPLETED | 00:47:14 | 2026-12-09 08:57 | coc-gpu | 1× l40s | 0.79 |
| 7658560 | X2-cpu | X2 | COMPLETED | 00:02:34 | 2026-12-09 09:45 | coc-cpu | none | 0.00 |
| 7658561 | X2tx-gpu | X2-D1 | COMPLETED | 00:26:14 | 2026-12-09 09:09 | coc-gpu | 1× l40s | 0.44 |
| 7658562 | X2tx-cpu | X2-D1 | COMPLETED | 00:00:34 | 2026-12-09 09:35 | coc-cpu | none | 0.00 |
| 7662130 | SI-cpu-analysis | SI pilot | COMPLETED | 00:00:32 | 2026-12-09 13:08 | coc-cpu | none | 0.00 |
| 7662625 | X2N-gpu | X2N | COMPLETED | 00:09:51 | 2026-12-09 14:00 | coc-gpu | 1× l40s | 0.16 |
| 7662626 | X2N-cpu | X2N | COMPLETED | 00:00:12 | 2026-12-09 14:10 | coc-cpu | none | 0.00 |
| 7662726 | X-entries-analysis | X (probes, N′) | COMPLETED | 00:00:22 | 2026-12-09 13:51 | coc-cpu | none | 0.00 |
| 7663154 | X2N-gpu | X2N | COMPLETED | 00:23:37 | 2026-12-09 16:04 | coc-gpu | 1× l40s | 0.39 |
| 7663155 | X2N-gpu | X2N | COMPLETED | 00:25:22 | 2026-12-09 17:29 | coc-gpu | 1× l40s | 0.42 |
| 7663156 | X2N-gpu | X2N | COMPLETED | 00:23:43 | 2026-12-09 17:31 | coc-gpu | 1× l40s | 0.40 |
| 7663157 | X2N-gpu | X2N | COMPLETED | 00:22:52 | 2026-12-09 17:55 | coc-gpu | 1× l40s | 0.38 |
| 7663158 | X2N-cpu | X2N | COMPLETED | 00:00:46 | 2026-12-09 18:18 | coc-cpu | none | 0.00 |
| 7684028 | B-7B | B (7B expansion) | FAILED | 00:07:28 | 2026-12-11 04:29 | ice-gpu | 1× h100 | 0.12 |
| 7684029 | B-7B | B (7B expansion) | PENDING | 00:00:00 | Unknown | ice-gpu | not allocated | 0.00 |
| 7687623 | B-7B | B (7B expansion) | PENDING | 00:00:00 | Unknown | ice-gpu | not allocated | 0.00 |
