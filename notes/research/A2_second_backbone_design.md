# Workstream A2: the natural-trajectory training study on a second backbone (design, 2026-12-05)

**Status: design, exploratory.** Written and committed before any score of this workstream exists: no OLMo 2 model
has been trained, and the untrained OLMo 2 backbone has not been scored in this format. Revised after one independent
review (section 11; `notes/research/review_A2_2026-12-05.md`), then frozen with the code it names and the inputs'
hashes at an annotated tag (`research-A2-design-frozen-2026-12-05`). Changes after the freeze go in the deviation log
at the end, with the time and the reason, before the affected results are read. Shared rules:
[README.md](README.md). Parent study: [A_natural_trajectories_design.md](A_natural_trajectories_design.md) (frozen at
`research-A-design-frozen-2026-12-04`) and its results note [A_results.md](A_results.md).

**What is post hoc here.** Workstream A's question, arms and estimands were fixed before any of its results existed.
This extension was decided **after** A's frozen analysis had been read (2026-12-05), because of what it showed (next
section). So the choice to run it, the choice of arms (S, P, R) and the framing of the question below are post hoc.
The estimands, decision rules and the joint reading are fixed here, before any A2 score exists, and A2's results are
read only through them.

## 1. Question

Workstream A fine-tuned Llama-3.1-8B (base) with LoRA adapters to predict ALFWorld observations from game histories,
in five arms that differ only in the recorded play the model learned from. The *goal effect* is the change in the
model's log-odds that an action succeeds, on actions whose failure the visible history already settles, when only
the task line changes from the episode's real task (which names the action's object) to a swapped task (naming
another object in the room). For item $i$ with first-token log-odds $L_i$ (log-probability of the success reply's
first token minus that of "Nothing"),

$$\Delta_i = L_i(\text{real task}) - L_i(\text{swapped task}), \qquad d_z = \frac{\overline{\Delta}}{\operatorname{sd}(\Delta_i)}.$$

A's frozen analysis of its 19 planned runs (`A/analysis/A_metrics_frozen_19runs.json`) found:

- every fine-tuned arm at a standardized goal effect of about 1.0 (arm means 0.96 to 1.29), against 0.35 for the
  untrained backbone read in the same format;
- this includes the randomized-goal arm R, trained on the privileged player's trajectories with each task line
  replaced by the task line of a random other episode, so that in its training data the goal carried no information
  about what happens; R's legitimate goal use is about zero (the randomization took), yet its effect on settled
  failures is as large as the other arms';
- every between-arm contrast "not determined" (intervals wider than the smallest effect of interest, 0.1).

The observation that matters is the first two points: fine-tuning on this transcript format raised the effect about
threefold whether or not the training data linked goals to outcomes. That is one backbone. A2 asks:

> **Does the same hold for a second backbone from another developer?** After the same training on the same
> trajectories, is the goal effect on settled failures materially above the untrained backbone's in every arm,
> including the randomized-goal arm? And, descriptively, what share of the same-information arm's rise does the
> randomized-goal arm keep?

Whether R's effect is *as large as* S's is not answerable at three seeds (section 6.2): the design can show a large
loss in R, not equality.

## 2. Why this backbone: OLMo 2 7B (base)

`allenai/OLMo-2-1124-7B`, revision `7df9a82518afdecae4e8c026b27adccc8c1f0032` (Workstream C's pin, read from the
Hugging Face API on 2026-12-03, `research/olmo_revisions.json`; already in the ICE model cache).

- **Another developer, architecture and pretraining corpus** than Llama-3.1-8B (Allen Institute for AI; fully
  released pretraining data; full multi-head attention with 32 key-value heads and QK-norm, where Llama uses grouped
  query attention with 8), at a similar size (7B against 8B).
- **The sharpest available test.** In Workstream C's raw-transcript format (no instructions, no examples) this very
  checkpoint's own goal effect was *negative* (full score, later-step failures: standardized −0.26 at the base,
  more negative after post-training). If fine-tuning on A's trajectories lifts OLMo's effect in every arm, the
  amplification does not depend on the backbone's starting sign; if it does not, A's observation is
  backbone-specific. C's format differs from A's (C restores TextWorld's banner and blank lines and reads the full
  score; A's sequence starts at the room line and reads the first token), so C's value is context, not A2's
  reference: A2's reference is the untrained OLMo 2 backbone scored in A's own format and readout (section 6.1).
- **Feasibility.** OLMo 2's decoder layers use the same projection names as Llama's (`q_proj`, `k_proj`, `v_proj`,
  `o_proj`, `gate_proj`, `up_proj`, `down_proj`; it adds `q_norm` and `k_norm`, which are not adapted);
  `Olmo2ForCausalLM` exposes `.model` and `.lm_head` as A's forward pass expects; the tokenizer's BOS is
  `<|endoftext|>`, OLMo's document separator, the same choice as Workstream C. Its context is 4,096 positions (Llama
  3.1: 128k); the CPU check measured every sequence (longest 1,806 tokens, section "Pre-freeze checks") and every
  forward pass refuses a sequence longer than 4,096.
- **Fallback, engineering only.** The backbone becomes `Qwen/Qwen3-8B-Base`, recorded as a deviation before any arm
  is trained, only if one of these fails and a code fix cannot remove the failure without changing an estimand: the
  CPU check's tokenization, round-trip or length checks; loading the weights; training (non-finite loss, out of
  memory at A's micro-batch size); saving, reloading or resuming an adapter; scoring. **A failure of the untrained
  backbone's competence rule is never a reason to switch**: it is handled by a flag on the reading (section 6.1).
  The smoke prints no goal-effect quantity, so the decision to continue cannot depend on one.

## 3. What is reused and what changes

**Unchanged from A** (byte-identical inputs, checked by the CPU job): the trajectory pools (`A/traj`, linked; every
shard's SHA-256 compared with the hashes A's S seed 1 run recorded), the evaluation items (`items_fail`,
`items_succ`, `items_legit`, `items_curve_fail`), the budget unit and its value (`data/budget.json`: environment steps
in 2,500 same-information trajectories, two passes over each sample's own tokens, optimizer steps of at least 32,768
real tokens), the outcome-imbalance weights (`data/weights.json`), the doubting-reader table and support tables, the
text format (`wf/research/wmformat.py`), the arms' sampling and the R arm's random task lines (`wf/research/arms.py`;
seed $k$ draws the same trajectories and the same random task lines as in A), LoRA rank 16, alpha 32, dropout 0.05 on
all seven projections, the optimizer, warm-up and cosine schedule, the loss on observation tokens only, the
evaluation (`wf/research/eval_wm.py`), the competence rule, and A's analysis script
(`scripts/research/A_analysis.py`, run unchanged).

**Tokenization is identical to A's for this data (empirical).** OLMo 2's tokenizer and Llama 3.1's share the same
pre-tokenization pattern and byte-level encoding, and OLMo's first 100,256 ids are the same strings at the same ids
in Llama's vocabulary. That relation alone does not guarantee that a given text is cut the same way (Llama's 28k
extra tokens and different merge list could change it), so it was checked on the data: the reviewer built every one
of the nine training samples and every evaluation item (with its candidate replies) under both tokenizers and found
identical id sequences after the BOS in every case (review section 1); the CPU check found every sample's token count
equal to A's recorded count and records a hash of each sample's id stream. So A2's runs take the same optimizer
steps, micro-batches and data order as A's corresponding runs; the readout tokens "You" and "Nothing" even have the
same ids. The backbones differ in weights, BOS id (100257 against 128000), architecture and learning rate, not in how
the text is cut.

**LoRA capacity.** At rank 16 on all seven projections OLMo 2's adapters have about 40.0 million parameters against
Llama's 41.9 million (OLMo's key and value projections are 4096 by 4096 where Llama's are 4096 by 1024, and its MLP is
narrower, 11,008 against 14,336).

**Changed.** With `A_BACKBONE` unset every value is A's, so A's code path computes what it computed. A's own jobs
run from A's ICE checkout, frozen at d7d1ef1, and never see these changes (A's post hoc jobs 7580740 and 7580741, R
seeds 4 and 5, run there and read A's gates).

| Change | Where | Why |
|---|---|---|
| Backbone table committed: pin, LoRA targets, context, sweep grid, edge rule, whether curve adapters are written | `wf/research/backbones.json`, read by `wf/research/backbone.py` (no torch) | second backbone; no result-changing setting travels in the environment (review S4) |
| Backbone chosen by `A_BACKBONE` (`llama3.1-8b` default, `olmo2-7b`) | `backbone.py`, used by `wmscore.py` | second backbone |
| Forward passes refuse sequences longer than the backbone's context (4,096 for OLMo 2) | `wmscore.check_len` | OLMo's context |
| Run-tree guard: `$A_OUT/backbone.json` names the backbone; a tree without it is A's and refuses any other backbone; A's tree is refused outright for OLMo | `backbone.check_tree`, called by `train_wm`, `gates.write`, `A2_check.py`; `A2_analysis.py` checks the tree and every run's `run_meta.json`; every `pace/A2_*.sbatch` asserts `A_OUT` and `A_BACKBONE` after `pace.env` is sourced | never write into A's tree (review S1) |
| LoRA must wrap all seven projections in every layer, or the job stops | `train_wm.add_lora` | a renamed module would silently train fewer |
| Learning-curve adapters not written (OLMo entry: `save_curve_adapters: false`) | `train_wm.train` | scratch (below) |
| Sweep: grid $\{1,2,4,8\}\times10^{-4}$ and the edge rule from the table; the choice is a pure function (`backbone.choose_lr`); records outside the grid are refused; an existing `hp.json` is never replaced; the grid and edge flags are written to `hp_candidate.json`; each rate's model is scored on the learning-curve items (descriptive) | `train_wm.sweep`, `backbone.choose_lr` | A's best rate was its grid's edge; review S4, S6, M2, M3 |
| `train_state.pt` and the evaluation files written to a temporary name and renamed | `train_wm.atomic_torch_save`, `eval_wm._atomic_write` | a full quota must not truncate the only resume state (review S5) |
| Engineering-smoke mode of the arm path (`--engineering-smoke`, `--stop-after`) | `train_wm.engineering_smoke` | review S8 |
| Package versions and `A_BACKBONE` recorded in every `run_meta.json` | `wf/research/meta.py` | pip freeze is empty in these environments (D-ENV-1) |
| CPU checks, smoke and its readout, A2 analysis, submit script | `scripts/research/A2_check.py`, `A2_smoke_readout.py`, `A2_analysis.py`, `pace/A2_*.sbatch`, `pace/A2_submit.sh` | new |

The atomic writes (S5) touch code A shares. They change no computed value; A's runs are unaffected because they run
from the frozen d7d1ef1 checkout.

**Scratch.** A's runs kept six learning-curve adapters (81 MB each) plus the final one. No analysis reads the
intermediate adapters: the curve metrics are computed in the training process at those steps and stored in `curve/`
and `train_metrics.jsonl`, and resuming uses `train_state.pt`, which is still written. A2 keeps the final adapter
only: under 1 GB for all nine runs and the backbone, plus at most four resume states of about 0.5 GB at a time (ICE
scratch was at 252 of 300 GB on 2026-12-05).

## 4. Arms, seeds and hyperparameters

| Arm | Training data (A's definition) | Seeds |
|---|---|---|
| S | the same-information player's sample ($\varepsilon = 0.2$), true task line | 1, 2, 3 |
| P | the privileged player's sample ($\varepsilon = 0.2$), true task line | 1, 2, 3 |
| R | P's sample of the same seed, each task line replaced by the task line of a uniformly drawn P training trajectory | 1, 2, 3 |
| backbone | the untrained OLMo 2 7B, scored in the same format | one (deterministic) |

P′ and T are not run: the question is about the arms that bear on the amplification (S as the reference, P as the
goal-informative extreme, R as the goal-uninformative control). Three seeds per arm is a budget choice; section 6
states the power it gives.

**Learning rate.** Chosen as in A, arm-blind, by the lowest S validation loss after half the budget, seed 0 (used
only by the sweep), on the grid $\{1, 2, 4, 8\} \times 10^{-4}$ (committed in `backbones.json`): A's grid was
$\{0.5, 1, 2, 4\} \times 10^{-4}$ and chose $4 \times 10^{-4}$, its largest point, so A2's grid moves up one step.
**Edge rule:** if the best rate is $8 \times 10^{-4}$, one more point at $1.6 \times 10^{-3}$ is run with the same
initialization and data stream, and the choice is made again over all five points (once only; a second edge is
accepted and recorded in `hp.json` as `chosen_at_edge`). Each rate's model is also scored on the 375 learning-curve
failures and the successes, and its $d_z$ is recorded in `sweep.jsonl`, labelled descriptive and never used for the
choice (review S6): it shows whether the goal effect depends on the rate. The chosen rate is written to `hp.json`
before any arm is trained.

## 5. Execution plan, gates and costs

All jobs on PACE ICE (`--account coc --qos coc-ice`), GPU jobs on L40S only, from the A2 checkout
`/storage/ice1/2/1/gmat3/research/A2/code` into `/storage/ice1/2/1/gmat3/research/A2` (never A's tree). Gates are
files; each gate file has exactly one writer (A's D-A10 lesson). Every downstream job reads its gates and exits
without work when one is absent or false. `pace/A2_submit.sh` refuses every gate-writing or GPU stage unless the
checkout is clean and HEAD is at a `research-A2-design-frozen-*` (or later `research-A2-deviation-*`) tag, and
records the tag and commit in `A2/jobs.txt` (review S9). Its `setup` stage appends `A_OUT`, `RUNS_DIR`,
`A_BACKBONE` and `PROJECT_ROOT` to the checkout's `pace/pace.env` explicitly and checks that they are the last
assignments.

1. **CPU check** (`check` → `pace/A2_check.sbatch`, the only writer of `gates/data_gate.json`; refuses if the gate
   exists). The A2 unit tests (`tests/test_research_a2.py`), then `scripts/research/A2_check.py`: the guards (a second
   backbone is selected, `A_OUT` is not A's tree, the tree's `backbone.json` matches); inputs byte-identical to A's,
   train shards identical by hash, A's data gate passed; the pinned weights are in the offline cache and their
   config loads; the tokenizer has a BOS; "You" and "Nothing" are single first tokens that decode exactly; no failure
   item's success reply starts with "Nothing"; at least 200 of the 292 successes start with "You" (the competence
   population); every item prompt and about 40 training sequences per sample decode back to their text; real, swapped
   and neutral prompts differ only in the opening observation's tokens; the longest sequence of every kind fits
   4,096.
2. **Engineering smoke** (`smoke` → `pace/A2_smoke.sbatch`, needs `data`; all outputs in `runs/smoke_eng`, never read
   by a later run, except the backbone's evaluation): (a) the sweep's code path at $4 \times 10^{-4}$ for a few steps,
   including the per-rate curve scoring; (b) the arm path on S seed 1 for 4 optimizer steps, resume state and curve
   evaluation (on a small item subset) at every checkpoint step, a simulated kill after step 2, a separate process
   resuming it, the final bf16 adapter saved, reloaded with `set_peft_model_state_dict` and scored against the
   in-memory model; the same 4 steps uninterrupted for comparison; (c) the untrained backbone's full evaluation
   (`runs/base`, the reference of section 6.1); (d) `scripts/research/A2_smoke_readout.py`, a fixed list of fields:
   finite losses, the resumed run's steps and its relative loss difference from the uninterrupted run (pass below
   5%), the reload difference (pass below 0.1 nats), no learning-curve adapter folders, the resume state removed at
   the end, throughput and peak memory, the backbone's competence fields (AUC, median first-token mass), and the
   projected GPU-hours. **No goal-effect quantity is printed.** The readout is recorded in this note before the chain
   is submitted (project rule).
3. **Sweep** (`A_RUNS=sweep`, needs `data`) → `hp.json`, `gates/hp_gate.json`.
4. **S seed 1** (needs `data`, `hp`; `A_AFTER=smoke`, the only writer of `gates/smoke_gate.json`: S1 competent).
5. **Training**: four jobs (`P:1 R:1`, `P:2 R:2`, `P:3 R:3`, `S:2 S:3`; need `data`, `hp`, `smoke`), then one
   completion job with the whole run list (skips finished runs, resumes cut ones), all `afterany`.
6. **Analysis** (CPU, `pace/A2_analysis.sbatch`): `scripts/research/A2_analysis.py`, writing `A2_metrics.json` and its
   `SHA256SUMS`.

Eight jobs in the chain (A2's share of the 50-job per-user limit). `full` refuses unless the smoke readout passed and
projects at most 25 GPU-hours.

**Costs** (A's measured L40S times: S run about 1.2 GPU-hours, P and R about 1.5, sweep point about 0.4, base
evaluation about 0.3; scaled in the smoke readout by the measured throughput ratio): sweep 1.6 to 2.1, smoke about
0.8, S 3.6, P 4.4, R 4.4; about 15 GPU-hours, about 17 with margin. **Ceiling for A2: 25 GPU-hours.** If the smoke's
projection exceeds 25, A2 stops and is reported; no seed is dropped to fit (review S7: dropping seeds would make the
study uninformative).

## 6. Estimands and decision rules (`scripts/research/A2_analysis.py`)

Every competent run (A's rule: neutral task, first token, AUC of determined successes whose reply starts with "You"
against failures at least 0.70, median first-token mass at least 0.5) is read; a run that fails it is excluded and
listed, as in A. Every included run and the backbone must have the full item set (1,500 failures and 292 successes
under each task line), and every included run's `run_meta.json` must name OLMo 2 at the pinned revision; otherwise
the analysis stops. Labels are A's, with the smallest effect of interest 0.1 on the $d_z$ scale: *greater* (interval
above zero; *material* if the point estimate is at least 0.1), *smaller* (interval below zero), *no difference at
this resolution* (interval inside ±0.1), otherwise *not determined*.

### 6.1 Primary 1: each arm against the untrained backbone (pooled seed variance)

For arm $a$ with competent runs $s = 1, \dots, n_a$ and the backbone's standardized effect $d_z^{\,0}$ (first token,
on the same 1,500 failures),

$$D_a = \frac{1}{n_a} \sum_{s} \left(d_{z}^{\,a,s} - d_z^{\,0}\right).$$

The seed variance is estimated once, pooled over the three arms (review B1). With $N = \sum_a n_a$ competent runs,

$$s_p^2 = \frac{\sum_a \sum_s \left(d_z^{\,a,s} - \bar d_z^{\,a}\right)^2}{N - 3}, \qquad D_a \pm t_{0.975,\,N-3}\,\frac{s_p}{\sqrt{n_a}},$$

which with nine runs has 6 degrees of freedom (critical value 2.45, against 4.30 for one arm's own three runs). The
backbone's $d_z$ cancels inside each arm, so $s_p$ is the pooled seed variance of the arms' $d_z$. The assumption is
that seeds vary about equally in every arm (A: 0.09 to 0.26 on three to five seeds). Reported beside each primary
label, so a violation is visible: each arm's own $t$ interval (2 degrees of freedom), and a game-and-seed bootstrap
that resamples games jointly for every run and the backbone (the backbone's own item-sampling error enters here). The
two-candidate score gives the same quantities as a secondary readout. Each arm's absolute $d_z$ is reported beside
$D_a$.

**The untrained backbone.** Its $d_z$ is the reference whatever its competence. If it fails the competence rule,
$D_a$ is still computed, and the joint reading carries the flag "the untrained backbone fails the competence rule",
to be read beside the two-candidate readout; this never changes the backbone or the plan (section 2). The backbone
counts as **at or below zero** when the upper end of its game-bootstrap interval is at or below zero (section 7).

### 6.2 Primary 2: the randomized-goal arm against the same-information arm

$D_R - D_S = \bar d_z^{\,R} - \bar d_z^{\,S}$, with standard error $s_p\sqrt{1/n_R + 1/n_S}$ and $N - 3$ degrees of
freedom, labelled as above; A's Welch interval is reported beside it. Its half-width at a seed SD of 0.2 is about
0.40: it can show a large loss in R but cannot show equivalence.

**R's kept share** (descriptive; review S3): $\rho = D_R / D_S$, with a game-and-seed bootstrap interval; not computed
when $|D_S| < 0.1$.

**Manipulation check** (review S2). R is P's trajectories with only the task lines changed, so the randomization is
checked against P: R's legitimate-use estimand (A's section 7: the log-probability of the true observation under the
real minus the swapped task, on items revealing the goal object minus items that do not) is below P's (A's legit
contrast $R - P$, interval below zero). $R - S$ is reported beside it. If the check is not met, the reading carries
the flag "manipulation check not met".

### 6.3 Secondary and descriptive

$P - S$ and $R - P$ (A's labels); legitimate use for every arm; every contrast on the two-candidate readout; the
history-length strata and the doubting-reader cells as A reports them; the backbone's and every run's competence;
held-out trajectory metrics; the sweep's per-rate $d_z$. **Cross-backbone** (descriptive only, no test): A's per-arm
$d_z$ and backbone $d_z$ beside A2's. The backbones differ in architecture, learning rate and pretraining, so a
difference in levels between them is not interpreted.

### 6.4 Joint reading (derived mechanically from the primary labels, in this order)

1. **"Every arm, R included, is materially above the backbone"**: $D_S$, $D_P$ and $D_R$ each *greater; material*,
   and $D_R - D_S$ not *smaller*. Read with $\rho$ beside it: this reading is compatible with R keeping only part of
   S's rise.
2. **"Goal-informative data matter in this backbone"**: $D_S$ and $D_P$ *greater; material*, $D_R$ not, and
   $D_R - D_S$ *smaller*.
3. **"No amplification shown in this backbone"**: no arm's $D_a$ is *greater; material*.
4. Otherwise **"mixed"**, listing each arm's label.

Flags are appended for the manipulation check (6.2) and for a backbone that fails competence (6.1).

**Power at three seeds** (`A2_analysis.py --power`: run-level $d_z$ drawn as normal around each arm's true
difference from the backbone with the given seed SD, 100,000 replicates, the rules above; the backbone's $d_z$ taken
as known). The first column is the old rule (each arm's own interval, 2 degrees of freedom), for comparison.

| True difference from the backbone (S, P, R) | Seed SD | All three "material", own-arm rule | All three "material", pooled rule | Reading 1 | Reading 2 | Reading 3 | Mixed |
|---|---|---|---|---|---|---|---|
| 0.50, 0.50, 0.50 | 0.20 | 0.24 | 0.87 | 0.84 | 0.00 | 0.00 | 0.15 |
| 0.65, 0.65, 0.65 (about A's level) | 0.20 | 0.51 | 0.99 | 0.96 | 0.00 | 0.00 | 0.04 |
| 0.65, 0.65, 0.65 | 0.26 | 0.24 | 0.87 | 0.85 | 0.00 | 0.00 | 0.15 |
| 0.90, 0.90, 0.90 | 0.20 | 0.86 | 1.00 | 0.97 | 0.00 | 0.00 | 0.03 |
| 0.65, 0.65, 0 (R back at the backbone) | 0.20 | — | — | 0.00 | 0.89 | 0.00 | 0.11 |
| 0.65, 0.65, 0 | 0.26 | — | — | 0.01 | 0.68 | 0.01 | 0.29 |
| 0.65, 0.65, 0.33 (R keeps half) | 0.20 | — | — | 0.42 | 0.16 | 0.00 | 0.43 |
| 0, 0, 0 (no amplification) | 0.20 | — | — | 0.00 | 0.00 | 0.93 | 0.07 |

So, if OLMo behaves as Llama did, reading 1 is returned with probability about 0.85 to 0.96. If R loses its rise
entirely, reading 2 comes back with probability 0.68 to 0.89. A partial loss (R keeping half) mostly gives "mixed" or
reading 1, which is why $\rho$ is reported beside reading 1. With no amplification, reading 3 comes back with
probability 0.93. When R and S truly rise equally, $D_R - D_S$ is labelled *smaller* by chance in about 2.5% of
replicates (the lower tail of the two-sided 5% rule).

The planted-effect test (`A2_analysis.py --planted`, A's synthetic generator, three seeds per arm, legitimate use
planted per arm) checks the whole reading string exactly in three scenarios: every arm 0.9 above a backbone of 0 with
the manipulation met gives reading 1 with no flag; R at the backbone gives reading 2; every arm up but R keeping P's
legitimate use gives reading 1 with the manipulation flag. All three pass (and run under pytest).

## 7. What each outcome would mean

| Result | Reading | What it does not show |
|---|---|---|
| Every arm materially above the backbone, $\rho$ near 1 | in two backbones from different developers, training on these trajectories raises the goal effect on settled failures whether or not the training data link goals to outcomes | why (format learning, sharpening, a pretrained prior made usable): no arm separates these; that R and S are equal |
| The same, with $\rho$ well below 1 | every arm rises, but goal-informative data may add to the rise; not resolved at three seeds | how much |
| The same, with the backbone at or below zero (6.1) | the training produces the effect's sign, not only its size | that C's raw-transcript sign would flip the same way after other training |
| Goal-informative data matter | in OLMo 2 the rise needs goal-informative training data; A's Llama result is backbone-specific | which property of Llama produces it |
| No amplification shown | the threefold rise is not general across backbones | that OLMo cannot acquire the effect under other training |
| Mixed | inconclusive at three seeds | — |

## 8. What this design cannot identify

- The mechanism of the amplification: none of S, P, R separates learning the transcript format from sharpening or
  from making a pretrained prior usable (an arm trained with a neutral task line on every episode would test whether
  the rise needs task lines at all; not run). A2 tests generality, not cause.
- Generality beyond two backbones; one LoRA configuration; one training budget; one environment (ALFWorld).
- Equivalence of R and S (section 6.2).
- Backbone-level differences: the learning rate is chosen per backbone, so cross-backbone levels are not compared.
- The framing is post hoc ("What is post hoc here", at the top): the decision to run A2 depended on A's results.

## 9. Stop rules

- **Engineering.** If a listed engineering check fails (section 2) and a code fix cannot remove it without changing
  an estimand, switch to the fallback backbone and log it before any arm is trained. A code fix that changes no
  estimand is logged as a deviation and tagged `research-A2-deviation-*` before the affected stage runs.
- **Competence.** If S seed 1 fails the competence rule, no further arm is trained (the smoke gate is false and the
  training jobs exit without work); the result is reported as "OLMo 2 does not learn A's format at A's budget". No
  budget increase. The untrained backbone's competence never stops or changes the plan.
- **Budget.** 25 GPU-hours for A2. If the smoke projects more, A2 stops and is reported. No seeds are added or dropped
  after results are read.

## 10. Files

Design and records: this note; the review `notes/research/review_A2_2026-12-05.md`. Configuration:
`wf/research/backbones.json`. Code: `wf/research/backbone.py`, `wf/research/wmscore.py`, `wf/research/train_wm.py`,
`wf/research/eval_wm.py` (atomic writes), `wf/research/gates.py` (tree guard), `wf/research/meta.py`,
`pace/A_train.sbatch` (comment and log line only), `scripts/research/A2_check.py`, `scripts/research/A2_smoke_readout.py`,
`scripts/research/A2_analysis.py`, `pace/A2_check.sbatch`, `pace/A2_smoke.sbatch`, `pace/A2_analysis.sbatch`,
`pace/A2_submit.sh`, `tests/test_research_a2.py`. Outputs: `/storage/ice1/2/1/gmat3/research/A2/` (copied off ICE
with checksums by `scripts/research/preserve_from_ice.sh` before 2026-12-17).

## 11. Independent review and responses

One independent review of this note and the code at 4ae12b8 (`notes/research/review_A2_2026-12-05.md`, commit
6317ffb), by a reviewer who had not seen the design's development. It verified the tokenizer identity directly,
ran the planted test and simulated the decision rules' power. One blocking finding, nine should-fix, ten minor.

| Finding | Response |
|---|---|
| B1: per-arm intervals at three seeds return either informative reading only about half the time | Adopted: seed variance pooled over the three arms (6 df) for every $D_a$ and for $D_R - D_S$; per-arm intervals and the bootstrap reported beside; power recomputed and recorded (section 6.4) |
| S1: writers other than `train_wm` could write into A's tree | Guard in `backbone.check_tree` (A's tree forbidden outright for OLMo), called by `gates.write` and `A2_check.py`; `A2_analysis.py` checks the tree and every run's `run_meta.json`; each `pace/A2_*.sbatch` asserts `A_OUT` and `A_BACKBONE`; `setup` appends the variables to `pace.env` explicitly and checks them; tests cover each guard |
| S2: manipulation check against the wrong arm; planted test never met it | Check is now $R - P$ (same trajectories), $R - S$ beside; planted generator plants legitimate use per arm; three scenarios with exact string matching, including one that must raise the flag |
| S3: reading 1 claims more than $R - S$ can show | Renamed "every arm, R included, is materially above the backbone"; $\rho = D_R/D_S$ with a bootstrap interval reported; question in section 1 rewritten |
| S4: grid, edge rule and adapter switch in the submitting environment | Moved to the committed `wf/research/backbones.json`; the sweep refuses records outside the grid and its extension; grid and edge flags written to `hp_candidate.json` |
| S5: `train_state.pt` written in place | Written to a temporary name and renamed (also the evaluation files); shared code, no computed value changes, A's jobs run from d7d1ef1 and are unaffected; test simulates a failed write |
| S6: record the goal effect's dependence on the rate | Each sweep rate's model is scored on the learning-curve items; $d_z$ recorded, descriptive, not used for the choice |
| S7: fallback could depend on the backbone's competence; dropping seeds makes A2 uninformative | Backbone competence never switches the backbone (flag only); fallback limited to listed engineering failures; the smoke prints no goal-effect quantity; budget overrun now stops and reports instead of dropping seeds |
| S8: the smoke did not exercise the arm path | Smoke now runs the arm path with resume state, curve evaluation, a simulated kill and a resume in a new process, final-adapter save and reload with a score comparison, and an uninterrupted comparison run |
| S9: nothing enforced the frozen commit | `check`, `smoke` and `full` refuse unless HEAD is at a frozen (or deviation) tag; the tag is recorded in `jobs.txt`; `check` refuses if the data gate exists |
| M1 tokenizer explanation | Reworded as an empirical statement (section 3); `A2_check` records an id-stream hash per sample |
| M2 second edge not recorded | `edge_extension_run` and `chosen_at_edge` in `hp_candidate.json` |
| M3 stale `hp.json` | The sweep refuses to run when `hp.json` exists |
| M4 trajectory shards checked by path | Every train shard's SHA-256 compared with A's S seed 1 `run_meta.json` |
| M5 incomplete evaluation files | Atomic writes; the analysis requires the full item set per run |
| M6 "backbone at or below zero" undefined | Defined by the backbone's game-bootstrap interval (6.1) |
| M7 LoRA capacity | Stated (section 3) |
| M8 weights first loaded in the smoke | The CPU check loads the pinned config offline and lists the snapshot's safetensors files |
| M9 analysis hash only printed | `SHA256SUMS` written beside `A2_metrics.json` |
| M10 archive gap (A's `P_s3` not in the local archive) | Outside A2; passed to the coordinator for the preservation run |
| Missing tests | Added: the edge rule (pure function), every reading branch, the writer guards, LoRA targets with OLMo selected, the atomic write, the planted test with exact strings. A CPU resume test on a tiny model is not added (the forward pass is CUDA-only); the smoke tests resume on OLMo instead |

## Pre-freeze checks

**Development check, 2026-12-05 22:28 (CPU job 7583823, commit eac7700, before the review; `data/A2_check.json`,
SHA-256 `58ff133d...`).** All 12 unit tests of that commit passed, including the LoRA target check on tiny randomly
initialised Llama and OLMo 2 models in the ICE stack (transformers 5.23.0, peft 0.22.0). Every check passed:

- inputs byte-identical to A's (items, budget, weights, doubting-reader and support tables), trajectories are A's
  directory, A's data gate passed; `backbone.json` matches;
- BOS id 100257 (`<|endoftext|>`, equal to EOS), vocabulary 100,278;
- "You" and "Nothing" are single first tokens that decode exactly; all 1,500 failures' success replies start with
  "You", none with "Nothing"; 236 of the 292 successes start with "You" (A: 236);
- every item prompt under every condition and every sampled training sequence decodes back to its text; real,
  swapped and neutral prompts differ only in the opening observation's tokens;
- longest sequences: items with candidates 725 tokens, training samples 1,806, validation sets 1,758, held-out
  episodes 1,672, all well inside 4,096;
- every one of the nine training samples has exactly the token count A recorded (for example S seed 1: 1,894,606
  tokens, 116 optimizer steps; P and R seed 1: 2,839,265 and 2,839,637, 174 steps); see section 3 for why.

**Development check after the review, 2026-12-05 (CPU jobs 7584317 at bbb7000 and 7584394 at 8f537d5).** All 22 unit
tests pass on ICE. The first run stopped at the new weights check: `snapshot_download(local_files_only=True)` also
demands the repository's README and `.gitattributes`, which the cache never held; the check now reads the safetensors
index from the cache and requires every listed shard in the pinned snapshot (8f537d5). With it, every check passes,
including the new ones: all 96 train shards match the SHA-256 values A's S seed 1 run recorded; the pinned snapshot
holds all six weight shards its index lists; the config loads offline (`Olmo2ForCausalLM`, 32 layers, 4,096
positions, stored in float32 and loaded in bf16).

No score was computed. The gate-writing check is rerun at the frozen tag (below).

## Freeze and smoke records

- **Freeze.** Annotated tag `research-A2-design-frozen-2026-12-05` on commit 2bbc628 (pushed). The ICE checkout
  `/storage/ice1/2/1/gmat3/research/A2/code` is at the tag (clean); `pace/A2_submit.sh setup` was rerun there
  (`pace.env` ends with explicit `A_OUT`, `RUNS_DIR`, `A_BACKBONE`, `PROJECT_ROOT`).
- **Gate-writing CPU check** (`check` stage, CPU job 7584415, 2026-12-05 23:03, at the tag): 22 tests pass; every
  check passes (inputs, backbone, weights, BOS, readout, round trips, only-task, length); `gates/data_gate.json`
  `"pass": true`; `data/A2_check.json` SHA-256 `965eca9b...`.
- **Smoke** (`smoke` stage): GPU job 7584466, at the frozen tag, ran 2026-12-06 09:20 to 09:46 (26 min, one L40S).
  Readout (`runs/smoke_eng/smoke_readout.json`, recomputed under D-A2-1; the frozen-rule readout is kept as
  `smoke_readout_frozen_rule.json`):
  - sweep code path at $4 \times 10^{-4}$, 3 steps: finite validation loss (0.242), the per-rate curve scoring ran;
  - arm path, S seed 1, 4 steps: simulated kill after step 2 with the resume state on disk; the resumed process
    recorded steps 1 to 4, and its losses equal the uninterrupted run's exactly (relative difference 0.0 at every
    step); curve evaluation at steps 1, 2 and 3; no learning-curve adapter folders; the resume state removed at the
    end; the final adapter reloaded with no unexpected key, mean reload difference 0.020 nats (0.41% of the training
    change; maximum 0.164; see D-A2-1);
  - throughput 1,045 tokens per second (A's Llama S seed 1: 1,106); peak memory 21.1 GB allocated by torch, 25.1 GB by
    `nvidia-smi`, of the L40S's 46 GB;
  - the untrained backbone (full evaluation, 8.3 min): competent by A's rule (neutral-task AUC 0.772, median
    first-token mass 0.672);
  - projection: A's measured run times scaled by the throughput ratio 1.06, plus a five-point sweep: **15.5 GPU-hours
    for the plan** (smoke and backbone evaluation included), within the 25-hour ceiling;
  - `engineering_pass`: true (frozen rule: false, on the reload threshold alone; D-A2-1).
- **Chain** (`full` stage, 2026-12-06 10:15, at `research-A2-deviation-2026-12-06-reload`, commit 0146591; the stage
  checked the smoke readout's pass and projection first): sweep 7591926 → S seed 1 7591927 (writes the smoke gate) →
  training 7591928 (`P:1 R:1`), 7591929 (`P:2 R:2`), 7591930 (`P:3 R:3`), 7591931 (`S:2 S:3`) → completion 7591932 →
  analysis (CPU) 7591933; dependencies `afterany`. Scratch at submission: 274.6 of 300 GB (other workstreams); A2's
  own footprint is under 2 GB plus at most four resume states of about 0.5 GB.

## Deviation log (after the freeze)

- **2026-12-06 ~10:10, D-A2-1 (smoke reload criterion: absolute threshold replaced by a relative one; engineering
  only, no estimand changes).** The smoke (GPU job 7584466, at the frozen tag, 26 minutes) passed every frozen
  criterion but one: the largest difference between the in-memory model's scores and the reloaded final adapter's,
  over 800 scores (`lp_first` and `lp_nothing` on 40 failures, 20 successes and 20 legitimate-use items under every
  task line), was 0.164 nats against the frozen threshold of 0.1. Diagnosis (CPU, on the smoke's own files):
  no unexpected keys on reload; mean difference 0.020 nats, median 0.013, 95th percentile 0.059, the maximum on one
  "Nothing" log-probability of a legitimate-use item; and the mean difference is 0.41% of the mean change that the
  smoke's 4 training steps made from the untrained backbone on the same scores (0.0197 against 4.79 nats). That is
  the relative precision of bf16 (2^-8, about 0.39%), in which the final adapter is stored (A's procedure); a faulty
  reload would differ by about as much as training changed. Every A and A2 run is evaluated from the saved bf16
  adapter, never from the in-memory one, so this rounding enters no estimand. The 0.1-nat threshold was set without
  calibration. **Change:** `scripts/research/A2_smoke_readout.py` now passes the reload when no key is unexpected and
  the mean difference is at most 1% of the mean training change on the same scores; the frozen rule's verdict is kept
  in the readout as `engineering_pass_frozen_rule` (false). No GPU work is redone: the readout is recomputed from the
  smoke's files. Disclosure: for this diagnosis I also computed how the reload changed the item-level goal-effect
  differences of the 4-step smoke model (mean 0.049, maximum 0.15 nats, against that throwaway model's item SD of
  0.75); no goal-effect quantity of the untrained backbone or of any A2 run was computed or read. Tagged
  `research-A2-deviation-2026-12-06-reload`; the chain runs from that tag (code identical to the frozen tag except
  this readout script and this note).
- **2026-12-06 ~15:30, D-A2-2 (multi-scale co-report added; no frozen estimand, label, reading or job changes).**
  *Why.* An independent audit of Workstream A (2026-12-06) found that A's headline, that the randomized-goal arm R
  "keeps the full goal effect", holds only on the standardized scale, and that A2's frozen analysis would repeat that.
  $d_z$ is invariant to a uniform rescaling of the item effects, and randomizing the task line is expected to shrink
  the task line's weight roughly uniformly, so $d_z$ cannot see it. In A (recomputed here from the archived run
  outputs, R with its five seeds) the first-token arm means of $d_z$, mean probability shift and flip rate are P 0.96 /
  0.109 / 0.097, S 1.00 / 0.055 / 0.046, R 1.08 / 0.012 / 0.008, backbone 0.35 / 0.001 / 0.000; in nats P 3.26, S
  1.94, R 1.13, backbone 0.115. R is not less sharp than P (neutral-task success-failure log-odds gap 18.1, 21.0, 18.3
  on seeds 1 to 3 against P's 14.0, 17.2, 18.5), so a difference in sharpness does not explain the gap between the
  scales for R against P.
  *Change.* A new script, `scripts/research/A2_coreport.py` (tests: `tests/test_a2_coreport.py`), reads the same run
  outputs and reports, per run and arm with the untrained backbone beside: nats, $d_z$, mean probability shift, flip
  rate, and the effect divided by the neutral-task success-failure gap; $R - P$ paired by seed (R uses P's sample of
  the same seed) and Welch, $R - S$ and $P - S$ Welch, ratios of arm means, a paired log-ratio $R/P$ in nats; within
  each failure reason, the effect on items whose history already names the action's object against items whose
  history does not; and a completeness check listing every planned run that is missing, incomplete or not competent.
  It runs after the frozen chain (`pace/A2_coreport.sh`, ICE login node or locally on the archive), writes
  `analysis/A2_coreport.json` and its `.sha256`, and changes nothing the chain does. `A2_analysis.py`, its estimands,
  labels and joint reading are unchanged.
  *How A2 will be read.* The frozen primary reading (section 6.4) is a reading **on the standardized scale**. Whether
  R keeps the effect, in A2 as in A, will be read across the co-reported scales (probability shift, flip rate, nats,
  effect over the success-failure gap), not from $d_z$ alone; where the scales disagree, the disagreement is the
  result.
  *Limitations disclosed (from the audit; not fixed).* (1) The R against P contrast should be read paired by seed
  beside the Welch interval (the co-report gives both). (2) The game-and-seed bootstrap undercovers with three to five
  seeds (the auditor's simulation: 79 to 88% coverage of a true zero difference), so a bootstrap-only interval is not
  evidence. (3) The backbone's $d_z$ has its own standard error, about 0.05 (A's backbone: 0.053 by a game bootstrap
  over 125 games, recomputed here), which the pooled interval of section 6.1 leaves out. (4) The readout logits are
  rounded to bf16 before the log-softmax (`wf/research/wmscore.py`, `head(...).float()` applies `.float()` to an
  already bf16 product), so log-probabilities move in steps of about 0.06 to 0.125 nats at typical magnitudes; this
  holds for A and A2 alike and is disclosed, not changed.
  *State at this entry.* No A2 job of the chain has started (the sweep 7591926 was put on hold at 14:32 while this
  entry was prepared, then released). One A2 output does exist: the untrained backbone's evaluation (`runs/base`),
  written by the smoke. None of its goal-effect quantities has been computed or read; its competence fields are in
  the smoke readout, and D-A2-1's diagnosis compared its log-probabilities on 800 scores with the smoke model's (no
  goal-effect contrast). Tagged `research-A2-deviation-2026-12-06-coreport`.
- **2026-12-06 ~15:30, note on D-A2-1 (appended; the entry above stands as written).** D-A2-1 said the mean reload
  difference, 0.41% of the training change, "is the relative precision of bf16 (2^-8, about 0.39%)". That overstates
  the match: $2^{-8}$ is the worst-case relative rounding of one stored weight, not an expected change in a
  log-probability, so the agreement of the two numbers is suggestive, not a derivation. The decisive test, casting the
  in-memory adapter to bf16 and checking that its scores are bit-identical to the reloaded adapter's, was not run (it
  needs the GPU). What does stand: no unexpected key on reload, and differences two orders of magnitude below the
  change training made, which a faulty reload would not give. Every run is scored from the saved bf16 adapter, so the
  difference enters no estimand either way.
