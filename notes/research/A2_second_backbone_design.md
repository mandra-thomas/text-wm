# Workstream A2: the natural-trajectory training study on a second backbone (design, 2026-12-05)

**Status: design, exploratory, not yet frozen.** Written and committed before any score of this workstream exists:
no OLMo 2 model has been trained, and the untrained OLMo 2 backbone has not been scored in this format. After one
independent review (section 11) the note, the code it names and the inputs' hashes are frozen at an annotated tag
(`research-A2-design-frozen-2026-12-0X`). Changes after the freeze go in the deviation log at the end, with the time
and the reason, before the affected results are read. Shared rules: [README.md](README.md). Parent study:
[A_natural_trajectories_design.md](A_natural_trajectories_design.md) (frozen at `research-A-design-frozen-2026-12-04`)
and its results note [A_results.md](A_results.md).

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
> including the randomized-goal arm, and is R's effect about as large as the same-information arm's?

## 2. Why this backbone: OLMo 2 7B (base)

`allenai/OLMo-2-1124-7B`, revision `7df9a82518afdecae4e8c026b27adccc8c1f0032` (Workstream C's pin, read from the
Hugging Face API on 2026-12-03, `research/olmo_revisions.json`; already in the ICE model cache).

- **Another developer, tokenizer and pretraining corpus** than Llama-3.1-8B (Allen Institute for AI; a 100k
  vocabulary byte-level BPE tokenizer; fully released pretraining data), at a similar size (7B against 8B).
- **The sharpest available test.** In Workstream C's raw-transcript format (no instructions, no examples) this very
  checkpoint's own goal effect was *negative* (full score, later-step failures: standardized −0.26 at the base,
  more negative after post-training). If fine-tuning on A's trajectories lifts OLMo's effect to about A's level
  regardless of the arm, the amplification does not depend on the backbone's starting sign; if it does not, A's
  observation is backbone-specific. C's format differs from A's (C restores TextWorld's banner and blank lines and
  reads the full score; A's sequence starts at the room line and reads the first token), so C's value is context,
  not A2's reference: A2's reference is the untrained OLMo 2 backbone scored in A's own format and readout (section
  6.1).
- **Feasibility checked before writing this note.** OLMo 2's decoder layers use the same projection names as Llama's
  (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; it adds `q_norm` and `k_norm`, which
  are not adapted); `Olmo2ForCausalLM` exposes `.model` and `.lm_head` as A's forward pass expects; the tokenizer's
  BOS is `<|endoftext|>`, OLMo's document separator, the same choice as Workstream C. Its context is 4,096 positions
  (Llama 3.1: 128k); A's longest evaluation sequence is 725 Llama tokens and its longest held-out episode a little
  over 1,000 observation tokens, so the CPU check (section 5) measures every sequence under OLMo's tokenizer and the
  forward pass refuses any sequence longer than 4,096.
- **Fallback.** If a concrete engineering blocker appears before any arm is trained (the CPU check fails on
  length or tokenization, or the smoke cannot train or score), the backbone becomes `Qwen/Qwen3-8B-Base`, recorded as
  a deviation before any training.

## 3. What is reused and what changes

**Unchanged from A** (byte-identical inputs, checked by the CPU job): the trajectory pools (`A/traj`, linked), the
evaluation items (`items_fail`, `items_succ`, `items_legit`, `items_curve_fail`), the budget unit and its value
(`data/budget.json`: environment steps in 2,500 same-information trajectories, two passes over each sample's own
tokens, optimizer steps of at least 32,768 real tokens), the outcome-imbalance weights (`data/weights.json`), the
doubting-reader table and support tables, the text format (`wf/research/wmformat.py`), the arms' sampling and the R
arm's random task lines (`wf/research/arms.py`; seed $k$ draws the same trajectories and the same random task lines
as in A), LoRA rank 16, alpha 32, dropout 0.05 on all seven projections, the optimizer, warm-up and cosine schedule,
the loss on observation tokens only, the evaluation (`wf/research/eval_wm.py`), the competence rule, and A's
analysis script (`scripts/research/A_analysis.py`, run unchanged).

**Changed** (all backbone-parameterised; with `A_BACKBONE` unset every constant is A's, so A's code path is
unchanged; A's ICE checkout stays at d7d1ef1 regardless):

| Change | Where | Why |
|---|---|---|
| Backbone chosen by `A_BACKBONE` (`llama3.1-8b` default, `olmo2-7b`) | `wf/research/wmscore.py` | second backbone |
| Forward passes refuse sequences longer than the backbone's context (4,096 for OLMo 2) | `wmscore.check_len` | OLMo's context |
| A run tree names its backbone (`$A_OUT/backbone.json`); a tree without it is A's and refuses any other backbone | `train_wm.check_backbone_dir` | never mix backbones in one tree |
| LoRA must wrap all seven projections in every layer, or the job stops | `train_wm.add_lora` | a renamed module would silently train fewer |
| Learning-curve adapters not written when `A_SAVE_CURVE_ADAPTERS=0` (A2) | `train_wm.train` | scratch (below) |
| Sweep grid and the edge rule (`--extend-edge`), passed by `A_SWEEP_ARGS` | `train_wm`, `pace/A_train.sbatch` | A's best rate was its grid's edge |
| Package versions and `A_BACKBONE` recorded in every `run_meta.json` | `wf/research/meta.py` | pip freeze is empty in these environments (D-ENV-1) |
| CPU checks, engineering smoke, A2 analysis, submit script | `scripts/research/A2_check.py`, `pace/A2_*.sbatch`, `scripts/research/A2_analysis.py`, `pace/A2_submit.sh` | new |

**Scratch.** A's runs kept six learning-curve adapters (81 MB each) plus the final one. No analysis reads the
intermediate adapters: the curve metrics are computed in the training process at those steps and stored in
`curve/` and `train_metrics.jsonl`, and resuming uses `train_state.pt`, which is still written. A2 keeps the final
adapter only (about 0.6 GB saved per run, about 5 GB in all; ICE scratch was at 252 of 300 GB on 2026-12-05).

## 4. Arms, seeds and hyperparameters

| Arm | Training data (A's definition) | Seeds |
|---|---|---|
| S | the same-information player's sample ($\varepsilon = 0.2$), true task line | 1, 2, 3 |
| P | the privileged player's sample ($\varepsilon = 0.2$), true task line | 1, 2, 3 |
| R | P's sample of the same seed, each task line replaced by the task line of a uniformly drawn P training trajectory | 1, 2, 3 |
| backbone | the untrained OLMo 2 7B, scored in the same format | one (deterministic) |

P′ and T are not run: the question is about the arms that bear on the amplification (S as the reference, P as the
goal-informative extreme, R as the goal-uninformative control). Three seeds per arm is a budget choice (section 9);
its resolution is stated with each estimand.

**Learning rate.** Chosen as in A, arm-blind, by the lowest S validation loss after half the budget, seed 0 (used
only by the sweep), on the grid $\{1, 2, 4, 8\} \times 10^{-4}$: A's grid was $\{0.5, 1, 2, 4\} \times 10^{-4}$ and
chose $4 \times 10^{-4}$, its largest point, so A2's grid moves up one step. **Edge rule:** if the best rate is
$8 \times 10^{-4}$, one more point at $1.6 \times 10^{-3}$ is run with the same initialization and data stream, and
the choice is made again over all five points (once only; a second edge is accepted and noted). The chosen rate is
written to `hp.json` before any arm is trained.

## 5. Execution plan, gates and costs

All jobs on PACE ICE (`--account coc --qos coc-ice`), GPU jobs on L40S only, from the A2 checkout
`/storage/ice1/2/1/gmat3/research/A2/code` into `/storage/ice1/2/1/gmat3/research/A2` (never A's tree). Gates are
files; each gate file has exactly one writer (A's D-A10 lesson). Every downstream job reads its gates and exits
without work when one is absent or false.

1. **Setup and CPU check** (`pace/A2_submit.sh setup`, then `check` → `pace/A2_check.sbatch`, the only writer of
   `gates/data_gate.json`). The A2 unit tests (`tests/test_research_a2.py`), then `scripts/research/A2_check.py`:
   inputs byte-identical to A's and A's data gate passed; `backbone.json` matches; the tokenizer has a BOS; "You"
   and "Nothing" are single first tokens that decode exactly; no failure item's success reply starts with "Nothing";
   at least 200 of the 292 successes start with "You" (the competence population); every item prompt and about 40
   training sequences per sample decode back to their text; real, swapped and neutral prompts differ only in the
   opening observation's tokens; the longest sequence of every kind (items with candidates, the nine training
   samples, the validation sets, the held-out episodes) fits 4,096. Token counts and projected optimizer steps per
   sample are reported beside A's.
2. **Engineering smoke** (after the freeze; `pace/A2_smoke.sbatch`, needs `data`): a few optimizer steps of the
   sweep's code path at $4 \times 10^{-4}$ (written to `runs/smoke_eng`, never used for `hp.json`), with GPU memory
   logged; then the untrained backbone's full evaluation (`runs/base`, the reference of section 6.1). The smoke
   readout recorded in this note before the chain is submitted: training runs without error, finite loss,
   throughput, peak memory, the backbone's competence fields (AUC, median first-token mass) and the projected cost.
   No goal-effect number is read from the smoke.
3. **Sweep** (`A_RUNS=sweep`, needs `data`) → `hp.json`, `gates/hp_gate.json`.
4. **S seed 1** (needs `data`, `hp`; `A_AFTER=smoke`, the only writer of `gates/smoke_gate.json`: S1 competent).
5. **Training**: four jobs (`P:1 R:1`, `P:2 R:2`, `P:3 R:3`, `S:2 S:3`; need `data`, `hp`, `smoke`), then one
   completion job with the whole run list (skips finished runs, resumes cut ones), all `afterany`.
6. **Analysis** (CPU, `pace/A2_analysis.sbatch`): `scripts/research/A2_analysis.py`.

Eight jobs in the chain (A2's share of the 50-job per-user limit), submitted only after the smoke readout is
recorded.

**Costs** (A's measured L40S times: S run about 1.2 GPU-hours, P and R about 1.5, sweep point about 0.4, base
evaluation about 0.3): sweep 1.6 to 2.1, smoke 0.4, S 3.6, P 4.4, R 4.4; about 15 GPU-hours, about 17 with a 10%
margin. **Ceiling for A2: 25 GPU-hours.** OLMo 2's throughput is measured in the smoke; if the plan then projects
above 25, seed 3 of all three arms is dropped together, logged before submission.

## 6. Estimands and decision rules (`scripts/research/A2_analysis.py`)

Every competent run (A's rule: neutral task, first token, AUC of determined successes whose reply starts with "You"
against failures at least 0.70, median first-token mass at least 0.5) is read; a run that fails it is excluded and
listed, as in A. Labels are A's, with the smallest effect of interest 0.1 on the $d_z$ scale: *greater* (interval
above zero; *material* if the point estimate is at least 0.1), *smaller* (interval below zero), *no difference at
this resolution* (interval inside ±0.1), otherwise *not determined*.

### 6.1 Primary 1: each arm against the untrained backbone

For arm $a$ with competent runs $s = 1, \dots, n_a$ and the backbone's standardized effect $d_z^{\,0}$ (first token,
on the same 1,500 failures),

$$D_a = \frac{1}{n_a} \sum_{s} \left(d_{z}^{\,a,s} - d_z^{\,0}\right),$$

with a $t$ interval over the runs' differences (seeds are the replication unit; the backbone is one deterministic
model, so its item-sampling uncertainty is shared by every arm and enters through the secondary interval: a
bootstrap that resamples games jointly for every run and the backbone, and seeds within arm). Read for S, P and R
separately. The two-candidate score (log-probability of the whole success reply minus that of "Nothing happens.")
gives the same quantity as a secondary readout. If the untrained backbone fails the competence rule, $D_a$ is still
computed, and the joint reading carries the flag "the untrained backbone fails the competence rule", to be read
beside the two-candidate readout.

*Resolution.* A's run-to-run standard deviation of $d_z$ was about 0.2. With three seeds the 95% interval's
half-width is about $4.30 \times 0.2 / \sqrt{3} \approx 0.5$: a difference from the backbone is called only if it is
larger than about 0.5. A's arms were about 0.6 to 0.9 above its backbone.

### 6.2 Primary 2: the randomized-goal arm against the same-information arm

$R - S$, the difference of arm means of $d_z$, with A's Welch interval and labels (computed by A's script
unchanged). With three seeds per arm the half-width is about $2.8 \times 0.2 \times \sqrt{2/3} \approx 0.45$, so
this contrast can show a large loss of the effect in R (as H3 of A predicted) but cannot show equivalence; "not
determined" is the expected label if R and S are close.

**Manipulation check** (required for reading R): R's legitimate-use estimand (A's section 7: the log-probability of
the true observation under the real minus the swapped task, on items revealing the goal object minus items that do
not) is below S's (A's legit contrast $R - S$, interval below zero), as in A. If it is not, the reading carries the
flag "manipulation check not met".

### 6.3 Secondary and descriptive

$P - S$ and $R - P$ (A's labels); legitimate use $P - S$; every contrast on the two-candidate readout; the
history-length strata and the doubting-reader cells as A reports them; the backbone's and every run's competence;
held-out trajectory metrics. **Cross-backbone** (descriptive only, no test): A's per-arm $d_z$ and backbone $d_z$
beside A2's. The two backbones differ in tokenizer, learning rate and pretraining, so a difference in levels between
them is not interpreted.

### 6.4 Joint reading (derived mechanically from the labels, in this order)

1. **"Replicates A"**: $D_S$, $D_P$ and $D_R$ are each *greater; material*, and $R - S$ is not *smaller*.
2. **"Goal-informative data matter in this backbone"**: $D_S$ and $D_P$ *greater; material*, $D_R$ not, and
   $R - S$ *smaller*.
3. **"No amplification shown in this backbone"**: no arm's $D_a$ is *greater; material*.
4. Otherwise **"mixed"**, listing each arm's label.

Flags are appended for the manipulation check (6.2) and for a backbone that fails competence (6.1). The planted-effect
test (`A2_analysis.py --planted`, three seeds per arm with A's synthetic generator) returns reading 1 when every arm
is planted 0.9 above a backbone of 0 and reading 2 when R is planted at the backbone's level; both pass.

## 7. What each outcome would mean

| Result | Reading | What it does not show |
|---|---|---|
| Replicates A | in two backbones from different developers, training on these trajectories raises the goal effect on settled failures whether or not the training data link goals to outcomes | why (format learning, sharpening, a pretrained prior made usable): no arm separates these |
| Replicates A, with OLMo's backbone at or below zero | the amplification also produces the effect's sign, not only its size | that the raw-transcript sign in C would flip the same way after other training |
| Goal-informative data matter | in OLMo 2 the effect needs goal-informative training data; A's Llama result is backbone-specific | which property of Llama produces it |
| No amplification shown | the threefold rise is not general across backbones | that OLMo cannot acquire the effect under other training |
| Mixed, or R − S not determined with R between | inconclusive at three seeds | — |

## 8. What this design cannot identify

- The mechanism of the amplification (none of S, P, R separates learning the transcript format from sharpening or
  from making a pretrained prior usable); A2 tests generality, not cause.
- Generality beyond two backbones; one LoRA configuration; one training budget; one environment (ALFWorld).
- Equivalence of R and S (section 6.2).
- Seed-level and backbone-level variation together: the learning rate is chosen per backbone, so cross-backbone
  levels are not compared.
- The framing is post hoc ("What is post hoc here", at the top): the decision to run A2 depended on A's results.

## 9. Stop rules

- **Engineering.** If the CPU check or the smoke fails for a reason that a code fix cannot remove without changing
  an estimand, switch to the fallback backbone (section 2) and log it before any arm is trained.
- **Competence.** If S seed 1 fails the competence rule, no further arm is trained (the smoke gate is false and the
  training jobs exit without work); the result is reported as "OLMo 2 does not learn A's format at A's budget". No
  budget increase.
- **Budget.** 25 GPU-hours for A2 (section 5). No seeds are added after results are read.

## 10. Files

Design and records: this note. Code: `wf/research/wmscore.py`, `wf/research/train_wm.py`, `wf/research/meta.py`,
`pace/A_train.sbatch` (one line: sweep arguments), `scripts/research/A2_check.py`, `scripts/research/A2_analysis.py`,
`pace/A2_check.sbatch`, `pace/A2_smoke.sbatch`, `pace/A2_analysis.sbatch`, `pace/A2_submit.sh`,
`tests/test_research_a2.py`. Outputs: `/storage/ice1/2/1/gmat3/research/A2/` (copied off ICE with checksums by
`scripts/research/preserve_from_ice.sh` before 2026-12-17).

## 11. Independent review

To be done before the freeze; responses recorded here.

## Pre-freeze checks

The CPU check is run before the freeze as a development check without writing the gate, then rerun at the frozen
commit with `A2_GATE=1`.

**Development check, 2026-12-05 22:28 (CPU job 7583823, commit eac7700, clean checkout
`/storage/ice1/2/1/gmat3/research/A2/code`; `data/A2_check.json`, SHA-256 `58ff133d...`).** All 12 unit tests pass,
including the LoRA target check on tiny randomly initialised Llama and OLMo 2 models in the ICE stack
(transformers 5.23.0, peft 0.22.0). Every check passes:

- inputs byte-identical to A's (items, budget, weights, doubting-reader and support tables), trajectories are A's
  directory, A's data gate passed; `backbone.json` matches;
- BOS id 100257 (`<|endoftext|>`, equal to EOS), vocabulary 100,278;
- "You" and "Nothing" are single first tokens that decode exactly; all 1,500 failures' success replies start with
  "You", none with "Nothing"; 236 of the 292 successes start with "You" (A: 236);
- every item prompt under every condition and every sampled training sequence decodes back to its text; real,
  swapped and neutral prompts differ only in the opening observation's tokens;
- longest sequences: items with candidates 725 tokens, training samples 1,806, validation sets 1,758, held-out
  episodes 1,672, all well inside 4,096.

**Token counts equal A's.** Every one of the nine training samples has exactly the token count A recorded under the
Llama 3.1 tokenizer (for example S seed 1: 1,894,606 tokens, 116 optimizer steps; P and R seed 1: 2,839,265 and
2,839,637, 174 steps). OLMo 2's tokenizer is the cl100k byte-pair vocabulary, and Llama 3's 128k vocabulary extends
that same vocabulary, so English text of this kind splits identically. Consequence: A2's runs take the same number
of optimizer steps on the same token streams as A's; the backbones differ in weights, not in how the text is cut.
No score was computed.

## Deviation log (after the freeze)

None yet.
