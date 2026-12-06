# Design entries for the approved training-origin items: P2, P3, P4 (gate-only probes) and N′ (2026-12-06)

**Status.** These are the per-item entries that the second-round review (`review2_xenv_training_origin_2026-12-06.md`,
B2) required before any freeze. They implement ranks 2 to 5 of `training_origin_design.md` §7 as approved by the
project owner, with the coordinator's decisions applied:

- Rank 3 is cut back to a gate-only probe.
- O′ (rank 6) is dropped, and its budget is moved to N′.

Each item is frozen at the annotated tag `research-X-entries-frozen-<date>` on branch `research/X-items`. The tag
commit is the code commit of every item. Changes after the freeze go to the deviation log at the end, before the
affected results are read.

**Budget.** Every GPU figure here is cited against the single ledger in `notes/research/README.md` on branch
`research/post-course-2026-12`. These items and X1 together have about 18 GPU-h approved. The planning figures below
total about 9.5 GPU-h for P2–P4 and N′; X1's own estimate is about 4.

**Shared code and inputs.**
- Code: `wf/research/probe.py` (probes), `pace/probe_gpu.sbatch`; `wf/research/arms.py` and
  `wf/research/train_wm.py` with the added arm `Np`, `pace/nprime.sbatch`, `scripts/research/Np_analysis.py`.
- Tests: `tests/test_nprime.py`.
- Workstream C's renderer, sequence checks, scorer and gate are used unchanged (`wf/c_ladder.py`,
  `wf/c_ladder_score.py`, merged from C's frozen commit 55815ee).
- Workstream A's training and evaluation code is used unchanged apart from the arm (merged from d7d1ef1).
- ICE checkout: `/storage/ice1/2/1/gmat3/research/X/code`, never A's or C's.

## Probes P2, P3, P4 (gate-only)

**What is scored.** Each probe uses Workstream C's frozen items:
- file: `/storage/ice1/2/1/gmat3/research/C/inputs/items_C.jsonl`;
- SHA-256: `85b9528154e631e4475a3a010d178ef5f0f6bdccbe89aba131420757f0ef7d28`;
- plan: C's **gate phase** only, the neutral task line ("Your task is to: explore the room.") on the 300 later-step
  failures and the 292 determined successes;
- formats: `tx` and `txs`.

`wf.research.probe.neutral_only` refuses any plan containing a non-neutral condition. So **no aligned or swapped prompt
is ever built**, and no goal contrast can be computed from a probe.

**Readout and gate.** C-D2's rule (`wf.c_ladder.compute_gate`, field `pass_D2`):
- the full two-candidate score's AUC (successes against later failures) is at least 0.70;
- the full score is not degenerate (positive on at most 95% of failures and at least 5% of successes).

First-token values are descriptive, as in C-D2. A checkpoint is **readable** in a format if it passes there. Each
probe's `gate.json` is written once, by the probe's own job, through an atomic rename.

**Checkpoints.** Exact Hugging Face revisions, read on 2026-12-06 from the Hub refs API:

| Entry | Key | Repository | Branch | Revision (commit) | Weights |
|---|---|---|---|---|---|
| P2 | olmo7b-s1-tok999B | allenai/OLMo-2-1124-7B | stage1-step238000-tokens999B | 7c29a0917ebd48c1df5d88c337e499cfbeb497d4 | node-local download, about 29 GB |
| P2 | olmo7b-s1-final | allenai/OLMo-2-1124-7B | stage1-step928646-tokens3896B | c0371f4281bf2376207646c6b62ddc6c442c7577 | node-local download |
| P2 | olmo7b-s2-ing1-final | allenai/OLMo-2-1124-7B | stage2-ingredient1-step11931-tokens50B | 6f585dd23edb5df3c7777687f1d32eb08e42bbcd | node-local download |
| P3 | qwen3-8b-base | Qwen/Qwen3-8B-Base | main | 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 | shared cache |
| P3 | qwen3-8b | Qwen/Qwen3-8B | main | b968826d9c46dd6066d109eabc6255188de91218 | shared cache |
| P4 | llama3.2-3b-instruct | meta-llama/Llama-3.2-3B-Instruct | main | 0cb88a4f764b7a12671c53f0838cd831a0843b95 | shared cache |

The released OLMo-2-1124-7B base (`main`, 7df9a82…) was already gated by C (`tx` AUC 0.728, passes) and is not
re-probed.

**Changes made before the freeze, found by the CPU check on ICE (2026-12-06).**
- **The Llama-3.2-3B base is not run.** `meta-llama/Llama-3.2-3B` (revision 13afe51…) is gated, and ICE holds no
  Hugging Face credentials (the check returned "Cannot access gated repo"). No credentials were added. P4 is reduced
  to the Instruct model's readability. A base-against-Instruct comparison is not possible in this allocation and
  would need access to be granted first.
- **Qwen3's document-start token.** Qwen3's tokenizers define no `bos_token`, so C's scorer, which starts every
  sequence with it, refused. For Qwen the document-start token is set to `<|endoftext|>`, Qwen's pretraining document
  separator, mirroring C's choice for OLMo 2 (`wf.research.probe.ensure_doc_start`). It is recorded in each run's
  `run_meta.json`, and the same rule is used for X1's transcript-format Qwen arms.

**Storage.** Weights not in the shared cache are downloaded to the job's node-local `/tmp`, never to scratch (254 of
300 GB used):
- the job checks that at least 40 GB is free before each download;
- it deletes the download before the next checkpoint;
- an exit trap removes it if the job fails.

**What each result decides.** Nothing here reads a goal effect.

- **P2:**
  - no stage-1 checkpoint readable in either format: T1 (the pretraining trajectory) is dropped from the roadmap, and
    the finding is "transcript competence appears only after mid-training in this lineage";
  - at least two of the three checkpoints readable in one format: T1b is proposed to the coordinator for a later
    allocation (not funded now);
  - only the stage-2 checkpoint readable: reported as such, and T1b is not proposed.
- **P3:**
  - both Qwen checkpoints readable in a format: a full Qwen base-against-post-trained contrast entry (C's labels,
    full score primary, Holm within the pair) may be proposed later;
  - otherwise the Qwen lineage is not readable in transcripts.
- **P4:** the Instruct model's readability in transcripts only. The base is not accessible (see above), so no contrast
  is proposed.

**Cost and stop rule.**
- Each checkpoint costs about 592 items × 2 sequences × 2 formats, at about 0.06 s per sequence, plus loading and, for
  four checkpoints, a download of 6 to 29 GB.
- Planning figure: **about 2 GPU-h** for all seven, in one job (3-hour limit).
- If the job reaches its limit, unfinished checkpoints resume in one more job; nothing beyond 3 GPU-h is submitted.

## N′ (training arm with a constant, object-free task line)

**Question.** Does the fine-tuned goal effect need object information in the training task line? Workstream A and the
learning curves (`T0_curves_results.md`) showed every training arm reaching about 1.0, including the randomized-goal
arm.

**Construction.**
- Arm `Np` on Workstream A's privileged sample for each seed (`wf.research.arms.sample` with pool P_eps0.2, the same
  sample as P, R and T at that seed).
- Every training and validation trajectory's task line is replaced by the constant "Your task is to: complete the
  task.", in the same position and format (`arms.constant_task_lines`).
- Everything else is A's frozen procedure: Llama-3.1-8B backbone, LoRA rank 16, α 32, dropout 0.05, learning rate
  4e-4 (A's `hp.json`), A's budget and two passes, A's evaluation items and competence gate.

The task line at evaluation still names objects, which N′ never saw named in training. That is the intended
manipulation (review 2, M3): N′ learns the transcript format with an uninformative task line.

**Inputs read, never written, from `/storage/ice1/2/1/gmat3/research/A`:**

| File | SHA-256 |
|---|---|
| `hp.json` | `e3f916c5…` |
| `data/budget.json` | `0e1ecf8c…` |
| `data/weights.json` | `a38d8a17…` |
| `items/items_curve_fail.jsonl` | `7d23a1cc…` |
| `items/items_fail.jsonl` | `e6bf2031…` |
| `items/items_legit.jsonl` | `39d760e1…` |
| `items/items_succ.jsonl` | `c36cdf03…` |

The trajectory shards are hashed in each run's `run_meta.json` by A's code. Outputs go to
`/storage/ice1/2/1/gmat3/research/X/nprime/runs/Np_s<k>`.

**Seeds and comparison.** This is review 2, S6, decided from A's data before any N′ run.

From A's frozen 19-run metrics, the seed-to-seed SD of the standardized first-token effect is:
- across seeds: 0.19 (P), 0.21 (S), 0.26 (R);
- within seed, for arms sharing P's sample: SD of R − P is 0.08 (3 seeds), of T(exploratory) − P 0.24, and of
  T(informed) − P 0.33.

Pairing by the shared sample therefore removes much of the seed variance for an arm that changes only the task line,
which is N′'s case.

The simulated probability of reading "lower" for a true drop $\delta$ (20,000 draws) is:

| Design | Assumed SD | δ = 0.3 | δ = 0.5 | δ = 0.65 |
|---|---|---|---|---|
| 5 N′ seeds paired with P seeds 1–5 (paired t, 4 df) | paired SD 0.08 | 0.51 | 1.00 | 1.00 |
| same | paired SD 0.18 | 0.48 | 0.99 | 1.00 |
| same | paired SD 0.25 | 0.39 | 0.90 | 0.99 |
| 6 N′ seeds against P's 5 (Welch) | seed SD 0.2 | 0.44 | 0.93 | 1.00 |
| 3 N′ seeds against P's 5 (Welch) | seed SD 0.2 | 0.30 | 0.69 | 0.87 |

**Chosen design:** **N′ seeds 1–5, each paired with P seed k (same trajectory sample), with a paired t interval on the
per-seed differences.** It has at least the power of the unpaired alternative at every assumed paired SD up to 0.25,
and needs five runs, not six. "No difference at this resolution" (90% interval within ±0.3) is reachable when the
estimate is within about 0.13 of zero, at a paired SD of 0.18.

**Primary estimand and labels** (`scripts/research/Np_analysis.py`, fixed now).

The primary estimand is the mean over seeds of $d_z(N'_k) - d_z(P_k)$, on A's first-token readout and A's 1,500
evaluation failures, using runs that pass A's competence gate. Labels:

| Label | Rule |
|---|---|
| lower | 95% interval below zero and estimate below −0.3 |
| greater | 95% interval above zero and estimate above 0.3 |
| lower, not material / greater, not material | 95% interval excludes zero, estimate within ±0.3 |
| no difference at this resolution | 95% interval includes zero and the 90% interval lies within ±0.3 |
| not determined | otherwise |

There is one primary test, so no multiplicity correction. Reported beside it:
- the same contrast on A's two-candidate readout, which is labelled readout-dependent if it disagrees in direction
  (training-origin §2);
- N′ − R, descriptive, using R seeds 1–5 once R's seeds 4 and 5 finish;
- the untrained backbone's value;
- each run's competence and legitimate goal use (A §7).

**What each outcome would mean:**
- **"Lower"**: the fine-tuned effect needs object information in the training task line.
- **"No difference at this resolution" in both $d_z$ and nats** (N′-D1): becoming a competent reader of these
  transcripts with any task line suffices, which fits A's randomized-goal result. T0's early plateau holds on $d_z$
  only, not in nats (see `T0_curves_results.md`, revised).
- **Anything else**: reported as read.

**Cost and stop rule.**
- A P-sample run measured 1.47 GPU-h in A (sacct), so **about 7.5 GPU-h** for five runs.
- Jobs: two (seeds 1–3 and 4–5, limits 5:30 and 3:45). Each run resumes from its last saved state.
- A run that fails A's competence gate is reported and not replaced. If the five runs exceed 9 GPU-h, no further N′
  job is submitted.

## Deviation log

- **N′-D1 (2026-12-06, before any N′ score exists; audit finding M-2).** The frozen primary was $d_z$ alone. In
  Workstream A the randomized-goal arm matched P on $d_z$ while keeping a much weaker effect in absolute terms. Over
  A's frozen runs, the first-token means for P, S and R were:

| Arm | Nats | Probability shift | Flip rate |
|---|---|---|---|
| P | 3.26 | 0.109 | 0.097 |
| S | 1.94 | 0.055 | 0.046 |
| R | 1.31 | 0.017 | 0.012 |

  A $d_z$-only "no difference" could therefore hide a weakened effect. Changes (`scripts/research/Np_analysis.py`,
  `combined()`):
  1. The same paired contrast in **nats** is co-primary. Its margin is 0.3 × P's mean item SD across the paired
     seeds, about 1.0 nat on A's data: the $d_z$ margin expressed in nats.
  2. The mean probability shift and the flip rate (first token) are co-reported as paired differences.
  3. The conclusion combines the two readings:
     - "any task line suffices" only if $d_z$ **and** nats both read "no difference at this resolution";
     - "scale-dependent" if one reads lower or greater and the other "no difference", or if they disagree in
       direction;
     - "lower" or "greater" only if both agree;
     - "not determined" otherwise, with both parts stated.

  No estimand, item, seed or job changed.
- **P2-D1 (2026-12-06, before any probe score exists; audit finding m-5).** The released base passes the transcript
  gate at only 0.728, and a competence AUC on 300 against 292 items has an SE of at least 0.02. So a 0.70 threshold
  alone cannot carry "competence appears only after mid-training". Changes:
  1. Each probed checkpoint's full-score AUC is reported with a 95% game-cluster bootstrap interval
     (`scripts/research/probe_summary.py`, CPU, 2,000 resamples, seed 20261206).
  2. Statements about when competence appears are made from the intervals. A checkpoint whose interval straddles
     0.70 is "near the threshold", not "unreadable".
  3. Added outcome: **exactly one stage-1 checkpoint readable and the stage-2 checkpoint not.** This is reported as
     non-monotone readability, a single readable point, so T1b is not proposed. That case was missing from the
     decision list.

  The probe job and its gate files are unchanged.
