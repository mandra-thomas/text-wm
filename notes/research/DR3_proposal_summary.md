# DR3 proposal summary: pretrained-model coupling dose and reversal (for the owner's approval)

**Branch** `research/DR3`. **Design** `notes/research/DR3_design.md`, with two independent reviews saved verbatim and
answered (section 14). **Freeze tag** `research-DR3-design-frozen-2026-12-12`. **Nothing has been submitted** except a
0.075 GPU-h timing smoke: a goal-free run with no treatment contrast.

**What it asks.** DR3 asks DR's question of a pretrained language model. DR's question is whether the learned goal
distortion follows the coupling between a player's intention and the outcome, and whether it reverses when the coupling
reverses. DR answered it only on a scratch Transformer: slope 0.86, full reversal. OLMo 1B failed competence in both DR
and DR2. DR3 keeps DR's five coupling arms (odds ratio 1/8 to 8, identical visible behaviour) and DR's exact
references, unchanged. It adds the uncoupled LR9 arm as the legitimate-information control. The backbone is
Qwen3-1.7B-Base, chosen because 60 of 60 FAM runs on it were competent, including arms as poor in sighted takes as
DR's.

OLMo 2 7B was considered and not chosen. It costs about 1.8 times as much per run, it needs an H200, it would afford
about 8 seeds instead of about 16, and it is the family that failed. The cost of choosing Qwen: Qwen carries less
settled spread than OLMo (FAM measured 0.44 of OLMo's).

**Calibration (cap 3.0 GPU-h; limit 2:40).** It runs on fresh seeds 1300 to 1307 and a fresh probe file. It trains
only the uncoupled arm r0 and scores only the neutral task line, so no aligned or other score exists to peek at. There
are three recipes, chosen in a strict order:

1. **D3:** trained directly from the base model at FAM's rate, 3e-4.
2. **D1:** the same at a lower rate, 1e-4.
3. **S1:** a goal-free shared start, then r0 continued from it at 1e-4. S1 runs only if neither direct recipe passes.

A recipe passes if at least 7 of 8 seeds are competent under DR2's four criteria. Direct training is preferred
because DR's estimand stays exact and there is no continuation that could erase competence, which was DR2's second
failure. Replay is not run: it would change every arm's data and references, and it is justified only after a
retention failure. If no recipe passes, the study stops and reports the platform limitation; nothing else is tried.

**Main experiment (9 GPU-h if approved; limit 8:50).** Up to 24 pre-listed seeds (1400 onward) are run in order, each
through all six arms. A seed starts only if all six runs fit in the remaining time; about 16 seeds are expected. Every
assigned run is analysed, and none is dropped for competence. In the two-stage branch, competent starts are selected
before any arm is trained, and each selected start is branched into every arm.

There are five confirmatory tests, Holm-corrected:

- **T1:** the dose slope.
- **T2:** the rm1 reversal.
- **T3:** the uncoupled arm's excess.
- **T4:** the settled-retry slope.
- **T5:** rm1 minus r0 on settled retries. It is paired with r0 so that Qwen's pretrained +0.4-nat tendency cannot mask
  a reversal.

Legitimate use (T6) is confirmatory too, but is read by DR2's classes outside Holm. Competence and registration are
reported per arm. A coupled arm counts as having lost competence only if an exact paired test against r0 says so.
Effects are reported on four scales: log-odds, probability, calibration (squared error and Kullback–Leibler
divergence against the interventional probability) and decisions. Seven predictions are scored mechanically.

**Power (planned on FAM's Qwen seed variances; "smallest meaningful" means twice the equivalence margin).** At 16
seeds and the expected effect, T1, T2 and T3 reach their intended reading with probability 1.00 under either variance
model. At the smallest meaningful effect, T2 drops to 0.78 under OLMo-like variances. T6 reads "kept" with probability
1.00 at FAM-like variances and 0.88 at OLMo-like ones. The family-wise false-difference rate is 0.04. The settled tests
are the weak part:

| Settled test | FAM-like variances | OLMo-like variances |
|---|---|---|
| T4 reads "difference" | 0.98 | 0.33 |
| T5 reads "reversed" | 0.72 | 0.14 |

So "not determined" is a likely settled outcome. A three-level design would raise T5 to about 0.84 but loses the shape
of the dose response, so five levels are kept.

**Measured cost.** The timing smoke (job 7708914, H200) measured 0.2855 s per step and 36 GB of peak memory. From
that, a calibration run takes about 4.4 minutes and a main run about 4.9 minutes.

| Job | Expected | Reserved |
|---|---|---|
| Calibration | about 1.4 h; about 2.5 h if S1 is needed | 2.67 GPU-h (with the smoke, 2.74 of the 3.0 cap) |
| Main | about 7.9 h for 16 seeds | 8.83 GPU-h (of 9.0) |
| Analysis | CPU | none |

GPU jobs run on H100 or H200 only.

**Gates.**

- **Smoke gate:** must pass before anything else runs.
- **Calibration verdict:** a failure stops the study with the platform-limitation report.
- **Platform gate:** after two main seeds, at least 3 of the 4 uncoupled-arm runs must be competent; otherwise
  training stops.
- **Reading condition:** at least half of r0's runs must be competent.
- **Analysis refusal:** the analysis computes nothing until training ends. An infrastructure stop does not count as an
  end, so a resubmission stays possible.
- **Retries:** no gate failure is ever retried. Each job may be resubmitted once, for infrastructure failures only.

**Storage and preservation.**

- **Scratch needed before main training:** about 7 GB (96 adapters of 67 MB, plus scores), or about 8.2 GB under the
  two-stage branch. Calibration needs under 0.1 GB.
- **What is kept:** every main adapter (bfloat16) and `runs/ADAPTERS.sha256`. Each run also records its config (seed,
  arm, learning rate, probe and start hashes), the hash of its training data, the commit, a clean-tree flag, package
  versions, the GPU, and the backbone revision with its SHA-256.

**Timeline.** The chain can be submitted as soon as approval arrives (by Dec 13 for queue slack). It ends in about 12
hours of GPU time after it starts. Slurm deadlines are set so that the calibration cannot start after Dec 15 20:00 and
the main job cannot run past Dec 16 10:00. The hard submission limit is Dec 15 12:00. Outputs are ready for copy-off on
Dec 16.

**Asked of the owner.** Approve (a) the calibration (2.67 GPU-h) and (b) the conditional main run (8.83 GPU-h,
released automatically only if calibration passes). Also confirm about 8.5 GB of scratch.
