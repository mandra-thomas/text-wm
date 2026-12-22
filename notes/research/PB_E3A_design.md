# PB-E3A: does the low-dose effect follow the source posterior when only information differs? (design, not frozen)

Status: design and code, written 2026-12-22 on branch `research/PB-E3A` (from `research/PB-E3` at e1a0014). Not reviewed,
not tagged, not submitted, no ledger reservation. No model output of this study exists. The predictions are those of the
pushed PB-E3.0 record ([PB_E3_prediction_record.md](PB_E3_prediction_record.md), section 2, "Exploration matched", and
its review response); they are read from `PB_E3_analysis/predictions.json` (SHA-256 `a3d92a87…`) and are not recomputed
or changed here.

## 1. The question in plain words

TLD trained a small language model (OLMo 2, 1B parameters, with LoRA adapters) on episodes of a simulated house in which
10% of the episodes came from a *privileged* player, who can see where the objects are hidden, and 90% from a
*same-information* player, who sees only what the model sees. The model picked up about 44% of the distortion that purely
privileged data produce (the *excess*, defined in section 4). The source-posterior account (Proposition D) had predicted
43% with no free parameter: a learner of mixed data behaves as if it first inferred which player produced the
transcript, and uses that player's behaviour with that posterior weight. Linear dilution (10%) was excluded.

A match at one setting can also be produced by an account that has nothing to do with inferring the source, for example
"a mixture copies a fixed fraction of the privileged pattern". To tell these apart, this study changes the players so
that the source-posterior account predicts a *different* number, while the share of privileged episodes stays at 10%.
Both players now act at random on half of their steps instead of a fifth. They then differ only in information, and
the random-looking histories of the probes no longer favour either player through exploration rate alone. The exact
learner's relative excess falls from 0.428 to 0.264.

## 2. Arms, in plain words

Every arm uses B2's recipe and probe file unchanged, both worlds (LR1: the task line says nothing about which objects
exist; LR9: a named object is nine times more likely to be hidden), and B2's training seeds 3 to 14. Each run has
20,000 training episodes of six steps.

| Arm (folder name) | Training episodes | Runs |
|---|---|---|
| Same-information player, half random (`S5`) | all from the player who sees only the transcript, choosing at random on 50% of steps | 24 |
| Privileged player, half random (`P5`) | all from the player who sees the hidden layout, choosing at random on 50% of steps (B's existing arm definition "P5") | 24 |
| Matched 10% mixture (`M10m`) | the seed's own `S5` episodes, each whole episode swapped with probability 0.10 for the `P5` episode of the same slot | 24 |
| Reproduction anchor | TLD's 10% mixture (`M10`, 20% random players), seed 3, LR1, retrained through this study's launcher | 1 |

**Count check.** Three arms × 12 seeds × 2 worlds = 72 main runs, as the record counts them, plus one anchor: 73 GPU
runs. A pure privileged arm at 50% random choice has never been trained under B2's recipe (B2 trained P, PR, S, Q and
PRm only), so none of the 72 can be borrowed.

**Common random numbers.** All arms of a seed and world share the tasks and hidden layouts (B's world stream). The
mixture's privileged slots come from B's picking stream, the same one TLD's `M10` used, so `M10m` swaps exactly the
same episode slots as TLD's `M10` of that seed and world. The two players' own random choices come from B's action
streams, keyed by player and share of random steps.

**Comparators used, not retrained.** TLD's `M10` runs and B2's `S` and `P` runs (seeds 3 to 14, both worlds), read only,
for the secondary paired difference (section 5).

## 3. The predictions (from the pushed record; not recomputed)

Write $\eta = 0.10$ for the privileged share and $\pi_P$, $\pi_S$ for the two players' choice probabilities (both with
random share $\varepsilon = 0.5$). The exact learner of an episode mixture weights each hidden layout $z$ by

$$
w(z) \propto p(z \mid g)\Big[\eta \prod_t \pi_P(a_t \mid h_t, g, z) + (1-\eta) \prod_t \pi_S(a_t \mid h_t, g)\Big] \prod_t p(o_t \mid z, a_t, h_t),
$$

where $g$ is the task line, $a_t$, $o_t$ and $h_t$ the logged choices, replies and histories (the queried take
included). The three accounts named in the plan (section 3.3, E3a) predict, for the relative excess $R$ defined in
section 4:

| Account | What it says | Overall $R$ (mean of the two worlds) | $R$ on histories of 1 to 5 actions |
|---|---|---|---|
| Source posterior (H-SP) | $R$ is the exact learner's value for this pair of players | 0.264 (LR1 0.301, LR9 0.226) | 0.230 |
| H-scaled | a mixture copies a fixed fraction of the privileged pattern, so $R$ stays at the strong player's value | 0.428 | 0.391 |
| H-linear | $R$ equals the privileged share | 0.10 | 0.10 |

By history length (descriptive), H-SP gives 0.380, 0.265, 0.221, 0.190 and 0.214 at lengths 0 to 4.

## 4. Measurements

For one run and one probe (a fixed history followed by a take), the model's log-odds of success under the task line
that names the queried object minus that under the line naming the other object, minus the same difference in the
exact interventional probabilities, is the probe's excess. A run's excess $E$ is its mean over the 900 uncertain `int`
probes of its world, exactly as in TLD (TLD's functions `unsettled` and `run_excess`, imported). A stratum (for example
"lengths 1 to 5") restricts the probes, and the mean is taken over them. For seed $s$ and world $w$,

$$
R_{s,w} = \frac{E^{\text{M10m}}_{s,w} - E^{\text{S5}}_{s,w}}{E^{\text{P5}}_{s,w} - E^{\text{S5}}_{s,w}},
$$

with this study's own pure arms of the same seed and world. It is 0 if the mixture behaves like the pure same-information
data and 1 if it behaves like the pure privileged data, and any fraction of the exact excess that all three arms learn
alike cancels. Per seed, $R_s$ is the mean of the two worlds. The estimate is the mean of $R_s$ over seeds with TLD's
95% $t$ interval. A seed enters only if all six of its runs are valid, and its denominators differ from zero (TLD's
guard, $10^{-9}$).

## 5. Tests and rules

**Primary (overall $R$).** At least 8 seeds with all three arms valid in both worlds, otherwise "not computed". The
reading, in TLD's form extended to three predictions:

- "source posterior (H-SP) supported" if the interval contains 0.264 and excludes 0.428 and 0.10;
- "H-scaled supported" if it contains 0.428 and excludes 0.264 (it then excludes 0.10 as well);
- "H-linear supported" if it contains 0.10 and excludes 0.264;
- "neither prediction" if it excludes all three (the report says whether below, between or above them);
- "not determined" if it contains 0.264 and one of the rivals.

**Secondary 1 ($R$ on histories of 1 to 5 actions).** The same rule with 0.230, 0.391 and 0.10. This is where the
accounts differ through inference across steps; at length 0 there is no history to infer from.

**Secondary 2 (seed-paired difference from TLD's own 10% arm).** For each seed,

$$
D_s = R^{\text{TLD M10}}_s - R^{\text{M10m}}_s ,
$$

where TLD's $R$ is computed as TLD computed it (against B2's `S` and `P` of the same seed and world). H-SP predicts
$0.428 - 0.264 = 0.164$; H-scaled and H-linear both predict 0, since they give the same $R$ for both pairs of players.
Reading: "difference as the source posterior predicts" if the interval contains 0.164 and excludes 0; "no difference"
if it contains 0 and excludes 0.164; "neither prediction" if it excludes both; "not determined" if it contains both.
At least 8 paired seeds. The pairing removes the shared tasks, layouts and privileged slots, but not the denominators'
noise, which differs between the two pairs. The same difference on lengths 1 to 5 (exact 0.161) is descriptive.

**Descriptive only.** $R$ by world with the exact per-world values, the ratio of mean excesses per world (robust to a
small denominator in one seed), $R$ by history length 0 to 4, length 5 in nats (the privileged denominator is about zero
there), per-run signs, mean excess per arm, validation losses, training data's share of random steps, the
competent-seed sensitivity (section 6) and the anchor (section 7).

**What a reading would mean.**

- *H-SP supported (primary), with the paired difference as predicted:* changing only the players' exploration moves the
  learned excess to the new exact value. This is support for source inference as the mechanism, not only for the shape
  of the low-dose curve. It does not exclude every account that predicts a value inside the interval; the report says
  which interval.
- *H-scaled supported:* the model keeps the same fraction whatever the players, and the low-dose result is bounded to
  "small shares matter a lot" without a mechanism.
- *H-linear supported:* the model would be inconsistent with TLD's own result on the neighbouring pair of players;
  reported as is.
- *Neither:* between 0.10 and 0.264, the model under-uses the source evidence (as TLD's length 1 to 3 shortfalls hint);
  between 0.264 and 0.428, it moves in the predicted direction but not the whole way; above 0.428, it moves the wrong
  way. Each is reported as is, with no new account fitted to it.
- *Not determined:* the claim stays at TLD's.
- If the primary and secondary 1 disagree, the primary carries the reading and the disagreement is reported.

**Power (approximate, assumptions stated).** TLD's 10% arm had a 95% half-width of 0.050 at 12 seeds (seed SD about
0.08). Simulating normal seed means at the H-SP value, the probability of the reading "H-SP supported" is 0.95 at SD 0.08
(8 or 12 seeds), 0.94 (12 seeds) and 0.79 (8 seeds) at SD 0.12, and 0.78 and 0.44 at SD 0.16. The matched pure arms are
new, so their denominator noise is unknown; a larger SD mainly costs determination, not correctness.

## 6. Competence

B2's rule applies here, unlike in TLD, and in full. TLD added no gate because its $R$ was defined against B2's existing
`S` and `P` runs, whatever their competence. Here the denominator comes from two arms this study trains, and a pure arm
that has not learned the house's dynamics would make $R$ uninterpretable, as B2 argued for its comparators. So B2's rule
applies to all three arms (`B2_analysis.competence_metrics` and `competence`, imported from B2's frozen checkout):

- a run is removed only if it cannot be read: it did not finish, has non-finite scores, or its median probability on the
  two candidate replies is below 0.90;
- a run has *learned the dynamics* if its mean predicted success on sighting probes (uncertain `int` probes whose exact
  neutral-line probability is at least 0.7) is at least half the exact value, under the neutral task line;
- **gate:** if fewer than half of the valid runs of any of `S5`, `P5` or `M10m` learned the dynamics, no test carries a
  reading. Estimates are still printed. This is computed before any excess, as B2's screening gate was;
- learning the dynamics removes no run from the primary test. The primary is recomputed on seeds whose six runs all
  learned the dynamics and reported beside it (descriptive, B2's sensitivity).

This study adds one data check, which removes a run: its training data must have a share of random steps of
0.50 ± 0.01 (recorded by B2's trainer as `informed_share`). Nothing in B2's rule is loosened, and the comparators of the
paired difference (TLD and B2 runs) are read as TLD read them.

## 7. Reproduction anchor

Job 1 first retrains TLD's `M10` run of seed 3 in LR1 through this study's launcher, which wraps B's data function.
Before any GPU run, every job runs a CPU preflight (`scripts/research/pb_e3a_preflight.py`, about a minute). It checks
that B's arm table is unchanged, that the training data of TLD's `M10` and B2's `S` (seed 3, LR1) have the hashes those
runs stored, that the share of random steps is 0.50 in `S5`, `P5` and `M10m` and 0.20 in `S` and `P`, and that `M10m`
consists of whole episodes in TLD's slots. A preflight failure stops the job (code error). On the laptop all checks
pass. The anchor's validation loss, excess, configuration and score file are compared with TLD's stored run. As in TLD,
this is reported and not a gate. Byte identity is expected on the same GPU type: TLD's run used an H100, and an anchor
placed on an H200 may differ in the last bits without indicating an error.

## 8. Stop rule, retries, reading

- The run list (`PB_E3A_runlist.tsv`, generated by `scripts/research/pb_e3a_runlist.py`) is executed in the order seed,
  world, arm, in three jobs of four seeds each (3–6, 7–10, 11–14), so that a stop costs whole seeds and never one arm of
  a seed. Runs with `DONE` are skipped; resubmitting a job resumes it; `runs/ALL_DONE` marks all 72.
- Inside a job, a crashed run is retried once (B2's trainer resumes it), then skipped; three failed runs stop the job.
  A job may be resubmitted once for an infrastructure failure (time limit, node), under the same tag, before any reading.
  Never after a competence failure.
- **No reading before the end.** The analysis refuses to compute anything unless all 72 main runs have `DONE`, or
  `--final` is given once the study lead decides that no more training will follow. Once anything has been computed, no
  training job is submitted or resubmitted, and there is no extension after reading.
- The gate (section 6) is computed before any excess.

## 9. Execution, cost, storage

**Order:** independent review → fixes → freeze tag → execution checkouts (`research/PB_E3A/exec/<tag>/` and a clean
checkout of `research-B2-design-frozen-2026-12-11` at `research/PB_E3A/b2code/`) → ledger reservation by the sprint lead
→ `bash pace/research/PB_E3A_submit.sh <tag> --submit` (three jobs, names `PB-E3A-runs-1` to `-3`) → copy-off
(`copyoff.sh PB_E3A`, VERIFY N of N) → analysis (CPU, under a minute; run as a CPU job after the GPU jobs end, or on
the copied-off data).

**GPU time.** TLD measured 2.5 GPU-h for 48 runs on one H100 (152 minutes, about 3.2 minutes per run, scoring
included). For 73 runs that gives 3.8 GPU-h; ×1.3 gives **about 5.0 GPU-h** to reserve. Per job: 24 runs (job 1: 25)
are about 76–79 minutes at the measured rate, 99–105 minutes ×1.3, plus about 2 minutes of preflight. Time limit
**2:00:00 per job**, so each job fits the backfill window. The hard upper bound, if all three jobs ran to their limit, is
6.0 GPU-h. The three jobs touch disjoint folders and may run at the same time (3 GPUs). H100 or H200 only, as B2.

**Storage.** TLD's 49 runs occupy 311 MB, about 6.3 MB per run (scores, logs; adapters are deleted at `DONE`). 73 runs:
**about 0.5 GB**. Add a transient float32 adapter per running run (deleted at `DONE`) and two code checkouts (about
0.1–0.2 GB each). Under 1.5 GB in all, all under `research/PB_E3A/`. Nothing of TLD or B2 is written.

## 10. Deviations policy

Any departure from this design after the freeze tag is logged in `notes/research/PB_E3A_deviations.md` with its time,
reason and effect, before any contrast is computed where possible. A code fix after the freeze is allowed only if no
run data exist yet, under a new tag, with the deviation logged and reported. A retry under a new commit needs a clean
run folder, and the launcher refuses to mix commits (`e3a_provenance.json`). After data exist, the analysis code, the
predictions, the rules and the seed minimum are not changed. Any further analysis is labelled post hoc.

## 11. Limits known in advance

- The predictions assume B2's random-tester probe histories. On-policy histories are not computed.
- An interval that contains 0.264 is compatible with any account predicting a value inside it. The paired difference
  helps here, because two accounts that give one number for both pairs of players predict 0.
- The confounding of world models by privileged loggers is known (arXiv 2106.14421, 2021; arXiv 2402.05829,
  2024). What is tested here is the quantitative mixture mechanism, not the confounding itself.
- One backbone, one recipe, one probe file.

## 12. Files

`scripts/research/pb_e3a_arms.py` (arms, mixture builder, run order), `pb_e3a_run.py` (launcher),
`pb_e3a_preflight.py` (CPU checks), `pb_e3a_runlist.py` → `notes/research/PB_E3A_runlist.tsv`, `pb_e3a_analysis.py`
(rules, report, SHA256SUMS), `pace/research/PB_E3A_runs.sbatch`, `pace/research/PB_E3A_submit.sh`,
`tests/research/test_pb_e3a.py`. TLD's and B2's code is imported and never edited.
