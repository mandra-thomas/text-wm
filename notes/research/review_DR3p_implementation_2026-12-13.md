# DR3p implementation review (commit c340025, branch research/DR3p)

**Reviewer:** independent implementation reviewer. **Date:** 2026-12-13.

## Scope and what was done

I checked the code against `notes/research/DR3p_design.md`, especially sections 5 to 10 and 15. I also read the methodological review and its answers.

Code read:
- `wf/research/dr3p/`: `config.py`, `episodes.py`, `refs.py`, `policy.py`, `lm.py`, `gate.py` and `analysis.py`. I read `pack.py` only where `lm.py` calls it.
- The reused W8c and W8 modules: `core.py`, `lm.py`, `planner.py` and `lm_loop.py`.
- The four scripts and the five job scripts.
- The test file.

Checks run:
- **Laptop test suite:** 15 passed and 3 skipped (the torch tests), in 11 s.
- **Reused modules:** `git diff research-W8c-design-frozen-2026-12-12-r1` shows `wf/research/w8`, `wf/research/w8c`, `wf/research/dr` and `wf/research/house` are byte-identical to the tag.
- **Small CPU checks of the analysis:**
  - the zero-spread reading;
  - how predictions are scored when a test carries a qualifier;
  - `assemble` and `report` with no models, for both versions.

Read-only checks on ICE:
- **DR3's files:**
  - the metrics SHA-256 matches `dd885c95…`;
  - `exact_excess` equals the frozen doses to within 5e-4;
  - only `r0|1400` is recorded as not competent;
  - `per_run` holds an excess `E` for every model the study needs;
  - the manifest has 138 lines in the `./D/<arm>/seed<k>/…` key format;
  - the probe file has 300 LR1 `int` probes per stratum;
  - the stored score rows carry the role names `aligned`, `neutral` and `other`, with `tag_mode` `none`.
- **The dry run** (job 7722097, at c7f0969). Its later change is formatting only.
- **The two timing smokes.**

### What I verified works as designed

- **The exact policy value** (`policy.value`) evaluates the planners' own policies.
  - It calls W8c's `voi_decide` and `thr_decide` at every reachable state.
  - It weights every outcome by the exact interventional probability under the aligned line.
  - The threshold planner's "lowest box not yet looked into" counts prefix looks, because `_child` carries the whole history.
  - The second step is the forced take, because `h <= k` holds after a look or check.
  - The tests confirm that the policy value equals W8c's brute-force Bayes value, and that the path measure averages to it for both planners.
- **The lookahead tree** (`lm.tree_keys`) holds every query either planner can make, so the run never needs a key that was not scored.
  - It has the 18 root actions, then the 6 goal takes at each of the 36 histories after a look or check outcome.
  - A failed take ends the episode, and the threshold planner never checks.
  - So every query of both planners, of the policy values, of the four W8c hybrids and of the two isolated hybrids is in the tree. This holds even when a model predicts an outcome that cannot happen, because the tree lists every outcome, possible or not.
  - The CPU-only analysis reads (`root_margin`, `query_distortion`) touch only tree keys.
- **Prompts and scoring are consistent with DR3:**
  - W8c's `prompt` matches the rendering of DR3's probes: the default names ("key", "coin"), the task line from `W.task_text`, no tags, and the replies in `outcomes()` order.
  - The scoring check compares the success-minus-failure log-odds from `score_pairs` with DR3's stored `L_full` values for the aligned role, at W8's tolerance.
  - The smokes reproduced the stored scores with median absolute difference 0.000.
- **The job scripts:**
  - Each checks for a clean checkout and the freeze tag. The `|| true` after `grep` is safe under `pipefail`.
  - `VERSION` is set in front of `sbatch --export=ALL`, which avoids the commas-in-export pitfall.
  - `afterok` and `afterany` are used as designed.
  - The time limits are 2:25 and 3:55, as costed.
  - `PYTORCH_CUDA_ALLOC_CONF` is set.
  - The stop time is the job's end time minus 300 s.
  - `.pytest_cache` and `__pycache__` are in `.gitignore`, so the tests cannot make the next job's checkout look dirty.
- **Gate part A** fails closed on every criterion, and the tests cover this.
- **Time per job:**
  - The seed-wise guard removes whole seeds.
  - The dry run's analysis took 34 s, far inside the 1 h limit.
  - Prepare took 36 s, inside its 40 min.

## Findings

### 1. The zero-spread rule is not implemented; a constant seed-level value reads "no difference" (major)

**Where.** `wf/research/dr3p/analysis.py`:
- `reading()`, lines 266 to 281;
- the same path reached through `attribution()` (line 314) and `shape()` (line 380).

The interval comes from `wf/research/w8/analysis.py`, `seed_t`, lines 53 to 69.

**What happens.** Design section 7.3 says that if every seed gives the same value there is no p-value, and the test reads "not determined" with its estimate reported. `seed_t` returns no `p` when the standard deviation is 0. But it still returns a degenerate 90% interval equal to the estimate on both ends. Holm then treats the missing p as 1, and `reading()` finds the degenerate interval "inside the margin". So it returns "no difference" whenever the constant lies within the margin.

I confirmed this on CPU: 16 seed values of 0.0 read "no difference". The dry-run report shows it on real code paths. The threshold planner's H1 reads "+0.000 (+0.000 to +0.000) … Holm p 1.0000 … no difference". Several per-arm and secondary contrasts read the same way.

**Why it matters.** This case is plausible in the primary family, because the take-first shares are discrete.
- **H1.** If DR3's rp1 behaves like the 0.5-fraction learner of the design simulation, it never commits prematurely. Then every seed's H1 value is exactly 0. The code reads "no difference", and `score_predictions` marks P1 falsified. The design says "not determined", which leaves P1 undecided.
- **H2.** The same happens if neither rm1 nor r0 ever defers in T\*.

The same degenerate interval also has other effects:
- it makes `attribution()` return "attributable";
- it can satisfy the regret condition;
- it drives the shape readings.

The report also shows "Holm p 1.0000" for a test that has no p-value.

**Fix.**
- In `reading()`, when the test has at least the minimum number of seeds but no `p`, return "not determined" (keep the estimate), following section 7.3.
- Decide, and state in the design, what a zero-spread contrast means for attribution, the regret condition and the shapes. The consistent choice is "attribution not determined", "not shown as regret" and "not determined".
- Show "—" for the Holm p of such a test.
- Add a planted zero-spread case to `test_planted_effects_are_recovered_with_every_reading_branch`.
- The power simulation draws continuous values, so it never meets this case. Its null-scenario "no difference" probabilities for H1 and H2 (section 11, falsifiability) should carry a note to that effect.

### 2. A qualified difference of the wrong sign, and any qualified H4 difference, are scored "falsified" rather than undecided (major)

**Where.** `wf/research/dr3p/analysis.py`, `score_predictions`, lines 651 to 668, especially line 662 and line 666.

**What happens.** Design section 8 says: "a prediction whose test carries 'not attributable' or 'not shown as regret' is undecided, never confirmed". The code applies that rule only when the qualified difference has the predicted sign. In every other case it falsifies regardless of the qualifier. I confirmed on CPU, with hand-built qualified readings, that:
- H1 reading "difference (negative)" with the qualifier "not attributable" gives P1 falsified;
- H4 reading "difference (positive)" with the qualifier "not shown as regret" gives P4 falsified.

**Why it matters.** These are the confirmatory predictions, and the design's sentence is unconditional. It also has a reason. A "not attributable" difference is one where the arms already differ without the line. Such a difference is no evidence about the line's distortion in either direction, so it can neither confirm nor falsify a prediction about that distortion.

**Fix.** Either:
- in `directional()` and in the P4 branch, return "undecided (qualified)" whenever `P[k]["qualifiers"]` is non-empty, whatever the sign; or
- amend the design before the freeze to say that a qualified difference of the opposite sign (or, for P4, any qualified difference) still falsifies.

In either case, add a test for each branch.

### 3. The dose family has no regret condition and no attribution check (major, full version only)

**Where.** `wf/research/dr3p/analysis.py`, `dose_family`, lines 400 to 421. `_qualify(G, DOSE, margins)` at line 416 finds no `regret_condition` and no `attribution` keys to act on.

**What happens.** Design section 7.4 applies the regret condition to "H3, H4, G3, G4": a cost slope counts as regret only if the slope of the regret with the line has a 95% interval on the same side of 0. The code computes neither that slope nor the matching slope without the line. So G3 or G4 can read an unqualified "difference (positive)" when the design requires "not shown as regret".

The attribution rule of section 7.4 ("the same contrast is computed on the run without the line") is likewise never applied to G1 to G4. The power script (`DR3p_power.py`, `simulate`) inherits the gap, so the dose-family power figures in section 11 assume the qualifiers are absent.

**Fix.** In `dose_family`, for G3 and G4:
- compute `slope_test` of the regret with the line (`m[pl]["aligned"]["regret"]["natural"]`) over the same arms and doses, and set `regret_condition` from its 95% interval, as `primary` does;
- compute the slope of the regret without the line, and set `attribution` from it with the slope margin.

For G1 and G2, do the same with the take-first shares without the line, or state in the design that attribution does not apply to slopes. Extend the planted test with a G3 case that fails the regret condition, and rerun the dose rows of the power simulation.

### 4. Saved caches are rounded to 8 decimals, so the CPU replay can differ from the GPU run (minor)

**Where.** `wf/research/dr3p/lm.py`, `write_cache`, line 69: `round(float(x), 8)`.

**What happens.** The closed loop on the GPU decides on unrounded probabilities. Gate part B and the analysis replay the decisions from the rounded cache. Two kinds of change follow:
- Rounding moves values by up to 5e-9, and the value-of-information planner breaks ties within 1e-9. A pair of Q-values (the planner's predicted success for each action) within about 1e-8 of each other can therefore flip.
- Look outcomes predicted below about 5e-9 become exactly 0, which changes the planner's pruning.

The likelihood is small. But the consequence is hard:
- if the flip happens in the first model, gate part B fails and stops the whole GPU job;
- in any later model, `planner_block` raises, and the analysis drops the whole model as an "analysis error".

**Fix.** Write full precision. Python's JSON writes floats with repr, which round-trips exactly. In other words, drop the `round(…, 8)`. The cache files grow modestly.

### 5. An exception inside gate part B leaves a gate.json that says "pass: true" (minor)

**Where.** `wf/research/dr3p/lm.py`, line 416 (`gb = G.gate_b(r, arm, seed, a)`); `wf/research/dr3p/gate.py`, lines 104 to 139.

**What happens.** Gate part B reads the first model's caches and records. If any of them is missing or corrupt, `gate_b` raises. The exception is not caught. The job then exits with an error, but `gate.json` still holds only part A with `"pass": true`. The analysis job runs afterwards (`afterany`) and reads whatever units exist.

**Fix.** Wrap the `gate_b` call in try/except. On an exception, write `{"part_a": ga, "part_b": {"pass": false, "error": …}, "pass": false}` and return.

### 6. The analysis needs its own commit to equal the GPU run's commit (minor)

**Where.** `wf/research/dr3p/analysis.py`:
- `unit_status`, line 544;
- its use at line 580;
- `--commit "$COMMIT"` in `pace/research/DR3p_analysis.sbatch`, lines 21 and 25.

**What happens.** A unit counts as "done" only if `DONE == {"commit": <analysis HEAD>}`. The re-tag rule allows a logged, post-freeze fix to the analysis code. Any such fix would change HEAD, and every unit would then read "absent". The study could not be analysed without hand edits.

**Fix.** Read the run's commit from `RUN/refs/prep_ok.json` (or `RUN/lm/gate.json`) and pass it as a separate `--run-commit`. Keep the analysis's own commit for provenance only, and record both in `DR3p_metrics.json`.

### 7. Some secondaries pre-specified in section 12 are computed but not written out (minor)

**Where.** `wf/research/dr3p/analysis.py`, `FIELDS` at line 424, `per_arm` at line 451, and `assemble`.

**What happens.** `planner_block` computes the following, but only the per-model working dictionary holds them, and that dictionary is discarded:
- first-decision departures from the oracle by kind (agree, premature, deferred, other box, other information action), for each role;
- the line cost in T\*.

Section 12 lists both ("first-decision departures from the oracle by kind"; the line cost "in T, T\*, L and balanced"). Only "other box" is reported. The fragility diagnostic reaches the JSON (`per_arm[…]["fragile_aligned"]`) but not the report.

**Fix.** Add the following to `FIELDS`:
- `line_cost_Tstar`;
- the with-line and without-line shares of "premature" in L and of "deferred" in T\*;
- their differences.

Add one row of fragility to the report.

### 8. The power simulation departs slightly from the frozen analysis (minor)

**Where.** `scripts/research/DR3p_power.py`, line 37 (`WT = 0.057`), line 38 (`T_STAR = 0.83`) and `simulate`.

**What happens.**
- The natural weight used is 0.057, not the frozen 0.05518.
- The decision-bearing share of T used is 0.83, against the 0.865 measured on 100,000 candidates.
- The dose family is simulated without the regret condition and attribution (finding 3).
- Take-first shifts are drawn as continuous values, so neither zero spread (finding 1) nor the discreteness of shares out of 50 (or about 43 in T\*) appears.

None of this changes the choice of design. But the falsification probabilities in section 11 are stated to two decimals as if they described the frozen analysis exactly.

**Fix.** Import `K.NATURAL_T_SHARE["LR1"]` and the measured T\* share. Rerun after fixes 1 to 3. Add a sentence in section 11 that the simulation treats the shares as continuous.

### 9. GPU job control: small inefficiencies and fragilities (minor)

**The guard's per-model estimate** (`lm.py`, line 402). The guard uses the larger of the 160 s estimate and the longest measured unit, then multiplies by 1.15 and adds 30 s. Section 10 says "the longest unit measured so far times 1.15". The code is more conservative than the design; either state that or drop the 160 s floor once a unit has been measured.

**Arms after a failed r0 check.** The runlist runs a seed's arms in the order rm1, r0, rp1. If r0's scoring check fails, rp1 is still run, although every primary test of that seed needs r0. That is about 150 s of wasted GPU time per such seed. You could run all three scoring checks of a seed before any unit (about 1 s each), and skip the seed if r0 fails.

**Gate part B and the first model's check.** Gate part B criterion 1 stops the whole study if the first model's own scoring check fails. That is literally what section 10 says. It is the opposite of the per-model rule in section 4 ("skipped and listed"). Stopping is defensible, because a failure there more likely means a systematic prompt or scorer problem. Say so in the design, so the two rules do not appear to conflict.

**Dependencies after a failed prepare.** If the prepare job fails, the GPU and analysis jobs stay pending on a dependency that can never be met, until the deadline. Add `--kill-on-invalid-dep=yes` to the `sbatch` calls in `DR3p_submit.sh`.

**The GPU script's time limit.** `DR3p_gpu.sbatch` has no `#SBATCH -t`. Submitted by hand without `-t`, it would take the partition's default limit. Consider adding a conservative default, such as the minimal version's 2:25:00.

### 10. Stale or loose text (nit)

**The `config.py` docstring** (line 7) still lists "a packed-prefix scorer that scores every query … in one row" as new. The run never uses it.

**The test count.** Design section 13 says "12 tests". The file now has 18 (15 run on the laptop, 3 skipped).

**The scoring-check seed.** The scoring check uses `CHECK_SEED = 4243` (`config.py`, line 65); W8's is 4242. The stratification method is W8's, but the subset differs. If "stratified as W8's check" is meant literally, record the seed in the design.

**The house and DR modules.** The design says DR3's house and DR modules are byte-identical to W8c's tag. I confirmed it with git, but no test checks it. Consider adding `wf/research/house` and `wf/research/dr` to `FROZEN`.

## Points checked and found correct (no action)

- **Estimands:**
  - The take-first shifts in L and in the decision-bearing part of T are aligned minus neutral, as defined in section 6.
  - The episodes in T\* are those whose exact oracle value lies strictly between $10^{-9}$ and $1-10^{-9}$. This is the same tolerance the natural-share stream used.
  - The regret is the oracle's value minus the policy's value, per role, with the frozen natural weight.
  - The line cost is the regret with the line minus the regret without it.
  - The composite $S$ is half the sum of the shifts in T and L.
  - For the hybrids, the line cost is the value without the line minus the value with it, which is the same quantity.
- **The primary family:**
  - The contrasts, margins (0.05, 0.05, 0.8 and 1.0 points), Holm over four, "not computed" below 8 seeds counting as $p=1$, the sign-disagreement prefix and the unread sign-flip p-value all match section 7.
  - The H1 and H2 attribution uses the take-first share without the line; H3 and H4 use the regret without the line.
  - The regret condition for H3 and H4 uses the 95% interval of the with-line regret contrast.
- **The dose family's slopes** use DR3's exact excess, read from the metrics and checked against the frozen values, and its absolute value on the anti-informed side.
- **The shape rules** match section 7.2, apart from finding 1.
- **Stratified episode sets:**
  - The first 50 of each kind are kept in episode order.
  - Every use rebuilds the set and checks the specification hashes.
  - Gate part A checks that the sets pair with the oracle references.
- **The GPU unit's flow:**
  - adapter SHA-256 against DR3's manifest at every swap and in gate part A;
  - W8c's swap pattern;
  - the scoring check before the unit;
  - two bulk prefetches, one per line;
  - both planners on the cache;
  - `DONE` written only after every file exists, with `NOT_RUN`, `ERROR` and `DONE` kept consistent.
- **Analysis error handling.** It is per model, and failures are listed. An empty run still produces a report and SHA256SUMS; I checked both versions with no models.
- **Cost:**
  - 96,000 sequences per model;
  - 147 s per model at 700 sequences per second;
  - limits of 2.42 and 3.92 GPU-h, matching section 10.
  - At smoke 1's slower rate (355 sequences per second), the guard would still complete 9 seeds in either version, so the 8-seed minimum holds.

## Verdict

**Freeze after the listed fixes.**

Nothing found is a blocker. The machinery that would waste GPU time or produce unreadable results is sound:
- the exact policy values;
- the coverage of the lookahead tree;
- the prompt and scoring consistency with DR3;
- the gates;
- the job chain.

Findings 1 to 3 are analysis-side and CPU-only, but they must be fixed before the freeze because they change how confirmatory results are read and scored:
- zero spread reads "no difference" instead of "not determined";
- qualified differences are falsified instead of left undecided;
- G3 and G4 lack the regret condition.

Findings 4 to 6 are cheap robustness fixes and should go in with them. After the fixes, rerun the test suite and the CPU dry run.
