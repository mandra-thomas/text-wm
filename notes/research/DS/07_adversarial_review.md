# DS-R Independent Adversarial Review

Independent adversarial review of study DS-R (Paper A downstream evaluation), based only on the design/contract, implementation, power artifact, Slurm scripts, unit tests, and score-free item-schema inspection listed in §0. No prior results notes, exposure audits, STATUS/handoffs, or agent transcripts were opened. No GPU jobs were run. Unit tests `tests/test_dsr_items_branch.py` and `tests/test_dsr_pipeline.py` were executed (13 passed).

---

## 0. Scope & materials reviewed

**Design / contract**
- `notes/research/DS/dsr_contract.md`
- `notes/research/DS/05_dsr_design.md`
- `notes/research/DS/dsr_power.json`

**Code**
- `wf/research/ds/{__init__,items,branch,models,score,analysis}.py`
- `scripts/research/dsr_build_items.py`
- `pace/research/{DSR_env.sh,DSR_job.sbatch,DSR_submit.sh}`
- `tests/test_dsr_{items_branch,pipeline}.py`

**Data metadata / schema only**
- `data/ds/dsr_items_v1.jsonl.gz.sha256` (matches `dsr_power.json` `items_sha256`)
- Aggregate schema/count checks on `data/ds/dsr_items_v1.jsonl.gz` (no model scores; no new analysis artifacts)

**Focus questions A–H** are answered inline under the relevant findings and summarized again in §5–§6.

---

## 1. Executive verdict (freeze/launch?)

**READY AFTER MUST-FIX**

The MVE design is unusually careful: game-disjoint split, four prompt conditions with shared suffixes, common vs separate calibration that matches the causal table, hard “not assessable” gating on primary verdicts, Holm-4 + δ=0.25 CI geometry, and Slurm immutability/checksum/mock refusals that look production-grade. Unit tests cover leakage guards, resume/torn-line, gate blocking, and zero dev←confirmatory calibration leakage.

Three issues still block an honest freeze/launch. (1) Confirmatory cluster bootstrap uses `BOOT_SEED + 1`, not the contracted seed `20261216`. (2) `--allow-partial` can mark G0 passed and emit confirmatory primary verdicts on an incomplete scored subset. (3) `expected_search_cost` silently falls back from missing `q_aw` to conditioned `p_aw`, while the frozen contract schema does not list `q_aw` even though it is load-bearing (especially for `need=2`). Fix those before tagging `design-frozen` and submitting ICE jobs. Several SHOULD-FIX items (control exact-ref claim, G1/G2 weakness, position-dependent open costs, lamp stub) should be resolved or explicitly demoted in the frozen contract so confirmatory prose cannot over-claim.

---

## 2. MUST-FIX findings (numbered M1, M2, ...)

### M1. Confirmatory bootstrap seed violates the frozen contract

**Claim.** Pre-registered confirmatory inference does not use the contracted bootstrap seed.

**Evidence.**
- Contract / design: `B = 2,000`, `seed = 20261216` (`dsr_contract.md` §5; `05_dsr_design.md` §6.3; `dsr_power.json` `meta.bootstrap_seed`).
- Implementation: `wf/research/ds/analysis.py` sets `BOOT_SEED = 20261216`, then builds `W_dev` with `BOOT_SEED` and `W_conf` with `BOOT_SEED + 1` (lines 267–268). All primary C1–C4 CIs/p-values therefore use seed **20261217**.

**Why it invalidates confirmatory inference.** The seed is part of the frozen analysis contract. Reporting “seed 20261216” while resampling confirmatory games under 20261217 is a pre-registration violation: power geometry, audit reproducibility, and any claim that analysis matches `dsr_power.json` meta are false as implemented.

**Concrete fix.** Use `seed=BOOT_SEED` (20261216) for `W_conf`, or amend the contract/power meta to the seed actually used *before* any scores exist—and keep one number everywhere. Prefer aligning code to the already-written contract.

---

### M2. `--allow-partial` can pass G0 and emit confirmatory primary verdicts on incomplete data

**Claim.** Partial score files can still produce gate-passed primary confirmatory claims.

**Evidence.**
- `analysis.py` `analyse_model` (≈256–261, 311–318, 390–412):
  - `g0_ok = ... and (len(missing) == 0 or allow_partial)`
  - `eval_split` **silently skips** states with any missing goal scores
  - Primary family is still classified with `classify_primary(..., all_gates_ok)` whenever gates pass
- CLI exposes `--allow-partial` (`analysis.py` ≈677–679). Default is false, but nothing hard-blocks confirmatory completeness when the flag is set.

**Why it invalidates confirmatory inference.** A partially finished shard run (or a resume hole) plus `--allow-partial` yields primary contrasts on a non-designed subset of confirmatory states while still printing ordinary Holm/δ verdicts instead of “not assessable (insufficient data)” for the whole family. That is confirmatory leakage of a different kind: selection on “whatever was scored.”

**Concrete fix.** Make confirmatory primary require `len(missing)==0` unconditionally. Restrict `--allow-partial` to smoke/dev diagnostics, or force every primary verdict to `not assessable (insufficient data)` whenever any confirmatory expected key is missing—regardless of G1/G2.

---

### M3. Silent `q_aw → p_aw` fallback can corrupt expected-cost estimands; contract omits load-bearing `q_aw`

**Claim.** Expected search cost is only correct if unconditioned `q_aw` is present; the API will quietly use conditioned `p_aw` otherwise, and the frozen contract schema does not require `q_aw`.

**Evidence.**
- `branch.py` `evaluate_order` (≈219–223): `q = rec.get("q_aw", rec["p_aw"])` with comment about avoiding double-conditioning on `need`.
- `items.py` writes both `p_aw` and `q_aw` (≈306–327); frozen file has `q_aw` on all 37,667 receptacles (schema check).
- Contract §3 receptacle schema lists `p_aw`…`p_base` but **not** `q_aw` or `post_discovery_steps`.
- Aggregate check: `p_aw` differs from `q_aw` on ≈98.6% of receptacles (mean |Δ|≈0.025, max≈0.88). On `need=2` states, swapping `p_aw` into `expected_search_cost` changes E[cost] by ~0.12 actions on average (sample of 50)—order-of-magnitude comparable to δ=0.25.

**Why it invalidates confirmatory inference.** C1–C3 are defined on expected search cost. Double-conditioning (`p_aw` already encodes ≥`need`, then `expected_search_cost(..., need)` conditions again) systematically biases the primary estimands. A contract-faithful rebuild that drops undocumented fields, or any consumer that strips unknown keys, would hit the fallback and silently corrupt confirmatory contrasts without raising.

**Concrete fix.**
1. Add `q_aw` (and `post_discovery_steps`) to `dsr_contract.md` §3 as required fields.
2. In `evaluate_order`, **require** `q_aw` (raise if missing); delete the `p_aw` fallback.
3. Keep the existing “use `q_aw` + `need`” math; document that design prose “under `p_aw`” means “task-aware Bayesian evaluation,” not the conditioned `p_aw` field.

---

## 3. SHOULD-FIX findings (S1, S2, ...)

### S1. Control “exact Bayesian shift = 0” is false in the frozen items

**Claim / evidence.** Design §3.2 / §5 and contract diagnostics say control spillover has exact reference `p_ctrl_aware − p_ctrl_blind = 0`. Schema check on the frozen items: **15,936** receptacle rows have equal priors; **21,731** differ (max |Δ|≈0.414, mean |Δ|≈0.020). Cause in `items.py` ≈312–313: `p_ctrl_blind = P.all.q(ct, rt)` vs `p_ctrl_aware = P.task(G.goal).q(ct, rt)`.

**Impact.** Primary C1–C4 do not use these fields, but any confirmatory-adjacent claim that nonzero `L_aware(ctrl)−L_blind(ctrl)` is “inappropriate because exact Δ=0” is unsupported. Fix by recomputing both arms from a prior that truly implies Δ=0, or by changing the diagnostic to report `L` shift **minus** the stored Bayesian Δ (and drop “exact ref = 0” language).

**Focus B (partial).** This is not a path of confirmatory scores into calibration, but it is a false zero-reference that would bias interpretation of a sealed diagnostic.

---

### S2. G1’s “≥ 1.00 action” bar is only a point estimate; CI only needs `lo > 0`

**Evidence.** Contract §5 / design §6.2 require ≥1.00 saving **and** 95% CI lower bound > 0. `analysis.py` ≈367–371 implements exactly that: `estimate >= 1.00` and `ci95[0] > 0`, **not** `ci95[0] >= 1.00`.

**Impact.** A model with estimated saving 1.01 and CI `[0.02, 2.0]` passes competence and unlocks confirmatory claims despite the 1-action margin being statistically compatible with near-zero competence. Tighten to `ci95[0] >= G1_MIN_SAVING` (or a pre-registered one-sided test of the 1.00 margin) before freeze, or explicitly label G1 as “point-estimate threshold + excludes zero.”

---

### S3. G2 can pass on a tiny positive point estimate with no CI discipline

**Evidence.** Design/contract: blind beats `object_agnostic` on expected cost with `delta > 0` **OR** AUROC ≥ 0.65. `analysis.py` ≈372–375: `dev_vs_objagn["estimate"] > 0` with no CI lower-bound requirement.

**Impact.** Object-specificity gate is extremely weak relative to G1 and to δ used later. Prefer `ci95[0] > 0` for the object-agnostic contrast, or make AUROC the sole hard rule with a CI/bootstrap statement.

---

### S4. “Holm-adjusted 95% CI” is not what the code computes (Focus C)

**Evidence.** Design §6.4: material harm/benefit when “Holm-adjusted 95% CI excludes 0 and lies outside ±0.25.” `classify_primary` (`analysis.py` ≈196–217) uses the **unadjusted** bootstrap CI together with Holm-adjusted **p-values**. Edge case verified: CI entirely above +0.25 but `p_holm ≥ 0.05` → labeled `underpowered_inconclusive`, not “significant magnitude, fails multiplicity.”

**Impact on “not assessable”.** Failed G0/G1/G2 correctly force `not assessable (failed competence gate)` for all four primaries (Focus C: **gates yes**; CI/Holm wording **no**). Informative-null / underpowered geometry for the zero-margin is implemented (`lo,hi` inside/outside ±δ). Fix either the design wording (“Holm-adjusted p + unadjusted CI magnitude”) or implement simultaneous/Holm CI adjustment and align labels when magnitude clears δ but Holm fails.

---

### S5. Position-dependent open cost: planner/E[cost] use cost=1; realised can charge 2

**Evidence.** `items.py` assigns `action="open {r}"`, `cost=1` when the agent already stands at a closed receptacle. `branch.py` `_realised_step_cost` (≈160–169) charges **2** if that receptacle is visited at `pos > 0`. Expected cost / Weitzman use the fixed `cost` field. **601** states have at least one open-here receptacle.

**Impact.** C1–C3 (expected) and the Weitzman policy are internally consistent but misspecified relative to true environment steps; C4 (realised) uses the position-dependent rule. Part of C2 vs C4 divergence can be accounting, not only placement noise. Fix by making planned costs position-aware (or documenting this as a frozen limitation and excluding open-here from expected-cost primaries).

---

### S6. Lamp probe is contracted in design but absent/broken in the pipeline (Focus H)

**Evidence.** Design §3.2 promises secondary lamp probes (324 items / 648 scores). Contract §3 primary schema lists only goal/control probes. `items.py` never sets `need_lamp` / `p_lamp_*` (schema check: 0). `score.py` ≈128–133 will call `IT.full_messages(..., "lamp", ...)` if `need_lamp` is ever set, but `items.probe_object` only accepts `goal`/`control` and would raise.

**Impact.** Not a primary-family bug today (lamp never scored), but a real API footgun and a design/implementation mismatch. Either implement lamp end-to-end or remove it from design/score before freeze.

---

### S7. Power artifact’s C3 contrast does not match analysis C3 (Focus F, partial)

**Evidence.** Design/analysis C3 = `aware_recal − exist_neutral_recal` (separate cals). `dsr_build_items.py` ≈329–330 subtracts precomputed `ex_exp` (exist under **common** `(a_ex,b_ex)`) from `aw_recal_exp`. Under the sim’s “only shift aware” design this is approximately equal to true C3, and uniform shifts correctly collapse on C3—but the code does not implement the named estimand.

**Impact.** Power claims for C3 are directionally informative but not a faithful Monte Carlo of the frozen analysis contrast. Recompute C3 as `aw_recal − exist_recal` with a separate exist Platt fit each rep.

**Focus F.** Informative-null criteria (CI inside ±0.25; half-width needing ≲0.25; C4 noisier) are consistent between design §6.4–6.5 and `dsr_power.json` ranges for C2/C3 half-widths (≈0–0.128) and C4 (up to ≈0.247), with `power_025_*` correctly meaning power against a **0.25-action** alternative given cluster SE—not power at the tiny simulated mean effects. Keep that distinction explicit in any paper text.

---

### S8. Confirmatory means are state-weighted inside game clusters (unregistered)

**Evidence.** `cluster_mean` (`analysis.py` ≈146–180) averages all state-level deltas with equal state weight; bootstrap resamples games. Games with more search states dominate.

**Impact.** Not wrong, but not stated in the contract. Pre-register “state-weighted game-cluster mean” or switch to within-game means then equal game weights.

---

### S9. `exist_neutral` wording vs contract abbreviation; treatment stripping is intentional (Focus A)

**Focus A answer.** Yes, with one precise caveat. `exist_neutral` replaces the task line with an existence note that names the goal type and matches count (`one` vs `two`) while removing task/target/treatment framing (`items.py` `exist_neutral_line` / `build_histories`; leakage tests assert no `Your task is to:`). Shared history still contains natural goal-directed actions from the archived trajectory (all arms)—an inherent matched-state limit, not a coding bug. Contract’s abbreviated `"at least two {goal}s"` vs code `"Note: there are at least two {goal}s somewhere in this room."` should be unified in the contract text.

---

## 4. NITs (N1, N2, ...)

1. **N1.** `dsr_power.json` reports `oracle.expected_cost ≈ 3.58` while design §6.5 correctly uses `—` for oracle expected (oracle order peeks at `has_goal`; E[·] under `q_aw` is not an ex-ante oracle value). Drop or flag that field.
2. **N2.** G0 prefix-cache check uses ≤2 smoke groups × ≤8 queries (`models.py` `g0_check`; `score.py` smoke sample), not “all smoke queries” as contract §5 wording suggests. Align wording or expand the check.
3. **N3.** Duplicate `score_key` helpers in `items.py` and `score.py`—fine, but import one.
4. **N4.** Mock `p_ref` for control under `aware` still uses `p_ctrl_blind` (`score.py` ≈127)—mock-only.
5. **N5.** `post_discovery_steps` can disagree by 1 vs live `transition.step` when earlier opens help later (test documents <3%); secondary 30-step win rates slightly optimistic vs full sim.
6. **N6.** Platt calibration treats receptacle-items as independent within games (point estimate OK; uncertainty not used).
7. **N7.** Need=2 Weitzman optimality is untested (`test_100_percent_reachability` only asserts need==1); `exact_aw` is a frozen greedy reference, not proven optimal for the need=2 conditional expectation.
8. **N8.** Analysis does not auto-verify items SHA against `dsr_power.json` / sidecar at analysis time (Slurm env does at score time).

---

## 5. What appears sound (explicitly list strengths you verified)

1. **Focus A (`exist_neutral`).** Existence-matched, framing-stripped prompt is correctly built and leakage-guarded; suffix shared across conditions; KV-prefix structure matches the contract.
2. **Focus B (calibration / gates / debias).** Dev-only Platt fits and debias offsets; confirmatory scores do not enter parameter fits (`test_zero_dev_to_confirmatory_leakage`). Primary path has no confirmatory→cal leakage when `--allow-partial` is false (see M2).
3. **Focus C (gates → not assessable).** Failed competence gates force all four primary verdicts to `not assessable (failed competence gate)` and never relax thresholds in code; prediction diagnostics remain separated. δ=0.25 CI geometry for bounded null / underpowered is implemented (Holm wording caveat in S4).
4. **Focus D (branch / Weitzman / expected cost).** Need=1 formula matches the standard conditional first-success expectation; need=2 formula matches E[cost to first hit | ≥2 successes] under independent boxes (synthetic check → 1.25). Weitzman `p/c` with lexical name ties is consistent; realised open-here accounting is deliberate; oracle realised dominates other modes in tests.
5. **Focus E (common vs separate cal).** `analysis.py` pred_map matches design Table §4: `aware`/`exist_neutral`/`blind` share `cal["blind"]`; `aware_recal` / `exist_neutral_recal` use own cals; `aware_debias` diagnostic-only.
6. **Focus F (power vs informative null).** Meta (100 games, 1612 states, B=2000, δ=0.25) matches design; C2/C3 half-width and `power_025` ranges support the informative-null story; C4 correctly marked noisier. (C3 construction caveat S7; seed caveat M1.)
7. **Focus G (Slurm).** `DSR_env.sh`: immutable `exec/<tag>` path, tag-points-at-HEAD, dirty refusal, `WF_MOCK_*` refusal, items `sha256sum -c`. `DSR_job.sbatch`: card/VRAM gate (exit 5), serve2 version assert, `--stop-epoch` → exit 3, resume via done JSONL, no mock. `DSR_submit.sh`: smoke vs frozen-tag gating, active-job collision check, status without printing scores.
8. **Focus H (API coherence for the primary path).** `items` ↔ `score` ↔ `analysis` ↔ `branch` agree on keys `model|sid|probe|r|cond`, conditions, common/recal arms, and Weitzman vs rank_only. Tests cover resume, G1 block, and SHA256SUMS. Remaining mismatches are lamp stub (S6) and `q_aw` contract/fallback (M3).
9. **Engineering.** Unified serve2 Yes/No readout, float32 head, cache fallback on ≥0.02 nat, append-only scoring without printing contrasts, per-model reporting with no pooling.

---

## 6. Recommended freeze checklist (ordered, concrete)

1. **Fix M1:** set confirmatory bootstrap seed to contracted `20261216` (or amend contract+power+analysis together before any GPU scores).
2. **Fix M2:** forbid confirmatory primary verdicts unless expected confirmatory keys are 100% present; quarantine `--allow-partial`.
3. **Fix M3:** require `q_aw` in contract §3 and in `evaluate_order` (no `p_aw` fallback); regenerate/verify SHA if schema text changes require a rebuild (frozen bytes already contain `q_aw`).
4. **Resolve S1:** either correct `p_ctrl_*` so Δ≡0 or rewrite control diagnostic against the true Bayesian Δ; delete “exact ref = 0” if priors differ.
5. **Harden G1/G2 (S2–S3)** or explicitly freeze the weaker rules in contract language reviewers will cite.
6. **Align Focus C wording (S4)** with `classify_primary` (Holm p + unadjusted CI) and relabel the Holm-fail/large-CI case.
7. **Decide S5** (position-dependent costs): fix planner costs or document as frozen limitation affecting C2↔C4 comparability.
8. **Drop or implement lamp (S6);** remove dead `score.py` path if dropped.
9. **Re-run or patch power C3 (S7)** so `dsr_power.json` matches analysis estimands; keep informative-null vs `power_025` distinction in text.
10. **Pre-register state- vs game-weighting (S8).**
11. **Unify `exist_neutral` two-object sentence in contract (S9).**
12. **Re-run** `pytest -q tests/test_dsr_items_branch.py tests/test_dsr_pipeline.py`; verify `sha256sum -c data/ds/dsr_items_v1.jsonl.gz.sha256` matches `dsr_power.json`.
13. **Tag** `research-DSR-design-frozen-*` only after the above; submit via `DSR_submit.sh` from the immutable ICE checkout (env already enforces tag cleanliness).
14. **Do not** open confirmatory analysis until scoring completes without `--allow-partial` and G0 files are clean per model/shard.

---

### Focus questions (compact answers)

| ID | Answer |
|----|--------|
| **A** | **Yes** — `exist_neutral` matches existence/count info and strips task/target/treatment framing; residual goal-directed *history* is shared by construction. |
| **B** | **No path into cal/debias/gates from confirmatory scores when flags are default**; **yes risk** via `--allow-partial` incomplete confirmatory primaries (**M2**). Control exact-ref claim is wrong in data (**S1**), not a score-leak. |
| **C** | **Gates: yes** (failed G1/G2 → not assessable). **Holm+δ geometry: mostly yes**, but not literally “Holm-adjusted CIs” (**S4**). |
| **D** | **Need=1: yes.** **Need=2: conditional first-hit math is coherent under independence**; Weitzman optimality unproven for need=2; open-here expected vs realised cost mismatch (**S5**). |
| **E** | **Yes** — common blind cal vs separate recal matches the causal attribution table. |
| **F** | **Largely yes** for informative-null / SE / C4-noisier story; C3 power contrast is approximate (**S7**); analysis seed ≠ power seed (**M1**). |
| **G** | **Yes** — immutable tag checkout, checksum, card check, mock refusal, resume, exit 3/5 are in place. |
| **H** | **Primary path coherent**; **silent corruption risk** on missing `q_aw` (**M3**); **lamp API trap** (**S6**). |
