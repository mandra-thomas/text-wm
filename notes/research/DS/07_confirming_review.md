# DS-R Confirming Review

Confirming re-review of MUST-FIX M1–M3 and claimed SHOULD-FIX resolutions from `07_review_response.md`, against the prior adversarial findings in `07_adversarial_review.md` and the cited fix sites only. No other files edited. Unit tests: `PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_dsr_items_branch.py tests/test_dsr_pipeline.py` → **13 passed**.

## Verdict: READY FOR FREEZE

## M1–M3 status (each: FIXED / NOT FIXED + evidence)

### M1 — Confirmatory bootstrap seed — **FIXED**

- `analysis.py`: `BOOT_SEED = 20261216`; both `W_dev` and `W_conf` call `boot_weights(..., seed=BOOT_SEED)`. The prior `BOOT_SEED + 1` for confirmatory is gone.
- Contract / design / power meta already specify seed `20261216`; code now matches.

### M2 — `--allow-partial` confirmatory primaries — **FIXED**

- `analysis.py`: `confirmatory_complete = len(missing_conf) == 0 and len(nonfinite) == 0`; `all_gates_ok` requires `g0_ok and g1_ok and g2_ok and confirmatory_complete`.
- `--allow-partial` may only satisfy G0 completeness via `(g0_complete or (allow_partial and confirmatory_complete))` — i.e. it can skip *dev/smoke* holes only when confirmatory keys are already complete. Incomplete confirmatory → `all_gates_ok` false → `classify_primary` returns `not assessable (failed competence gate)`.
- CLI help documents the restriction. Ordinary Holm/δ primary labels cannot issue on incomplete confirmatory data.

### M3 — Silent `q_aw → p_aw` fallback — **FIXED**

- `branch.py` `evaluate_order`: requires `rec["q_aw"]`; missing key raises `KeyError` with an explicit no-fallback message (no `rec.get("q_aw", rec["p_aw"])`).
- `dsr_contract.md` §3 lists `q_aw` and `post_discovery_steps` as required; design §4/§6.2 state expected cost uses unconditioned `q_aw` + `need`.

## SHOULD-FIX residual risks (brief)

| ID | Status | Residual |
|----|--------|----------|
| **S1** | Mostly fixed | Analysis reports raw + excess-over-Bayesian control Δ; contract/§3.2 prose corrected. **Design §5 causal table row 5 still says “exact ref = 0”** — stale wording risk if cited instead of §3.2/contract. |
| **S2** | Fixed | G1 requires `ci95[0] >= 1.00` on both expected and realised; contract/design match. |
| **S3** | Fixed | G2 object-agnostic contrast requires `ci95[0] > 0` (or AUROC ≥ 0.65). |
| **S4** | Fixed | `classify_primary` uses unadjusted CI + Holm p; label `magnitude_clears_margin_holm_fail`; contract/design aligned. |
| **S5** | Fixed (documented) | Open-here expected vs realised cost mismatch frozen as a limitation in contract §5 and design §6.4. |
| **S6** | Fixed (ops) | Lamp scoring path removed (`score.py` comment: deferred). Module docstring still lists `lamp` among probes — cosmetic only. Design/contract defer lamp to Preferred. |
| **S7** | Accepted | C3 power remains approximate; review response accepts deferral. **Caveat is not written into design §6.5 / contract** — paper text must not treat `dsr_power.json` C3 as a faithful Monte Carlo of separate-cal C3. |
| **S8** | Fixed | `cluster_mean` docstring + contract §5 pre-register state-weighted game-cluster mean. |
| **S9** | Fixed in contract | Contract two-object `exist_neutral` sentence matches code. Design §3.2 still abbreviates `"at least two {goal}s"` in one place — non-blocking if contract is authoritative. |

N1–N8 remain non-blocking as previously deferred.

## Freeze go / no-go (1 paragraph)

**Go for freeze.** M1–M3 are resolved in code and contract: confirmatory bootstrap uses seed `20261216`, incomplete confirmatory scores cannot unlock primary verdicts even with `--allow-partial`, and `q_aw` is required with no `p_aw` fallback. Hardened G1/G2, Holm/CI wording, control excess diagnostic, open-here limitation, lamp deferral, and state-weighted estimator are in place; the claimed unit-test verification holds (13 passed). Before tagging, optionally scrub the leftover design §5 “exact ref = 0” cell and the `score.py` docstring `lamp` mention so frozen prose cannot be mis-cited; neither blocks confirmatory inference. Do not treat C3 power as faithful re-sim (S7 accepted). After freeze, submit only from the immutable ICE checkout without `--allow-partial` for confirmatory scoring.
