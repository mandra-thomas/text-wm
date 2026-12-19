# DS-R Review Response (`07_adversarial_review.md`)

Response to the independent adversarial review. No GPU scores existed when these fixes were applied. All changes are pre-freeze.

## Verdict after fixes

**READY FOR FREEZE** pending confirming re-review of M1–M3 and the hardened G1/G2 / control / lamp / Holm wording.

## MUST-FIX

| ID | Resolution |
|----|------------|
| **M1** | `analysis.py`: `W_conf` now uses `seed=BOOT_SEED` (`20261216`), matching `dsr_contract.md` / `dsr_power.json`. |
| **M2** | `analysis.py`: confirmatory primary `all_gates_ok` requires `confirmatory_complete` (0 missing confirmatory keys) **regardless** of `--allow-partial`. The flag may only skip *dev/smoke* holes for diagnostics; CLI help documents this. Incomplete confirmatory data → `not assessable`. |
| **M3** | `branch.py` `evaluate_order` **requires** `q_aw` (raises `KeyError` if missing; no `p_aw` fallback). `dsr_contract.md` §3 lists `q_aw` and `post_discovery_steps` as required. Frozen items already contain both (SHA unchanged). Design prose clarified: expected cost uses unconditioned `q_aw` + `need`. |

## SHOULD-FIX

| ID | Resolution |
|----|------------|
| **S1** | Control diagnostic now reports raw nats **and** excess over stored Bayesian `logit(p_ctrl_aware)−logit(p_ctrl_blind)`; dropped “exact ref = 0” language in contract/design/report. |
| **S2** | G1 hardened: both expected and realised require `ci95[0] >= 1.00`. |
| **S3** | G2 hardened: object-agnostic contrast requires `ci95[0] > 0` (or AUROC ≥ 0.65). |
| **S4** | Design/contract wording aligned to unadjusted CI + Holm p; new label `magnitude_clears_margin_holm_fail`. |
| **S5** | Documented as frozen open-here cost limitation in contract §5 and design §6.4 (no silent change to planner costs). |
| **S6** | Lamp path removed from `score.py` MVE; deferred to preferred follow-up in design/contract. |
| **S7** | Accepted as approximate for freeze: C3 power under “aware-only shift” collapses correctly for uniform intercepts; full faithful re-sim deferred to Preferred (noted; does not change analysis estimand). |
| **S8** | State-weighted game-cluster mean pre-registered in `cluster_mean` docstring and contract §5. |
| **S9** | Contract `exist_neutral` two-object sentence unified with code. |

## NITs

N1–N8 acknowledged; N1/N2 wording fixed where adjacent to MUST/SHOULD edits; others deferred as non-blocking.

## Verification

```
PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_dsr_items_branch.py tests/test_dsr_pipeline.py
# 13 passed
```

Items checksum unchanged: `fea9f4b6b9a8a24be5cb2823c04e8685ad3158e5dd7bf648f923c96cd11f5a62`.
