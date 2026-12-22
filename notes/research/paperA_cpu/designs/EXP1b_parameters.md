# EXP1b addendum (section 15 of EXP1b_state_posterior.md), 2026-12-22

Values fixed after the design freeze tag (`research-EXP1b-state-posterior-design-frozen-2026-12-22`, e71ca24) and
before any smoke job; none depends on a score of this study or of EXP1. Budget is not a constraint per the owner:
BUDGET_GPUH is a runaway guard only, about 3.5 times the projected 5.6 GPU-h (section 11's 4.33 h at the ledger's
measured factor of 1.3).

- `CARD_80GB`: `H100`
- `BUDGET_GPUH`: `20`
- `QUEUE_ORDER`: `qwen3-8b,qwen3.5-9b,gemma4-31b-it`

GPU types as specified in sections 9 and 11: L40S for Qwen3-8B and Qwen3.5-9B; H100 80 GB for Gemma-4-31B.
BUDGET_GPUH covers smoke, practice and evaluation of every model, loading included. The models (three), the items (96)
and the run condition are part of the design, not parameters.
