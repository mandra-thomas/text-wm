"""Conditional follow-up studies of 2026-12-14 (notes/research/followups_conditional_2026-12-14.md).

Three outcome-robust follow-ups, each a fresh study with its own predictions, gates and analysis. They import the
frozen code of the studies they follow (PA-SB, LS, natcons) and never change it; `frozen_files.json` lists every
imported frozen file with its git blob hash at the frozen tag, and `common.check_frozen` refuses a run if any differs.

- ``sbmech``: new arms on PA-SB's TextWorld items (failure-polarity outcome question, equal-words card lines, the
  action-free inference under goal lines): separates semantic priming, generic success bias and residual distortion
  after registration, beside PA-SB's own registration, inference and presupposition readouts.
- ``lsmech``: belief arms on LS's house items (what the look reported, what box 3 holds, with and without the action
  shown, under neutral, goal and card lines): separates failed registration, failed inference, presupposition and
  residual distortion where LS's outcome is settled.
- ``nreg``: registration-paired goal effect at the natural ALFWorld decision states of natcons.
"""
