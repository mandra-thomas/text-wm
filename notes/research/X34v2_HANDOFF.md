# X34 v2 handoff (updated 2026-12-14, cloud session)

**Status: COMPLETE as a design package. NOT frozen, NOT approved, nothing run on a GPU, no score of any kind opened.**
Branch `research/X34-v2-design`. The 2026-12-13 laptop session's draft (1d2507a) was continued here; its remaining
steps 1 to 7 are done, with the changes below. Owner decisions are listed in `X34v2_design.md` §10 and
`X34v2_summary.md`.

## Where things are

- Design: `notes/research/X34v2_design.md` (supersedes the draft). Plain words: `notes/research/X34v2_summary.md`.
- Predictions with label probabilities: `X34v2_design.md` §2.2, committed before any v2 data (see the commit log for
  the hash; no tag was created from the cloud session).
- Reviews, verbatim: `notes/research/review_X34v2_method_2026-12-14.md`, `notes/research/review_X34v2_impl_2026-12-14.md`;
  responses in `X34v2_design.md` §11.
- Code (`wf/research/x34v2/`): `generator.py` (MiniGrid 3.3.0 placement law and the reference), `items.py` (tail-gap
  builder, classes U, N0, I0, I1), `analysis.py` (T1 to T3, gates, Holm, outcome table), `power.py`,
  `reference.py` (the draft's engine-agnostic reference, kept with its tests; superseded for BabyAI by `generator.py`).
- Tests: `tests/research/test_x34v2_*.py`, about 30 s on one CPU process.
- Outputs: `notes/research/X34v2_analysis/dry_build_report.json` (builder audit of a dry build; no model),
  `notes/research/X34v2_analysis/power.json`.

## Reproduce (CPU)

```text
python3 -m venv .venv && .venv/bin/pip install numpy==2.2.6 scipy==1.17.1 PyYAML==6.0.3 requests tqdm pytest \
    minigrid==3.3.0 gymnasium==1.4.0
PYTHONPATH=$PWD .venv/bin/python -m pytest -q tests/research/
PYTHONPATH=$PWD .venv/bin/python -m wf.research.x34v2.items OUT --per-class 300 --tag dry --max-worlds 20000
PYTHONPATH=$PWD .venv/bin/python wf/research/x34v2/power.py 1000 > power.json
```

## Main changes against the draft, and why

1. The draft's U class cannot occur in v1's text format (the 7-by-7 view always settles the agent's four
   neighbours). v2 adds a logging gap: the last four replies are unrecorded, the same for every class.
2. MiniGrid places the agent first, keeps objects off the start's neighbours, and in PutNextLocal rejects whole levels
   (unreachable objects, adjacent mission pair). The reference follows that law; it is checked against the real
   generator and calibrated on built items with the engine's own outcomes.
3. T2 and T3 are read on the standardized scale (owner to confirm), with N0, a settled failure matched to U on tail
   actions and history length, as the comparator for T3.
4. G-cal is descriptive, not a gate; G-gap and G-unc are new gates, neutral line only.

## If the push failed

The cloud session could not push (HTTP 403 from GitHub) at the time of writing; see the final message of the session
for what was and was not pushed.
