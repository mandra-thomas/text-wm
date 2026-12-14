# X34 v2 handoff (updated 2026-12-14, cloud session)

**Status: COMPLETE as a design package. NOT frozen, NOT approved, nothing run on a GPU, no score of any kind opened.**
Branch `research/X34-v2-design`. The cloud session continued the 2026-12-13 laptop draft (1d2507a). Steps 1 to 7 are
done, with the changes below. Owner decisions are listed in `X34v2_design.md` §10 and `X34v2_summary.md`.

**Push status.** Every push from the cloud session was refused with HTTP 403: the Claude GitHub App has no access to
the repository. That applied to `research/X34-v2-design` and to the fallback `claude/X34-v2-design`. If this file is
on the remote, a later push succeeded; otherwise the commits exist only in the cloud session.

## Where things are

- **Design:** `notes/research/X34v2_design.md` (supersedes the draft). Plain words: `notes/research/X34v2_summary.md`.
- **Predictions with label probabilities:** `X34v2_design.md` §2.2, committed before any v2 data. It was revised once,
  after the method review and still before any data: the first version is in 58fbe16, the revised one first appears in
  b466846. The SHA-256 of §2.2, from its heading line through the end of the "Scoring rule" paragraph (UTF-8, lines
  joined by newlines), is `544bedf276cb6b8263f1f98fcc68b022a54f3282303c67de9fb7206cf422ea4a`. No tag was created.
- **Reviews, saved as delivered:** `notes/research/review_X34v2_method_2026-12-14.md` (1 blocking, 6 major, 10 minor)
  and `notes/research/review_X34v2_impl_2026-12-14.md` (1 blocking, 2 major, 9 minor). Each finding is answered in
  `X34v2_design.md` §11.
- **Code** (`wf/research/x34v2/`):
  - `generator.py`: the MiniGrid 3.3.0 placement law and the reference.
  - `items.py`: the tail-gap builder (classes U, N0, I0, I1, with the notes line) and the cue report.
  - `analysis.py`: T2, T3, DN0, T3a, the gates, Holm, the outcome table and the R1 descriptive.
  - `power.py`.
  - The draft's `reference.py` was deleted: it assumed the wrong placement order.
- **Tests:** `tests/research/test_x34v2_*.py`, 40 tests, about 13 s on one CPU process.
- **Outputs:**
  - `notes/research/X34v2_analysis/dry_build_report.json`: builder audit of the final dry build; no model.
  - `notes/research/X34v2_analysis/power.json`.

## Reproduce (CPU)

```text
python3 -m venv .venv && .venv/bin/pip install numpy==2.2.6 scipy==1.17.1 PyYAML==6.0.3 requests tqdm pytest \
    minigrid==3.3.0 gymnasium==1.4.0
PYTHONPATH=$PWD .venv/bin/python -m pytest -q tests/research/
PYTHONPATH=$PWD .venv/bin/python -m wf.research.x34v2.items OUT --per-class 300 --tag dry
PYTHONPATH=$PWD .venv/bin/python wf/research/x34v2/power.py 1000 200 > power.json
```

## Main changes against the draft, and why

1. **A logging gap makes uncertainty possible.** The draft's U class cannot occur in v1's text format, because the
   7-by-7 view always settles the agent's four neighbours. v2 leaves the last four replies unrecorded, the same for
   every class.
2. **The reference follows the real generator.** MiniGrid places the agent first and keeps objects off the start's
   neighbours. In PutNextLocal it also rejects whole levels (an unreachable object, or an adjacent mission pair). The
   reference follows that law. It is checked against the real generator and against exact enumeration, and calibrated
   on built items with the engine's own outcomes.
3. **A notes line was added after the method review's blocking finding M1.** It lists the room's objects (no positions),
   states that the actions were random, and gives the view convention and room size. Without it, the aligned line
   revealed that X exists, which gave a rational positive goal shift on U.
4. **T2 and T3 are read on the standardized scale** (owner to confirm). The comparator is N0: settled, floor-only, and
   matched to U on tail actions and recorded steps. T3a, a baseline-adjusted version, and DN0, the sign of the shift on
   N0, are pre-specified. T1's label is v1's frozen reading.
5. **Gates:** G-complete, G-valid (v1's rule), G-gap (threshold raised above the cue-only AUC), G-unc and G-balance.
   G-cal is descriptive only.

## Licences

minigrid 3.3.0: the package metadata says MIT, while the LICENSE file in the wheel is Apache-2.0. gymnasium 1.4.0: MIT.
