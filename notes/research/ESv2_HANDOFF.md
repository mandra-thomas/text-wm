# ES-v2 handoff (status: design complete and implemented for PACE ICE; NOT frozen; nothing submitted or run on a GPU)

The laptop session of 2026-12-13 left the work incomplete; an unattended cloud continuation on 2026-12-14 finished it.
Every item the earlier version of this file listed as half-done or remaining is done; see `ESv2_design.md` section 12.

- Design: [ESv2_design.md](ESv2_design.md); summary: [ESv2_summary.md](ESv2_summary.md).
- Independent methodological review (one, fresh reviewer, given file paths only), saved verbatim:
  `review_ESv2_method_2026-12-14.md`; every finding answered in the design's section 11.
- Code: `wf/research/esv2/`; scripts `scripts/research/ESv2_refs.py`, `scripts/research/ESv2_power.py`; outputs
  `ESv2_refs.json`, `ESv2_power.json`; tests `tests/research/test_esv2_*.py` (run `python -m pytest -q
  tests/research/test_esv2_*.py`).

What remains is for the owner (design section 13): approval, platform, allocation; then implementation of the GPU
training/scoring job, an implementation review, the timing smoke and pilot, and a freeze.

**Delivery note (2026-12-14).** The cloud session's first pushes were refused with HTTP 403 (no GitHub App access), so the
commits were also saved as a `git format-patch` series in a private artifact. Access was later restored and the branch
was pushed normally; the patch is no longer needed.

**Pipeline pass (2026-12-14, laptop session).** Implementation for PACE ICE, an independent review of the
implementation and the revised method, and the smoke's command: [ESv2_pipeline.md](ESv2_pipeline.md). What remains:
the owner's decisions listed in `ESv2_summary.md`; the freeze tag (coordinator); the smoke submission (coordinator,
`pace/research/ESv2_submit.sh smoke`, reserve 1.08 GPU-h); its readout committed to ESv2_pipeline.md before any main
submission; the owner's explicit confirmation of the pipeline pass's decision 11 at the freeze; then the owner's choice
of a main version (if any) with the measured cost.
