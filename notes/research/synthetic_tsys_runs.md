# Synthetic transition systems: run record

Design: `synthetic_tsys_design.md`, frozen at the annotated tag `research-SYN-design-frozen-2026-12-11`. Times are EST.

**Before any job (2026-12-11).**
- Item files built on ICE with `wf.research.syn.build --check-frozen` (Python 3.11) are byte-identical to the local
  build (Python 3.14). SHA-256: in `wf/research/syn/frozen.json`.
- Real-tokenizer check on ICE, CPU, on a stratified sample of up to 40 items per block of the main item set: no problem
  for any of the four models; prompts are at most 877 tokens.

**Jobs.** Recorded below as they are submitted.

| Job | What | Command | Submitted | Limits and dependencies |
|---|---|---|---|---|
| 7688584 (`SYN-pilot`) | the competence pilot for the four models, then the gate (`gates/gate.json`, `gates/pilot_report.md`) | `pace/research/syn_submit_pilot.sh` from the ICE checkout at the tag (commit 0fce787) | 2026-12-11, about 06:01 | one L40S, `-t 0:45`, nice 600, no dependency; 0.75 GPU-h reserved in the shared ledger beforehand |

| 7689296 (`SYN-tests`) | the test suite of the D-SYN1 commit (bfca741) on ICE CPU, in a scratch clone | `sbatch --wrap` | 2026-12-11 | no GPU; 44 passed, 1 failed: the made-up-word check, against ICE's larger word list (see D-SYN1; a test-only change) |

**Checkout.** `SYN/code` stays at the original tag until job 7688584, and any retry of it, has finished. Before any main
run, move it to `research-SYN-design-frozen-2026-12-11-r1` (deviation D-SYN1):
`cd /storage/ice1/2/1/gmat3/research/SYN/code && git fetch /storage/ice1/2/1/gmat3/research/SYN/tmp/r1.bundle
'refs/tags/*:refs/tags/*' && git checkout -q research-SYN-design-frozen-2026-12-11-r1`.

The main run is not submitted and not chained. The coordinator releases it by the rule in section 8 of the design:
`pace/research/syn_submit_main.sh main --dry-run` prints the reservation the gate computed, and
`pace/research/syn_submit_main.sh main` (or `minimal`) submits it and its analysis.

**Outcome (2026-12-11/12).**
- Job 7688584 completed (15:37 to 15:56 EST, one L40S, 19 min). Gate: `"pass": false`, "competence gate failed (scientific;
  final, no bypass)"; infrastructure checks passed. No model passes the D2 cells. Readout: `synthetic_tsys_pilot_results.md`.
- The main run is not released. No retry (the failure is scientific).
- The ICE checkout was moved to the `-r1` tag after the pilot finished. The CPU analysis job 7702271 (7 s) wrote
  `analysis/report.md`, `metrics.json` and `SHA256SUMS`, which state that the gate failed and that no main scores exist.
