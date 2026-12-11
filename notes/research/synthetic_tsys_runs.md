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

The main run is not submitted and not chained. The coordinator releases it by the rule in section 8 of the design:
`pace/research/syn_submit_main.sh main --dry-run` prints the reservation the gate computed, and
`pace/research/syn_submit_main.sh main` (or `minimal`) submits it and its analysis.
