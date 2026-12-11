# Synthetic transition systems: run record

Design: `synthetic_tsys_design.md`, frozen at the annotated tag `research-SYN-design-frozen-2026-12-11`. Times are EST.

**Before any job (2026-12-11).**
- Item files built on ICE with `wf.research.syn.build --check-frozen` (Python 3.11) are byte-identical to the local
  build (Python 3.14). SHA-256: in `wf/research/syn/frozen.json`.
- Real-tokenizer check on ICE, CPU, on a stratified sample of up to 40 items per block of the main item set: no problem
  for any of the four models; prompts are at most 877 tokens.

**Jobs.** Recorded below as they are submitted.
