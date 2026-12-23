# ADR parameters addendum

Fixed after the design freeze tag (`research-ADR-action-dependent-relevance-design-frozen-2026-12-23`) and before any smoke job. The design is `ADR_action_dependent_relevance.md` in this folder. The two parameter lines below are the only lines the scorer and the job scripts read.

- `CARD_80GB`: `H100`
- `QUEUE_ORDER`: `qwen3-8b, qwen3.5-9b, gemma4-31b-it, qwen3.8-27b, mistral-7b-v0.3`

## Pre-freeze token checks (recorded facts)

The cluster token check (`pace/ADR_tokcheck.sbatch`, CPU, offline from the shared cache) passed for the two models that needed it. G-TOK passes for all 14 code letters, each with a single stable natural form and its leading-space alternative.

- Mistral-7B-Instruct-v0.3 at revision c170c708c41dac9275d15a8fff4eca08d52bab71: the system text lands in the last user turn (after the last `[INST]`, before `[/INST]`); mean prompt length 449.0 tokens (max 489). Record `tokcheck_mistral.json`, SHA-256 7f8eeb26b1c717b4b9e3503c75efb16b098deb16a1229b1cc9e15ed519ec580a.
- Qwen3-8B at revision b968826d9c46dd6066d109eabc6255188de91218: system text in the system turn; mean prompt length 419.1 tokens (max 462), identical to the design-time proxy. Record `tokcheck_qwen3-8b.json`, SHA-256 dcd97e0c4401d446110a9b53570b44e0cc476a990677406f93be03fb76dd303d.
- Gemma-4-31B-it at revision 842da3794eaa0b77d5f08bae87a17459d91ff475 (non-gating record): the scored Gemma prompt (its own template under the LS pins, with the empty thought channel) equals the design-time token-check string on every sampled prompt; mean prompt length 423.3 tokens (max 459). Record `tokcheck_gemma4-31b-it.json`, SHA-256 8de1534bd3122fb41a2e4d156b71bf55a515b624709def82d525f80e66d089e8.

The measured Mistral length (449 tokens) is below the roughly 466-token prompts whose pace the cost projection uses, so its length ratio is about 0.96; the ratio is floored at 1, and the projection is unchanged.

A model refused by G-TOK on the dev stage has no dev completion record, so the analysis command refuses it; its table row comes from its status marker ("not assessable (refused: tokenization)").

## Frozen analysis call

    python -m wf.research.adr.analysis --model <m> --root <ADR>/scores --out <json>

one call per model, with the models reported separately.
