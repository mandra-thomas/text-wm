# Sources of the course report's figures and tables

The report draws its plots from numbers typed into the LaTeX source. Each number comes from a committed metrics file in `notes/`. Only Figure 2 is computed directly from stored per-item scores, by `fig2_score_distributions.py` in this folder, from the headline archive in `repro/`. "Recompute" below means reading the value from the metrics file. Recomputing the metrics files themselves needs the stored scores, which are public only for the headline test (see `notes/reproducing.md`).

| Report item | Source file | Keys or section |
|---|---|---|
| Table 1, two-candidate rows | `notes/rq2_confirmatory_metrics.json`; `notes/qwen_effect_audit_forensic.md` sections 3–4 | `per_model.<model>.delta_L_nats`, CI, `delta_p_pp`; standardized effect, share and flips from the forensic note's size table |
| Table 1, yes/no rows | `notes/rq1v_v2_metrics.json`; `notes/cross_model_summary.md` section 5 | yes/no goal effect; No→Yes flips |
| Figure 1 example scores | `notes/walkthroughs/01_alfworld.md` | item `t_002295` |
| Figure 2 | `repro/rq2-headline-inputs.tar.gz` | `python scripts/paper_figures/fig2_score_distributions.py runs` after unpacking |
| Figure 3 | `notes/lexsem_metrics.json.gz` | `qwen_plain.first.later`, `qwen_plain.yn.later`, `llama_chat.yn.later`: `G`, `A.numerator_nats`, `delta_nats.<sentence>` |
| Table 2 | `notes/rq2_results.md` (2×2); `notes/exploratory_results.md` (description, facts note, layout, rules); `notes/lexsem_metrics.json.gz` | as cited in the table |
| Figure 4, left | `notes/families_waveb_metrics_2026-11-26.json` (`models.<id>` and `reference.<id>`), `notes/families_metrics.json` (`models.llama3.2-3b`) | `primary_metrics.item_share_toward_yes`; Qwen3-4B and 14B from the size table in `notes/qwen_effect_audit_forensic.md` |
| Figure 4, right | same files | `standardised_effect.two_candidate`; Qwen3-4B and 14B as two-candidate nats divided by the SD of the swapped score in the forensic size table |
| Table 3 | `notes/tau_results.md`, `notes/tau_families_results.md`, `notes/textcraft_results.md`, `notes/textcraft_r2_results.md`, `notes/textcraft_r3_results.md` | primary estimates |
| Figure 5 | `notes/optionc_results.md`, `notes/decisionsim_results.md`, `notes/decisionsim_agent_results.md`, `notes/decisionsim_agent_exposure.md` | aware minus blind differences |
| Supplementary yes/no figure | `notes/qwen_effect_audit_forensic.md` size table; `notes/cross_model_summary.md` section 5 | standardized yes/no effect, No→Yes flips |
