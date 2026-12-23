# Claim to evidence

Status values: `frozen` (published metrics, not re-adjudicated), `reanalysis` (recomputed here on previously inspected games), `identity` (checked residual), `diagnostic` (uses `works` or `useful`), `not assessable` (failed gate, not bypassed), `unsupported`.

| Claim | Status | Source | Limit |
|---|---|---|---|
| DepDAG pv10 aware−blind fail: Mistral `+0.080`, Qwen3-8B `−0.347`, Qwen3.5-9B `+0.507` [0.333, 0.680], Gemma `−0.140` | frozen | `dsq_depdag/metrics.json`. Recomputed, 40/40 within 1e-4 | Fixed trajectory, not closed loop |
| Margin-to-tau does not explain the Qwen3.5-9B DepDAG harm | frozen | `hx/report.md` §2, §9. Even half `+0.423` | Do not retune 0.5 nat |
| Qwen3.5-9B pv10 fail gap by class: fallback `+0.453`, inflation `+0.220`, suppression `+0.187`, other `−0.353` | reanalysis | `decision/metrics.json`. Counts match HX (386; 86/39/183/78; harm 129/benefit 53) | Class priority was predeclared. Contributions are an identity, not a mechanism license |
| pv20 classes, previously missing: fallback 15, inflation 42, suppression 80, other 100; fail/ep `+0.087/+0.253/+0.067/−0.487`; net `−0.080` | reanalysis | `decision/metrics.json` | Sign agreement of classes on odd and even halves is stability, not prospective confirmation |
| Chosen-pair margin and class-mean margin have opposite signs on 105/386 Qwen3.5-9B pv10 changes (`r = 0.17`) | reanalysis | `decision/metrics.json` | Does not resurrect the rule |
| Crossing rates are useful-enriched, as the band was (Qwen3.5-9B useful 0.295 vs failing 0.096) | reanalysis | `decision/metrics.json` | Explains why swapping band for crossing would not have predicted harm |
| Neutral−blind pv10 fail, Qwen3.5-9B `−0.053`; Qwen3-8B `−0.407` | frozen, recomputed | `decision/report.md` matches published | Aware−blind is not the neutral contrast |
| Withlist regret is missing on 3114/6325 confirmatory candidates | reanalysis | `repro_audit.json` | Regret was not imputed. Fail endpoint only |
| Qual and confirmatory blind scores differ for Mistral (981/2005, median 0.094 nat) and Qwen3-8B (1964/2005, median 0.297). Confirmatory copy matches frozen tau | reanalysis | `repro_audit.json` | Do not refit tau from the qual directory |
| DS-CL steps aware−blind: Qwen3.5-9B `+2.678`, Mistral `−0.222`, Qwen3-8B `−2.017` with aware−neutral `+1.011`, Gemma `+0.089` | frozen | `dscl_depdag/metrics.json`. Recomputed within 1e-3 | All four pass `blind < none` |
| Under topdown, step gap equals fail gap (residual 0). `opt_steps` is initial cost-to-go | identity | `closedloop/metrics.json`, `review_round1.md` | Holds because every confirmatory episode is won and no success exceeds task length |
| Qwen3.5-9B topdown fallback `+4.456` steps/ep; useful rejections 3.74 → 15.68; recovery 0.717 → 0.555 | reanalysis | `closedloop/metrics.json` | Descriptive on the executed trace |
| Depth gap `+1.97/+2.38/+3.68`; per blind step `+0.36/+0.28/+0.30`; rate term larger than decision-count term at each depth | reanalysis | `closedloop/metrics.json` | Accounting identity on ratios of means. Not a scaling law. Qwen3-8B decision-count term is negative |
| DS-CL-LLM steps `−0.133` [−1.133, +0.859]; gate failed | not assessable | `dscl_llm_depdag/metrics.json` | Do not cite as a null effect on steps |
| DS-CL-LLM fails `+0.958`, unnecessary `−0.992`. Useful proposals 6.83 vs 6.47 | frozen secondary; reanalysis of proposals | `dscl_llm_depdag/metrics.json`, `closedloop/metrics.json` | Secondary endpoints. Arithmetic cancellation is not mediation. Upper CI `+1.734` vs `+1.725` is Monte Carlo, same point estimate |
| Opposition of fails and unnecessary actions is absent under topdown and incomplete inside the LLM cells (same sign on history-only depth 2 and 3) | reanalysis | `closedloop/metrics.json` | Cross-proposer comparison is confounded |
| Margin-edit splice (same edit as closed loop): Qwen3.5-9B fail, all suppressed feasible `−0.693` vs sham `−0.254`; inflated failures `−0.280` vs sham `−0.077`. The raw copy at the aware tau (suppressed useful `−0.040`) leaves 296 of 338 restored candidates rejected and is not a test of suppression | diagnostic, post hoc | `margin_edit/metrics.json`, `interventions/metrics.json` | Fixed trajectory only. Same direction as closed-loop `corr_supp` (corrected 23 Dec) |
| Closed-loop replay of those splices | unsupported | Traces store scores on the realized path | Needs new inference. See `gpu_remaining.md` |
| House D1 and withlist transfer of margin-to-tau | frozen | `hx/report.md` §7 | "No withlist harm" failed for three models. House intervals contain 0 except Mistral `+0.075`, below SESOI 0.15 |
| DS-R competence gate | not assessable | `08_dsr_results.md` | 7/7 models fail G1. Not a null |
| Universal harm, or a scaling law across the four checkpoints | unsupported | Gemma pv10 and closed-loop gaps are near zero or negative | Report models separately |

Populations already inspected before this note: DepDAG qual, DepDAG confirmatory including the even half, house D1, withlist, DS-CL aggregates, DS-CL-LLM aggregates. Development used here for description only: DepDAG qual, and closed-loop development seed 20261219 for the unnecessary-action definition. No untouched prospective sample was available.
