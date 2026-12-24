"""Resolve pinned study notes and verify the residual-dependence example. Run inside git."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import csv, json, subprocess
here=Path(__file__).resolve().parent
sources="""69966139 evidence_processing_2026-12-23/DESIGN.md
2165a7a3 eproc_extension_execution_2026-12-24/README.md
834e26e7 explanatory_followup_2026-12-24/eproc/PROTOCOL.md explanatory_followup_2026-12-24/eproc/REPORT.md explanatory_followup_2026-12-24/source/MATCHED_SOURCE.md explanatory_followup_2026-12-24/ASSESSMENT.md
9312cb83 conditional_campaign_2026-12-23/evidence_coordination.md conditional_campaign_2026-12-23/downstream_plan.md conditional_campaign_2026-12-23/source_and_mitigation.md
211a0d51 conditional_campaign_2026-12-23/evidence_coordination.md
68cb409c source_role_2026-12-24/PROTOCOL.md
c7396ce2 sgu_screen_2026-12-24/PROTOCOL.md
217ac6eb conditional_execution_results_2026-12-24.md ced_craft_2026-12-24/protocol.md ced_craft_2026-12-24/RESULTS.md stamp_cost_check_2026-12-24/DESIGN.md source_role_2026-12-24/PROTOCOL.md sgu_screen_2026-12-24/PROTOCOL.md
88b24f66 CSA_results.md
70af2d20 paperA_cpu/designs/ADR_OOS_protocol.md
928b0527 paperA_cpu/designs/ADR_action_dependent_relevance.md paperA_cpu/ADR_Qwen35_results_2026-12-24.md
3bcbf97e paperA_cpu/designs/FACT_factorized_mitigation.md
338795c1 harm_causal_results.md
9f3d9bd4 HCX_results_2026-12-16.md
86f97710 CALPLAN_2026-12-15.md
6b5f09e8 DS/transplant/design.md DS/transplant_results.md
0f208e3f DS/10_dscl_design.md DS/11_paperA_final_downstream_report.md
d3703a68 paperA_cpu/designs/QFL_question_free_closed_loop.md paperA_cpu/QFL_development_results_2026-12-24.md
6c4a1144 W8LM_design.md W8LM_results.md
89ee91cf W8_planner_design.md W8b_results.md
fce9fde2 structural_measurement_2026-12-23/README.md
094c8877 RO_results_2026-12-15.md
7e8a1532 agent_harm_design.md
d058eb5e program_audit_2026-12-23/experiment_matrix.md
8a6fffad selective_mitigation_2026-12-24/REPRODUCTION.md
429dd53b heterogeneous_evidence_2026-12-24/ASSESSMENT.md heterogeneous_evidence_2026-12-24/PAPER_B_AUDIT.md heterogeneous_evidence_2026-12-24/LS_RESULTS.md heterogeneous_evidence_2026-12-24/TECHNICAL_PROTOCOL.md"""
def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()
out=[]
for row in sources.splitlines():
    ref,*paths=row.split()
    for suffix in paths:
        path='notes/research/'+suffix
        out.append([ref,git('rev-parse','--verify',ref+'^{commit}'),path,git('rev-parse','--verify',ref+':'+path)])
for ref,path in [('b3ad5ea8c','notes/decisionsim_agent_results.md'),('b3ad5ea8c','notes/decisionsim_results.md'),('485c01259','notes/decisionsim_agent_exposure.md')]:
    out.append([ref,git('rev-parse','--verify',ref+'^{commit}'),path,git('rev-parse','--verify',ref+':'+path)])
with (here/'sources.tsv').open('w') as f:
    writer=csv.writer(f,delimiter='\t',lineterminator='\n')
    writer.writerows([['reference','commit','path','blob'],*out])
for key in ['evidence_coordination.md','sgu_screen_2026-12-24/PROTOCOL.md','source_role_2026-12-24/PROTOCOL.md']:
    assert len({r[3] for r in out if r[2].endswith(key)})==1
# Restrict to neutral-correct, unique-best A. Central named margin after fitted shifts is 1/2.
couplings={'same':[(-1,-1),(1,1)],'independent':list(product((-1,1),repeat=2)),'opposite':[(-1,1),(1,-1)]}
summary={}
for name,pairs in couplings.items():
    for k in [0,1]:
        assert all(F(sum(row[k]==s for row in pairs),len(pairs))==F(1,2) for s in [-1,1])
    p=F(sum(F(1,2)+a-b<0 for a,b in pairs),len(pairs))
    summary[name]={'harm_probability':float(p),'excess_expected_brier_under_independent_prediction':float((p-F(1,4))**2)}
assert [v['harm_probability'] for v in summary.values()]==[0,.25,.5]
(here/'dependence.json').write_text(json.dumps(summary,indent=2)+'\n')
print(len(out),'pinned documents and',len(couplings),'couplings verified')
