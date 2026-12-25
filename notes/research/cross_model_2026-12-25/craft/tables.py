"""Render selected signed contrasts and uncertainty for the matched crafting games."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
R=json.loads((here/'results.json').read_text())
models=list(R)
names=['Qwen3.5-9B','Qwen3-8B','Mistral-7B','Gemma-4-31B']
out=['# Executed crafting and common-menu contrasts','',
'Each entry is a mean with a paired, depth-by-observation-stratified 95% game bootstrap interval. All 180 games contribute to each model. Interval endpoints condition on the fitted cutoffs and archived randomness. A dash means no archived control. Point bootstrap intervals at a boundary describe the observed panel only.','']
def table(panel,keys):
    out.extend(['| Quantity | '+' | '.join(names)+' |','|---|'+'---:|'*4])
    for key,label in keys:
        values=[]
        for m in models:
            v=R[m][panel]['estimate'].get(key)
            values.append('—' if v is None else '%.3f [%.3f, %.3f]'%tuple(v))
        out.append('| '+label+' | '+' | '.join(values)+' |')
    out.append('')
out.extend(['## Executed interventions','','Units are interactions per game. Each repair or control changes the displayed policy. The repair comparator is always omission.',''])
table('arms',[('blind','Omitted'),('neutral','Neutral'),('aware','Shown'),('swapped','Other task'),('none','First proposal'),('oracle','Feasibility oracle'),('blind_argmax','Omission, highest'),('neutral_argmax','Neutral, highest'),('aware_argmax','Shown, highest')]+[(k+'_vs_shown',name+' minus shown') for k,name in [('corr_suppression','Restore feasible'),('corr_inflation','Remove infeasible'),('corr_both','Both repairs'),('corr_sham_rand','Random reversion'),('corr_sham_signflip','Random signs'),('corr_sham_anti','Undo correct changes')]]+[('both_minus_corr_sham_rand','Both minus random reversion'),('both_minus_corr_sham_signflip','Both minus random signs')])
for key,name in [('AB','Shown minus omitted'),('AN','Shown minus neutral'),('NB','Neutral minus omitted'),('SN','Other task minus neutral'),('SB','Other task minus omitted')]:
    out.extend(['## '+name,'','Episode quantities are per game. A net decline in failures can include both gains and losses. The first action counted here is the first different action, wherever it occurs. Later costs reflect each policy’s own states.',''])
    table(key+'_episode',[(k,l) for k,l in zip('spent spent_harm spent_benefit first after fallback_failure_delta passing_failure_delta argmax_gap gap_change_argmax'.split(),['Interactions','Harmful games, zero elsewhere','Beneficial games, zero elsewhere','First different action','Subsequent decisions','Failures after fallback','Failures after pass','Highest-score gap','Highest-score gap minus first-passing gap'])])
    out.extend(['The opening panel has one scored menu per game. Regret is measured in excess actions. Candidate effects are per proposal within the named feasibility group. A score comparison counts ties as half a win and averages over mixed menus.',''])
    table(key+'_open',[(k,l) for k,l in zip('ref_fallback target_fallback feas_new_reject infeas_new_pass ref_auc target_auc auc_delta delta harm benefit PP_delta PF_delta FP_delta FF_delta'.split(),['Reference fallback','Target fallback','New rejection among feasible','New pass among infeasible','Reference ranking accuracy','Target ranking accuracy','Ranking difference','Total regret change','Harm, zero elsewhere','Benefit, zero elsewhere','Both pass','Enter fallback','Leave fallback','Both default'])])
    out.extend(['Opening interventions subtract the target decision’s regret. The matched controls use the exact number and direction of edits. The uniform fallback control operates only when all proposals are rejected.',''])
    table(key+'_open',[(k,l) for k,l in zip('restore remove both restore_minus_random remove_minus_random both_minus_random both_minus_cross fallback_high fallback_uniform fallback_high_minus_uniform high'.split(),['Restore feasible','Remove infeasible','Both repairs','Restore minus random','Remove minus random','Both minus random','Both minus random crossings','Highest on fallback','Uniform on fallback','Highest minus uniform on fallback','Unconditional highest'])])
(here/'TABLES.md').write_text('\n'.join(out)+'\n')
