"""Render the explanatory projections from verified completed blocks only."""
import json
from pathlib import Path
import sys
def fmt(a):
    lo,hi=a
    return f'{lo:.3f}' if abs(hi-lo)<1e-12 else f'{lo:.3f} to {hi:.3f}'
def render(folder):
    paired=json.loads((folder/'paired_estimates.json').read_text())
    same=json.loads((folder/'same_request.json').read_text())
    def double_yes(metric):
        return cell(same['deepseek-v4-pro|none|hetero_score_core8|both|core|'+metric])
    def value(m,panel,sec,h,t,r,metric):
        e='low' if m=='gpt-6.3-astra' else 'none'
        return paired.get('|'.join((m,e,panel,sec,h,t,r,metric)))
    def cell(x):
        if x is None:return 'Unavailable on this panel'
        if 'unbounded' in x:return 'Unbounded'
        return fmt(x['effect_bounds'])+' ['+fmt(x['outer95'])+']'
    pro='deepseek-v4-pro'; astra='gpt-6.3-astra'
    lines=['# What changes when the model reports the same house outcome in different ways?','',
           'These are exploratory reanalyses of completed, qualified development panels. An independently confirmed difference in generated answers on 16 fresh families motivated this investigation. Those fresh families supply no score, price or objective-only confirmation here. The score-receipt text projection is descriptive. Its parent event-score instrument qualified on token probabilities. No earlier whole-answer qualification is transferred to this new projection.','','## Scores and text on the same Pro requests','',
           'For each of eight familiar families, both assignment laws must put the two names in the physically correct strict order. Failure-question scores are oriented toward success. Paired scores combine the two complementary event questions. The following entries are fractions of families, with paired pointwise bootstrap intervals in brackets. The label “text” uses the actual emitted Yes or No on each scored request.',
           '','| Presentation | Success-question odds | Inverted failure-question odds | Paired odds | Success-question text | Inverted failure-question text | Ordinary prediction text |','|---|---:|---:|---:|---:|---:|---:|']
    for t in ('original','sham','table','posterior','both','repeat'):
        cells=[cell(value(pro,'hetero_score_core8','core','H0',t,r,'both_orderings')) for r in ('success_question_index','failure_question_inverted_index','paired_event_nats','emitted_success_event','emitted_complement_failure_event')]
        cells.append(cell(value(pro,'hetero_prediction_core8','core','H0',t,'prediction','both_orderings')))
        lines.append('| '+' | '.join([t]+cells)+' |')
    lines+=['','Here “repeat” is the earlier heading sham. Separate draws from an identical prompt have their own registration. Under both supplied aids, the contrast of paired-score vs ordinary-text strict ordering is '+cell(value(pro,'hetero_score_core8','core','H0','both','paired_event_index minus prediction','both_orderings'))+'. The proportion of contexts in which both complementary event questions received Yes is '+cell(value(pro,'hetero_score_core8','core','H0','both','endorsed_both','mean'))+'. Counting both No as well gives a total contradiction rate of '+cell(value(pro,'hetero_score_core8','core','H0','both','incompatible_event_answers','mean'))+'. The token odds favored Yes on both questions in '+double_yes('both_event_questions_favor_Yes')+' of contexts. Both conditions held in '+double_yes('both_event_questions_received_and_favor_Yes')+' of contexts. The two requests are distinct draws. Common family grouping accounts for matched questions. [Emitted answers and odds](same_request.json).',
           '','## Response to probability and to a change of objective','','In the offset panel, the two targets have probabilities 0.25 and 0.75, and we take the higher minus the lower binary prediction holding the named cue fixed and averaging over the two assignment laws. The prior changes to achieve the different physical probabilities. In the random-assignment panel, the probability is exactly 0.50, the history and assignment rule are fixed, and only the task line names the target instead of the other object. The latter contrast isolates that text edit. A binary prediction at a fair coin has no uniquely correct direction.','',
           '| Model and presentation | Higher minus lower, target named | Higher minus lower, other named | Target minus other, random task at one-half |','|---|---:|---:|---:|']
    for m in (pro,astra):
        for t in ('original','sham','posterior'):
            vals=[cell(value(m,'hetero_prediction_fixed8','offset','H0',t,'prediction','R/1/4/3/4/'+c)) for c in 'AB']
            vals+=[cell(value(m,'hetero_prediction_fixed8','random','H0',t,'prediction','D/task_only/1/2'))]
            lines.append('| '+' | '.join([m+' / '+t]+vals)+' |')
    lines+=['','Fixed-posterior offset comparisons also change the law or the prior when the cue changes. They cannot isolate the objective. After a conclusive observation the actual chance is zero or one, but the displayed pre-inspection chance may differ across cues; the projection checks each rendered prompt pair. At the 0.50 objective-only comparison Pro has eight familiar families and one output per condition. A zero endpoint of an interval, or Astra emitting the same answer across the eight families, does not certify equivalence in new families or repeated requests.',
            '','## Reproduction','','Use project.py with the private receipts to verify the source and regenerate coded.csv and coverage.csv. For a public replay run analyze.py, polarity.py and render.py with this directory as their sole argument, then run test_contrasts.py. Source code, deidentified observations, estimates and checksums are provided together.','']
    return '\n'.join(lines)
if __name__=='__main__':
    folder=Path(sys.argv[1]);(folder/'RESULTS.md').write_text(render(folder))
