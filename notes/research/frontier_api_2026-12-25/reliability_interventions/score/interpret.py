"""Render scientific observations available at this checkpoint without a generated narrative."""
from pathlib import Path
import json

def read(p):return json.loads(p.read_bytes())
def interval(x):return ' to '.join(f'{v:.3f}' if isinstance(v,(int,float)) else str(v) for v in x)
def render(live,states,plan):
    lines=['','## What the completed panels identify','']
    n=0
    for state,job in zip(states,plan['jobs']):
        if state['state']!='analyzed':continue
        m,e,ch,stage=(state[k] for k in ('model','effort','channel','stage'))
        d=read(live/m/e/(job['name']+'.summary.json'))
        subject=f'{m}, {e} effort, {ch}'
        if ch=='diagnostic':
            lines.append(f"- {subject}. On separate comprehension questions it answered {d['law']['correct']} of eight law questions and {d['posterior']['correct']} of eight posterior questions correctly.");n+=1
        elif stage=='pilot' and ch=='score':
            c=d['calibration'];lines.append(f"- {subject}. The first-position instrument {'passed' if d['gate']['score'] else 'failed'} its new screen with {c['exact']} of 96 exact pairs. The settled success, settled failure and evidence-use checks passed in {c['settled_success']}, {c['settled_failure']} and {c['use_evidence']} of twelve families.");n+=1
        elif stage=='pilot':
            v=d['pilot']['readout'];c=d['pilot'];law=c['law'];post=c['posterior']
            lines.append(f"- {subject}. The readout {'passed' if d['gate']['behavior'] else 'failed'} with {v['valid']} of 24 valid practice answers and {v['truncated']} truncated. Separately it answered {law['yes']+law['no']} of eight law questions and {post['yes']+post['no']} of eight posterior questions correctly.");n+=1
        elif stage in ('core8','to24'):
            for t in ('table','posterior','both'):
                if ch=='score':
                    summaries=(d['cumulative_24'] if stage=='to24' else d)['summaries']
                    gap=summaries[f'core|{t} minus sham|H0|both|1/2|M']['mean']
                    payoff=summaries[f'core|{t} minus sham|H0|-2|1/2|payoff']['outer95']
                else:
                    summaries=d['stages'][stage]['metrics']
                    gap=summaries[t+'.minus_sham.M']['bounds'] if t+'.minus_sham.M' in summaries else None
                    payoff=summaries[t+'.minus_sham.reversed_value']['outer95']
                detail=(' The mean reversal-margin change was '+interval(gap)+'.') if gap is not None else ''
                lines.append(f"- {subject}, {stage}, {t} versus sham. The paired outer 95% interval for reversed payoff change was {interval(payoff)}.{detail}");n+=1
        elif ch!='score' and stage=='fixed8':
            winners=[t for t,v in d['stages'][stage]['tests'].items() if v['selective']]
            msg=', '.join(winners) if winners else 'none'
            lines.append(f'- {subject}. Formats meeting the full selective-recovery rule on eight families: {msg}. This rule includes preservation of favorable and settled value.');n+=1
    if n==0:lines+=['Qualification is pending. No intervention effect can yet be estimated.']
    lines+=['','Comprehension and readout qualification use disjoint questions. A successful response to an isolated diagnostic does not establish the posterior used on a later trial. Distinguish the paired effect of a rendering from the cause of that effect. The second sham changes a heading and does not measure within-prompt sampling variance.']
    return lines
