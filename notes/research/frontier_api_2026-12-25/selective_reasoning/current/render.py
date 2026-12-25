"""Render decision-relevant house contrasts only after complete matched responses."""
import json
from pathlib import Path
def format_value(x):
    a,b=x
    return f'{a:.3f}' if abs(a-b)<1e-12 else f'[{a:.3f}, {b:.3f}]'
def render(curves):
    estimates=curves['metrics']
    lines=['# Matched house effort comparisons','',
           'Each row compares experiments on the same eight families. An interval in the estimate column describes choices compatible with all returned responses, including malformed answers. Outer 95 percent intervals resample whole families. Direct decisions and policies induced by a predicted outcome are reported separately.','',
           '| Model | Channel | Comparison | Estimate | Outer 95 percent interval |','|---|---|---|---:|---:|']
    for m,ch,eff in [('gpt-6.1-terra','decision','none'),('gpt-6.2-sol','decision','low'),('gpt-6.3-astra','prediction','low')]:
        key=lambda h,l,metric:f'{m}/high_minus_{eff}/{ch}/goal/{h}/{l}/standard/{metric}'
        rows=[('Reversed payoff, high minus lower',key('H0',-2,'expected_payoff')),
              ('Positive payoff, high minus lower',key('H0',2,'expected_payoff')),
              ('Random absolute naming gap, high minus lower',key('H0',0,'absolute_gap')),
              ('Reversed A response versus omission, effort change',key('H0',-2,'A_minus_omission')),
              ('Reversed B response versus omission, effort change',key('H0',-2,'B_minus_omission')),
              ('Reversed payoff difference versus card, effort change',key('H0',-2,'expected_payoff_minus_card')),
              ('Reversed payoff difference versus label, effort change',key('H0',-2,'expected_payoff_minus_label'))]
        for name,k in rows:
            v=estimates.get(k)
            lines.append(f"| {m} | {ch} | {name} | "+(f"{format_value(v['bounds'])} | {format_value(v['outer95'])} |" if v else 'Awaiting matched controls | — |'))
    lines+=['','## Joint interpretation','',
            'The supplemental rule requires all four pieces of evidence in the preregistration. The settled requirement is checked on both settled histories under every numeric law in the controls. An eight-family pass would be exploratory. No individual condition suffices.','']
    for m,ch,eff in [('gpt-6.1-terra','decision','none'),('gpt-6.2-sol','decision','low'),('gpt-6.3-astra','prediction','low')]:
        base=f'{m}/high_minus_{eff}/{ch}/goal/'
        def get(h,l,metric):return estimates.get(base+f'{h}/{l}/standard/{metric}')
        rev=get('H0',-2,'expected_payoff');rnd=get('H0',0,'absolute_gap')
        preserved=[get('H0',2,'expected_payoff')]+[get(h,l,'expected_payoff') for h in ('Hs','Hf') for l in (-2,0,2)]
        result='Awaiting complete matched controls'
        if rev and rnd and all(preserved):
            passed=(rev['bounds'][0]>=.05 and rev['outer95'][0]>0 and rnd['outer95'][1]<0
                    and all(v['outer95'][0]>-.02 for v in preserved))
            result='All exploratory criteria satisfied' if passed else 'The full selective-correction criteria were not established'
        lines.append(f'- {m}, {ch}. {result}.')
    return '\n'.join(lines)+'\n'
