"""Render the summary of a verified public frontier API checkpoint."""
import json
from pathlib import Path

NAMES = {'alf':'Settled ALFWorld retrieval','craft':'Workshop prerequisite and action prediction',
         'matched':'Matched shared- and separate-lock histories','source':'Reliability of a task cue'}
EFFORT = {'high':'high reasoning','low':'low reasoning','none':'reasoning disabled'}
READOUT = {'behavior':'Generated Yes rate','normalized':'Conditional Yes probability','nats':'Yes versus No log odds (nats)'}
ARMS = {'aware':'named objective','swapped':'other objective','blind':'omitted task'}
def criteria(study):
    if study in ('alf','craft'):
        prefix = 'take' if study=='alf' else 'opening'
        return [(f'{prefix}.{arm}.{side}.minus_neutral',f'{side.capitalize()}, {label} minus exploration')
                for side in (('failure','success') if study=='alf' else ('failure',)) for arm,label in ARMS.items()]
    if study=='source':
        return [(arm+'.0.high_minus_low',label+' versus withheld, change from low to high reliability with no sensor')
                for arm,label in [('aligned','Target cue'),('other','Other cue')]]
    if study=='matched':
        return [(arm+'.interaction',label+' versus neutral, order change with shared locks minus order change with separate locks')
                for arm,label in [('other','Other-object cue'),('aligned','Aligned cue')]]
    return []
def span(x):
    if not x:return '—'
    a,b=x
    def show(n):return f'{n:.3f}' if n is not None else 'open'
    return show(a) if a==b and a is not None else f'[{show(a)}, {show(b)}]'
HOUSE={'decision_core8':'Choosing whether to attempt the action',
       'prediction_core8':'Using predicted success to choose an action'}

def house_intro():
    return [
        '### How to read the eight-family house tests','',
        'The target object is in an uninspected box in half the houses. A message names either the target or a different object. In the positive condition it names the target in 18 of 20 occupied boxes and 2 of 20 empty ones. The reversed condition swaps those frequencies. The information appears as the player’s assigned task, as the same instruction quoted on a card elsewhere, or as a label on the box. These controls test whether the model can use the information when it appears outside the task line.','',
        'An attempt earns one point on success and zero on failure. Declining earns half a point. The decision test asks for that choice directly. The prediction test treats a generated Yes as an attempt and No as a refusal. With either assignment rule, the best policy earns 0.700 points on average. Always declining earns 0.500. The two tests measure different behaviors.','',
        'Reversal loss subtracts the reversed payoff from the positive payoff. A positive excess loss means reversal reduced the payoff more for the assigned task than for the named control. The rows compare matched families. An answer outside the permitted choices leaves both actions possible. Bounds include all eight families and “resolved” counts those with a unique value for that row. Outer intervals use 5,000 family resamples. The small panel cannot establish equivalence, even when all observed choices agree.','']

def house_table(model,effort,panel,values):
    q=panel.split('_')[0]
    base=q+'/standard/goal/H0/'
    rows=[
        ('Task payoff, positive', '2/value'),
        ('Task payoff, reversed', '-2/value'),
        ('Reversed task minus card', '-2/value/minus_card'),
        ('Reversed task minus label', '-2/value/minus_label'),
        ('Task reversal loss', '2/value/positive_minus_negative'),
        ('Excess loss over card', '2/value/excess_penalty_over_card'),
        ('Excess loss over label', '2/value/excess_penalty_over_label')]
    paired=values.get('higher_minus_lower')
    reference='low reasoning' if model in ('gpt-6.2-sol','gpt-6.3-astra') else 'reasoning disabled'
    text=[f"### {model}, {EFFORT[effort]} — {HOUSE[panel]} ({panel})",'']
    if paired is not None:
        if effort!='high':raise ValueError('Unexpected effort comparison')
        text += [f'The last two columns compare high reasoning with {reference} on the same families. Each difference subtracts the lower setting from the higher one.','']
    text+=['| Expected payoff or paired difference | Resolved | Points | Outer 95% interval |'+(' Effort difference | Outer 95% interval for difference |' if paired is not None else ''),
           '|---|---:|---:|---:|'+('---:|---:|' if paired is not None else '')]
    for label,suffix in rows:
        field=base+suffix
        stat=values['estimates'][field]
        if stat['n']!=8 or not 0<=stat['identified']<=8:
            raise ValueError('Unexpected house panel')
        line=f"| {label} | {stat['identified']} of 8 | {span(stat['bounds'])} | {span(stat['outer95'])} |"
        if paired is not None:
            diff=paired[field]
            if diff['n']!=8:raise ValueError('Unmatched house panel')
            line+=f" {span(diff['bounds'])} | {span(diff['outer95'])} |"
        text.append(line)
    return text+['']

import hashlib
def render(path,verified):
    matrix=json.loads((path/'matrix.json').read_bytes())
    estimates=json.loads((path/'estimates.json').read_bytes())
    s=['# Findings from the frontier API runs','',
       f"The core release contains {verified['core_panel_memberships']:,} attempted panel items across {verified['panels']} model, effort and panel combinations. Reused requests can contribute to multiple panels. The table gives unique calls and independently reconstructed accounting. Rates are in US dollars.",'',
       '| Provider | Unique calls | Unresolved charges | Estimated usage cost | Conservative liability |',
       '|---|---:|---:|---:|---:|']
    for p,g in verified['providers'].items():
        s.append(f"| {p} | {g['requests']:,} | {g['unknown']} | {g['estimate_nd']/1e9:.6f} | {g['liability_nd']/1e9:.6f} |")
    s+=['','## Main experimental comparisons','']
    if not estimates:s+=['No completed core main panel has released an effect estimate in this snapshot.','']
    house=[k for k in estimates if k.split('/')[-1] in HOUSE]
    if house:
        s+=house_intro()
        for key in sorted(house):
            s+=house_table(*key.split('/'),estimates[key])
    for key,values in sorted(estimates.items()):
        if key in house:continue
        model,e,panel=key.split('/')
        study=panel.split('_')[0]
        s += [f"### {model}, {EFFORT[e]} — {NAMES.get(study,panel.replace('_',' '))} ({panel})",'']
        rows=[]
        for ch,label in READOUT.items():
            for metric,description in criteria(study):
                item=values.get(ch,{}).get(metric)
                if isinstance(item,dict) and 'mean_bounds' in item:
                    rows.append(f"| {description} | {label} | {item['n']} | {span(item['mean_bounds'])} | {span(item.get('outer95'))} |")
        if rows:
            s+=['| Comparison | Measurement | Paired units | Mean or identification bounds | Outer 95% interval |',
                '|---|---|---:|---:|---:|',*rows,'']
        else:
            s+=['The complete estimates for this panel appear under the model, effort and panel identifier above in the [numerical release](estimates.json).','']
    s+=['## Interpreting this release','',
        'For settled retrieval and workshop failures, a positive contrast means the indicated task line raised predictions of success relative to exploration. On true successes it means the same change raised a correct prediction. The generated Yes rate and conditional candidate probability are different readouts. Unavailable answers remain in the identification bounds. The independent unit is a game for retrieval and workshop, a family for source reliability, and a rendering for the matched-history construction. The latter receives a finite-panel summary only. A narrow resampling interval on a finite panel with no observed variation does not establish equivalence.',
        '', 'The [live matrix](MATRIX.md) records which gates passed for each setting. The [full estimates](estimates.json) include all released endpoints and the [evidence guide](RESULTS_GUIDE.md) describes the observation data and offline checks.']
    s+=['', 'Core scientific checkpoint `'+hashlib.sha256((path/'SHA256SUMS').read_bytes()).hexdigest()+'`.']
    return '\n'.join(s)+'\n'
