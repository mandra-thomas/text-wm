"""Render human-readable tables from metrics.json."""
from analyze import HERE, ARMS, TIERS, LAWS, READS, load, sys, Path
path=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
m=load(path/'metrics.json')
cuts=load(HERE/'frozen.json')['common_increasing']
def table(head,rows):
    print('| '+' | '.join(head)+' |')
    print('| '+' | '.join('---' for _ in head)+' |')
    for row in rows:print('| '+' | '.join(map(str,row))+' |')
    print()
def fmt(x):return f'{x:.5f}'
def bounds(x,n=None):
    a,b=x['mean'];fn=(lambda v:str(round(n*v))) if n else fmt
    return fn(a) if abs(a-b)<1e-12 else fn(a)+' to '+fn(b)
def interval(x):return bounds(x)+' ['+', '.join(map(fmt,x['outer95']))+']'
def cv(z):return fmt(z['value'])+' ['+', '.join(map(fmt,z['outer95']))+']'
print("""# Tables for the Pro posterior analysis

The format control is called sham in the data. Repeat changes its heading. Both means table and supplied posterior together. Each group uses the named families only. Counts in the order and split tables have one denominator per row, the number of families in the group. The first score combines the two event wordings. Inverted failure negates failure log odds or reverses a binary answer. Generated answers on the score requests and separate ordinary forecasts have no fitted rule here. Their pass counts require four correct answers. Ambiguous answers are counted under every possible binary completion.

Square brackets contain outer 95 percent intervals from paired family resampling. For a score cutoff, a correct split attempts only on the profitable cue. A wrong split does the opposite. The remaining possibilities are two declines or two attempts.
""")
print('## Retrospective transfer from eight to sixteen\n')
rows=[]
for t in ARMS:
    a=m['transfer'][t][t]
    rows.append([t,cuts[t]['cutoff'],fmt(cuts[t]['development_value']),*[interval(a[l]['value']) for l in (*LAWS,'common')],bounds(a['joint_split'],16)])
table(['Fit and test format','Frozen cutoff','Training mean','Favorable','Reversed','Equal laws','Joint splits'],rows)
print('Each row below fixes the training format. Each column changes the evaluation format. Each cell is mean payoff across both laws on the sixteen additional families. No cutoff is refitted.\n')
table(['Fit format',*ARMS],[[t,*[f"{m['transfer'][t][k]['common']['value']['mean'][0]:.5f}" for k in ARMS]]for t in ARMS])
for tier,ids in TIERS.items():
    n=len(ids);r=m['tiers'][tier];b=r['readouts']['balanced'];e=b['estimates']
    print('## '+{'original8':'Original eight','additional16':'Additional sixteen','cumulative24':'Pooled twenty-four'}[tier]+'\n')
    print('### Orders, decisions at zero and candidate mass\n')
    table(['Format','Favorable order','Reversed order','Joint order','Joint split','Min mass','Median mass'],
     [[t,*[bounds(e[t][k],n) for k in ['favorable_ordered','reversed_ordered','joint','joint_split']],*[f"{r['candidate_mass'][t]['both'][k]:.6f}" for k in ['minimum','median']]] for t in ARMS])
    table(['Format','Law','Correct split','Wrong split','Decline both','Attempt both','Zero payoff','Best increasing','Held-out increasing','Best decreasing','Held-out decreasing'],
      [[t,l,*[bounds(e[t][l+'_'+k],n) for k in ('split_correct','split_wrong','both_decline','both_attempt')],interval(e[t][l+'_payoff']),
        *[x for side in ('increasing','decreasing') for a in [b['policies'][t][l][side]] for x in (fmt(a['ceiling']),cv(a['heldout']))]] for t in ARMS for l in LAWS])
    print('### Reversed loss decomposition\n')
    table(['Format','Family cutoffs','Common cutoff','Zero','Order loss','Incompatibility','Placement','Total regret'],
      [[t,*[fmt(b['policies'][t]['reversed_decomposition'][k]) for k in ('pair','common','zero','ordering_loss','incompatibility_loss','placement_loss','regret')]] for t in ARMS])
    print('### Joint orders or four-answer passes by measurement\n')
    table(['Format','Combined','Success','Inverted failure','Generated success','Generated inverted failure','Ordinary'],
      [[t,*[bounds(r['readouts'][name]['estimates'][t]['joint'],n) for name in READS]] for t in ARMS])
    print('### Paired score changes and individual formats\n')
    table(['Format or contrast','Persistent gap','Reversal response','Minimum margin','Joint order rate','Favorable payoff','Reversed payoff'],
     [[t,*[interval(e[t][k]) for k in ('persistent','responsive','margin','joint','favorable_payoff','reversed_payoff')]] for t in [*ARMS,*sorted(set(e)-set(ARMS))]])
print('## Selective recovery on the original eight\n')
for name in ['balanced','ordinary']:
    print('### '+('Combined event score' if name=='balanced' else 'Ordinary forecast')+'\n')
    rows=[]
    for t in ('table','posterior','both'):
        for ref in ['original','sham']:
            v=m['tiers']['original8']['readouts'][name]['selectivity'][t][ref]
            rows.append([t+' minus '+ref,*[interval(v['changes'][k])for k in ('reversed_payoff','favorable_payoff','random_abs','settled_success','settled_failure')],
                ', '.join(k.replace('_',' ') for k in v['failed']) or 'None'])
    table(['Contrast','Reversed','Favorable','Random absolute gap','Settled success','Settled failure','Criteria missed'],rows)
