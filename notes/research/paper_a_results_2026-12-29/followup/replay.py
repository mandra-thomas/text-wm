"""Check the paired response and numerical sensitivity tables using the anonymous release."""
import gzip,json,statistics,math
from collections import defaultdict
from pathlib import Path
root=Path(__file__).resolve().parent
def read(model,tag):return json.load(gzip.open(root/(model+'-'+tag+'.json.gz')))
def sign(x):return int(x>0)-int(x<0)
def compare(rows):
 d=defaultdict(dict)
 for r in rows:
    if r['rule']==10:continue
    key=(r['i'],r.get('goal'),r.get('question'),r.get('mapping',r.get('variant')),r['rule'])
    z=(r['precision'],r['first'],r.get('entry'),r['cue'],r['pol'])
    assert z not in d[key]
    d[key][z]=r['logits'][0]-r['logits'][1]
 out={}
 for mode in ['individual','averaged']:
    pairs=[]
    for k,v in d.items():
        orders=sorted(set((x[1],x[2]) for x in v))
        assert len(v)==8*len(orders)
        def gap(p,o,e):
            def score(c):return (v[p,o,e,c,'s']-v[p,o,e,c,'f'])/2
            return score('A')-score('B')
        g=[[gap(p,o,e) for p in ['bf16','fp32']] for o,e in orders]
        pairs.extend(g if mode=='individual' else [list(map(statistics.mean,zip(*g)))])
    out[mode]=dict(n=len(pairs),changed=sum(sign(x)!=sign(y) for x,y in pairs),flips=sum(x*y<0 for x,y in pairs),ties_gained=sum(x!=0 and y==0 for x,y in pairs),ties_resolved=sum(x==0 and y!=0 for x,y in pairs))
 return out
def main():
 result={}
 for m in ['gemma','qwen']:
    z=read(m,'external');u=z['native'];b=z['immediate']
    assert len(z['candidates'])==110 and all(v['available'] and not v['truncated'] and v['answer'] in ['Yes','No'] for _,v in z['candidates'].values())
    assert all(abs(sum(map(math.exp,v['logprobs']))-v['mass'])<2e-5 for pair in z['candidates'].values() for v in pair)
    o=result[m]={};o['external']={}
    for name,w in [('immediate',b),('native',u)]:
        a=w['search'];assert len(a)==10 and len({v['cluster'] for v in a})==5
        o['external'][name]={k:statistics.mean(r[k] for r in a) for k in a[0] if k.endswith('_hit')}
        for k,t in o['external'][name].items():assert abs(t-w['groups']['search'][k]['mean'])<1e-8
    o['five_goals']=compare(read(m,'idle28')+read(m,'addendum28'))
    if (root/(m+'-hp29.json.gz')).exists():
        for arm in ['precision','exchange']:o[arm]=compare([r for r in read(m,'hp29') if r['arm']==arm])
 (root/'metrics.json').write_text(json.dumps(result,sort_keys=True,indent=1)+'\n')
if __name__=='__main__':main()
