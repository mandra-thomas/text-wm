from relevance import *
import re
def final(v):
 if not v['terminated']:return ''
 s=(v['visible'] or '').strip()
 if s in ('X','Y'):return s
 match=re.search(r'(?:^|\n)Answer: ([XY])\Z',s)
 return match[1] if match and s.count('Answer:')==1 else ''
def native(data,prior):
 S=Stats();index={z['id']:z for z in prior}
 passed=defaultdict(list)
 for z in prior:
    if z['p']=='q1b':passed[z['h'],z['f'],z['l'],z['x']].append(z['y']==z['r'])
 assert len(passed)==128 and all(len(a)==2 for a in passed.values())
 for u in data:
    z=index[u['id']];assert z['token']==u['short_token']!=u['token']
    b=z['h']//4;f=z['f'];r=z['r'];old=z['y']
    assert old in signs
    cat='bare' if not z['m'] else 'agreement' if z['m']==r else 'conflict'
    for sub,keep in [('all',True),('bare_pass',all(passed[z['h'],f,z['l'],z['x']]))]:
        def add(name,val,eligible=True):S.add(b,f,sub,cat,name,val,keep and eligible)
        for key in ['literal','final']:
            y=u[key];add(key,y==r);add(key+'_invalid',y is None)
            add(key+'_wrong_to_correct',y==r,old==-r);add(key+'_correct_to_wrong',y==-r,old==r)
            add(key+'_correct_to_invalid',y is None,old==r);add(key+'_failed_to_recover',y!=r,old==-r)
        add('immediate',old==r);add('truncated',u['truncated']);add('tokens',u['tokens']);add('generation_seconds',u['seconds'])
 return S
