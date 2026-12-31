"""One model at a time. Repeated presentations contribute to the same block."""
import numpy as np
from collections import defaultdict, Counter
from pathlib import Path
import json,gzip,csv
def analyze(rows,links):
 stats=defaultdict(lambda:np.zeros((16,2),np.int64))
 def add(f,b,sub,p,metric,v):
    for fmt in ([f,'both'] if f!='probe' else [f]):
        z=stats[fmt,sub,p,metric][b];z[0]+=int(v);z[1]+=1
 obs={v['id']:v for v in rows}
 assert len(obs)==len(rows)==len({v['token'] for v in rows})
 def index(v):return v['p'],v['f'],v['h'],v['l'],v['x'],v['r'],v['d'],v['m'] or v['perm']
 lookup={index(v):v for v in rows if v['p'][0]=='q'}
 assert len(lookup)==sum(v['p'][0]=='q' for v in rows)
 panels=Counter(v['p'] for v in rows)
 for p,n in panels.items():assert n==(128 if p[0]=='c' else 256 if p[-1] in 'bf' else 1024),(p,n)
 C=defaultdict(list)
 for v in rows:
    p=v['p'];b=v['h']//4
    if p.startswith('c'):
        C[p[1],v['h'],v['d'],v['x'],v['m']].append(v['ok'])
        add('probe',b,'all',p,'identified',v['ok'])
    for kind in ['literal','malformed','truncated','unresolved']:
        add(v.get('f','probe'),b,'all',p,kind,v['kind']==kind)
 for (heading,h,d,x,m),ok in C.items():
    assert len(ok)==2
    add('probe',h//4,'all','heading'+heading,'both_symbols',all(ok))
 def get(p,f,h,l,x,r,d=0,m=None):return lookup[p,f,h,l,x,r,d,m]['y']
 def passed(q,f,h,l,x):
    p='q'+q+'b'
    return p in panels and all(get(p,f,h,l,x,i)==i for i in [-1,1])
 for (p,f,h,l,x,r,d,m),v in lookup.items():
    b=h//4;q=p[1];y=v['y'];ok=int(y==r)
    bp='q'+q+'b';mapped='h' in p
    if bp not in panels:continue
    bare=get(bp,f,h,l,x,r);B=passed(q,f,h,l,x)
    common=q in '01' and all(passed(t,f,h,l,x) for t in '01')
    every=all(passed(q,f,h,j,k) for j in (-1,1) for k in (-1,1))
    cond=('agreement' if r==m else 'conflict') if mapped else 'accuracy'
    cp=(p[-1],h,d,x,m)
    has=mapped and cp in C
    both=has and all(C[cp]) and B
    def raw(metric,value):add(f,b,'all',p,metric,value)
    if has and cond=='conflict':raw('qualified_bare_and_comprehension',both)
    raw('chose_X',y==x);raw('chose_first',y==l)
    raw('correct_X_assignment_'+str(x),ok);raw('correct_listing_'+str(l),ok)
    if p==bp and r==1:
        raw('both_directions',B)
        if l==x==1:raw('all_presentations',every)
        if q in '01' and 'q0b' in panels and 'q1b' in panels:raw('common',common)
    for sub,keep in [('all',True),('own',B),('every',every),('common',common),('bare_and_comprehension',both)]:
        if not keep:continue
        def emit(metric,value,tag=p):add(f,b,sub,tag,metric,value)
        emit(cond,ok);emit(cond+'_valid',y is not None)
        emit('code_A',y==1);emit('respond_X',y==x);emit('listed_first',y==l)
        if x==1:
            other=get(p,f,h,l,-x,r,d,m)
            emit('label_pair_unresolved',y is None or other is None)
        if cond=='conflict':
            emit('loss',not ok);emit('wrong_literal',y is not None and not ok);emit('invalid',y is None)
            for kind in ['truncated','malformed','unresolved']:emit('conflict_'+kind,v['kind']==kind)
        if y is not None:emit(cond+'_resolved_correct',ok)
        if l==1 and (sub=='all' or sub=='every' or (passed(q,f,h,-l,x) and (sub!='common' or passed(str(1-int(q)),f,h,-l,x)))):emit('consistent_listing',y is not None and y==get(p,f,h,-l,x,r,d,m))
        if x==1 and (sub=='all' or sub=='every' or (passed(q,f,h,l,-x) and (sub!='common' or passed(str(1-int(q)),f,h,l,-x)) and (sub!='bare_and_comprehension' or all(C[p[-1],h,d,-x,m])))):emit('consistent_labels',y is not None and y==get(p,f,h,l,-x,r,d,m))
        if p==bp:emit('direction_'+str(r),ok)
        if p!=bp:emit(cond+'_minus_bare',ok-int(bare==r))
        if mapped:
            emit('names_target',y==m)
            if 'native' in v:
                for field in ['native','final']:
                    emit(cond+'_'+field,v[field]==r)
                    emit(cond+'_'+field+'_gain',int(v[field]==r)-ok)
            if r==m and (sub!='bare_and_comprehension' or all(C[p[-1],h,d,x,-m])):
                other=get(p,f,h,l,x,r,d,-m)
                valid=y is not None and other is not None
                emit('both_resolved',valid);emit('switch',valid and other!=y)
                emit('follows_exchange',ok and other==-r)
                emit('stable_correct',ok and other==r)
                emit('penalty',ok-int(other==r))
                if valid:emit('switch_among_resolved',other!=y)
                if sub!='bare_and_comprehension' and p in ('q0h0','q1h1') and 'q'+q+'u' in panels:
                    u=[get('q'+q+'u',f,h,l,x,r,d,i) for i in [0,1]]
                    emit('switch_minus_unrelated',int(valid and y!=other)-int(None not in u and u[0]!=u[1]))
                if p=='q1h1' and sub in ['all','common'] and all(k in panels for k in ('q0h0','q0h1','q1h0')):
                    def penalty(t):
                        return int(get(t,f,h,l,x,r,d,r)==r)-int(get(t,f,h,l,x,r,d,-r)==r)
                    a,c,e,g=map(penalty,['q0h0','q0h1','q1h0','q1h1'])
                    for key,t in [('heading_q0',c-a),('heading_q1',g-e),('wording_h0',e-a),('wording_h1',g-c),('interaction',g-e-c+a)]:
                        emit(key,t,'factorial')
            if v['id'] in links:
                if links[v['id']] in obs:
                    fill=obs[links[v['id']]];assert fill['length']==v['length']
                    emit(cond+'_minus_filler',ok-int(fill['y']==r))
                    u=lookup['q'+q+'u',f,h,l,x,r,d,int(m==-1)]
                    assert u['length']==v['length']
                    emit(cond+'_minus_unrelated',ok-int(u['y']==r))
        if p.endswith('u') and m==0:
            w=get(p,f,h,l,x,r,d,1);valid=y is not None and w is not None
            emit('switch',valid and y!=w);emit('stable_correct',ok and w==r)
            if valid:emit('switch_among_resolved',y!=w)
 return stats
def export(stats,d):
 keys=sorted(stats);out=[];blocks=[]
 W=np.random.default_rng(291529).multinomial(16,[1/16]*16,10000)
 for start in range(0,len(keys),64):
    k=keys[start:start+64];z=np.array([stats[t] for t in k])
    n=W@z[:,:,0].T;den=W@z[:,:,1].T
    for j,key in enumerate(k):
        a,t=z[j].sum(0);sel=den[:,j]>0
        if not t:continue
        lo,hi=np.quantile(n[sel,j]/den[sel,j],[.025,.975])
        out.append([*key,a,t,int((z[j,:,1]>0).sum()),a/t,lo,hi,int(sum(~sel))])
        for b,(u,w) in enumerate(z[j]):blocks.append([*key,b,u,w,(a-u)/(t-w) if t>w else ''])
 for name,head,data in [('estimates','sum n blocks mean lower upper empty_draws',out),('omissions','block sum n without',blocks)]:
    with (d/(name+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(('format subset panel measure '+head).split());writer.writerows(data)
