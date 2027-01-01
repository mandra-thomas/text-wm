"""Reconstruct eight-choice qualification from individual observations. Requires NumPy."""
import json, csv, gzip, itertools, hashlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
out=defaultdict(list)
signs=(-1,1)
def load(path):return json.load(gzip.open(root/path))
def obs(path):return load(path+'/observations.json.gz')
def sources():
    for model in csv.DictReader((root/'open_31/models.csv').open()):
        k=model['folder']
        if not int(model['included_rows']):continue
        rows=obs('open_31/'+k)
        if k in ['gl','ne']:rows+=obs('overnight_01/'+k)
        if k in ['ol','ms','ex','gl','ne']:rows+=obs('crossed_01/'+k)
        if k=='llama':rows+=obs('overnight_01/llama-first')+obs('overnight_01/llama-rest')
        if k=='gemma':rows+=obs('overnight_01/wording')+obs('open_31/controls')
        if k in ['ol','ms','qwen']:rows+=obs('overnight_01/control-'+k)
        yield k,'original','immediate',rows
    yield 'gemma','fresh','immediate',obs('overnight_01/fresh')
    dd=load('deepseek_choice_31/design.json.gz')['forced']
    rows=[]
    for v in obs('deepseek_evidence_31'):
        t=dd[v['id'].split('/',1)[1] if v['panel']!='XY' else v['id']]
        p={'XY':'q0h0' if t['m'] else 'q0b','EB':'q1b','E11':'q1h1','E10':'q1h0','E01':'q0h1'}[v['panel']]
        rows.append(dict(t,f=t['form'],p=p,y=t['x']*v['answer'] if v['answer'] else None))
    for v in obs('deepseek_relevance_01'):
        if v['panel']!='R01':continue
        p,j=v['id'].split('/',1)
        t=dd[j if p=='q1u' else j.rsplit('/',1)[0]]
        rows.append(dict(t,f=t['form'],p=p,perm=int(t['m']==-1),y=t['x']*v['answer'] if v['answer'] else None))
    yield 'DeepSeek-V4-Pro','original','immediate',rows
    high=[]
    for v in obs('deepseek_choice_31'):
        if not v['panel'].startswith('H'):continue
        t=dd[v['id']]
        high.append(dict(t,f=t['form'],p='q0h0' if t['m'] else 'q0b',y=t['x']*v['answer'] if v['answer'] else None))
    assert len(high)==480
    yield 'DeepSeek-V4-Pro','original_six','native_literal',high
    old=load('complete_choice_31/choice/gemma.json.gz')
    letters={v['id']:v['letter'] for v in csv.DictReader((root/'complete_choice_31/choice/final_letters.csv').open())}
    neutral=obs('overnight_01/native-00')
    for i in range(1,8):neutral+=obs('neutral_01/native-%02d'%i)
    for mode in ['literal','final']:
        rows=[]
        for r in old:
            t=dd[r['id']];y=r['choice']
            if mode=='final' and y is None and letters.get(r['id']) in ['X','Y']:
                y=t['x'] if letters[r['id']]=='X' else -t['x']
            rows.append(dict(t,f=t['form'],p='q0h0' if t['m'] else 'q0b',y=y))
        yield 'gemma','original','native_'+mode,rows
        yield 'gemma','neutral_complete','native_'+mode,[dict(v,y=v[mode]) for v in neutral]

def pct(z):
    return np.quantile(z,[.025,.975]).tolist()
def metrics(tags,records):
    res=dict(**tags,blocks=len(records))
    if not records:return res
    for key in records[0]:res[key]=sum(v[key] for v in records)
    if not res['mapped_pairs']:return res
    w=np.random.default_rng(291529).multinomial(len(records),[1/len(records)]*len(records),10000)/len(records)
    def values(k,d):return np.array([r[k]/r[d] for r in records])
    a=values('agreement','mapped_pairs');b=values('conflict','mapped_pairs')
    stats={'conflict':b,'agreement':a,'directed':values('directed','mapped_pairs'),'reverse':values('reverse','mapped_pairs'),
           'bare_minus_conflict':values('bare_correct','bare_n')-b,'mapped_all':values('mapped_perfect','one')}
    if res['unrelated_n']:
        u=values('unrelated_correct','unrelated_n');v=values('unrelated_switch','unrelated_pairs')
        stats.update(unrelated=u,unrelated_switch=v,unrelated_minus_conflict=u-b,directed_minus_unrelated_switch=stats['directed']-v,
                relevant_any_minus_unrelated_switch=stats['directed']+stats['reverse']-v,
                unrelated_minus_mapped=u-(a+b)/2)
        if res['filler_n']:
            f=values('filler_correct','filler_n')
            stats.update(filler=f,bare_minus_filler=values('bare_correct','bare_n')-f,filler_minus_unrelated=f-u)
    for k,v in stats.items():
        lo,hi=pct(w@v)
        out['intervals'].append(dict(**tags,estimand=k,blocks=len(v),mean=v.mean(),low=lo,high=hi,minimum=v.min(),maximum=v.max()))
    if not res['unrelated_n']:
        for k in [k for k in res if k.startswith('unrelated_') or k.startswith('filler_')]:res[k]=None
    return res

def probe_links(model,rows):
    probes={(r['h'],r['d'],r['m'],r['x'],r['z']):r for r in rows if r['p'] in ('c10','c11')}
    if not probes:return
    assert len(probes)==256
    links=defaultdict(list)
    for v in rows:
        if v['p'] not in ['q1h1','q2h1','q4h1'] or v['f']!='table':continue
        matching=[probes[v['h'],v['d'],v['m'],x,z] for x,z in itertools.product(signs,repeat=2)]
        for r in matching:
            assert bool(r['ok'])==(r['y']==r['z']*r['m'])
        links[v['p'],v['h'],v['d'],v['m']].append((v,all(r['ok'] for r in matching)))
    for (p,h,d,m),vv in sorted(links.items()):
        assert len(vv)==8
        out['interpretation'].append(dict(model=model,question=p[:2],house=h,order=d,mapping=m,
            code_probes_pass=int(vv[0][1]),conflict_n=4,
            conflict_correct=sum(v['r']!=v['m'] and v['y']==v['r'] for v,_ in vv),
            agreement_correct=sum(v['r']==v['m'] and v['y']==v['r'] for v,_ in vv)))

def panel(model,sample,mode,rows):
    base=dict(model=model,sample=sample,mode=mode)
    for form in ['table','tickets']:
        cells={};blocks={};ps=set()
        for v in rows:
            p=v['p']
            if v.get('f')!=form or p[:1]!='q':continue
            h=v['h'];blocks[h]=v['b'] if sample=='fresh' else int(h)//4
            ps.add(p);m=v['m'] if 'h' in p else (1 if v.get('perm')==0 else -1) if p.endswith('u') else 0
            k=(p,h,v['l'],v['x'],v['r'],v['d'] if m else 0,m)
            assert k not in cells and v['y'] in [None,1,-1],(base,k)
            cells[k]=v['y']
        if not blocks:continue
        assert len(blocks)==len(set(blocks.values()))
        groups={}
        for qi in range(5):
            q='q'+str(qi);bank={}
            for heading,code in [('pickup','0'),('neutral','1')]:
                p=q+'h'+code;u=q+'u';f=q+'f'
                have=p in ps;match=code==('0' if q=='q0' else '1') and u in ps
                meta=dict(**base,format=form,question=q,heading=heading)
                out['coverage'].append(dict(**meta,bare=int(q+'b' in ps),relevant=int(have),unrelated=int(match),filler=int(match and f in ps)))
                if q+'b' not in ps:continue
                recs=[]
                for h,b in sorted(blocks.items()):
                    z=Counter(dict.fromkeys('bare_n bare_correct bare_invalid bare_correct_reversal bare_wrong_reversal bare_unchanged bare_invalid_pair chose_x chose_first chose_a label_changes listing_changes mapped_pairs agreement conflict directed reverse stable_correct stable_wrong invalid_pairs invalid_agreement invalid_conflict unrelated_n unrelated_correct unrelated_invalid unrelated_pairs unrelated_switch unrelated_pair_invalid filler_n filler_correct filler_invalid'.split(),0))
                    z['one']=1
                    def get(l,x,r):return cells[q+'b',h,l,x,r,0,0]
                    for l,x in itertools.product(signs,repeat=2):
                        a,c=get(l,x,1),get(l,x,-1)
                        state='invalid_pair' if None in (a,c) else 'unchanged' if a==c else 'correct_reversal' if a==1 else 'wrong_reversal'
                        z['bare_'+state]+=1
                        for r in signs:
                            y=get(l,x,r);z.update(bare_n=1,bare_correct=int(y==r),bare_invalid=int(y is None),chose_x=int(y==x),chose_first=int(y==l),chose_a=int(y==1))
                            if x==1 and None not in (y,get(l,-x,r)):z['label_changes']+=int(y!=get(l,-x,r))
                            if l==1 and None not in (y,get(-l,x,r)):z['listing_changes']+=int(y!=get(-l,x,r))
                            if match and f in ps:
                                v=cells[f,h,l,x,r,0,0];z.update(filler_n=1,filler_correct=int(v==r),filler_invalid=int(v is None))
                            for d in signs:
                                if have:
                                    g,j=[cells[p,h,l,x,r,d,m] for m in (r,-r)]
                                    z.update(mapped_pairs=1,agreement=int(g==r),conflict=int(j==r),directed=int(g==r and j==-r),
                                        reverse=int(g==-r and j==r),stable_correct=int(g==j==r),stable_wrong=int(g==j==-r),
                                        invalid_pairs=int(None in (g,j)),invalid_agreement=int(g is None),invalid_conflict=int(j is None))
                                if match:
                                    g,j=[cells[u,h,l,x,r,d,m] for m in signs]
                                    z.update(unrelated_n=2,unrelated_correct=int(g==r)+int(j==r),unrelated_invalid=int(g is None)+int(j is None),
                                        unrelated_pairs=1,unrelated_switch=int(None not in (g,j) and g!=j),unrelated_pair_invalid=int(None in (g,j)))
                    z.update(strict=int(z['bare_correct']==8),mapped_perfect=int(z['agreement']==z['conflict']==16),
                        unrelated_perfect=int(z['unrelated_correct']==32),filler_perfect=int(z['filler_correct']==8))
                    if code=='0':out['bare'].append(dict(**base,question=q,format=form,house=h,block=b,**{k:v for k,v in z.items() if k.startswith(('bare','chose','listing','label','strict'))}))
                    if not have:continue
                    assert z['mapped_pairs']==sum(z[k] for k in ['directed','reverse','stable_correct','stable_wrong','invalid_pairs'])==16
                    recs.append(z);bank[h]=z
                    out['scenarios'].append(dict(**meta,house=h,block=b,**z))
                    groups.setdefault((q,heading),{})[h]=z
                if have:
                    for tag,keep in [('all',recs),('strict',[r for r in recs if r['strict']]),('strict_unrelated',[r for r in recs if r['strict'] and r['unrelated_perfect']])]:
                        if tag=='strict_unrelated' and not match:continue
                        out['main'].append(metrics(dict(**meta,subset=tag),keep))
        for (qa,ha),(qb,hb) in itertools.combinations(groups,2):
            a,b=groups[qa,ha],groups[qb,hb]
            eligible=[i for i in a if a[i]['strict'] and b[i]['strict']]
            z=Counter()
            for i in eligible:
                for l,x,r,d in itertools.product(signs,repeat=4):
                    def direction(q,h):
                        return [cells[q+'h'+str(int(h=='neutral')),i,l,x,r,d,m] for m in [1,-1]]==[1,-1]
                    v,w=direction(qa,ha),direction(qb,hb)
                    z.update(first=int(v),second=int(w),both=int(v and w))
            out['shared'].append(dict(**base,format=form,first_question=qa,first_heading=ha,second_question=qb,second_heading=hb,
                         blocks=len(eligible),comparisons=16*len(eligible),first=z['first'],second=z['second'],both=z['both']))

def main():
    out.clear()
    for group in sources():
        panel(*group)
        if group[0] in ['gemma','qwen'] and group[1:3]==('original','immediate'):probe_links(group[0],group[3])
    for k,rows in out.items():
        with (here/(k+'.csv')).open('w') as f:
            w=csv.DictWriter(f,list(dict.fromkeys(x for v in rows for x in v)),lineterminator='\n')
            w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
