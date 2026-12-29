"""Recompute prompt distributions and complete-constituent exchange sensitivities."""
from pathlib import Path
import json,gzip,csv,itertools,collections,math
import numpy as np
from scipy.stats import rankdata
p=Path(__file__).resolve().parent;src=p.parent
def get(f):return json.load(gzip.open(src/f))
def write(name,rows):
 with (p/name).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    w.writeheader();w.writerows(rows)
def rankcorr(x,y):
 if len(x)<3 or len(set(x))<=1 or len(set(y))<=1:return None
 return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])
def micro(y,n):return round(round(y,6)*1e6)-round(round(n,6)*1e6)
data=collections.defaultdict(dict);dist=[];contrasts=[];out=[];relations=[];profiles=[]
def put(panel,m,prec,i,b,arm,o,e,r,c,q,lp,top=None,raw=None):
 if r not in ('F','R'):return
 key=i,b,arm,o,e,r,c,q
 d=data[panel,m,prec]
 assert key not in d
 mass=math.exp(float(np.logaddexp(*lp)))
 assert 0<=mass<=1.00001
 d[key]=(micro(*lp)/1e6 if raw is None else raw,mass,top)
def read():
 saved=get('counts/scores.json.gz')
 opposite={(m,i) for panel,m,i,*_ in saved if panel=='reverse_card'}
 fixed={}
 for panel,m,i,b,arm,o,e,r,c,q,s,y,n,_ in saved:
    if panel not in ('original','reverse_card','reference64') or r not in ('F','R'):continue
    assert micro(y,n)==s
    if panel=='reference64':fixed[m,i,arm,o,e,r,c,q]=[y,n]
    if panel!='reverse_card':put(panel,m,'bf16',i,b,arm,o,e,r,c,q,[y,n])
    if panel!='reference64' and (m,i) in opposite and arm!='bare':
        put('historical16',m,'bf16',i,b,arm,o,e,r,c,q,[y,n])
 for m,rs in get('replication/original.json.gz').items():
    for i,arm,r,o,c,q,flip,y,n,logit,top in rs:
        assert not flip and top is None
        if r!=10:assert fixed[m,i,arm,o,('-' if arm=='bare' else 'AB'[i%4>=2]),'F' if r==18 else 'R',c,q]==[y,n]
 for m in ['gemma','qwen']:
    ids=[10784,3771] if m=='gemma' else [9175,2665]
    for f,panel in [('factorial/'+m+'/scores.json.gz','factorial32'),('closure/'+m+'_precision.json.gz','precision4'),('followup/'+m+'-hp29.json.gz','precision8')]:
        obj=get(f)
        if panel=='precision8':rs=obj
        else:
            rows,vals=obj;rs=[dict(x,**vals[x['id']]) for x in rows]
        for v in rs:
            if v['rule']==10:continue
            i=v['i'];r='F' if v['rule']==18 else 'R'
            if 'mass' in v:assert abs(v['mass']-math.exp(float(np.logaddexp(*v['logprobs']))))<1e-5
            if 'tokens' in v:assert v['tokens']==ids
            if v.get('arm')=='exchange':
                name='fresh16';e='AB'[i%4>=2];b=i//4;arm=v['variant']
            else:
                name=panel+'_'+v['goal']+'_'+v['question'];e=v['entry'];b=i;arm=['aligned','swapped'][v['mapping']]
            raw=None if panel=='factorial32' else v['logits'][0]-v['logits'][1]
            put(name,m,v.get('precision','bf16'),i,b,arm,v['first'],e,r,v['cue'],v['pol'],v['logprobs'],v['top'] in ids,raw)
 for v in get('formats/gemma-formats.json.gz'):
    assert v['rule'] in (18,2)
    put('comparative_'+v['form'],'gemma','fp32',v['i'],v['i']//4,v['arm'],v['first'],v['entry'],'F' if v['rule']==18 else 'R',v['cue'],'single',v['logprobs'],v['binary_top'])
def stats(v):
 x=np.array([z[1] for z in v]);t=[z[2] for z in v if z[2]!=None]
 return dict(n=len(x),mean=float(x.mean()),**dict(zip(('min','p10','p25','median','p75','p90','max'),np.quantile(x,[0,.1,.25,.5,.75,.9,1]).tolist())),**{'above_'+str(q):float(np.mean(x>q)) for q in [.1,.5,.9]},top_recorded=len(t),candidate_top=sum(t) if t else None,top_rate=sum(t)/len(t) if t else None)
def sensitivity(meta,rows):
 assert len(set(x['required'] for x in rows))==1
 for level in ['all',.1,.5,.9,'top']:
    unknown=level=='top' and any(x['top']==None for x in rows)
    v=[] if unknown else [x for x in rows if level=='all' or (x['top'] if level=='top' else x['mass']>level)]
    n=len(v);counts={k:sum(x[k] for x in v) for k in ('directed','reverse','tie','stable_correct','stable_wrong','agree','conflict')}
    out.append(dict(**meta,filter=level,available=not unknown,required=rows[0]['required'],total=len(rows),retained=n if not unknown else None,houses=len(set(x['house'] for x in v)) if not unknown else None,blocks=len(set(x['block'] for x in v)) if not unknown else None,**(counts if not unknown else {}),switch_rate=counts['directed']/n if n else None,accuracy=(counts['agree']+counts['conflict'])/(2*n) if n else None,conflict_rate=counts['conflict']/n if n else None))
def run(panel,m,prec,d):
 meta=dict(study=panel,model=m,precision=prec)
 multi=panel=='historical16' or panel.startswith(('precision','factorial','comparative'))
 comp=panel.startswith('comparative')
 groups=collections.defaultdict(list);grid=collections.defaultdict(dict)
 for (i,b,arm,o,e,r,c,q),z in d.items():
    groups[arm,o,e,r,q].append(z);groups[arm,'all','all','all','all'].append(z)
    grid[i,b,arm,r][o,e,c,q]=z
 for (arm,o,e,r,q),vs in sorted(groups.items()):
    dist.append(dict(**meta,mapping=arm,first=o,entry=e,rule=r,question=q,**stats(vs)))
 houses=sorted({k[:2] for k in grid})
 assert len(houses)==len({h[0] for h in houses})
 for o,e in itertools.product(['A','B','mean'],['A','B','mean'] if multi else ['fixed']):
    meta2=dict(**meta,listing=o,entry=e)
    armdata=collections.defaultdict(list);rows=[];ab=[]
    for i,b in houses:
        gs={};bucket=collections.defaultdict(list)
        for arm,r in itertools.product(['bare','aligned','swapped'],'FR'):
            g=grid.get((i,b,arm,r))
            if not g:assert arm=='bare';continue
            cells={key:v for key,v in g.items() if (o=='mean' or key[0]==o) and (e in ['fixed','mean'] or arm=='bare' or key[1]==e)}
            assert len(cells)==2*(1 if comp else 2)*(2 if o=='mean' else 1)*(2 if e=='mean' and arm!='bare' else 1)
            signs=[(1 if c=='A' else -1)*(1 if q!='f' else -1)*v[0] for (_,_,c,q),v in cells.items()]
            # Average over polarities and presentations separately for each cue.
            gs[arm,r]=math.fsum(signs)*2/len(cells)
            if arm!='bare':bucket[r].extend(cells.values())
        for arm in ['bare','aligned','swapped']:
            if (arm,'F') in gs:
                f,z=gs[arm,'F'],gs[arm,'R'];armdata[arm].append((f,z))
        for r in 'FR':
            x,y=gs['aligned',r],gs['swapped',r];v=bucket[r]
            agree=x>0 if r=='F' else y<0;conflict=y>0 if r=='F' else x<0
            row=dict(**meta2,house=i,block=b,rule=r,aligned=x,exchanged=y,required=len(v),mass=min(z[1] for z in v),top=None if any(z[2]==None for z in v) else all(z[2] for z in v),directed=x>0>y,reverse=y>0>x,tie=x*y==0,stable_correct=agree and conflict,stable_wrong=x*y>0 and not agree and not conflict,agree=agree,conflict=conflict)
            assert sum(row[k] for k in ('directed','reverse','tie','stable_correct','stable_wrong'))==1
            rows.append(row);contrasts.append(row)
        x,y=rows[-2:]
        ab.append([min(x['mass'],y['mass']),abs(x['aligned']-x['exchanged']+y['aligned']-y['exchanged'])/4,(x['aligned']+x['exchanged']-y['aligned']-y['exchanged'])/4,(x['directed']+y['directed'])/2])
    sensitivity(meta2,rows)
    for arm,v in armdata.items():
        f,z=np.array(v).T
        profiles.append(dict(**meta2,mapping=arm,houses=len(v),blocks=len(set(t[1] for t in houses)),joint=sum((f>0)&(z<0)),ties=sum(f==0)+sum(z==0),midpoint=float(np.mean(f+z)/2),response=float(np.mean(f-z)/2)))
    x,k,y,s=np.array(ab).T
    # Rounded log-probability panels lie on an exact fractional micro-nat grid.
    # Merge machine-epsilon differences before assigning average ranks to ties.
    if not panel.startswith(('precision','fresh16')):k,y=np.round(k,10),np.round(y,10)
    relations.append(dict(**meta2,houses=len(x),blocks=len(set(t[1] for t in houses)),minmass_vs_abs_preference=rankcorr(x,k),minmass_vs_response=rankcorr(x,y),minmass_vs_switch_fraction=rankcorr(x,s),comparison_minmass_vs_switch=rankcorr([t['mass'] for t in rows],[int(t['directed']) for t in rows])))
read()
for (panel,m,prec),d in sorted(data.items()):run(panel,m,prec,d)
for r in csv.DictReader((src/'counts/switch_sensitivity.csv').open()):
 if r['panel'] not in ('original','reference64','historical16'):continue
 v,=[x for x in out if x['study']==r['panel'] and x['model']==r['model'] and x['listing']==r['listing'] and x['entry']==r['entry'] and x['filter']=='all']
 assert v['directed']==int(r['primary']),(v,r)
write('candidate.csv',dist);write('switches.csv',out);write('correlations.csv',relations);write('profiles.csv',profiles);write('exchange.csv',contrasts)
