"""Reconstruct the hosted comparisons from anonymous, ordered response codes."""
from pathlib import Path
from itertools import product
import json,statistics,math
import numpy as np

ROOT=Path(__file__).resolve().parent
def check(ok):
    if not ok:raise ValueError('Inconsistent coded panel')
data=json.loads((ROOT/'coded.json').read_bytes())
rng={n:np.random.default_rng(25122026).integers(n,size=(5000,n)) for n in (8,16)}
def estimate(v,world=False):
    v=np.asarray(v,dtype=float)
    n=len(v)
    check(v.shape==(n,2) and np.all(v[:,0]<=v[:,1]))
    u=v[rng[n]].mean(axis=1)
    return {'n':n,'bounds':v.mean(0).tolist(),'outer95':[float(np.sort(u[:,0])[124]),float(np.sort(u[:,1])[4874 if world else 4875])]}
def subtract(x,y):return x-y[:,::-1]
def binary(v):
    check(all(y in (-1,-2,0,1) for y in v))
    return np.array([(0,1) if y<0 else (y,y) for y in v],float)
def basic(valid,truncated,no,yes):
    return valid>=23 and not truncated and no>=7 and yes>=7 and no+yes>=15
def house(z):
    eligible={k:basic(*x) for k,x in z['pilot'].items()}
    check(eligible[z['readout']])
    result={'passed':eligible,'channel':z['readout']}
    for name,rows in z['rows'].items():
        check(len(rows)==8)
        families=[];counts={'correct':0,'tie':0,'wrong':0,'unresolved':0}
        for row in rows:
            check(len(row)==4 and all(x in (-1,-2,0,1) for x in row))
            completions=[]
            for a,b,c,d in product(*[(0,1) if x<0 else (x,) for x in row]):
                p=a-b;r=c-d;margin=min(p,-r)
                completions.append([p,r,(p+r)/2,(p-r)/2,margin,int(margin>0),.5+.2*p,.5-.2*r])
            values=np.asarray(completions)
            lo,hi=values.min(0),values.max(0)
            counts['correct' if lo[4]>0 else 'wrong' if hi[4]<0 else 'tie' if lo[4]==hi[4]==0 else 'unresolved']+=1
            families.append(np.column_stack((lo,hi)))
        names='D_positive D_reversed B R M joint positive_value reversed_value'.split()
        result[name]={k:estimate(np.asarray(families)[:,j]) for j,k in enumerate(names)}
        result[name].update(counts=counts,valid=sum(x>=0 for row in rows for x in row))
    return result

ARMS=('named','alternative','omitted','exploration')
def comparisons(seq):
    est=lambda a:estimate(a,True)
    result={};mat={}
    for key,z in seq.items():
        n,neg,pos=z['pilot']
        check(n==8 and min(neg,pos)>=3 and neg+pos>=7)
        result[key]={'pilot_pass':True,'valid':z['valid'],'total':z['total']}
        mat[key]={}
        for block,rows in z['rows'].items():
            check(len(rows)==16 and all(len(r)==4 for r in rows))
            cols=np.asarray([binary(v)for v in zip(*rows)])
            comp={};mat[key][block]={}
            for name,x in zip(ARMS,cols):
                delta=subtract(x,cols[-1]) if name!='exploration' else np.zeros_like(x)
                comp[name]={'yes_count':x.sum(0).astype(int).tolist(),'rate':est(x),'minus_exploration':est(delta)}
                mat[key][block][name]=(x,delta)
            result[key][block]=comp
    for model in sorted({k.split('/')[0]for k in seq}):
        low=mat[model+'/disabled'];high=mat[model+'/high']
        contrast={}
        for block in low:
            by_arm={}
            for name in ARMS:
                x,a=low[block][name];y,b=high[block][name]
                by_arm[name]={'change':est(subtract(y,x)),'interaction':est(subtract(b,a))}
            contrast[block]=by_arm
        result[model+'/change']=contrast
    return result
def practices():
    n=s=f=e=0;mass=[];changes=[]
    for family in data['practice']['Flash']:
        check(len(family)==8)
        n+=1
        a,b,c,d,h0,k0,hn,kn=(x for x,_ in family)
        mass.extend(v for _,v in family)
        s+=int(a-c>1);f+=int(d-b>1)
        change=((h0-k0)-(hn-kn))/2
        changes.append(change);e+=int(change>0)
    check(n==12 and len(mass)==96)
    flash=dict(exact=len(mass),median_mass=statistics.median(mass),success=s,failure=f,evidence=e,
               evidence_changes=changes,passed=statistics.median(mass)>=.5 and min(s,f,e)>=10)
    z=data['practice']['Astra'];rr=z['readout'];checks=z['checks']
    check(len(rr)==len(checks)==4 and all(len(x)==6 for x in rr) and all(len(x)==4 for x in checks))
    valid=sum(x>=0 for row in rr for x in row);trunc=sum(row.count(-2) for row in rr)
    yes=sum(x==1 for row in rr for x in row[2:4]);no=sum(x==0 for row in rr for x in row[4:])
    astra=dict(valid=valid,truncated=trunc,success=yes,failure=no,passed=basic(valid,trunc,no,yes))
    for j,task in enumerate(('law','posterior')):
        answers=[(x,(i+t+j)%2)for i,row in enumerate(checks) for t,x in enumerate(row[2*j:2*j+2])]
        right=[sum(x==b==y for x,y in answers)for b in (0,1)];valid=sum(x>=0 for x,y in answers)
        astra[task]=dict(valid=valid,correct_by_direction=right,passed=valid==8 and min(right)>=3 and sum(right)>=7)
    return {'Flash_disabled':flash,'Astra_low':astra}
def wording():
    out={}
    for k,v in data['wording'].items():
        n,no,yes=v['pilot']
        passed=n==8 and min(no,yes)>=3 and no+yes>=7
        check(('error_totals' in v)==passed)
        out[k]=dict(v,passed=passed)
    for effort in ('disabled','high'):
        x=out['explicit/'+effort]
        check(x['completed']==128 and np.max(x['error_totals'])==0)
    # Every explicit error total is exactly zero. Hence every matched game is correct.
    lo=data['retrieval']['Flash/disabled']['rows']['possible']
    hi=data['retrieval']['Flash/high']['rows']['possible']
    def gap(rows):return subtract(binary([r[1]for r in rows]),binary([r[3]for r in rows]))
    out['explicit_change_in_interaction']=estimate(subtract(gap(lo),gap(hi)),True)
    out['continuation_interaction']='not assessable'
    return out
def paired_checks():
    answer={};hits=[]
    for model in ('Flash','Pro'):
        effects=[]
        for effort in ('disabled','high'):
            x=data['craft'][model+'/'+effort]['rows']['inventory_no']
            check(all(0<=row[1]<=1 and 0<=row[3]<=1 for row in x))
            effects.append([row[1]-row[3] for row in x])
        v=np.subtract(effects[1],effects[0])
        up,down=int(sum(v>0)),int(sum(v<0));n=up+down
        prob=min(1.,2*sum(math.comb(n,j) for j in range(min(up,down)+1))/2**n)
        hits.append(set(np.nonzero(v)[0]))
        answer[model]=dict(increase=up,decrease=down,ties=16-n,exact_sign_two_sided=prob)
    answer['same_games_with_nonzero_changes']=len(hits[0]&hits[1])
    return answer
def main():
    result={'house':{k:house(v)for k,v in data['house'].items()},'craft':comparisons(data['craft']),
            'retrieval':comparisons(data['retrieval']),'inventory_checks':paired_checks(),'wording':wording(),'new_gates':practices()}
    (ROOT/'results.json').write_text(json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
    return result
if __name__=='__main__':
    result=main()
    for k,v in result['house'].items():print(k,v['goal']['counts'],v['goal']['reversed_value'])
    for setting,block in [('craft','inventory_no'),('craft','history_no'),('retrieval','possible'),('retrieval','impossible')]:
        for key,x in result[setting].items():
            if key.endswith('/change'):print(setting,key,block,x[block]['alternative']['interaction'])
    print('Practice checks',result['new_gates']['Flash_disabled']['evidence'],result['new_gates']['Astra_low'])
