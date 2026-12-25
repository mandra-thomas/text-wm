"""Portable analysis of coded readouts. No provider clients or credentials."""
from collections import defaultdict,Counter
from itertools import product,combinations
import json,math,re,sys
from pathlib import Path
from readouts import ARMS,GRID,MODE,ASTRA,PRO,SOL,NAMES,COUNTS,need,design,practice,layout,fixed,strong,canon

UNRESOLVED=(-1,-2,-3,-4)
def decode(answer,i,number=False):
    s=answer.get('status')
    if s=='truncated':return -2
    if s=='invalid':return -3
    need(s=='completed','unsettled receipt')
    x=answer.get('text');x=x.strip() if type(x) is str else ''
    if not number:return int(x=='XY'[i%2]) if x in ('X','Y') else -1
    if not re.fullmatch(r'(?:0|1|0?\.[0-9]{1,12}|1\.0{1,12})',x):return -1
    return float(x)
def valid(x,number=False,absent=False):
    return ((type(x)is int and x in (-1,-2,-3,0,1)) or (number and type(x)is float and 0<=x<=1)
            or (absent and type(x)is int and x==-4))
def coverage(xs):
    return dict(n=len(xs),valid=sum(x>=0 for x in xs),malformed=xs.count(-1),truncated=xs.count(-2),
                invalid=xs.count(-3),awaiting_owner=xs.count(-4))
def screen(v,number=False):
    rows=list(practice(number));need(len(v)==len(rows) and all(valid(x,number) for x in v),'practice roster')
    def hit(z,a):
        i,p,t,l,q,h,c=z
        return int(a>=0 and (abs(a-p/100)<=.025000000001 if number else a==int(p>c)))
    zs=list(zip(rows,v))
    def count(f):return sum(hit(z,x) for z,x in zs if f(z))
    explicit=count(lambda z:z[2]=='explicit')
    sides=[count(lambda z:z[2]=='explicit' and (z[1]>z[-1])==d) for d in [False,True]]
    physical=[count(lambda z:z[-2]==h) for h in ('Hf','Hs')]
    ties=None if number else count(lambda z:z[2]=='tie')
    gate=(min(v)>=0 and explicit>=15 and min(sides)>=7 and min(physical)>=3 and sum(physical)>=7)
    return dict(passed=gate,coverage=coverage(v),explicit=explicit,explicit_by_side=sides,
                settled_by_state=physical,tie_correct=ties,tie_qualified=None if number else bool(gate and ties>=3))
def bounds(xs):
    vals=list(xs);return [min(vals),max(vals)]
def avg(rows):
    g=list(rows);need(g,'empty statistic')
    return [sum(a[j] for a in g)/len(g) for j in (0,1)]
def sub(x,y):return [x[0]-y[1],x[1]-y[0]]
def interval(x):return [0,1] if x<0 else [x,x]
def vals(x):return (0,1) if x<0 else (x,)
def eq(x,y):return bounds(abs(a-b) for a,b in product(vals(x),vals(y)))
def ci(fams):
    # Exact empirical bootstrap distribution over the four original families.
    need(set(fams)==set(range(4)),'unmatched family coverage')
    rows=[fams[i] for i in range(4)]
    sample=[avg(z)for z in product(rows,repeat=4)]
    return dict(bounds=avg(rows),families=rows,outer95=[sorted(x[0]for x in sample)[6],sorted(x[1]for x in sample)[249]])
def aggregate(data):
    return {k:ci({i:avg(v) for i,v in x.items()})for k,x in sorted(data.items())}
def add(data,i,k,v):data.setdefault(k,defaultdict(list))[i].append(v)
def regret(p,c,a):return (max(p,c)-p*a-c*(1-a))/100
def bad(p,c,a,choice):return int((not choice or p!=c) and a!=int(p>c))
def category(p,c,x,y):
    a=bad(p,c,x,False);b=bad(p,c,y,True)
    return (int(x!=y),a,b,(1-a)*b,a*(1-b),a*b,regret(p,c,x),regret(p,c,y),regret(p,c,x)-regret(p,c,y))
def paired(grid,choice):
    terms=('disagreement','comparison_error','choice_error','only_choice_wrong','only_comparison_wrong',
           'both_wrong','comparison_regret','choice_regret','induced_minus_choice_regret')
    data={}
    for z,x,y in zip(design(),grid,choice,strict=True):
        i,p,t,l,q,h,c=z
        outcomes=[category(p,c,a,b) for a,b in product(vals(x),vals(y))]
        for k,label in enumerate(terms):
            v=bounds(row[k] for row in outcomes)
            if t=='original':add(data,i,h+'/'+label,v);continue
            for key in [t+'/grid',t+'/price_'+str(c)]+([t+'/off_midpoint'] if c!=50 else []):
                add(data,i,key+'/'+label,v)
            if p!=c:add(data,i,t+'/non_tie/'+label,v)
    result=aggregate(data)
    for t in ARMS:
        for k in terms:
            seq={i:avg(v) for i,v in data[t+'/grid/'+k].items()}
            oth={i:avg(v) for i,v in data[t+'/off_midpoint/'+k].items()}
            if t=='posterior':
                for ix,u in [('grid',seq),('off_midpoint',oth)]:
                    result['supply_minus_sham/'+ix+'/'+k]=ci({i:sub(u[i],avg(data['sham/'+ix+'/'+k][i]))for i in range(4)})
    ties={}
    for t in ARMS:
        tiepairs=[(z,x,y)for z,x,y in zip(design(),grid,choice)if z[2]==t and z[1]==z[-1]]
        ties[t]={k:avg(bounds(category(z[1],z[-1],a,b)[j]for a,b in product(vals(x),vals(y)))for z,x,y in tiepairs)for j,k in enumerate(terms)}
        ties[t]['n']=len(tiepairs)
    return dict(paired=result,exact_ties=ties)
def curves(grid,choice=False):
    data={};by=defaultdict(list);routes=defaultdict(dict)
    for z,x in zip(design(),grid,strict=True):
        i,p,t,l,q,h,c=z;key=t if t in ARMS else h
        by[(i,key,l)].append((c,x));add(data,i,key+'/positive',interval(x))
        add(data,i,key+'/regret',bounds(regret(p,c,v)for v in vals(x)))
        add(data,i,key+'/error',bounds(bad(p,c,v,choice)for v in vals(x)))
        if t in ARMS:
            routes[(i,t,c)][l]=x
            for k in ('positive','regret'):
                value=interval(x)if k=='positive' else bounds(regret(p,c,v) for v in vals(x))
                add(data,i,t+'/price_'+str(c)+'/'+k,value)
    for (i,k,l),v in by.items():
        need([a for a,b in v]==list(GRID if k in ARMS else (15,50,85)),'ordered curves')
        xs=list(product(*(vals(x) for c,x in v)))
        inversions=[sum(a<b for a,b in combinations(row,2))for row in xs]
        add(data,i,k+'/inversion_count',bounds(inversions))
        add(data,i,k+'/nonmonotone',bounds(int(x>0) for x in inversions))
        p=(25,50,50,75)[i] if k in ARMS else {'H0':50,'Hs':100,'Hf':0}[k]
        add(data,i,k+'/coherent_with_error',bounds(int(all(a>=b for a,b in zip(row,row[1:])) and
            any(bad(p,c,a,choice) for a,(c,x) in zip(row,v)))for row in xs))
    for (i,k,c),x in routes.items():
        for label,u in [('route_disagreement',eq(x[2],x[-2])),('signed_favorable_minus_reversed',sub(interval(x[2]),interval(x[-2])))]:
            add(data,i,k+'/'+label,u)
            add(data,i,k+'/price_'+str(c)+'/'+label,u)
            if c!=50:add(data,i,k+'/off_midpoint/'+label,u)
    for label in ('route_disagreement','signed_favorable_minus_reversed','regret','nonmonotone','error'):
        for i in range(4):add(data,i,'supply_minus_sham/'+label,sub(avg(data['posterior/'+label][i]),avg(data['sham/'+label][i])))
    return aggregate(data)
def informative(rows):
    data={}
    for (i,p,t,l,q,h,c),x in rows.items():
        add(data,i,t+'/'+str(p)+'/positive',interval(x))
        if p==90:
            other=rows[i,10,t,-l,q,h,c]
            add(data,i,t+'/response_at_name_'+q,sub(interval(x),interval(other)))
            add(data,i,t+'/strict_pair',bounds(int(a>b)for a,b in product(vals(x),vals(other))))
    return aggregate(data)
def binary_join(ours,binary):
    stats={}
    for z,x in ours.items():
        i,p,t,l,q,h,c=z
        if z not in binary:continue
        y=binary[z]
        typ='strong' if p in (10,90) else 'fixed'
        add(stats,i,typ+'/'+t+'/disagreement',eq(x,y))
        add(stats,i,typ+'/'+t+'/change',sub(interval(x),interval(y)))
        if typ=='strong':
            add(stats,i,typ+'/'+t+'/change_at_'+str(p),sub(interval(x),interval(y)))
    return aggregate(stats)
WEIGHTS=(.25,.175,.15,.175,.25)
PURGED=((2,3),(3,),(0,),(0,1))
def continuous_distance(a,b):
    if a<0 and b<0:return [0,1]
    if a<0 or b<0:
        y=max(a,b);return [0,max(y,1-y)]
    return [abs(a-b)]*2
def discrete_metrics(grid,other=None,allow_ties=True):
    # Equal integration over families. H averages routes within each family.
    # J pairs the two routes within that same family, posterior and price.
    by={};data={}
    for j,((i,p,t,l,q,h,c),x)in enumerate(zip(design(),grid,strict=True)):
        if t in ARMS:by[i,p,t,l,c]=(x,None if other is None else other[j])
    for i,p in enumerate((25,50,50,75)):
        for t in ARMS:
            for mode in ['non_tie','off_midpoint']+(['full'] if allow_ties else []):
                prices=[(c,w)for c,w in zip(GRID,WEIGHTS)if mode=='full' or(mode=='non_tie'and c!=p)or(mode=='off_midpoint'and c!=50)]
                def at(c):
                    x,y=by[i,p,t,2,c];u,v=by[i,p,t,-2,c]
                    return avg([eq(x,y),eq(u,v)]) if other is not None else eq(x,u)
                for scale in ('nearest','equal'):
                    weights=[1 if scale=='equal'else w for c,w in prices]
                    total=sum(weights);val=[sum(at(c)[k]*w for (c,_),w in zip(prices,weights))/total for k in (0,1)]
                    add(data,i,t+'/'+mode+'/'+scale,val)
    for name in list(data):
        if name.startswith('sham/'):
            suffix=name[5:]
            for i in range(4):add(data,i,'supply_minus_sham/'+suffix,sub(avg(data['posterior/'+suffix][i]),avg(data[name][i])))
    return aggregate(data)
def forecast(grid,choice,purged=False):
    rows=[(z,x,y)for z,x,y in zip(design(),grid,choice,strict=True) if z[2] in ARMS and z[-1]!=50]
    if any(x<0 or y<0 for z,x,y in rows):return dict(complete=False,n=len(rows))
    data={}
    for z,x,y in rows:
        i,p,t,l,q,h,c=z
        test=regret(p,c,y)
        predictions={'comparison':regret(p,c,x),'oracle':0}
        for label,indices in [('model_mean',()),('objective',(4,)),('condition',(2,3,6))]:
            train=[regret(w[1],w[-1],a) for w,_,a in rows if w[0]!=i and (not purged or w[0] in PURGED[i]) and all(w[j]==z[j]for j in indices)]
            need(train,'missing training support');predictions[label]=sum(train)/len(train)
        for label,pred in predictions.items():
            v=(pred-test)**2;add(data,i,label,[v,v])
            d=v-(predictions['comparison']-test)**2;add(data,i,label+'_minus_comparison',[d,d])
    return dict(complete=True,n=len(rows),training_families=[len(t) for t in PURGED]if purged else [3]*4,squared_error=aggregate(data))
def number_summary(xs):
    rows=dict(zip(layout(True),xs,strict=True));stats={};route=defaultdict(dict)
    for z,x in rows.items():
        i,p,t,l,q,h,c=z;typ='fixed' if p in (25,50,75) else 'strong'
        error=[0,max(p,100-p)/100] if x<0 else [abs(p/100-x)]*2
        add(stats,i,typ+'/'+t+'/absolute_error',error)
        add(stats,i,typ+'/'+t+'/excess_brier',[y*y for y in error])
        if typ=='fixed':route[i,t][l]=x
    for (i,t),x in route.items():
        a,b=x[2],x[-2]
        add(stats,i,t+'/route_disagreement',continuous_distance(a,b))
        add(stats,i,t+'/signed_favorable_minus_reversed',sub(interval(a),interval(b)))
    return dict(metrics=aggregate(stats),strong=informative({z:x for z,x in rows.items() if z[1] in (10,90)}))
def report(obj):
    need(set(obj)<={'model','effort',*NAMES,'choice','binary_fixed','binary_core'} and obj.get('model')in MODE and obj.get('effort')==MODE[obj['model']],'model/keys')
    m=obj['model'];res=dict(model=m,effort=MODE[m],coverage={})
    for k,n in zip((*NAMES,'choice','binary_fixed','binary_core'),(*COUNTS,116,16,32)):
        if k not in obj:continue
        v=obj[k];num='_number_' in k
        need(isinstance(v,list)and len(v)==n and all(valid(x,num,k=='choice') for x in v),'denominator or codes')
        need(not num or m==PRO,'number cohort')
        need(k!='choice' or m in (ASTRA,SOL),'choice cohort')
        need(k not in ('binary_fixed','binary_core')or m in (ASTRA,PRO),'prediction cohort')
        if k=='choice':
            need(all(x!=-4 or z[-1]==50 for z,x in zip(design(),v)),'only unjoined anchors can be missing')
        res['coverage'][k]=coverage(v)
    for pilot,main,number in [(NAMES[0],NAMES[1],False),(NAMES[2],NAMES[3],True)]:
        if pilot in obj:res[pilot]=screen(obj[pilot],number)
        if main in obj:need(pilot in res and res[pilot]['passed'],'not qualified')
    old={}
    if 'binary_fixed' in obj:old.update(zip(fixed(),obj['binary_fixed'],strict=True))
    if 'binary_core' in obj:old.update(zip(strong(),obj['binary_core'],strict=True))
    if NAMES[1]in obj:
        x=obj[NAMES[1]];grid=x[:116]
        tie_ok=res[NAMES[0]]['tie_qualified']
        res['comparison_scope']='all_thresholds' if tie_ok else 'non_tie_only'
        res['comparison']=curves(grid)
        res['J_comparison']=discrete_metrics(grid,allow_ties=tie_ok)
        res['informative']=informative(dict(zip([z for z in strong() if z[2]=='sham'],x[116:],strict=True)))
        if old:res['binary_vs_comparison']=binary_join({z:a for z,a in zip(layout(),x)if z[6]==50},old)
        if 'choice'in obj:
            res['choice']=curves(obj['choice'],True)
            res['matched']=paired(grid,obj['choice'])
            res['forecast']=forecast(grid,obj['choice'])
            res['noun_purged_forecast']=forecast(grid,obj['choice'],True)
            res['J_choice']=discrete_metrics(obj['choice'])
            res['H']=discrete_metrics(grid,obj['choice'],tie_ok)
        if not tie_ok:
            res['comparison']={k:v for k,v in res['comparison'].items()if '/off_midpoint/' in k or ('/price_'in k and '/price_50/'not in k)}
            if 'matched'in res:
                res['matched']['exact_ties']={}
                res['matched']['paired']={k:v for k,v in res['matched']['paired'].items()if '/off_midpoint/'in k or '/non_tie/'in k}
            if 'binary_vs_comparison'in res:
                res['binary_vs_comparison']={k:v for k,v in res['binary_vs_comparison'].items()if k.startswith('strong/')}
    if NAMES[3]in obj:
        x=obj[NAMES[3]];res['numerical']=number_summary(x)
        if old:res['binary_vs_numerical_at_half']=binary_join({z:(int(a>.5) if a>=0 else a)for z,a in zip(layout(True),x)},old)
        if NAMES[1]in obj:
            scores={z[:-1]:a for z,a in zip(layout(True),x)}
            values={}
            for z,a in zip(layout(),obj[NAMES[1]]):
                if z[:-1] not in scores or (not tie_ok and z[1]==z[-1]):continue
                b=scores[z[:-1]]
                add(values,z[0],('strong/' if z[1]in (10,90)else 'fixed/')+z[2],eq(a,int(b>z[-1]/100) if b>=0 else b))
            res['numerical_vs_comparison']=aggregate(values)
    return res
if __name__=='__main__':
    for f in sys.argv[1:]:print(canon(report(json.loads(Path(f).read_bytes()))))
