"""Build the three manuscript tables and audit numerical sensitivity from the same score files."""
import analysis as a
import collections, json, gzip, csv, math
import numpy as np
root=a.root
def read(f):return list(csv.DictReader((root/(f+'.csv')).open()))
def show(x):
    if x in ('',None):return '—'
    return f'{float(x):.3f}'
names={'gemma':'Gemma-4-31B','qwen':'Qwen3.8-27B','olmo':'OLMo-2-7B','llama3.1-8b':'Llama-3.1-8B','mistral-7b-v0.3':'Mistral-7B','qwen3-8b':'Qwen3-8B','qwen3.5-9b':'Qwen3.5-9B'}
panels={'original':'Original 32','historical16':'Original subset 16, crossed across runs','reference64':'Fresh 64','glossary_exact':'Glossary 32','factorial32':'Fresh factorial 32','integrated32':'Same-run 32','retrieval16':'ALFWorld 16','requests96':'Ordinary 96'}
def table(head,rows):return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [head,['---']*len(head),*rows])
def write(name,s): (root/name).write_text(s+'\n')
def mean(r):return r['listing']=='mean' and r['entry'] in ('mean','fixed')
def key(r):return tuple(r[k] for k in ['panel','model','listing','entry'])
rankings=read('rankings');mapping=read('mapping')
ranks={key(r)+(r['arm'],):r for r in rankings}
maps={key(r):r for r in mapping}
A=[];C=[];B=[]
for m,name in names.items():
 for st,panel in panels.items():
    rows=[r for r in mapping if r['panel']==st and r['model']==m]
    if st=='integrated32' and m in ('gemma','qwen') and not rows:
        A.append([name,panel]+['—']*9)
    for r in rows:
        if mean(r):A.append([name,panel]+[show(r.get(k)) for k in ['K_F','K_R','K_N','K_U','K_L','K_info','total','frequency','residual']])
        if st not in ('historical16','integrated32'):continue
        al,sw=[ranks[key(r)+(arm,)] for arm in ['aligned','swapped']]
        B.append([name,panel,r['listing'],r['entry'],show(r['K_info']),al['joint'],sw['joint'],r['directed'],r['reverse'],r['ties'],r['agreement'],r['conflict']])
    for r in rankings:
        if r['panel']!=st or r['model']!=m or not mean(r):continue
        z=maps.get(key(r),{}) if r['arm'] in ('aligned','swapped') else {}
        C.append([name,panel,r['arm'].replace('swapped','exchanged')]+[show(r[k]) for k in ('M','abs_M','O','H')]+[show(z.get('K_info')),z.get('directed','—')]+[r[k] for k in ('joint','corrected','restored','damaged')]+[show(r[k]) for k in ('reward','reward_after')])
write('table_a.md','''# Table A. How strongly does the score follow the code that names the target?

Values are in nats. The informative effect averages the favorable and reversed effects. Total is informative minus balanced. Frequency is the mean of high and low minus balanced. Residual is informative minus the mean of high and low. Each effect uses both statistical listings. Original 32 and fresh 64 have the original entry arrangement per house. The remaining measured rows average both orders of the dictionary entries. Blank comparisons are unavailable. The same-run study is pending until its verified measurements appear here.

'''+table(['Model','Roster','Favorable','Reversed','Balanced','High','Low','Informative','Total','Frequency','Residual'],A))
write('table_b.md','''# Table B. Exchanging meanings on the original houses

The available historical subset combines separate acquisitions. A complete same-run result requires 32 houses. The first two order columns give which code appears first in the assignment frequencies and the dictionary respectively. Mean averages scores before testing signs. Each joint count is out of the number of houses. Switches, ties and accuracies count two informative rules per house. Ties refer to either mapped ranking. [All margins, favorable and reversed counts](rankings.csv) and [switch categories](mapping.csv) are reported separately.

'''+table(['Model','Roster','Counts','Definitions','Effect in nats','Aligned joint','Exchanged joint','Directed','Reverse','Tied','Agree correct','Conflict correct'],B))
write('table_c.md','''# Table C. Why rankings change and what random subtraction recovers

All values average statistical listings before ranking. Where available, both dictionary orders are also averaged. Signed and absolute midpoint, response, margin and mapping effect are averages of house values in nats. Switches are out of twice the number of houses and compare the two mapped rows together. Joint, after subtraction, restored and damaged are house counts. The last two columns give expected reward at a fixed zero cutoff before and after subtraction. Blanks mark comparisons without an exchange. No matched dictionary deliberation outcomes were available at this release. Literal answers will be reported as categories separately from native answer-boundary scores.

'''+table(['Model','Roster','Mapping','Midpoint','Absolute midpoint','Response','Margin','Effect','Switches','Joint','After','Restored','Damaged','Reward','After'],C))
data=a.load('scores.json.gz')
for f in sorted(root.glob('integrated-*.json.gz')):data+=json.load(gzip.open(f))
groups=collections.defaultdict(list);coverage=[];sens=[]
for row in data:
 st,m,i,b,arm,o,d,law,c,p,s,y,no,g=row
 groups[st,m,arm].append(row)
for (st,m,arm),rs in sorted(groups.items()):
    full=all(r[-1]!=None for r in rs)
    coverage.append(dict(panel=st,model=m,mapping=arm,houses=len(set(r[2] for r in rs)),blocks=len(set(r[3] for r in rs)),laws=''.join(l for l in 'FRNUL' if any(r[7]==l for r in rs)),listing='AB',entries='both' if st in ['glossary_exact','factorial32','integrated32'] else 'none' if arm in ['request','bare'] else 'opposite per house' if st=='reverse_card' else 'fixed per house',goal='retrieve' if arm=='request' else 'explore',question='pickup success and failure',inference='immediate BF16',rows=len(rs),mean_binary_mass=np.mean([math.exp(r[11])+math.exp(r[12]) for r in rs]),logits_available=sum(r[-1]!=None for r in rs),status='measured'))
    x=a.cube(rs)[0]
    for alt in ['unrounded']+(['logit'] if full else []):
        y=a.cube(rs,alt)[0]
        for (o,d,v),(_,_,u) in zip(a.views(x),a.views(y),strict=True):
            base=(v[:,0,:,0]-v[:,0,:,1])/1e6;new=(u[:,0,:,0]-u[:,0,:,1]).astype(float)
            def joint(z):return (z[:,0]>0)&(z[:,1]<0)
            sens.append(dict(panel=st,model=m,arm=arm,listing=o,entry=d,method=alt,max_gap_drift=abs(base-new).max(),informative_sign_changes=int((np.sign(base[:,:2])!=np.sign(new[:,:2])).sum()),joint_changes=int((joint(base)!=joint(new)).sum()),random_sign_changes=int((np.sign(base[:,2])!=np.sign(new[:,2])).sum())))
for m in ('gemma','qwen'):
 if ('integrated32',m,'aligned') not in groups:
    for arm in ['aligned','swapped']:coverage.append(dict(panel='integrated32',model=m,mapping=arm,houses=32,blocks=8,laws='FRNUL',listing='AB',entries='both',goal='explore',question='pickup success and failure',inference='immediate BF16',rows=2560,status='queued'))
a.csvout('coverage',coverage);a.csvout('numerical',sens)
# Compare signs at the same gap construction before and after rounding, including subtraction.
audit=[];switch=[]
orig={(r[1],r[2],r[4],r[5],r[6],r[7],r[8],r[9]):r for r in data if r[0] in ('original','reverse_card')}
subset={r[2] for r in data if r[0]=='reverse_card'}
for m in names:
 for st in panels:
    arms={}
    for arm in ['request','bare','aligned','swapped']:
        rs=groups.get((st,m,arm),[])
        if st=='historical16' and arm in ('aligned','swapped'):
            rs=[r for r in orig.values() if r[1]==m and r[2] in subset and r[4]==arm]
        if not rs:continue
        x=a.cube(rs)[0];y=a.cube(rs,'unrounded')[0]
        for (o,d,v),(_,_,u) in zip(a.views(x),a.views(y),strict=True):
            p=v[:,0,:,0]-v[:,0,:,1];q=u[:,0,:,0]-u[:,0,:,1]
            def signs(z):
                f,r,n=z[:,:3].T
                return int(((f>0)&(r<0)).sum()),int(((f>n)&(r<n)).sum())
            audit.append(dict(panel=st,model=m,listing=o,entry=d,arm=arm,primary_joint=signs(p)[0],unrounded_joint=signs(q)[0],primary_after=signs(p)[1],unrounded_after=signs(q)[1]))
            arms[arm,o,d]=(p,q)
    for arm,o,d in arms:
        if arm!='swapped':continue
        x,y=arms['aligned',o,d];v,w=arms[arm,o,d]
        def count(x,v):return int(((x[:,:2]>0)&(v[:,:2]<0)).sum())
        switch.append(dict(panel=st,model=m,listing=o,entry=d,primary=count(x,v),unrounded=count(y,w),max_K_drift=np.max(abs((x-v)/2e6-((y-w)/2).astype(float)))))
a.csvout('subtraction_sensitivity',audit);a.csvout('switch_sensitivity',switch)
