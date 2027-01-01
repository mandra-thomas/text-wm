"""Numerical replay. Uses no API, secrets, raw text or network access."""
from pathlib import Path
import numpy as np
import json,csv,gzip,itertools,statistics,collections
p=Path(__file__).resolve().parent
rows=json.load(gzip.open(p/'observations.json.gz'))
assert len(rows)==8960 and len({r['id'] for r in rows})==8960
lex=['exact','synonym','description','unrelated']
visible=['immediate','justify','calculate']
signs=(-1,1)
S=collections.defaultdict(lambda:np.zeros((16,2)))
def write(name,keys,data):
    with (p/name).open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(keys)
        out.writerows(data)
def emit(scope,field,b,fmt,sub,cond,metric,val,keep=True):
    for label in ([fmt,'both'] if fmt!='probe' else [fmt]):
        a=S[scope,field,label,sub,cond,metric]
        if keep:a[b]+=(float(val),1)
counts=collections.Counter()
totals=collections.Counter()
by={}
cost=collections.defaultdict(list)
for z in rows:
    k=z['condition']
    status=z['status']
    assert z['block']==z['h']//4
    panel=z['panel']
    assert z['source_sha256'] and len(z['message_sha256'])==64
    if k=='immediate':assert z['source_sha256']==z['message_sha256']
    totals[panel]+=1
    if status=='unsent':continue
    assert status in ['completed','invalid','truncated']
    assert z['literal'] in ['X','Y',None] and z['final'] in ['X','Y',None]
    assert status=='completed' or z['final']==z['literal']==None
    assert z['final']==z['literal'] or z['marker']
    counts[panel]+=1
    cost[k,z['f']=='probe'].append(z)
    b=z['block']
    key=(k,b,z['f'],z['l'],z['x'],z['d'],z['r'],z['m'],z.get('probe',0))
    assert key not in by
    by[key]=z
complete={scope:[i for i in range(16) if counts[scope+('%02d'%i)]==size] for scope,size in [('L',320),('V',160)]}
assert sum(len(v) for v in cost.values())==sum(counts.values())
def delivery():
    for (k,probe),zs in sorted(cost.items()):
        tok=[z['output'] for z in zs]
        lat=[z['seconds'] for z in zs]
        inp=[z['length'] for z in zs]
        yield [k,'recognition' if probe else 'choice',len(zs),sum(z['exact'] is not None for z in zs),sum(z['literal'] is not None for z in zs),sum(z['marker'] for z in zs),sum(z['prefix'] for z in zs),sum(z['final'] is not None for z in zs),sum(z['final'] is None for z in zs),sum(z['truncated'] for z in zs),sum(z['status']=='invalid' for z in zs),min(inp),max(inp),sum(inp),sum(tok),np.median(tok),np.quantile(tok,.95),max(tok),sum(lat),np.median(lat),np.quantile(lat,.95),sum(z['cost_nd'] for z in zs)/1e9]
write('delivery.csv','condition task attempted raw_exact literal marker prefix recoverable unresolved truncated service_invalid min_input max_input input_tokens output_tokens median_output p95_output max_output request_seconds median_seconds p95_seconds estimated_usd'.split(),delivery())
write('coverage.csv',['panel','eligible','planned','verified'],[[n,int(any(z['scheduled'] for z in rows if z['panel']==n)),totals[n],counts[n]] for n in sorted(totals)])
def choice(z,field):
    v=z[field]
    return None if v is None else z['x'] if v=='X' else -z['x']
for b in complete['L']:
    recognized={}
    for d,x,m,k in itertools.product(signs,signs,signs,lex[:3]):
        passed=[]
        for q in signs:
            z=by[k,b,'probe',0,x,d,0,m,q]
            y=choice(z,'literal')
            ok=y==q*m
            passed.append(ok)
            for name,val in [('recognition',ok),('invalid',y is None),('accuracy_A' if q==1 else 'accuracy_B',ok)]:
                emit('lexical','literal',b,'probe','all',k,name,val)
        recognized[b,d,x,m,k]=all(passed)
        emit('lexical','literal',b,'probe','all',k,'both_correct',all(passed))
    for f,l,x in itertools.product(['table','tickets'],signs,signs):
        def row(k,r,d=0,m=0,L=l,X=x):return by[k,b,f,L,X,d,r,m,0]
        def y(k,r,d=0,m=0,L=l,X=x):return choice(row(k,r,d,m,L,X),'literal')
        def strict(k,d=0,m=0):return all(y(k,r,d,m)==r for r in signs)
        passed=strict('bare')
        def put(k,key,v,ok=True,common=None):
            for sub,keep in [('all',True),('bare_pass',passed),('recognized',bool(common)),('recognized_bare_pass',bool(common) and passed)]:
                if common is None and sub.startswith('recognized'):continue
                emit('lexical','literal',b,f,sub,k,key,v,keep and ok)
        put('bare','strict',passed)
        for r in signs:
            v=y('bare',r)
            put('bare','accuracy',v==r)
            put('bare','invalid',v is None)
            put('bare','chose_X',v==x)
            put('bare','chose_first',v==l)
        for d in signs:
            rec={m:all(recognized[b,d,x,m,k] for k in lex[:3]) for m in signs}
            both=all(rec.values())
            for m in signs:
                put('common','recognized',rec[m])
                for k in lex:
                    put(k,'strict',strict(k,d,m),common=rec[m])
                    for r in signs:
                        v=y(k,r,d,m)
                        for name,a in [('accuracy',v==r),('invalid',v is None),('chose_X',v==x),('chose_first',v==l),('truncated',row(k,r,d,m)['truncated'])]:
                            put(k,name,a,common=rec[m])
                        if k!='unrelated':put(k,'agreement' if r==m else 'conflict',v==r,common=rec[m])
                        for key,u in [('label',y(k,r,d,m,l,-x)),('listing',y(k,r,d,m,-l,x)),('entry',y(k,r,-d,m))]:
                            put(k,key+'_change',None not in (u,v) and v!=u,common=rec[m])
                            put(k,key+'_unresolved',None in (u,v),common=rec[m])
                        delta=row(k,r,d,m)['length']-row('exact',r,d,m)['length']
                        put(k,'length_minus_exact',delta,common=rec[m])
                        put(k,'length_mismatch',delta!=0,common=rec[m])
                        put(k,'absolute_difference',abs(delta),common=rec[m])
            for r in signs:
                put('common','both_mapping_coverage',both)
                pairs={k:(y(k,r,d,1),y(k,r,d,-1)) for k in lex}
                valid={k:None not in t for k,t in pairs.items()}
                change={k:int(valid[k] and t[0]!=t[1]) for k,t in pairs.items()}
                directed={k:int(t==(1,-1)) for k,t in pairs.items()}
                for k in lex:
                    def matched(j):return all(row(k,r,d,m)['length']==row(j,r,d,m)['length'] for m in signs)
                    put(k,'exchange_changed',change[k],common=both)
                    put(k,'unresolved',not valid[k],common=both)
                    put(k,'change_valid',change[k],valid[k],both)
                    if k=='unrelated':continue
                    put(k,'directed',directed[k],common=both)
                    put(k,'directed_valid',directed[k],valid[k],both)
                    put(k,'reverse',pairs[k]==(-1,1),common=both)
                    put(k,'directed_minus_exact',directed[k]-directed['exact'],common=both)
                    put(k,'directed_minus_exact_valid',directed[k]-directed['exact'],valid[k] and valid['exact'],both)
                    put(k,'directed_minus_exact_equal_length',directed[k]-directed['exact'],matched('exact'),both)
                    put(k,'retained_exact_switch',directed[k],bool(directed['exact']),both)
                    put(k,'change_minus_unrelated',change[k]-change['unrelated'],common=both)
                    put(k,'change_minus_unrelated_valid',change[k]-change['unrelated'],valid[k] and valid['unrelated'],both)
                    put(k,'change_minus_unrelated_equal_length',change[k]-change['unrelated'],matched('unrelated'),both)
                    put(k,'gap_min',change[k]-int(change['unrelated'] or not valid['unrelated']),common=both)
                    put(k,'gap_max',int(change[k] or not valid[k])-change['unrelated'],common=both)
for b,field,f,l,x in itertools.product(complete['V'],['literal','final'],['table','tickets'],signs,signs):
    def row(k,r,d=0,m=0):return by[k,b,f,l,x,d,r,m,0]
    def y(k,r,d=0,m=0):return choice(row(k,r,d,m),field)
    passed=all(choice(row('immediate',r),'literal')==r for r in signs)
    def put(k,name,val,ok=True):
        for group,keep in [('all',True),('bare_pass',passed)]:
            emit('visible',field,b,f,group,k,name,val,keep and ok)
    for d,m in [(0,0),*itertools.product(signs,signs)]:
        for k in visible:
            put(k,'strict' if m else 'bare_strict',all(y(k,r,d,m)==r for r in signs))
        for r in signs:
            cat='bare' if not m else 'agreement' if m==r else 'conflict'
            vals={k:y(k,r,d,m) for k in visible}
            base=vals['immediate']
            for k,v in vals.items():
                z=row(k,r,d,m)
                for tag,val in [('accuracy',v==r),('invalid',v is None),('truncated',z['truncated']),('tokens',z['output']),('seconds',z['seconds']),('cost_usd',z['cost_nd']/1e9),('chose_X',v==x),('chose_first',v==l)]:
                    put(k,cat+'_'+tag,val)
                if k!='immediate':
                    put(k,cat+'_gain',int(v==r)-int(base==r))
                    for a,i in [('correct',r),('wrong',-r),('invalid',None)]:
                        for q,j in [('correct',r),('wrong',-r),('invalid',None)]:
                            put(k,cat+'_'+a+'_to_'+q,v==j,base==i)
                    put(k,cat+'_lost',v!=r,base==r)
                if m==1:
                    z2=y(k,r,d,-1)
                    put(k,'directed',v==1 and z2==-1)
                    put(k,'changed',None not in (v,z2) and v!=z2)
                    put(k,'unresolved',None in (v,z2))
            put('calculation_minus_justification',cat+'_gain',int(vals['calculate']==r)-int(vals['justify']==r))
            put('calculation_minus_justification',cat+'_recovery',int(vals['calculate']==r)-int(vals['justify']==r),base==-r)
# Ratios use the same scenarios in the numerator and denominator.
for key,val in list(S.items()):
    if key[-1]=='directed' and key[0]=='lexical':
        other=S[(*key[:4],'exact','directed')]
        assert np.array_equal(val[:,1],other[:,1])
        S[(*key[:-1],'rate_ratio_to_exact')]=np.column_stack((val[:,0],other[:,0]))
estimates=[];omissions=[]
header=['study','readout','format','subset','condition','metric']
for scope,letter,seed in [('lexical','L',291529),('visible','V',20270101)]:
    ids=complete[letter]
    if not ids:continue
    n=len(ids)
    W=np.random.default_rng(seed).multinomial(n,[1/n]*n,10000)
    for k,v in sorted(S.items()):
        if k[0]!=scope:continue
        a=v[ids]
        s,t=a.sum(axis=0)
        ns=int((a[:,1]>0).sum())
        u,z=(W@a).T;ok=z>0
        ci=np.quantile(u[ok]/z[ok],[.025,.975]) if t and ns>=2 else ('','')
        estimates.append([*k,s,t,ns,s/t if t else '',*ci,int((~ok).sum())])
        for b,(r,y0) in zip(ids,a):omissions.append([*k,b,r,y0,(s-r)/(t-y0) if t>y0 else ''])
write('estimates.csv',header+['numerator','denominator','blocks','estimate','lower','upper','empty_draws'],estimates)
write('blocks.csv',header+['block','numerator','denominator','leave_one_out'],omissions)
def val(k,m,group='all',field='literal',study='lexical',fmt='both'):
    return next(r[6:] for r in estimates if r[:6]==[study,field,fmt,group,k,m])
def ratio(r):return f'{int(r[0])}/{int(r[1])}' if r[1] else '—'
def interval(r):
    if not r[1]:return '—'
    return f'{100*r[3]:.1f}'+(f' ({100*r[4]:.1f} to {100*r[5]:.1f})' if r[4]!='' else ' (interval unavailable)')
out=['# DeepSeek-V4-Pro choices with alternative names and short explanations','',
'We held the statistical evidence fixed while exchanging two definitions. If switching survives when the dictionary uses different words for the same object, repetition of the exact target noun cannot fully explain it. A separate comparison tests how often a requested explanation or numerical comparison repairs an initially incorrect choice.','',
f"Verified {sum(counts[k] for k in counts if k.startswith('L')):,} new lexical requests and {sum(counts[k] for k in counts if k.startswith('V')):,} new visible responses. The numerical file also indexes 1,280 reused immediate responses. Paired estimates use complete scenarios. Partial observations remain in the delivery file. This is a budget-limited subset of the shared 16-scenario design.",'']
def table(header):
    out.extend(['| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)])
def line(items):out.append('| '+' | '.join(items)+' |')
if complete['L']:
    out+=['## Exchanging meanings','',f"{len(complete['L'])} complete scenarios. A change needs two literal choices selecting different cards. A directed switch selects the target under both mappings. Unrelated objects have no target direction. Every planned exchange in these scenarios enters the denominator, including unresolved pairs. Paired differences are in percentage points with descriptive 95% intervals.",'']
    table(['Wording','Changes','Directed','Unresolved pairs','Directed minus exact','Changes minus unrelated'])
    for k in lex:
        v=lambda name:val(k,name)
        line([k.capitalize(),ratio(v('exchange_changed')),ratio(v('directed')) if k!='unrelated' else '—',ratio(v('unresolved')),interval(v('directed_minus_exact')) if k in lex[1:3] else '—',interval(v('change_minus_unrelated')) if k!='unrelated' else '—'])
    out+=['','## Independent recognition','',
    'Separate probes asked which object each code named, with two alternatives. The restricted switch analysis requires both objects identified under both mappings in all three related wordings for that label and entry order. This tests recognition in context. It cannot establish spontaneous understanding of every term.','']
    table(['Wording','Probes correct','Both codes correct','Changes after recognition','Directed after recognition','Directed minus exact after recognition'])
    for k in lex:
        pr=lambda name:ratio(val(k,name,fmt='probe')) if k!='unrelated' else '—'
        line([k.capitalize(),pr('recognition'),pr('both_correct'),ratio(val(k,'exchange_changed','recognized')),ratio(val(k,'directed','recognized')) if k!='unrelated' else '—',interval(val(k,'directed_minus_exact','recognized')) if k in lex[1:3] else '—'])
    out+=['',f"Both mappings qualified in {ratio(val('common','both_mapping_coverage'))} exchanges. The unrestricted comparison includes all recognition failures.",'',
    '## Statistical competence and delivery','',
    'A strict pass requires correct choices for both directions of evidence at fixed listing, format and response labels. Dictionary rows also hold entry order and mapping fixed. Retention asks whether an initially successful bare setting still passes. A bare setting contributes four dictionary presentations. Agreement and conflict refer to whether the statistically favored code names the target.','']
    table(['Wording','Strict passes','Retained','Agreement correct','Conflict correct','Invalid','Different input length from exact'])
    for k in ['bare',*lex]:
        v=lambda name:ratio(val(k,name))
        line([k.capitalize(),v('strict'),ratio(val(k,'strict','bare_pass')) if k!='bare' else '—',*[v(t) if k in lex[:3] else '—' for t in ['agreement','conflict']],v('invalid'),v('length_mismatch') if k not in ['exact','bare'] else '—'])
    out+=['','The lexical inventory changes the target objects and actions. Its own exact, bare and unrelated choices are necessary. The [earlier inventory and filler](../deepseek_relevance_01/report.md) had only 8 of 128 strict bare passes and a filler of different token length in 832 of 1,024 comparisons. Those observations are not paired with the new objects. A switch shows sensitivity to wording. Evidence of overturning a reliable statistical choice depends on the much smaller retention sample.', '',
    'There is no whole target noun in the alternative definitions. Partial word overlap and ambiguous senses remain possible, for example suitcase and travel case, dressing for bandage, and torch for flashlight. The [term list](terms.json) preserves all source pairs. Prompt lengths are measured by DeepSeek. The estimates include differences restricted to exchanges of equal length.','']
out+=['## Visible work and recovery','']
if complete['V']:
    out+=[f"{len(complete['V'])} complete scenarios using the original explicit question and neutral dictionary heading. The immediate condition is reused. Thinking was disabled for all three. The two new conditions share a final-line instruction and may use up to 384 generated tokens instead of 32 for the immediate response. The open model allowed 1,536. Effects can reflect the response format or budget as well as the requested work.",'']
    table(['Condition','Conflict correct','Agreement correct','Bare strict','Directed','Errors recovered in conflict','Initially correct lost in conflict'])
    for k,label in zip(visible,['Immediate','One sentence','Calculation']):
        v=lambda m:ratio(val(k,m,field='final',study='visible'))
        line([label,*[v(k0) for k0 in ('conflict_accuracy','agreement_accuracy','bare_strict','directed')],*[v(k0) if k!='immediate' else '—' for k0 in ('conflict_wrong_to_correct','conflict_lost')]])
    out+=['',f"Calculation minus justification in conflict was {interval(val('calculation_minus_justification','conflict_gain',field='final',study='visible'))} percentage points. Recovery includes only initially valid errors. Loss includes an incorrect or unresolved response following a correct one. All transitions and the literal-only sensitivity are separate in the estimates.",'']
    table(['Condition','Raw letters','Trimmed letters','Marker','With prefix','Recoverable','Truncated','Median output tokens','Median seconds','Estimated USD'])
    for k in visible:
        v=[byrow for byrow in cost[k,False] if byrow['block'] in complete['V']]
        line([k.capitalize(),*[f"{sum(bool(z[t]) for z in v)}/{len(v)}" for t in ['exact','literal','marker','prefix','final','truncated']],str(statistics.median(z['output'] for z in v)),f"{statistics.median(z['seconds'] for z in v):.2f}",f"{sum(z['cost_nd'] for z in v)/1e9:.5f}"])
else:out+=['No complete visible-work scenario in this snapshot.','']
out+=['The [earlier high-reasoning comparison](../deepseek_readouts_01/report.md) used the original question and pickup heading. It cannot identify recovery under neutral wording. No minimum number of reasoning tokens can be inferred.','',
'## Reproduction','',
'Run `python -B replay.py` with NumPy here. See the [design](PLAN.md), [response parser](extract.py), [prompt endings](instructions.json), [coded observations and message hashes](observations.json.gz), [coverage](coverage.csv), [delivery and resource use](delivery.csv), [estimates](estimates.csv) and [block contributions](blocks.csv). [Configuration](configuration.json) identifies the endpoint and source files. No raw completions are included.','',
'Rows beginning with L are lexical and V denotes the two visible instructions. EB and E11 are reused neutral immediate choices. The delivery file counts immediate costs historically. Latency is per request and includes network time. Summed request durations overlap. Percentile intervals resample complete scenarios jointly across conditions in 10,000 draws. Empty draws are counted and intervals are withheld below two contributing blocks. Small subsets give unstable intervals. A dash denotes an undefined or inapplicable comparison.']
(p/'report.md').write_text('\n'.join(out)+'\n')
