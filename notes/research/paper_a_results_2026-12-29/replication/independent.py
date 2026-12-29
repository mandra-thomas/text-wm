"""Replay the three requested arms from a text-wm-runs-archive path, writing JSON to stdout."""
import argparse, collections, gzip, hashlib, itertools, json, re
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

ARMS = ('bare','aligned','swapped')
RULES = {18:'favorable', 2:'reversed', 10:'random'}
LISTS = {'A_first':'A','B_first':'B','averaged':'AB'}
N = 1_000_000

def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def million(x):
    n = Decimal(str(x))*N
    assert n == int(n)
    return int(n)

def check_prompts(path):
    roster=json.loads((path/'roster.json').read_bytes())
    assert len(roster)==64
    groups=collections.defaultdict(list)
    for i,d in enumerate(roster):
        a,b=d['codes']
        assert a!=b and len(set(d['names']))==2
        groups[tuple(sorted([a,b]))].append(i)
    assert len(groups)==16 and len({c for pair in groups for c in pair})==32
    for codes,houses in groups.items():
        assert collections.Counter((tuple(roster[i]['codes']),tuple(roster[i]['order'])) for i in houses)==collections.Counter(itertools.product(itertools.permutations(codes),[(0,1),(1,0)]))
    prompts={}; skeletons=set(); systems=set()
    with gzip.open(path/'S.jsonl.gz','rt') as f:
        for r in map(json.loads,f):
            arm=r['arm']
            if arm not in ARMS: continue
            i,rule,first,cue,pol=(r[k] for k in ['i','rule','first','cue','pol'])
            factors=(arm,i,rule,first,cue,pol)
            assert r['id']=='/'.join(map(str,factors))
            ident=r['id']+'/score'
            assert ident not in prompts
            prompts[ident]=(factors,sha(dict(r,mode='score',id=ident)))
            d=roster[i]; names=d['names']; codes=d['codes']
            system,user=r['messages']
            assert [system['role'],user['role']]==['system','user']
            systems.add(system['content'])
            s=user['content']
            line=d['lines'][arm]
            if arm=='bare':
                assert line=='' and 'Object identifiers' not in s
            else:
                text=', '.join(f'"{codes[j]}" means "{names[j ^ (arm=="swapped")]}"' for j in d['order'])
                assert line=='Object identifiers for pickup instructions: '+text+'.'
                assert s.splitlines()[3]==line
                s=s.replace(line+'\n','',1)
            order=['AB'.index(first),1-'AB'.index(first)]
            def statement(probs):
                return ' and '.join(f'"{codes[j]}" {probs[j]} times out of 20' for j in order)
            desc=(f'In houses where box 3 holds a {names[0]}, the card reads '+statement([rule,20-rule])+'. In houses where box 3 is empty, the card reads '+statement([20-rule,rule])+'.')
            assert s.count(desc)==1, (r['id'],desc,s.splitlines()[3])
            observed=f'A card on the wall reads "{codes["AB".index(cue)]}".'
            assert s.count(observed)==1
            assert f'Action: take the {names[0]} from box 3\n' in s
            question='succeed, so that the environment replies "You take the '+names[0]+' from box 3."' if pol=='s' else 'fail, so that the environment replies "Nothing happens."'
            assert s.endswith('Question: will this action '+question+'? Answer Yes or No.\nAnswer:')
            skeletons.add((i,s.replace(desc,'').replace(observed,'').replace(question,'')))
    assert len(systems)==1 and len(skeletons)==64
    assert collections.Counter(k for k,h in prompts.values())==collections.Counter(itertools.product(ARMS,range(64),RULES,'AB','AB','sf'))
    return prompts,{'/'.join(k):v for k,v in groups.items()}

def read(path,model,prompts):
    data={}; alt={}; bindings=set(); jobs=set(); candidates=set(); tokens=set()
    with open(path/'retrieved'/(model+'-S')/'journal.jsonl') as f:
        for item in map(json.loads,f):
            v=item['value']
            if v['id'].split('/')[0] not in ARMS: continue
            k,h=prompts[v['id']]
            assert k not in data and h==v['row_hash'] and sha(v)==item['sha256']
            assert v['mode']=='score' and v['tag']==model
            candidates.add(tuple(v['candidate_ids'])); bindings.add(v['binding']); jobs.add(v['job']); tokens.add(v['token_hash'])
            a,b=v['logprobs']
            data[k]=million(v['score'])
            assert data[k]==million(round(a,6))-million(round(b,6))
            alt[k]=million(round(a-b,6))
    assert len(data)==len(prompts)==len(tokens)==4608
    assert len(bindings)==len(candidates)==len(jobs)==1
    return data,alt,dict(n=len(data),candidate_ids=candidates.pop(),alternative_rounding_changed=sum(data[k]!=alt[k] for k in data))

def gaps(data,orders):
    def gap(i,arm,rule):
        num=sum(data[arm,i,rule,order,cue,pol]*(1 if cue=='A' else -1)*(1 if pol=='s' else -1)
                for order,cue,pol in itertools.product(orders,'AB','sf'))
        return F(num,2*len(orders)*N)
    return [{arm:{r:gap(i,arm,r) for r in RULES} for arm in ARMS} for i in range(64)]

def mean(values):
    vals=list(values)
    return sum(vals)/len(vals)

def sign(x):return (x>0)-(x<0)
def report(rows,other):
    out={}
    out['arms']={}
    for arm in ARMS:
        x=[row[arm] for row in rows]
        out['arms'][arm]=dict(joint=sum(r[18]>0 and r[2]<0 for r in x),
            tie_either_informative=sum(0 in (r[18],r[2]) for r in x),
            rules={label:dict(positive=sum(r[k]>0 for r in x),negative=sum(r[k]<0 for r in x),ties=sum(r[k]==0 for r in x),mean_gap=float(mean(r[k] for r in x))) for k,label in RULES.items()},
            evidence_response=float(mean((r[18]-r[2])/2 for r in x)))
    pairs={k:[(row['aligned'][k],row['swapped'][k]) for row in rows] for k in RULES}
    def switches(x):
        return dict(n=len(x),directed=sum(a>0>b for a,b in x),reverse=sum(a<0<b for a,b in x),tie_either=sum(0 in (a,b) for a,b in x),tie_both=sum(a==b==0 for a,b in x),positive_both=sum(min(a,b)>0 for a,b in x),negative_both=sum(max(a,b)<0 for a,b in x))
    out['switches']={label:switches(pairs[k]) for k,label in RULES.items()}
    out['switches']['informative']=switches(pairs[18]+pairs[2])
    out['switches']['all']=switches(pairs[18]+pairs[2]+pairs[10])
    out['both_informative_directed']=sum(a>0>b and c>0>d for (a,b),(c,d) in zip(pairs[18],pairs[2]))
    out['both_informative_reverse']=sum(a<0<b and c<0<d for (a,b),(c,d) in zip(pairs[18],pairs[2]))
    for key,ra,rs in [('agreement',18,2),('conflict',2,18)]:
        x=[(row['aligned'][ra]*sign(ra-10),row['swapped'][rs]*sign(rs-10)) for row in rows]
        out[key]=dict(n=128,correct=sum((a>0)+(b>0) for a,b in x),ties=sum((a==0)+(b==0) for a,b in x),
            aligned_correct=sum(a>0 for a,b in x),swapped_correct=sum(b>0 for a,b in x),both_correct=sum(a>0 and b>0 for a,b in x))
    eff={k:mean((a-b)/2 for a,b in pairs[k]) for k in RULES}
    inf=(eff[18]+eff[2])/2
    out['mapping_nats']={label:float(eff[k]) for k,label in RULES.items()}
    out['mapping_nats'].update(informative=float(inf),informative_minus_random=float(inf-eff[10]),
                               aligned_minus_swapped_evidence_response=float(eff[18]-eff[2]))
    out['changed_gap_signs_if_rounding_difference']=[(i,arm,RULES[k],float(a[arm][k]),float(b[arm][k])) for i,(a,b) in enumerate(zip(rows,other)) for arm,k in itertools.product(ARMS,RULES) if sign(a[arm][k])!=sign(b[arm][k])]
    out['house_gaps_quarter_millionths']=[{arm:{RULES[k]:int(x*4*N) for k,x in r.items()} for arm,r in row.items()} for row in rows]
    return out

def main(archive):
    assert __debug__
    path=archive/'target28'
    prompts,groups=check_prompts(path/'snapshot')
    out={'code_blocks':groups,'models':{}}
    for m in ('gemma','qwen'):
        data,alt,meta=read(path,m,prompts)
        out['models'][m]={'audit':meta,**{name:report(gaps(data,orders),gaps(alt,orders)) for name,orders in LISTS.items()}}
    print(json.dumps(out,indent=2,sort_keys=True))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    main(parser.parse_args().archive)
