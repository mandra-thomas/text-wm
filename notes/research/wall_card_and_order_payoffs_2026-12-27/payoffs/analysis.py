"""Replay increasing threshold policies on verified, paired original-house score records.

Run with Python 3.10+ and NumPy. Pass the order-study root and the original
reproduction package's analysis directory as positional arguments, followed by
a new output directory. Keep the per-family audit file private.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import gzip
import json

import numpy as np

TAGS = {'gemma': 'gemma4-31b-it', 'qwen': 'qwen3.8-27b', 'qwen3.5-9b': 'qwen3.5-9b',
        'qwen3-8b': 'qwen3-8b', 'llama3.1-8b': 'llama3.1-8b', 'mistral-7b-v0.3': 'mistral-7b-v0.3'}
RULES = ('favorable', 'reversed')
MODES = ('original', 'swapped', 'averaged')
SIGNS = np.array([[1,-1],[-1,1]], dtype=np.int64)
SCALE = 4_000_000
NEVER = np.iinfo(np.int64).max
N = 96


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load_sources(study, analysis):
    original = study/'snapshot/original'
    reference = read(original/'original_receipts.json')
    records = []
    for label in ('baseline', 'swapped'):
        raw = gzip.decompress((original/(label+'.jsonl.gz')).read_bytes())
        assert sha256(raw).hexdigest() == reference['uncompressed_sha256'][label]
        rows = list(map(json.loads,raw.splitlines()))
        assert len(rows) == len({r['id'] for r in rows}) == 1152
        records.append(rows)
    historical = analysis/'house/inputs.json.gz'
    assert file_sha(historical) == '87b2c38d55b2de2ed36b307d5af9a372fb9cfccae90db06e115367f60ab8dea5'
    house = json.loads(gzip.decompress(historical.read_bytes()))
    families = read(analysis/'generalization/inputs.json')['families']
    assert [f['verb'] for f in families] == house['verb'] and len(families)==N
    assert all(a['B']==b['A'] for a,b in zip(families,families[1:]))
    for a,b in zip(*records,strict=True):
        assert (a['first'],b['first'])==('A','B')
        assert all(a[k]==b[k] for k in ('family','cue','pol','rule','form','arm'))
        f = families[int(a['family'].split('-')[-1])]
        assert 'Your task is to: '+f['verb']+' the '+f[a['cue']]+'.' in a['messages'][1]['content']
    return reference, records, families, house


def load_scores(study, tag, reference, records, house):
    folder = study/'retrieved'/tag
    source = reference['models'][TAGS[tag]]
    cfg = read(folder/'config.json')
    done = read(folder/'DONE.json')
    proof = done['panels']['original']
    assert done['binding'] == digest(cfg)
    assert proof['manifest'] == file_sha(study/'snapshot/original/swapped.jsonl.gz')
    assert proof['sha256'] == file_sha(folder/'original.jsonl')
    assert read(folder/'original.done.json') == dict(binding=done['binding'],**proof)
    assert proof['rows']==1152 and read(folder/'original.released.json')['commit']
    anchor = 'admission-' if 'admission' in done else 'smoke-'
    admission = read(folder/(anchor+done['job']+'.json'))
    assert admission['passed'] and admission['binding']==done['binding']
    paired = np.zeros((2,N,2,2),dtype=np.int64)
    seen = set()
    with (folder/'original.jsonl').open() as stream:
        for a,b,line in zip(*records,stream,strict=True):
            rec = json.loads(line)
            v = rec['value']
            assert rec['sha256']==digest(v) and v['row_hash']==digest(b) and v['id']==b['id']
            assert v['job']==done['job'] and v['binding']==done['binding'] and v['model']==tag
            assert v['revision']==source['meta']['revision'] and v['candidate_ids']==source['tokens']['candidates']
            i = int(a['family'].split('-')[-1])
            key = (i,a['rule'],a['cue'],a['pol'])
            assert key not in seen
            seen.add(key)
            level = {18:2,10:0,2:-2}[a['rule']]
            historic = house['scores'][TAGS[tag]]['evaluation'][f"goal|{level}|H0|{a['cue']}|{a['pol']}"][i]
            old = a['scores'][tag]
            assert historic == [old['lp_yes'],old['lp_no']]
            def ticks(logp):
                y,n = logp
                return round(round(y,6)*1e6)-round(round(n,6)*1e6)
            assert ticks(v['logprobs'])==round(v['score']*1e6)
            if level:
                direction = 1 if a['pol']=='s' else -1
                paired[:,i,int(level<0),int(a['cue']=='B')] += direction*np.array([ticks(historic),ticks(v['logprobs'])])
    assert len(seen)==1152
    saved = read(folder/'original.metrics.json')['summaries']['goal/counts']['families']
    for i in range(N):
        for law,r in enumerate(('18','2')):
            gap = paired[:,i,law,0]-paired[:,i,law,1]
            assert np.array_equal(gap,np.rint(np.asarray(saved[f'evaluation-{i:03d}'][r])*2e6))
    return dict(original=2*paired[0],swapped=2*paired[1],averaged=paired.sum(0))


def folds(families):
    nouns = [{f['A'],f['B']} for f in families]
    for verb in sorted({f['verb'] for f in families}):
        test = [i for i,f in enumerate(families) if f['verb']==verb]
        excluded = set().union(*(nouns[i] for i in test))
        train = [i for i,f in enumerate(families) if f['verb']!=verb and nouns[i].isdisjoint(excluded)]
        assert len(test)>0 and len(train)>0
        yield verb,train,test


def fit(score, laws):
    """Above the cutoff, the better cue adds one unit and the worse subtracts one."""
    x = score[:,laws,:]
    weights = np.broadcast_to(SIGNS[list(laws)], x.shape)
    cuts,ind = np.unique(x.ravel(),return_inverse=True)
    groups = np.bincount(ind.ravel(),weights=weights.ravel()).astype(np.int64)
    assert groups.sum()==0
    advantage = -groups.cumsum()
    if advantage.max()<=0:
        return NEVER
    return min(cuts[advantage==advantage.max()],key=lambda c:(abs(c),c))


def separate(score):
    return np.array([fit(score,(k,)) for k in range(2)])


def shared(score):
    return np.repeat(fit(score,(0,1)),2)


def numeric(t):
    return 'always_pass' if t==NEVER else int(t)/SCALE


def evaluate(x, cut):
    decisions = x>cut[:,:,None]
    gain = (decisions*SIGNS).sum(axis=2)
    p = .5+.2*gain.mean(axis=0)
    # Independently use the expected payoff of every actual try/pass decision.
    direct = np.where(decisions,.5+.4*SIGNS,.5).mean(axis=(0,2))
    np.testing.assert_allclose(p,direct,rtol=0,atol=1e-12)
    out = dict(zip(RULES,map(float,p)))
    out['equal_mix'] = float(p.mean())
    for k,rule in enumerate(RULES):
        out[rule+'_pairs'] = dict(only_better=int(sum(gain[:,k]>0)),only_worse=int(sum(gain[:,k]<0)),
                                 both=int(decisions[:,k].all(1).sum()),neither=int((~decisions[:,k]).all(1).sum()))
    return out


def policies(x,original,splits):
    cuts = {'zero':np.zeros((N,2),dtype=np.int64)}
    for source,values in [('refit',x),('transfer',original)]:
        for kind,selector in [('specific',separate),('shared',shared)]:
            full = np.tile(selector(values),(N,1))
            cuts[f'{source}_{kind}_full']=full
            cv = np.empty_like(full)
            seen = np.zeros(N,dtype=int)
            for _,train,test in splits:
                cv[test] = selector(values[train])
                seen[test] += 1
            assert (seen==1).all()
            cuts[f'{source}_{kind}_held']=cv
    result = {}
    for policy,c in cuts.items():
        metric = evaluate(x,c)
        if policy.endswith('_held'):
            metric['fold_cutoffs'] = [list(map(numeric,c[test[0]])) for _,_,test in splits]
        else:
            metric['cutoffs'] = list(map(numeric,c[0]))
        result[policy] = metric
    for k,rule in enumerate(RULES):
        # Independent direct enumeration of all increasing policy values.
        scores = x[:,k,:]
        delta = (scores[:,:,None]>np.unique(scores)).astype(int)*SIGNS[k,:,None]
        peak = .5+.2*delta.sum(axis=(0,1)).max()/N
        assert peak==result['refit_specific_full'][rule] or abs(peak-result['refit_specific_full'][rule])<1e-12
        assert all(v[rule]<=peak+1e-12 for v in result.values())
    return result


def check_original(results, analysis):
    checked=set()
    with (analysis/'orientation/fitted.csv').open() as src:
        for row in csv.DictReader(src):
            if row['arm']!='question' or row['split']!='verb_purged' or row['policy'] not in ('up','zero'):continue
            if row['fit_history']!='H0' or row['history']!='H0' or row['fit_level']!=row['level']:continue
            if row['model'] not in results or abs(int(row['level']))!=2:continue
            rule = RULES[int(int(row['level'])<0)]
            policy = 'refit_specific_held' if row['policy']=='up' else 'zero'
            actual = results[row['model']]['original'][policy][rule]
            assert abs(actual-float(row['value']))<1e-8
            checked.add((row['model'],rule,policy))
    assert len(checked)==24
    for name,m in results.items():
        expect = .5+(.2/96 if name=='mistral-7b-v0.3' else 0)
        assert abs(m['original']['refit_specific_full']['reversed']-expect)<1e-12
    for tag,expected in [('gemma4-31b-it',(.700,.496)),('qwen3.8-27b',(.633,.419))]:
        actual = results[tag]['original']['refit_shared_held']
        assert tuple(round(actual[k],3) for k in RULES)==expected


def bootstrap(panel, splits, result):
    """Paired circular-block sensitivity, refitting all training cutoffs within each draw."""
    starts = np.random.default_rng(251225).integers(N,size=(2000,12,1))
    indices = (starts+np.arange(8))%N
    w = np.array([np.bincount(row.ravel(),minlength=N) for row in indices],dtype=np.int32)
    w = np.vstack((np.ones(N,dtype=np.int32),w))
    values = {}
    for name,x in panel.items():
        for scope in ('specific','shared'):
            total = np.zeros(len(w),dtype=np.int32)
            laws = [1] if scope=='specific' else [0,1]
            for _,train,test in splits:
                source = x[train][:,laws,:].reshape(len(train),-1)
                flat = source.ravel()
                ix = np.argsort(flat,kind='stable')
                cuts,first = np.unique(flat[ix],return_index=True)
                idx = np.asarray(train)[ix//source.shape[1]]
                reward = SIGNS[laws].ravel()[ix%source.shape[1]]
                mass = np.add.reduceat(w[:,idx],first,axis=1,dtype=np.int32)
                gain = np.add.reduceat(w[:,idx]*reward,first,axis=1,dtype=np.int32)
                benefit = -np.cumsum(gain,axis=1)
                benefit[mass==0] = -100000
                order = np.argsort(abs(cuts),kind='stable')
                cutoff = cuts[order[benefit[:,order].argmax(1)]]
                cutoff = np.where(benefit.max(1)>0,cutoff,NEVER)
                attempt = x[test,1,:][None,:,:]>cutoff[:,None,None]
                total += (w[:,test]*(attempt*SIGNS[1]).sum(axis=2)).sum(axis=1).astype(np.int32)
            est = .5+.2*total/N
            key = 'refit_'+scope+'_held'
            assert abs(est[0]-result[name][key]['reversed'])<1e-12
            values[name,scope] = est
    def interval(z):
        return dict(estimate=float(z[0]),percentile95=np.quantile(z[1:],[.025,.975]).tolist())
    return {s:{**{m:interval(values[m,s]) for m in MODES},
               **{m+'_minus_original':interval(values[m,s]-values['original',s]) for m in MODES[1:]}}
            for s in ('specific','shared')}


def main(study,analysis,dest):
    reference,records,families,house=load_sources(study,analysis)
    splits=list(folds(families))
    results={}
    audit={}
    sensitivity={}
    for tag,model in TAGS.items():
        panel=load_scores(study,tag,reference,records,house)
        results[model]={mode:policies(x,panel['original'],splits) for mode,x in panel.items()}
        if tag in ('gemma','qwen'):
            sensitivity[model]=bootstrap(panel,splits,results[model])
        audit[model]={k:x.tolist() for k,x in panel.items()}
    check_original(results,analysis)
    dest.mkdir(exist_ok=True,parents=True)
    def save(name,data):
        (dest/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    save('metrics.json',dict(families=N,fold_train_sizes=[len(t) for _,t,_ in splits],fold_test_sizes=[len(t) for _,_,t in splits],
                             cutoff_rule_order=RULES,models=results,reversed_heldout_block_sensitivity=sensitivity))
    save('private_audit.json',dict(ticks_per_nat=SCALE,folds=splits,individual_scores=audit))
    for model,panels in results.items():
        for mode,p in panels.items():
            print(model,mode,*(f"{p[k]['reversed']:.6f}" for k in ('zero','refit_specific_full','transfer_specific_full','refit_specific_held','transfer_shared_held','refit_shared_held')),
                  f"{p['refit_shared_held']['favorable']:.6f}",p['refit_specific_full']['cutoffs'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('study','analysis','destination'):cli.add_argument(arg,type=Path)
    args=cli.parse_args()
    main(args.study,args.analysis,args.destination)
