"""Recompute response, evidence-format, frequency-control and matched results from anonymous inputs."""
import collections, gzip, json, math, statistics, subprocess, sys
from pathlib import Path
import comparative as cp
root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'counts'))
import analysis as controls

def load(name):
    return json.load(gzip.open(root/(name+'.json.gz')))

def odds(y,n):
    return round(round(y,6)*1e6)-round(round(n,6)*1e6)

def responses(model):
    data=collections.defaultdict(dict)
    diag=collections.defaultdict(list)
    samples=collections.defaultdict(dict)
    for row in load(model+'-responses'):
        group,mode,i,arm,rule,first,entry,cue,*fmt=row['id'].split('/')
        key=(int(i),arm,first,entry,cue,int(rule))
        name=fmt[0] if group=='format' else mode
        assert key not in samples[name]
        samples[name][key]=row
        assert abs(sum(map(math.exp,row['lp']))-row['mass'])<1e-5
        assert row['values'][{'short':'immediate','native':'boundary'}.get(mode,name)]==odds(*row['lp'])
        for label,value in row['values'].items():
            assert key not in data[label]
            data[label][key]=value
        for a in (arm,'all'):
            diag[name,a].append(row)
    assert set(samples)=={'native','short','count','percent','tickets','table'}
    for k,t in samples.items():
        assert len(t)==(dict(gemma=160,qwen=320)[model] if k=='native' else 2560)
        assert t.keys()<=samples['short'].keys()
    out,effects,_=cp.replay(data,model)
    cp.csvout(root/(model+'-outcomes.csv'),out)
    cp.dump(root/(model+'-paired.json'),effects)
    stats=[]
    for (name,arm),rows in sorted(diag.items()):
        mass=[r['mass'] for r in rows]
        v=dict(mode=name,arm=arm,n=len(rows),mean_mass=statistics.mean(mass),
               median_mass=statistics.median(mass),top_binary=sum(r['top_binary'] for r in rows))
        if name in ('native','short'):
            choices=[r['values'][name+'_literal'] for r in rows]
            v.update(yes=choices.count(1),no=choices.count(0),missing=choices.count(None),
                     truncated=sum(r['truncated'] for r in rows),tokens=sum(r['tokens'] for r in rows))
        stats.append(v)
    cp.csvout(root/(model+'-support.csv'),stats)
    # Compare the first reasoning batches only against identical houses in the short run.
    keys=set(samples['native'])
    matched={k:{i:z for i,z in d.items() if i in keys} for k,d in data.items()
             if k in ('boundary','immediate','native_literal','short_literal')}
    matched_out,paired,_=cp.replay(matched,model)
    cp.csvout(root/(model+'-native-subset.csv'),matched_out)
    cp.dump(root/(model+'-native-paired.json'),paired)

def frequency(model):
    base=controls.load('scores.json.gz')
    controls.historical_entry={r[2]:r[6] for r in base if r[0]=='original' and r[4]=='aligned'}
    subset=[r for r in base if r[0]=='original' and r[1]==model and r[4]!='bare']
    rows=load(model+'-controls')
    assert len(rows)==5120
    for r in rows:
        assert r[1]==model and r[10]==odds(*r[11:13])
        assert abs(sum(map(math.exp,r[11:13]))-r[14]['mass'])<1e-5
        assert r[14]['logits'][0]-r[14]['logits'][1]==r[13]
    outputs=controls.analyze(subset+[r[:14] for r in rows])
    for k,v in outputs.items():
        cp.csvout(root/(model+'-controls-'+k+'.csv'),v)
    return outputs

def main():
    summary={}
    for m in ['gemma','qwen']:
        responses(m)
        t=frequency(m)
        summary[m]=next(r for r in t['mapping'] if r['panel']=='integrated32' and r['listing']==r['entry']=='mean')
    cp.dump(root/'control-summary.json',summary)
    subprocess.run([sys.executable,'-B',root.parent/'balance/balance.py',root.parent/'sensitivity',root,'gemma','qwen'],check=True)
    subprocess.run([sys.executable,'-B',root/'verify_matched.py'],check=True)

if __name__=='__main__':
    main()
