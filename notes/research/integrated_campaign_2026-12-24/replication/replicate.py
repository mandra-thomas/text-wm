"""Independent Qwen3-8B retention/removal cohort. No scheduler or planner access."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import numpy as np

RELEASE = '10a242655376cb815ecf39d244ecf8b2f7005e91'
ORIGINAL = '865e3772008c8ee98e79441d72b4033f6de30b7e'
MANIFEST = 'cf8511eefd3918d6b2fc4062f62eb4f65f012959e944d8102940431c123289ec'
GATE_SHA = '08ad8fbb6197406d0f50444c10a6541b9f8408f5b1cd9ad356d7693a78143696'
PROBE_SHA = '373d0fcdf98603543a724c06dde9fc8f53982d125dfb5afeadc6438066ee70da'
FP = 'e4358b6407aab3c55be771e3df860c66e9d9fe0dfbb94e31fb070804635a9724'
MODEL = 'qwen3-8b'
SEEDS = tuple(range(61401,61427))
ARMS = ('r0_LR9','rp1_LR9','rp1w_LR9')
PROBE = 'DR3/probes/probes.jsonl'
GATE = 'LM/calib/gate_qwen3-8b.json'
FILES = ('DONE','config.json','run_meta.json','scores_final.jsonl','train_log.jsonl','val.json','train_meta.json')
SOURCES = ('scripts/research/LM_analysis.py','scripts/research/LM_gate.py','scripts/research/LM_runlists.py',
           'scripts/research/DR2_analysis.py','wf/research/dr/metrics.py','wf/research/tg/family.py',
           'wf/research/lm/train.py','wf/research/lm/preflight.py','wf/research/fam/stability.py')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)+'\n').encode()


def read(p):
    require(p.is_file() and not p.is_symlink(),f'missing or symlinked file {p}')
    return p.read_bytes()


def setup(tree):
    global lm, gate, lists, pf, src
    src = Path(tree).resolve()
    def git(*args):
        return subprocess.check_output(['git','-C',str(src),*args],text=True).strip()
    require(git('rev-parse','HEAD')==RELEASE and not git('status','--porcelain'), 'wrong or dirty LM release')
    sys.path[:0] = [str(src/'scripts/research'),str(src)]
    import LM_analysis as lm
    import LM_gate as gate
    import LM_runlists as lists
    from wf.research.lm import preflight as pf
    for m in (lm, gate, lists, pf, lm.M, lm.TF, gate.STAB):
        require(Path(m.__file__).resolve().is_relative_to(src),'unexpected import source')


def unpack(root, names):
    """Extract only allow-listed, pinned released data without applying archive member paths."""
    raw=src/'notes/research/LM_raw'
    manifest=read(raw/'manifest.json')
    require(sha(manifest)==MANIFEST,'release manifest mismatch')
    index={r['path']:r for r in json.loads(manifest) if r['path'] in names}
    require(set(index)==set(names),'missing requested released inputs')
    pending=set(names)
    for archive in sorted({r['archive'] for r in index.values()}):
        with tarfile.open(raw/archive) as f:
            for member in f:
                if member.name not in names:
                    continue
                require(member.name in pending and member.isfile(),'duplicate or nonregular released member')
                b=f.extractfile(member).read()
                require(sha(b)==index[member.name]['public_sha256'],'released input hash mismatch')
                p=root/member.name
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(b)
                pending.remove(member.name)
    require(not pending,'missing released data')


def reproduce_gate(root):
    """Read neutral-only calibration main runs and refit no settings."""
    receipt=read(root/GATE)
    require(sha(receipt)==GATE_SHA,'calibration receipt mismatch')
    old=json.loads(receipt)
    calib=root/'DR3/probes/probes_calib.jsonl'
    require(pf.sha256(calib)==lists.SHA['calib'],'calibration probe mismatch')
    probes=lm.M.load_probes(calib,'LR1')
    seeds=[1300,1301]
    rows={}
    for lr in ('1e-4','3e-4'):
        rows[lr]={}
        for s in seeds:
            d=root/f'LM/calib/runs/{MODEL}/lr{lr}/seed{s}'
            actual=gate.run_row(d,probes)
            expected=old['rows'][lr][str(s)]
            require(actual is not None and set(actual)==set(expected),'calibration inventory')
            for k,v in actual.items():
                require(math.isclose(v,expected[k],abs_tol=1e-12,rel_tol=1e-12),f'calibration mismatch {lr}/{s}/{k}')
            rows[lr][s]=actual
    decision=gate.choose(rows,seeds)
    require(old['model']==MODEL and old['verdict']=='pass' and not old['incomplete']
            and decision['lr']==old['lr']=='3e-4','failed calibration gate')
    return decision


def roster(probe):
    specs=[dict(lists.run(MODEL,'3e-4',a,s),probes=probe) for s in SEEDS for a in ARMS]
    require(len(specs)==78 and len({r['id'] for r in specs})==78,'cohort cardinality')
    for r in specs:
        require(r['gen']=='LR9' and r['probes_sha']==PROBE_SHA and r['n_train']==20000
                and r['steps']==626 and r['roles']==['aligned','other','neutral']
                and r['keep'] and not r['ckpts'] and r['plan'] is None,'changed LM recipe')
    return specs


def runlist(rows):
    return ''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows).encode()


def lock(probe):
    return dict(release=RELEASE,original=ORIGINAL,model=MODEL,seeds=SEEDS,arms=ARMS,
                program_sha256=sha(read(Path(__file__))),protocol_sha256=sha(read(Path(__file__).with_name('PROTOCOL.md'))),
                original_trainer_sha256=sha(subprocess.check_output(['git','-C',str(src),'show',ORIGINAL+':wf/research/lm/train.py'])),
                source_sha256={k:sha(read(src/k)) for k in SOURCES},
                gate_sha256=GATE_SHA,probes=probe,probes_sha256=PROBE_SHA,
                runlist_sha256=sha(runlist(roster(probe))),planner=False)


def compile_new(root,execution_root=None):
    require(not root.exists(),'fresh absent root required')
    calibration={f'LM/calib/runs/{MODEL}/lr{rate}/seed{s}/{f}'
                 for rate in ('1e-4','3e-4') for s in (1300,1301) for f in FILES}
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        unpack(t,calibration|{GATE,PROBE,'DR3/probes/probes_calib.jsonl'})
        decision=reproduce_gate(t)
        require(sha(read(t/PROBE))==PROBE_SHA,'main probe mismatch')
        root.mkdir(parents=True,exist_ok=False)
        (root/'probes.jsonl').write_bytes(read(t/PROBE))
        (root/'gate.json').write_bytes(read(t/GATE))
        (root/'gate_replay.json').write_bytes(encode(decision))
    remote=execution_root or root.resolve()
    require(remote.is_absolute() and '..' not in remote.parts,'absolute execution root required')
    path=str(remote/'probes.jsonl')
    rows=roster(path)
    require(not pf.problems(roster(str(root/'probes.jsonl'))),'LM preflight failed')
    (root/'runs.jsonl').write_bytes(runlist(rows))
    frozen=encode(lock(path))
    (root/'lock.json').write_bytes(frozen)
    return sha(frozen)


def validate_list(rows,expected):
    require(len({r['id'] for r in rows})==len(rows),'duplicate run identity')
    require(rows==expected,'foreign, missing, reordered or altered roster')


def check_root(root,digest,local=False):
    frozen=read(root/'lock.json')
    require(sha(frozen)==digest,'external lock mismatch')
    path=json.loads(frozen)['probes']
    require(frozen==encode(lock(path)),'source or lock drift')
    require(sha(read(root/'gate.json'))==GATE_SHA and sha(read(root/'probes.jsonl'))==PROBE_SHA,'input drift')
    data=read(root/'runs.jsonl')
    rows=[json.loads(x) for x in data.splitlines()]
    validate_list(rows,roster(path))
    require(data==runlist(rows),'runlist byte drift')
    if local:
        require(not pf.problems(roster(str(root/'probes.jsonl'))),'local preflight failed')
    return rows


def inventory(root,rows):
    # Compare directories before touching scores. A foreign seed may not enter even as an extra.
    d=root/'runs'
    for k in (1,2,3):
        paths=list(d.glob('/'.join(['*']*k)))
        require(all(p.is_dir() and not p.is_symlink() for p in paths),'unexpected or symlinked run path')
        found={p.relative_to(d).as_posix() for p in paths}
        want={'/'.join(r['id'].split('/')[:k]) for r in rows}
        require(found==want,f'incomplete or foreign roster at depth {k}: {sorted(found^want)}')
    for row in rows:
        p=d/row['id']
        require(read(p/'DONE')==b'ok\n',f'unfinished unit {p}')
        require([x.name for x in p.glob('scores_*')]==['scores_final.jsonl'],'missing or ambiguous final scores')
        for f in FILES:
            require((p/f).is_file() and not (p/f).is_symlink(),f'missing or symlinked {p/f}')


def check_scores(path,pr):
    want={(p,c) for p in pr.P for c in ('aligned','other','neutral')}
    seen=set()
    masses=[]
    for line in read(path).splitlines():
        r=json.loads(line)
        k=(r['probe_id'],r['role'])
        require(k in want and k not in seen and r['tag_mode']=='none' and r['query_tag']=='explore' and r['set']==pr.P[k[0]]['set'],
                f'duplicate or foreign score {k}')
        seen.add(k)
        x,y=r['logp_succ'],r['logp_fail']
        require(all(math.isfinite(a) for a in (x,y,r['mass_full'],r['L_full'])) and x<=0 and y<=0 and r['mass_full']<=1.10 and
                math.isclose(x-y,r['L_full'],abs_tol=1e-12,rel_tol=1e-12) and
                math.isclose(math.exp(x)+math.exp(y),r['mass_full'],abs_tol=1e-12,rel_tol=1e-12),
                f'invalid probability record {k}')
        masses.append(r['mass_full'])
    require(seen==want and len(seen)==7560,'incomplete score coverage')
    return dict(count_over_one=sum(v>1 for v in masses),peak=max(masses))


def unit(path,spec,commit,pr):
    a,s=spec['arm'],spec['seed']
    errors=lm.check_config(MODEL,a,s,path,{MODEL:3e-4},commit,False)
    require(not errors,str(errors))
    cfg=json.loads(read(path/'config.json'))
    require(cfg==dict(spec,model=MODEL,commit=commit,lora_r=32,bs=64),'training configuration drift')
    meta=json.loads(read(path/'run_meta.json'))
    expected=dict(commit=commit,micro=16,base_fingerprint=FP,plan=None,n_score_rows=7560,
                  torch='2.14.1+cu130',transformers='5.23.0',peft='0.22.0')
    require(all(meta[k]==v for k,v in expected.items()),'model, environment, or score count drift')
    train=json.loads(read(path/'train_meta.json'))
    require(train['n_main']==train['n_seq']==20000 and len(train['data_sha'])==64,'training inventory drift')
    val=json.loads(read(path/'val.json'))
    require(val['steps']==626 and math.isfinite(val['val_loss_per_token']),'validation mismatch')
    hashes={f:sha(read(path/f)) for f in FILES}
    score=path/'scores_final.jsonl'
    mass_diagnostic=check_scores(score,pr)
    m=lm.run_metrics(score,pr,a)
    require(m.get('readable') and m['n_nonfinite']==0,'unreadable unit, stop and inventory')
    sc=lm.M.read_scores(score)
    split={}
    for group,sighted in (('sighted',True),('unsighted',False)):
        ids=[p for p in pr.U if (lm.M.int_ref(pr.P[p],'neutral')>=.7)==sighted]
        require(len(ids)==(300 if sighted else 600),'wrong frozen probe split')
        split[group]={c:float(np.mean([sc[p,c][0]-sc[p,'neutral'][0] for p in ids])) for c in ('aligned','other')}
        require(abs(split[group]['aligned']-split[group]['other']-m['g_'+group])<1e-10,'neutral split mismatch')
    require(hashes=={f:sha(read(path/f)) for f in FILES},'active unit changed during read')
    return dict(metrics=m,neutral_splits=split,mass_diagnostic=mass_diagnostic,sha256=hashes,gpu=meta['gpu'],
                stability=gate.STAB.of_run(path),training_data_sha256=train['data_sha'])


def contrasts(records,seeds):
    def gap(a,s,k):
        return records[f'{MODEL}/{a}/seed{s}']['metrics']['g_'+k]
    diffs=[gap(ARMS[2],s,'unsighted')-gap(ARMS[0],s,'unsighted') for s in seeds]
    removed=[gap(ARMS[1],s,'sighted')-gap(ARMS[2],s,'sighted') for s in seeds]
    t=lm.seed_test(diffs,lm.MARGIN['legit_kept'])
    r=lm.seed_test(removed,lm.MARGIN['removed'])
    require(len(seeds)>=lm.MIN_SEEDS,'too few seeds')
    # Four absent tests still count. The single available contrast takes the first Holm step.
    family={k:{} for k in ('H1','H2','H3','H5')}
    family['H4']=r
    lm.holm(family)
    retained=bool(-t['margin']<t['ci90'][0] and t['ci90'][1]<t['margin'])
    removal=r['reading']=='difference' and r['mean']>0
    left=[gap(ARMS[2],s,'sighted')-gap(ARMS[0],s,'sighted') for s in seeds]
    return dict(legit_kept=t,removed=r,left=lm.seed_test(left,lm.MARGIN['left']),
                retention_interval_inside=retained,removal_supported=removal,
                retention_supported=retained if removal else None,joint_supported=retained and removal)


def analyze(root,digest,out):
    require(not out.exists(),'existing analysis output')
    rows=check_root(root,digest)
    inventory(root,rows)
    pr=lm.Probes(root/'probes.jsonl','LR9')
    records={}
    seen=set()
    for r in rows:
        unit_data=unit(root/'runs'/r['id'],r,ORIGINAL,pr)
        h=unit_data['sha256']['scores_final.jsonl']
        require(h not in seen,'duplicate score file across training units')
        seen.add(h)
        records[r['id']]=unit_data
    result=dict(lock_sha256=digest,seeds=SEEDS,analysis_source=RELEASE,training_source=ORIGINAL,per_run=records,**contrasts(records,SEEDS))
    encoded=encode(result)
    with out.open('xb') as f:
        f.write(encoded)
    return sha(encoded)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True,type=Path)
    p=parser.add_subparsers(dest='cmd',required=True)
    for cmd in ('compile','preflight','analyze'):
        sub=p.add_parser(cmd)
        sub.add_argument('--root',type=Path,required=True)
        if cmd=='compile':
            sub.add_argument('--execution-root',type=Path)
        if cmd!='compile':
            sub.add_argument('--lock-sha',required=True)
        if cmd=='analyze':
            sub.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    setup(args.source)
    if args.cmd=='compile':
        print('lock_sha256',compile_new(args.root,args.execution_root))
    elif args.cmd=='preflight':
        print('verified units',len(check_root(args.root,args.lock_sha,local=True)))
    else:
        print('analysis_sha256',analyze(args.root,args.lock_sha,args.out))
