"""Closed-loop dispatch via the central controller's sealed, budgeted interface only."""
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import tempfile
from . import game, science, build_index

PIN='912491ecd65e2c7bab8c8dba4fbe07d23408f744308ac0e9c6965f3aca292f48'
MODELS=tuple(build_index.RATES)


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


@lru_cache(maxsize=1)
def index():
    payload=(game.HERE/'index.json').read_bytes()
    check(game.sha(payload)==PIN,'rollout index drift')
    meta=json.loads(payload)
    check(meta==build_index.bounds(),'wrong simulation or bounds')
    return meta['scopes']


def save(path,content):
    path.parent.mkdir(exist_ok=True,parents=True,mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def public_data(model,scope,observations):
    check(model in MODELS and 'development' in observations,'release model or scope')
    result=dict(model=model,effort='none')
    for s,compact in observations.items():
        check(s in ('development',scope),'unexpected experiment')
        restored=science.reconstruct(s,compact)
        result[s]=science.analyze(s,restored)
    check(len(observations)==1 or result['development']['competent'],'failed development')
    return result


def payload(result):
    return (json.dumps(result,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()


def write_release(folder,model,scope,compact):
    observations={'development':compact}
    if scope!='development':
        current=verify_public(folder)
        check(current['development']['competent'] and not {'full','subset'}&set(current),'ineligible expansion')
        observations=json.loads(gzip.decompress((folder/'episodes.json.gz').read_bytes()))
        observations[scope]=compact
    result=public_data(model,scope,observations)
    files={'episodes.json.gz':gzip.compress(game.encoded(observations),mtime=0),'results.json':payload(result)}
    for name,content in files.items():
        save(folder/name,content)
    save(folder/'SHA256SUMS',''.join(f'{game.sha(data)}  {name}\n' for name,data in sorted(files.items())).encode())
    return result


def verify_public(folder):
    folder=Path(folder)
    check(folder.name=='none' and folder.parent.name in MODELS and not folder.is_symlink(),'release identity')
    names=['episodes.json.gz','results.json']
    check({f.name for f in folder.iterdir()}==set(names+['SHA256SUMS']) and
          all(f.is_file() and not f.is_symlink() for f in folder.iterdir()),'release files')
    data=[(folder/n).read_bytes() for n in names]
    sums=''.join(f'{game.sha(x)}  {name}\n' for x,name in zip(data,names))
    check(sums.encode()==(folder/'SHA256SUMS').read_bytes(),'release digest')
    return dict(_verified(folder.parent.name,*data))


@lru_cache(maxsize=8)
def _verified(model,raw,metrics):
    obs=json.loads(gzip.decompress(raw))
    check(set(obs) in ({'development'},{'development','full'},{'development','subset'}),'release scope')
    scope=next(iter(set(obs)-{'development'}),'development')
    check(raw==gzip.compress(game.encoded(obs),mtime=0),'release encoding')
    out=public_data(model,scope,obs)
    check(metrics==payload(out),'release analysis mismatch')
    return out


def alias(e,scope):
    return e+':r180:'+scope


def escrow(c,m,e,scope,headroom):
    """Lock a separate scope with the same transactional ledger used for every reservation."""
    import run
    from official import Failure
    p=c.provider
    budget=index()[scope]['guard_nd'][m]
    db=c.db
    tag=alias(e,scope)
    with db:
        db.execute('BEGIN IMMEDIATE')
        other='full' if scope=='subset' else 'subset'
        if scope!='development' and db.execute('SELECT 1 FROM pools WHERE model=? AND effort=?',(m,alias(e,other))).fetchone():
            raise Failure('conflicting_rollout_scopes')
        prior=db.execute('SELECT provider,budget,closed FROM pools WHERE model=? AND effort=?',(m,tag)).fetchone()
        if prior:
            check(prior==(p,budget,0),'changed or closed scope')
            return True
        if budget>headroom:
            return False
        db.execute('INSERT INTO pools VALUES(?,?,?,?,?,0)',(p,m,tag,budget,budget))
        total,sub=run.balances(db,p,'main')
        if p=='openai':
            run.promotion.check(db,total)
        if total>run.TOTAL[p]*run.UNIT or sub>run.stage_limit(db,p,'main'):
            raise Failure('spend_guard_main')
    return True


def receipt_bit(run,db,m,e,raw,identities):
    r=json.loads(raw)
    key,body=run.request(r,m,e)
    check(r['request_key']==key,'wrong draw')
    observed=db.execute('SELECT provider,model,effort,result FROM requests WHERE key=?',(key,)).fetchone()
    check(observed and observed[:3]==(run.PROVIDER[m],m,e) and observed[3] is not None,'unsettled draw')
    result=json.loads(observed[3])
    check(result==r['result'] and result.get('status') in ('completed','truncated','invalid','incomplete'),'invalid receipt')
    identities.add((result.get('model'),result.get('effort'),result.get('fingerprint')))
    check(len(identities)==1 and next(iter(identities))[:2]==(m,e) and result.get('provider')==run.PROVIDER[m],
          'measurement identity drift')
    if result.get('request_sha256')!=run.digest(body):
        _,stronger=run.request(dict(r,logprobs=True),m,e)
        check(result.get('request_sha256')==run.digest(stronger),'different settings')
    label=result.get('text') if result['status']=='completed' else ''
    return {'Yes':1,'No':0}.get(label.strip() if type(label)==str else '',-1)


def collected(c,m,e,scope):
    """Only finalized panels determine the next synchronized wave. Partial waves resume by exact key."""
    import run
    known={}
    identities=set()
    panels=c.record(m,e)['panels']
    prefix=f'r180_{scope}_'
    round_no=0
    while True:
        name=prefix+str(round_no)
        panel=panels.get(name,{})
        if not panel.get('finalized'):
            break
        check(not panel.get('technical_error'),'failed rollout panel')
        rows=[]
        for raw in c.output(m,e,name).read_bytes().splitlines():
            r=json.loads(raw)
            bit=receipt_bit(run,c.db,m,e,raw,identities)
            r.pop('request_key')
            r.pop('result')
            rows.append(r)
            check(r['id'] not in known,'duplicate receipt')
            known[r['id']]=(r,bit)
        check(panel['manifest_sha256']==run.digest(rows) and panel['scheduled']==len(rows),'manifest mismatch')
        round_no+=1
    used=set()
    def lookup(r):
        if r['id'] not in known:
            return None
        old,bit=known[r['id']]
        check(old==r,'trajectory or measurement drift')
        used.add(r['id'])
        return bit
    games,pending=game.generate(scope,lookup)
    check(used==set(known),'orphaned draw')
    check(len(known)+len(pending)<=index()[scope]['max_calls'],'rollout request bound')
    return games,pending,name,len(known)


def dispatch(c,m,e,headroom_nd):
    """Advance one simultaneous menu wave under the already reviewed primary campaign."""
    import run
    from official import Failure
    check(m in MODELS and e=='none' and run.PROVIDER[m]==c.provider,'provider or effort')
    check(':r180:' in run.reserve.__code__.co_consts,'missing scoped escrow')
    rec=c.record(m,e)
    q=c.proof['proposal']['qualification'].get(m,{}).get(e,{})
    if not (q.get('craft_behavior') and rec['qualified'].get('craft_behavior') and
            rec.get('closed_loop',{}).get('state')=='complete'):
        return dict(state='unqualified')
    check(m in c.available and c.proof['provider']==c.provider and c.proof['decision']=='admit','closed approval')
    receipt=c.db.execute('SELECT evidence_digest FROM live_release WHERE provider=?',(c.provider,)).fetchone()
    check(receipt==(run.digest(c.proof),),'unsealed decision')
    meta=(game.HERE/'index.json').read_bytes()
    check(game.sha(meta)==PIN,'envelope drift')
    for f,h in json.loads(meta)['source'].items():
        check(game.sha((c.root/'worlds'/f).read_bytes())==h,'simulator drift')
    check((run.RATES[m][-1],run.RATES[m][2])==build_index.RATES[m],'tariff drift')
    folder=c.root/'release/rollout_extension'/m/e
    results=verify_public(folder) if (folder/'SHA256SUMS').exists() else {}
    for s in game.SCOPE:
        if s in results:
            held=c.db.execute('SELECT provider,budget,closed FROM pools WHERE model=? AND effort=?',
                              (m,alias(e,s))).fetchone()
            check(held and held[:2]==(c.provider,index()[s]['guard_nd'][m]),'unfunded release')
            # Rebuild the development admission decision from the authoritative ledger.
            if not held[2] or (s=='development' and not set(results)&{'full','subset'}):
                prior,pending,_,_=collected(c,m,e,s)
                check(not pending and science.analyze(s,prior)==results[s],'unverified release')
            if not held[2]:
                run.release_pool(c.db,m,alias(e,s))
    if 'subset' in results or 'full' in results:
        return dict(state='complete')
    if results and not results['development']['competent']:
        return dict(state='failed_development')
    choices=['development'] if not results else ['full','subset']
    if results:
        locked=[s for s in choices if c.db.execute('SELECT 1 FROM pools WHERE model=? AND effort=?',(m,alias(e,s))).fetchone()]
        check(len(locked)<=1,'conflicting scopes')
        choices=locked or choices
    if c.left<1:
        return dict(state='paused')
    scope=next((s for s in choices if escrow(c,m,e,s,headroom_nd)),None)
    if not scope:
        return dict(state='insufficient_headroom')
    games,rows,name,n=collected(c,m,e,scope)
    if rows:
        try:
            c.panel(m,e,name,'main',False,dynamic=(rows,run.digest(rows)))
        except Failure as ex:
            if str(ex)!='invocation_limit':
                raise
            c.progress()
        return dict(state='running',wave=name,ready=n)
    output=write_release(folder,m,scope,science.project(scope,games))
    check(verify_public(folder)==output,'release verification failed')
    run.release_pool(c.db,m,alias(e,scope))
    c.progress()
    return dict(state='complete' if scope!='development' else
                'qualified' if output['development']['competent'] else 'failed_development')
