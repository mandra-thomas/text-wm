"""Optional read-only verification of the Pro projections and strict answer codes."""
import collections, json, sys, math, sqlite3, hashlib
from decimal import Decimal
from pathlib import Path
from freeze import sha, MODEL

def decode(row):
    a=row['result']
    assert a['reason']=='stop' and a['status']=='completed'
    return {'Yes':1,'No':0}.get(a['text'].strip(),-1)

def verify(r,p):
    db=sqlite3.connect((r/'state/ledger.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
    codes={}; audit={}; ids=set(); keys=set(); fingerprints=set(); contexts={}
    for stage in ['pilot','core8','fixed8','to24']:
        for instrument in ('prediction','score'):
            stem=f'hetero_{instrument}_{stage}'
            src=r/'receipts'/MODEL/'none'/(stem+'.jsonl')
            manifest=r/'hetero_extension/manifests'/(stem+'.jsonl')
            plan=list(map(json.loads,manifest.open()))
            raw=list(map(json.loads,src.open()))
            pro=p/'reliability_interventions/live'/MODEL/'none'/(stem+'.observations.json')
            data=json.loads(pro.read_bytes())
            if instrument=='prediction':data=data['panels'][stem]
            stamps=[]; hashes=[]; bits=[]; err=0.; mh=sha(manifest)
            for item,row,code in zip(plan,raw,data,strict=True):
                a=row['result']; key=row['request_key']
                assert row==dict(item,request_key=key,result=a)
                assert key not in keys and a['request_id'] not in ids
                ids.add(a['request_id']);keys.add(key);fingerprints.add(a['fingerprint'])
                stamps.append(a['finished_utc'])
                query=db.execute('SELECT model, effort, result, row_id, manifest FROM requests WHERE key=?',(key,)).fetchone()
                assert query[:2]==(MODEL,'none') and json.loads(query[2])==a
                cfg=dict(model=MODEL,max_tokens=32,thinking={'type':'disabled'},stream=False)
                if instrument=='score':
                    assert query[3:]==(item['id'],mh)
                    cfg.update(logprobs=True,top_logprobs=20)
                assert cfg==a['settings'] and a['usage']['completion_tokens_details']['reasoning_tokens']==0
                blob=json.dumps(dict(cfg,messages=item['messages']),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
                assert hashlib.sha256(blob).hexdigest()==a['request_sha256']
                hashes.append(a['request_sha256']);bits.append(decode(row))
                if stage!='pilot':
                    k=tuple(str(item[x]) for x in ['family','section','treatment','level','cue','hist','prior','posterior'])
                    context=(item['messages'][0],item['messages'][1]['content'].split('\n\nQuestion:')[0])
                    assert contexts.setdefault(k,context)==context
                if instrument=='prediction':
                    assert bits[-1]==code
                    continue
                if stage=="pilot":item=dict(item,section="pilot",treatment="neutral")
                assert all(item.get(k)==v for k,v in code.items() if k not in ('mass','odds','status'))
                assert code['status']==a['status']
                pos=a['logprobs'][0]
                logps={bytes(z['bytes']):z['logprob'] for z in pos['top_logprobs']}
                assert len(logps)==len(pos['top_logprobs'])==20
                assert all(-9999<v<=0 for v in logps.values()) and sum(map(math.exp,logps.values()))<=1.0001
                for z in pos['top_logprobs']:
                    b=bytes(z['bytes'])
                    if b!=z['token'].encode():
                        assert z['token'].lower()==''.join('\\x%02x'%x for x in b)
                        try:b.decode()
                        except UnicodeDecodeError as e:assert e.start==0 and e.end==len(b) and e.reason=='unexpected end of data'
                        else:raise ValueError('Undeclared spelling')
                assert a['text'].encode().startswith(bytes(pos['bytes'])) and abs(logps[bytes(pos['bytes'])]-pos['logprob'])<1e-5
                y,n=(Decimal(str(logps[b])).exp() for b in (b'Yes',b'No'))
                err=max(err,abs(float((y/n).ln())-code['odds']),abs(float(y+n)-code['mass']))
                assert err<1e-10
            if instrument=='score':codes[stage]=bits
            audit[stem]=dict(n=len(bits),valid=sum(b>=0 for b in bits),manifest_sha256=mh,receipt_sha256=sha(src),
                first=min(stamps),last=max(stamps),max_score_or_mass_error=err if instrument=='score' else None,
                request_hash_sequence_sha256=hashlib.sha256(('\n'.join(hashes)+'\n').encode()).hexdigest())
    assert len(fingerprints)==1 and len(contexts)==1104
    return dict(panels=audit,matched_contexts=len(contexts),distinct_requests=len(keys),checkpoints=len(fingerprints),answers=codes)
if __name__=='__main__':print(json.dumps(verify(*map(Path,sys.argv[1:])),sort_keys=True,separators=(',',':')))
