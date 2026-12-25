"""Check the published arithmetic without needing credentials, receipts or the private transport."""
from pathlib import Path
import hashlib
import json
import re
def require(test):
    if not test:
        raise ValueError('financial release verification failed')
def verify(root):
    files={'README.md','test_finance.py','test_batch_faults.py','snapshot.json','checks.json','verify.py'}
    expected=''.join(hashlib.sha256((root/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in sorted(files))
    require(expected==(root/'SHA256SUMS').read_text())
    data=json.loads((root/'snapshot.json').read_bytes())
    checks=json.loads((root/'checks.json').read_bytes())
    require(checks['after']==dict(financial=18,batch=11,earlier_regressions=22,failures=0,errors=0))
    require(checks['before']==dict(tests=18,failures=5,errors=1))
    require(set(data['providers'])=={'openai','deepseek'})
    for name,digest in data['source_sha256'].items():
        require(re.fullmatch('[0-9a-f]{64}',digest))
        if name in checks['modules']:
            require(digest==checks['modules'][name]['after'])
    for p,v in data['providers'].items():
        require(all(type(z) is int and z>=0 for z in v.values()))
        require(v['reserved_keys']==v['settled']+v['pending']+v['unknown'])
        require(v['main_requests']==v['main_approved_before_dispatch']<=v['reserved_keys'])
        require(v['reasoning_tokens']<=v['output_tokens'] and v['cache_write_tokens']<=v['input_tokens'])
        require(v['reconciled_batch_rows']<=v['submitted_batch_rows']<=v['reserved_keys'])
        require(v['batch_discount_nd']<=v['gross_estimate_nd']<=v['settled_guard_nd'])
        require(v['liability_nd']==sum(v[k] for k in ('settled_guard_nd','pending_nd','unknown_nd','pool_nd','legacy_nd')))
        require(v['liability_nd']<=v['campaign_ceiling_nd']==dict(openai=195,deepseek=60)[p]*10**9)
        require(v['unknown']==v['pending']==v['pending_nd']==v['unknown_nd']==0)
    return {'settled':sum(q['settled'] for q in data['providers'].values()),'tests':51,'arithmetic':True}
if __name__=='__main__':print(json.dumps(verify(Path(__file__).resolve().parent)))
