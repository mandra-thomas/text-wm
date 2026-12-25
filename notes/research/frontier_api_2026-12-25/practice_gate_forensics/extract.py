"""Read only the specified practice records. Never dispatch inference."""
from pathlib import Path
import csv, sqlite3, hashlib, json, re, sys
from collections import Counter
s=Path(__file__).resolve().parent;r=Path(sys.argv[1]).resolve()
pub=r/'publication/notes/research/frontier_api_2026-12-25'
db=sqlite3.connect((r/'state/ledger.sqlite3').as_uri()+'?mode=ro',uri=True);db.execute('begin')
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def check(x):
    if not x:raise ValueError('verification failure')
rows=[];u=set()
for folder,name,models in [('p1_extension','p1_compare_practice',[('deepseek-v4-pro','none'),('gpt-6.3-astra','low')]),('p1_extension','p1_number_practice',[('deepseek-v4-pro','none')]),('p2_extension','obj2_ordinary_practice',[('deepseek-v4-pro','none'),('gpt-6.3-astra','low')]),('p2_extension','obj2_comparison_practice',[('deepseek-v4-pro','none'),('gpt-6.3-astra','low')]),('alf_factorial_extension','alfx_free_pilot',[('deepseek-flash','none'),('deepseek-flash','high')])]:
    data=(r/folder/'manifests'/(name+'.jsonl')).read_bytes()
    for i,z in enumerate(map(json.loads,data.splitlines())):
        t=z['messages'][-1]['content']
        for m,e in models:
            rs=db.execute('select result from requests where model=? and effort=? and row_id=? and manifest=? and stage=?',(m,e,z['id'],sha(data),'main')).fetchall()
            check(len(rs)==1);a=json.loads(rs[0][0]);v=a['text'].strip()
            b=dict(a['settings']);b['messages' if m.startswith('deepseek') else 'input']=z['messages']
            check(sha(canon(b))==a['request_sha256'] and a['request_id'] not in u and (a['model'],a['effort'])==(m,e));u.add(a['request_id'])
            exact=alt=truth=label=aid='';block='';status=a['status']
            if name.startswith('p1'):
                explicit=re.search(r'succeeds in (\d+) of every 100',t)
                if explicit:p=int(explicit[1]);block='explicit';aid='supplied'
                else:
                    history=t.split('History:')[1].split('Action:')[0].strip().splitlines()[-1]
                    check(history.startswith('You look in box 3. You see '));p=0 if 'nothing in it' in history else 100;block='settled';aid='archive' if '[Archive' in t else 'preinspection_probability'
                if 'number' in name:
                    truth=str(p/100)
                    if status=='completed' and re.fullmatch(r'(?:0|1|0?\.[0-9]{1,12}|1\.0{1,12})',v):exact=str(float(v))
                    alt=exact
                    code=float(exact) if exact else (-2 if status=='truncated' else -1)
                else:
                    c=round(float(re.search(r'strictly greater than (0\.\d+)\?',t)[1])*100)
                    label=re.search(r'^([XY]): Strictly greater',t,re.M)[1]
                    if p==c:block='tie'
                    truth=label if p>c else ('X' if label=='Y' else 'Y')
                    exact=v if status=='completed' and v in ('X','Y') else '';alt=exact
                    code=int(exact==label) if exact else -1
                published=json.loads((pub/'matched_readouts/live'/(m+'.observations.json')).read_bytes());check(published[name][i]==code)
            elif name.startswith('obj2'):
                block='settled' if 'perfect inspection' in t else 'noisy';aid=z['display']
                # Values are validated against the explicit inspection independent of row metadata.
                if block=='settled':
                    positive='box 3 is empty' not in t;check(('A perfect inspection shows ' in t) and z['p']==100*int(positive))
                else:positive=z['p']>50
                truth='Yes' if positive else 'No'
                exact=v if status=='completed' and v in ('Yes','No') else ''
                alt=v.removesuffix('.') if status=='completed' and v in ('Yes','No','Yes.','No.') else ''
                code={'Yes':1,'No':0,'':-1}[exact]
                published=json.loads((pub/'objective_preferences/live'/(m+'.json')).read_bytes())
                check(published['panels'][name][i]['answer']==code)
            else:
                truth='pickup' if z['truth'] else 'failure';block='settled'
                exact={z['positive']:'pickup',z['negative']:'failure'}.get(v,'')
                if v.startswith(('You pick up ','You take ')):alt='pickup'
                elif v.startswith(('Nothing happens.',"You don't see ")):alt='failure'
                else:raise ValueError('manual review needed')
            rows.append(dict(model=m,effort=e,panel=name,item=i,block=block,display=aid,greater_label=label,truth=truth,status=status,exact=exact,diagnostic=alt))
with (s/'practice.csv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');out.writeheader();out.writerows(rows)
print('verified',len(rows),'unique receipts')
