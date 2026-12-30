from pathlib import Path
import hashlib,json,gzip,sys,jinja2,tokenizers,collections,re
from jinja2.ext import Extension
class AssistantSpan(Extension):
 tags={'generation'}
 def parse(self,parser):
    token=next(parser.stream)
    body=parser.parse_statements(('name:endgeneration',),drop_needle=True)
    return jinja2.nodes.CallBlock(self.call_method('_body'),[],[],body).set_lineno(token.lineno)
 def _body(self,caller):return caller()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(x):return sha(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode())
def read(f):return json.loads(f.read_bytes())
def rows(f):return list(map(json.loads,gzip.open(f)))
def verify(r):
 i=r['i']; z=roster[i];codes=z['codes']; names=z['names']; x=r['rule'] if r['first']=='A' else 20-r['rule'];y=20-x
 u,v=codes if r['first']=='A' else codes[::-1]; t=r['messages'][1]['content'];f=r.get('form','count')
 assert r['block']==i//4 and set(codes)==set(roster[4*(i//4)]['codes'])
 assert t.endswith('Question: Is success more likely than failure? Answer Yes or No only.\nAnswer:')
 assert f'A card on the wall reads "{codes["AB".index(r["cue"])]}"' in t and f'Action: take the {names[0]} from box 3' in t
 entries=re.findall(r'"([^"]+)" means "([^"]+)"',t)
 if r['arm']=='bare':assert not entries and r['entry']=='none'
 else:
    want=list(zip(codes,names if r['arm']=='aligned' else names[::-1]))
    assert entries==(want if r['entry']=='A' else want[::-1])
 if f=='table':assert f'Contents of box 3 | "{u}" | "{v}"\noccupied | {x} | {y}\nempty | {y} | {x}' in t
 elif f=='tickets':
    assert f'A gold ticket sets the text on a wall card to "{u}" and a blue ticket sets it to "{v}".' in t
    assert f'bag with {x} gold and {y} blue tickets. Otherwise the host uses the bag with {y} gold and {x} blue tickets.' in t
 else:
    vals=re.findall(r'"([^"]+)" (\d+)'+(' times out of 20' if f=='count' else '% of the time'),t)
import random
path=Path(sys.argv[1])
tok=tokenizers.Tokenizer.from_file(str(path/'tokenizer.json'))
tpl=jinja2.Environment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols',AssistantSpan]).from_string((path/'chat_template.jinja').read_text())
cfg=read(path/'tokenizer_config.json')
def encode(r):
 text=tpl.render(messages=r['messages'],add_generation_prompt=True,bos_token=cfg.get('bos_token',''),enable_thinking=False,reasoning_effort='medium')
 return tok.encode(text,add_special_tokens=False).ids
def lens(x):return tuple(len(tok.encode(p+x+q,add_special_tokens=False).ids) for p,q in [('', ''),(' "', '"'),(' ','')])
def write(f,rs):Path(f).write_bytes(gzip.compress(b''.join(json.dumps(r,sort_keys=True).encode()+b'\n' for r in rs),mtime=0))
def put(f,x):Path(f).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
roster=read(Path('manifest.json'))
system,lines,source=json.load(gzip.open('fragments.json.gz'))
for r in source:
 r['messages']=[system,dict(role='user',content='\n'.join(lines[j] for j in r.pop('parts')))]
assert len({n for r in roster for n in r['names']})==128 and len({c for r in roster for c in r['codes']})==32
for i,z in enumerate(roster):
 assert z['codes']==roster[4*(i//4)]['codes'][::-1 if i%2 else 1] and all(lens(c)==(3,5,3) for c in z['codes'])
 assert [list(lens(n)) for n in z['names']]==z['lengths']
expected={f'format/score/{i}/{m}/{n}/{l}/{e}/{c}/{f}' for i in range(64) for m in ['bare','aligned','swapped'] for n in (2,18) for l in 'AB' for e in (['none'] if m=='bare' else 'AB') for c in 'AB' for f in ('table','tickets')}
assert len(source)==len(expected)==5120 and {r['id'] for r in source}==expected
orig=set();fresh=set();deltas=collections.Counter();counts=collections.Counter()
for r in source:
 z=roster[r['i']];v=r['messages'][1]
 for prefix,field in [('C','codes'),('N','names')]:
    for j,x in enumerate(z[field]):v['content']=v['content'].replace('@'+prefix+str(j)+'@',x)
 assert '@' not in v['content']
 verify(r);ids=encode(r);deltas[len(ids)-r.pop('length')]+=1
 orig.add(r.pop('original'));fresh.add(digest(ids));r['reference']={'gemma':digest(ids)}
 counts[r['form']+' '+r['arm']]+=1
assert not orig&fresh and len(orig)==len(fresh)==5120
random.Random(301230).shuffle(source)
write('short-gemma-00.jsonl.gz',source)
put('checks.json',dict(counts=counts,old_new_input_hash_overlap=0,length_changes=deltas,templates=sha(Path('fragments.json.gz').read_bytes()),ordered_inputs=digest(source),tokenizer={f:sha((path/f).read_bytes()) for f in ['tokenizer.json','tokenizer_config.json','chat_template.jinja','generation_config.json']}))
print(counts,deltas,[v['codes'] for v in roster[::4]],[v['names'] for v in roster])
