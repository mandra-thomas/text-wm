"""Use frozen template fragments and a local pinned tokenizer. No outcomes used."""
import sys,gzip,hashlib,json,random,itertools,collections
from pathlib import Path
import jinja2,tokenizers
from jinja2.ext import Extension
class AssistantSpan(Extension):
 tags={'generation'}
 def parse(self,parser):
    token=next(parser.stream)
    body=parser.parse_statements(('name:endgeneration',),drop_needle=True)
    return jinja2.nodes.CallBlock(self.call_method('_body'),[],[],body).set_lineno(token.lineno)
 def _body(self,caller):return caller()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def put(f,x):f.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n')
def write(f,rs):f.write_bytes(gzip.compress(b''.join(json.dumps(x,sort_keys=True).encode()+b'\n' for x in rs),mtime=0))
path,j,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True)
for f,h in read(j/'checks.json')['tokenizer'].items():assert hashlib.sha256((path/f).read_bytes()).hexdigest()==h
tok=tokenizers.Tokenizer.from_file(str(path/'tokenizer.json'));cfg=read(path/'tokenizer_config.json')
tpl=jinja2.Environment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols',AssistantSpan]).from_string((path/'chat_template.jinja').read_text())
def render(messages,on):
 text=tpl.render(messages=messages,add_generation_prompt=True,bos_token=cfg['bos_token'],enable_thinking=on,reasoning_effort='medium')
 assert ('<|think|>' in text)==on
 return digest(tok.encode(text,add_special_tokens=False).ids)
roster=read(j/'manifest.json');system,lines,rs=json.load(gzip.open(j/'fragments.json.gz'))
rng=random.Random(301231);offset=[]
for q in range(4):
 a=list(range(4));rng.shuffle(a);offset+=a
houses=[4*b+i for b,i in enumerate(offset)]
plan=dict(seed=301231,houses=houses,offsets=offset,roster=[roster[i] for i in houses],protocol={},ordered_inputs={})
short='Answer Yes or No only.'
worked='Show the calculation and explain your answer. End with a separate line containing only Yes or No.'
tasks={};all_hashes=set();prompts=[]
for mode,hours in [('native',6),('worked',4)]:
 panels=collections.defaultdict(list)
 for r in rs:
    i=r['i']
    if i not in houses:continue
    z=roster[i];t='\n'.join(lines[n] for n in r['parts'])
    for prefix,field in [('C','codes'),('N','names')]:
        for n,v in enumerate(z[field]):t=t.replace('@'+prefix+str(n)+'@',v)
    assert '@' not in t and t.endswith('Is success more likely than failure? '+short+'\nAnswer:')
    base=[system,dict(role='user',content=t)]
    if mode=='worked':t=t.replace(short,worked)
    msg=[system,dict(role='user',content=t)]
    v={k:r[k] for k in ('id','i','block','rule','first','entry','arm','cue','form')}
    v.update(mode=mode,messages=msg,reference={'gemma':render(msg,mode=='native')})
    v['short_message']=digest(base)
    assert v['reference']['gemma'] not in all_hashes;all_hashes.add(v['reference']['gemma'])
    panels[i//8].append(v)
    prompts.append(dict(mode=mode,id=v['id'],input_hash=v['reference']['gemma'],short_message=v['short_message']))
 for p,rows in sorted(panels.items()):
    key=f'{mode}-gemma-{p:02d}'
    assert len(set(v['id'] for v in rows))==len(rows)==160
    assert {v['i'] for v in rows}==set(houses[2*p:2*p+2])
    random.Random(301232+p).shuffle(rows);write(out/(key+'.jsonl.gz'),rows)
    tasks[key]=dict(hours=hours,site='futurama',name=mode,model='gemma',precision='fp32',part=p,n=160,priority=p+(0 if mode=='native' else 10))
    plan['ordered_inputs'][key]=digest(rows)
 plan['protocol'][mode]=dict(limit=16384 if mode=='native' else 1536,instruction=short if mode=='native' else worked)
assert len(all_hashes)==len(prompts)==2560
put(out/'tasks.json',tasks);put(out/'sample.json',plan);write(out/'bindings.jsonl.gz',prompts)
print(houses,collections.Counter((v['mode'],v['id'].split('/')[-1],v['id'].split('/')[3]) for v in prompts))
