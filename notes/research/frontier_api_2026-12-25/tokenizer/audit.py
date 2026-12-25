"""Pinned local text-token audit. Fetch and measurement are separate invocations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import statistics
import subprocess
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
PINS=json.loads((HERE/'pins.json').read_text())
TESTS=('Yes','No','yes','no','YES','NO','X','Y','x','y','Attempt','Decline')
PREFIXES=('',' ','\n','\n ','  ','\t')
SHAPES=[p+t for t in TESTS for p in PREFIXES]+[t+s for t in ('Yes','No','X','Y') for s in ('.','\n',' ')]


def verify(data,digest):
    if sha256(data).hexdigest()!=digest:
        raise ValueError('digest mismatch')


def fetch(cache):
    # An anonymous client. Only immutable public file paths and IDs are sent.
    def get(url):
        return subprocess.check_output(['curl','--disable','--fail','--location','--silent','--show-error',
            '--proto','=https','--proto-redir','=https','--max-redirs','4',url])
    for family,pin in PINS.items():
        folder=cache/family
        folder.mkdir(parents=True,exist_ok=True)
        name,rev=pin['model'],pin['commit']
        meta=json.loads(get(f'https://huggingface.co/api/models/{name}/revision/{rev}'))
        if meta['id']!=name or meta['sha']!=rev:
            raise ValueError('revision not confirmed')
        for item,digest in pin['files'].items():
            payload=get(f'https://huggingface.co/{name}/resolve/{rev}/{item}')
            verify(payload,digest)
            (folder/Path(item).name).write_bytes(payload)


def independent(raw):
    # ASCII byte-to-unicode table and BPE for precisely the restricted label grammar.
    alphabet=list(range(33,127))+list(range(161,173))+list(range(174,256))
    table={b:chr(b) for b in alphabet}
    for i,b in enumerate(b for b in range(256) if b not in alphabet):
        table[b]=chr(256+i)
    rank={tuple(m.split(' ')):i for i,m in enumerate(raw['model']['merges'])}
    vocab=raw['model']['vocab']
    def encode(text):
        word=text.strip()
        assert word.strip('.').isalpha() and text.isascii()
        word=word.strip('.')
        prefix,_,suffix=text.partition(word)
        if prefix and prefix[-1] not in '\n\r':
            chunks=[prefix[:-1],prefix[-1]+word,suffix]
        else:
            chunks=[prefix,word,suffix]
        result=[]
        for part in chunks:
            symbols=[table[b] for b in part.encode()]
            while len(symbols)>1:
                pairs=[(rank[pair],i) for i,pair in enumerate(zip(symbols,symbols[1:])) if pair in rank]
                if not pairs:
                    break
                _,i=min(pairs)
                symbols[i:i+2]=[''.join(symbols[i:i+2])]
            result.extend(vocab[s] for s in symbols)
        return result
    return encode


def read_panels(root):
    registry=json.loads((root/'transport/approved.json').read_text())
    prompts={}
    panels={}
    for name,(group,digest) in sorted(registry.items()):
        raw=(root/group/'manifests'/(name+'.jsonl')).read_bytes()
        verify(raw,digest)
        keys=[]
        for line in raw.splitlines():
            messages=json.loads(line)['messages']
            key=sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest()
            prompts[key]=messages
            keys.append(key)
        panels[name]=dict(keys=keys,sha256=digest)
    return prompts,panels


def measure(cache,root):
    import tokenizers
    if tokenizers.__version__!='0.22.2':
        raise ValueError('use tokenizers==0.22.2')
    prompts,panels=read_panels(root)
    report=dict(tokenizers=tokenizers.__version__,manifest_rows=sum(len(x['keys']) for x in panels.values()),
                unique_messages=len(prompts),labels={},models={})
    stats={}
    data={}
    for family,pin in PINS.items():
        folder=cache/family
        for file,digest in pin['files'].items():
            verify((folder/Path(file).name).read_bytes(),digest)
        raw=json.loads((folder/'tokenizer.json').read_bytes())
        data[family]=raw
        token=tokenizers.Tokenizer.from_file(str(folder/'tokenizer.json'))
        independent_id=independent(raw)
        source='encoding.py' if family=='flash' else 'encoding_dsv4.py'
        official=runpy.run_path(str(folder/source))
        def ids(prompt):
            if family=='flash':
                return official['tokenize_prompt'](prompt,SimpleNamespace(backend_tokenizer=token))
            return token.encode(prompt,add_special_tokens=False).ids
        def encode(messages,mode):
            return ids(official['encode_messages'](messages,thinking_mode=mode))
        by_text={}
        for text in SHAPES:
            value=token.encode(text,add_special_tokens=False).ids
            assert value==independent_id(text),(repr(text),value,independent_id(text))
            assert token.decode(value,skip_special_tokens=False)==text
            by_text[text]=value
        if report['labels']:
            assert report['labels']==by_text
        report['labels']=by_text
        entry=dict(base_vocab=len(raw['model']['vocab']),added_tokens=len(raw['added_tokens']),
                   bpe_checks=len(SHAPES),modes={})
        report['models'][family]=entry
        for mode in ('chat','thinking'):
            suffix=[128804,128822 if mode=='chat' else 128821]
            count=0
            for user in ['Answer:','Answer: ','Answer:\n','A literal </think> in the user input.']:
                msgs=[dict(role='system',content='Give one answer.'),dict(role='user',content=user)]
                start=encode(msgs,mode)
                assert start[-2:]==suffix
                for text in SHAPES:
                    stub='Checked.' if mode=='thinking' else ''
                    reply=dict(role='assistant',content=text,reasoning_content=stub)
                    actual=encode(msgs+[reply],mode)
                    expected=start+([*token.encode(stub,add_special_tokens=False).ids,128822] if stub else [])
                    expected+=by_text[text]+[1]
                    assert actual==expected,(family,mode,repr(text),actual[-10:],expected[-10:])
                    count+=1
            lengths={}
            for k,messages in prompts.items():
                value=encode(messages,mode)
                assert value[-2:]==suffix and value[0]==0
                lengths[k]=len(value)
            entry['modes'][mode]=dict(assistant_prefix=suffix,full_turn_checks=count,
                        unique_boundary_checks=len(lengths),min_tokens=min(lengths.values()),
                        median_tokens=statistics.median(lengths.values()),max_tokens=max(lengths.values()))
            for name,info in panels.items():
                values=[lengths[k] for k in info['keys']]
                stats.setdefault(name,dict(n=len(values),sha256=info['sha256']))[family+'_'+mode]=dict(
                    total=sum(values),median=statistics.median(values),maximum=max(values),minimum=min(values))
    diff=[key for key in data['flash'] if data['flash'][key]!=data['pro'][key]]
    assert diff==['added_tokens'] and data['flash'].keys()==data['pro'].keys()
    a,b=[{r['id']:r for r in data[k]['added_tokens']} for k in ('flash','pro')]
    assert a.keys()==b.keys()
    report['different_added_ids']=sorted(k for k in a if a[k]!=b[k])
    report['different_tokenizer_fields']=diff
    return report,stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('fetch','measure'))
    parser.add_argument('cache',type=Path)
    parser.add_argument('--campaign',type=Path,default=HERE.parent)
    parser.add_argument('--out',type=Path,default=HERE)
    args=parser.parse_args()
    if args.mode=='fetch':
        fetch(args.cache)
    else:
        report,stats=measure(args.cache,args.campaign)
        args.out.mkdir(parents=True,exist_ok=True)
        for name,obj in (('measurement',report),('lengths',stats)):
            (args.out/(name+'.json')).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='labels'},indent=2))
