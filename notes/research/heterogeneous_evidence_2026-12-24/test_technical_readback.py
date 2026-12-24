from pathlib import Path
import hashlib,json,math,os,shutil
import pytest
import heterogeneous as h
import analyze_technical as a

def fixture(tmp_path,monkeypatch):
    backend=Path(os.environ.get('HETERO_BACKEND','/private/tmp/text-wm-campaign-execution'))
    if not backend.exists():pytest.skip('pinned backend checkout required')
    h.check_backend(backend)
    root=h.ROOT
    for name in ['heterogeneous.py','analyze_technical.py']:shutil.copy2(root/name,tmp_path/name)
    monkeypatch.setattr(h,'ROOT',tmp_path)
    lock={'backend':h.BACKEND,'case_hash':h.digest(h.panel('technical')),'files':{n:hashlib.sha256((tmp_path/n).read_bytes()).hexdigest() for n in ['heterogeneous.py','analyze_technical.py']}}
    (tmp_path/'TECHNICAL_LOCK.json').write_text(json.dumps(lock));lh=h.check_lock()
    tokens={h.digest(h.render(c)):{'tokens':1,'input_sha256':h.digest(c['key']),'id_p':0,'id_q':1} for c in h.panel('technical')}
    (tmp_path/'TOKEN_MANIFEST.json').write_text(json.dumps({'tokens':tokens}));th=hashlib.sha256((tmp_path/'TOKEN_MANIFEST.json').read_bytes()).hexdigest()
    files={'model.safetensors.index.json':{'bytes':1,'sha256':'a'*64},'model-1.safetensors':{'bytes':1,'sha256':'b'*64}}
    paths=[]
    for name,dtype,gpu in [('primary','bfloat16','H100'),('repeat','bfloat16','H100'),('precision','float32','H200')]:
        path=tmp_path/name;path.mkdir();rows=[]
        for c in h.panel('technical'):
            p=min(1-1e-6,max(1e-6,h.truth(c)));cp=p if c['mapping']==0 else 1-p;pp=.99*cp;pq=.99*(1-cp);lp=math.log(pp);lq=math.log(pq);L=(lp-lq)*(1-2*c['mapping']);first=int(pq>pp)
            v={**tokens[h.digest(h.render(c))],'mapping':c['mapping'],'L':L,'p_success':float(math.exp(-float(__import__('numpy').logaddexp(0,-L)))),'log_z':0.,'logit_p':lp,'logit_q':lq,'prob_p':pp,'prob_q':pq,'mass':pp+pq,'top_logit':max(lp,lq),'vocab_size':3,'first_id':first,'first_text':'Q' if first else 'P'}
            rows.append({'key':c['key'],'prompt_hash':h.digest(h.render(c)),'score':v})
        raw=''.join(json.dumps(r)+'\n' for r in rows).encode();(path/'scores.jsonl').write_bytes(raw)
        meta={'model':'gemma4-31b-it','hf_id':'google/gemma-4-31B-it','revision':'842da3794eaa0b77d5f08bae87a17459d91ff475','dtype':dtype,'gpu':gpu,'normalization_dtype':'float64','tf32':False,'autocast':False,'attn':'sdpa','torch':'2.14.1+cu126','transformers':'5.23.0','source_weights':{'files':files,'sha256':h.digest(files)},'chat_template_sha256':'c'*64,'template_options_sha256':'d'*64,'model_config_sha256':'e'*64,'model_class':'Gemma','tokenizer_class':'GemmaTok','activation_dtypes':[{'name':f'model.layers.{i}.proj','input':'torch.'+dtype,'output':'torch.'+dtype} for i in range(3)],'logits_dtype':'torch.'+dtype}
        done={'backend':h.BACKEND,'pass':name,'lock_sha256':lh,'token_manifest_sha256':th,'metadata':meta,'scores_sha256':hashlib.sha256(raw).hexdigest()};(path/'DONE.json').write_text(json.dumps(done));paths.append(path)
    return backend,paths

def test_valid_planted_three_passes(tmp_path,monkeypatch):
    backend,paths=fixture(tmp_path,monkeypatch);r=a.analyze(paths,backend)
    assert r['technical_ready'] and not r['development_authorized'] and not r['adaptation_claim']
    with pytest.raises(ValueError):a.analyze(paths[:1],backend)

@pytest.mark.parametrize('field,value',[('model','wrong'),('revision','wrong'),('gpu','CPU'),('dtype','bfloat16'),('chat_template_sha256',None)])
def test_bad_precision_identity(tmp_path,monkeypatch,field,value):
    backend,paths=fixture(tmp_path,monkeypatch);p=paths[-1]/'DONE.json';d=json.loads(p.read_text());d['metadata'][field]=value;p.write_text(json.dumps(d))
    with pytest.raises((ValueError,TypeError)):a.analyze(paths,backend)

@pytest.mark.parametrize('field,value',[('top_logit',-900),('input_sha256','z'*64),('id_q',0)])
def test_bad_saved_row(tmp_path,monkeypatch,field,value):
    backend,paths=fixture(tmp_path,monkeypatch);p=paths[0]/'scores.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()];rows[0]['score'][field]=value;raw=''.join(json.dumps(x)+'\n' for x in rows).encode();p.write_bytes(raw);done=paths[0]/'DONE.json';d=json.loads(done.read_text());d['scores_sha256']=hashlib.sha256(raw).hexdigest();done.write_text(json.dumps(d))
    with pytest.raises((ValueError,TypeError)):a.analyze(paths,backend)

def test_code_mutation_rejected(tmp_path,monkeypatch):
    backend,paths=fixture(tmp_path,monkeypatch);p=tmp_path/'heterogeneous.py';p.write_text(p.read_text()+'\n# mutation\n')
    with pytest.raises(ValueError):a.analyze(paths,backend)
