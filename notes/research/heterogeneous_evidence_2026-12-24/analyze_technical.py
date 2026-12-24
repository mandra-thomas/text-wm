"""Fail-closed readback of three technical passes; no development release."""
from pathlib import Path
import argparse,json,hashlib,math
import numpy as np
import heterogeneous as h

def read_pass(path):
    done=json.loads((path/'DONE.json').read_text());raw=(path/'scores.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=done['scores_sha256']:raise ValueError('score digest mismatch')
    if done['backend']!=h.BACKEND:raise ValueError('backend mismatch')
    cases=h.panel('technical');bykey={}
    for line in raw.splitlines():
        r=json.loads(line)
        if r['key'] in bykey:raise ValueError('duplicate row')
        bykey[r['key']]=r
    if set(bykey)!={c['key'] for c in cases}:raise ValueError('missing/extra rows')
    rows=[]
    for c in cases:
        r=bykey[c['key']];v=r['score']
        if r['prompt_hash']!=h.digest(h.render(c)):raise ValueError('prompt mismatch')
        if v['mapping']!=c['mapping']:raise ValueError('mapping mismatch')
        for key in ['L','p_success','log_z','logit_p','logit_q','prob_p','prob_q','mass','top_logit']:
            if not math.isfinite(v[key]):raise ValueError('nonfinite')
        if v['id_p']==v['id_q']:raise ValueError('overlapping codes')
        if not 0<=v['mass']<=1+1e-12:raise ValueError('mass')
        if abs(v['prob_p']+v['prob_q']-v['mass'])>1e-12:raise ValueError('normalization')
        for code in ['p','q']:
            if abs(math.exp(v['logit_'+code]-v['log_z'])-v['prob_'+code])>1e-12:raise ValueError('probability mismatch')
        if abs((v['logit_p']-v['logit_q'])*(1-2*c['mapping'])-v['L'])>1e-12:raise ValueError('orientation mismatch')
        prob=float(np.exp(-np.logaddexp(0,-v['L'])))
        if abs(prob-v['p_success'])>1e-12:raise ValueError('probability/logit mismatch')
        if v['tokens']<=0 or len(v['input_sha256'])!=64:raise ValueError('token binding absent')
        rows.append(v)
    return cases,rows,done

def contrasts(cases,x):
    out=[]
    for family in h.SPLITS['technical']:
        for fmt in ['structured','text']:
            for mapping in [0,1]:
                sub=[(c,x[i]) for i,c in enumerate(cases) if c['family']==family and c['format']==fmt and c['mapping']==mapping]
                for profile in ['mixed','equal']:
                    vals={(c['j'],c['g']):v for c,v in sub if c['kind']=='source' and c['h']=='unseen' and c['profile']==profile}
                    for g in [0,1,None]:out.append(vals[0,g]-vals[1,g])
                    for j in [0,1]:
                        for g in [0,1]:out.append(vals[j,g]-vals[j,None])
                for g in [0,1]:
                    vals={c['h']:v for c,v in sub if c['kind']=='source' and c['h'] in ['empty','present'] and c['g']==g};out.append(vals['present']-vals['empty'])
                    vals={c['reliable']:v for c,v in sub if c['kind']=='rule' and c['g']==g};out.append(vals[1]-vals[0])
                for probe in ['binding','verified']:
                    vals={c['answer']:v for c,v in sub if c['kind']=='lookup' and c['probe']==probe};out.append(vals[1]-vals[0])
    return np.array(out)

def analyze(paths,backend):
    if len(paths)!=3:raise ValueError('exactly three passes required')
    h.check_backend(backend);h.sys.path.insert(0,str(backend))
    from wf.research.source_role import score as native
    lock_hash=h.check_lock();token_file=h.ROOT/'TOKEN_MANIFEST.json';token_hash=hashlib.sha256(token_file.read_bytes()).hexdigest();token_data=json.loads(token_file.read_text())
    passes=[read_pass(p) for p in paths];base=passes[0];results={};fingerprints=list(native.FIXED)
    for name,(cases,rows,done) in zip(['primary','repeat','precision'],passes):
        if done['pass']!=name:raise ValueError('pass identity mismatch')
        if done.get('lock_sha256')!=lock_hash or done.get('token_manifest_sha256')!=token_hash:raise ValueError('lock/token manifest mismatch')
        meta=done['metadata'];codes=[rows[0]['id_p'],rows[0]['id_q']]
        spec={'pass':name};native.check_identity({'settings':spec,'metadata':meta,'codes':codes},spec)
        for field in ['chat_template_sha256','template_options_sha256','model_config_sha256']:
            if not isinstance(meta.get(field),str) or native.HASH.fullmatch(meta[field]) is None:raise ValueError('missing hash '+field)
        weights=meta['source_weights']
        if not weights.get('files') or native.canonical(weights['files'])!=weights['sha256']:raise ValueError('weights manifest invalid')
        native.native.validate_projection_dtypes(meta['activation_dtypes'],meta['dtype'])
        if meta['logits_dtype'] not in ('torch.'+meta['dtype'],'torch.float32'):raise ValueError('logit dtype invalid')
        for c,v in zip(cases,rows):
            native.validate(v)
            if [v['id_p'],v['id_q']]!=codes:raise ValueError('candidate IDs changed')
            expected=token_data['tokens'][h.digest(h.render(c))]
            if any(v[k]!=expected[k] for k in ['tokens','input_sha256','id_p','id_q']):raise ValueError('measured tokens do not match manifest')
        for field in fingerprints:
            if field not in done['metadata'] or done['metadata'][field]!=base[2]['metadata'].get(field):raise ValueError('model identity mismatch '+field)
        for a,b in zip(base[1],rows):
            if any(a[k]!=b[k] for k in ['input_sha256','id_p','id_q','tokens']):raise ValueError('input token drift')
        p=np.array([v['p_success'] for v in rows]);L=np.array([v['L'] for v in rows]);controls=np.array([c['kind']!='source' or c['h'] in ['empty','present'] for c in cases]);y=np.array([h.truth(c) for c in cases])
        preference=((p>.5)==(y==1))&(p!=.5)
        masses=[];valid=[]
        for f in h.SPLITS['technical']:
            for fmt in ['structured','text']:
                for mapping in [0,1]:
                    ix=[i for i,c in enumerate(cases) if c['family']==f and c['format']==fmt and c['mapping']==mapping]
                    masses.append(float(np.median([rows[i]['mass'] for i in ix])))
                    selected=[i for i in ix if controls[i]];valid.append(float(np.mean([rows[i]['first_id'] in [rows[i]['id_p'],rows[i]['id_q']] for i in selected])))
        bounds={'row_logit':float(np.max(abs(L-np.array([v['L'] for v in base[1]])))),'row_probability':float(np.max(abs(p-np.array([v['p_success'] for v in base[1]])))),
                'contrast_logit':float(np.max(abs(contrasts(cases,L)-contrasts(cases,np.array([v['L'] for v in base[1]]))))),
                'contrast_probability':float(np.max(abs(contrasts(cases,p)-contrasts(cases,np.array([v['p_success'] for v in base[1]])))))}
        lt,pt=(.10,.01) if name=='repeat' else (.20,.02)
        numeric=bounds['row_logit']<=lt and bounds['contrast_logit']<=lt and bounds['row_probability']<=pt and bounds['contrast_probability']<=pt
        results[name]={'control_preference_pass':bool(np.all(preference[controls])),'control_errors':int(np.sum(~preference[controls])),'minimum_median_mass':min(masses),'minimum_greedy_code_fraction':min(valid),'numerical_bounds':bounds,'numeric_pass':numeric,'diagnostic_mse':float(np.mean((p-y)**2))}
    ready=all(v['control_preference_pass'] and v['numeric_pass'] and v['minimum_median_mass']>=.5 and v['minimum_greedy_code_fraction']>=.9 for v in results.values())
    return {'technical_ready':ready,'development_authorized':False,'adaptation_claim':False,'passes':results}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('primary',type=Path);ap.add_argument('repeat',type=Path);ap.add_argument('precision',type=Path);ap.add_argument('--backend',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    result=analyze([args.primary,args.repeat,args.precision],args.backend);args.out.write_text(json.dumps(result,indent=2)+'\n')
