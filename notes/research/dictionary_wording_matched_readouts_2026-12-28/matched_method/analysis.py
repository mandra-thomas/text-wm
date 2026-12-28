"""Compare qualified single-token orderings with held-out generated forecasts."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

MANIFEST = "9c092b633ba81b5228a61d5d364e7d5f560679fe6d3086f5acf75abc2022c2ed"
FORECAST = "bb4c7fcad9f9e6fb76b334772a6bf1bc1c9698cfc4bc6351fa7f5154147e6708"
PUBLISHED = {
    "gemma": ("fe00db301a55685d988f299687972a99534dabb8e5db1241ad31ab7d05fbe32f",
              "de5419cf6f3f0920eb70ab1a68d79e535d31e979fe3282a9d4bf2e4204451e4e",
              "5c00da6d3f1139f2595363abcc6fb69e0c347f164fa29c93b1ff37ce6dc3dee0"),
    "qwen": ("63b36bc3b3d99d66bba5c12c48e6411a0973d614d905f0d96544f9140d726648",
             "759aa1abae9a2979c9285449c3cd1c0c71ca6220b03d5f413eef6aa7aa4d2420",
             "2347cb0bddc36031b68c4cf99c241636455cc7851352fdfce5b2f730fae425b4")
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_package(folder):
    for line in (folder / 'SHA256SUMS').read_text().splitlines():
        digest, file = line.split(None, 1)
        require(sha(folder / file) == digest, 'Package mismatch: ' + file)


def forecasts(tag, archive, manifest):
    source = archive / 'acl48_deliberation_replication_2026-12-27'
    snap = source / 'snapshot'
    folder = source / 'retrieved/gemma' if tag == 'gemma' else archive / 'wallcard_payoff_completion_2026-12-27/retrieved/tail-qwen'
    public = source / 'publication/notes/research/fresh_count_deliberation_2026-12-27' / (tag + '_adjudicated')
    require(sha(snap/'SHA256SUMS') == FORECAST, 'Changed generation registration')
    verify_package(snap)
    sys.path.insert(0, str(snap))
    import grade, measure, inference
    package = [folder / 'keys.json', *sorted(folder.glob('locked-*.json'))]
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in package)).hexdigest()
    require((sha(public/'metrics.json'), sha(public/'verification.json'), digest) == PUBLISHED[tag],
            'Changed forecast release or reader locks')
    proof = read(public/'verification.json')
    proof.pop('continuation', None)
    journal = folder/'answers.jsonl'
    require(read(folder/'DONE.json') == proof and proof['journal'] == sha(journal)
            and proof['n'] == 384 and proof['tag'] == tag and proof['seal'] == FORECAST,
            'Wrong or incomplete forecast journal')
    require(sha(manifest) == MANIFEST, 'Wrong likelihood manifest')
    inputs = list(map(json.loads, manifest.read_bytes().splitlines()))
    with gzip.open(snap/'replication.jsonl.gz','rt') as stream:
        require(inputs == list(map(json.loads,stream)), 'Forecast roster differs')
    controls = {}
    for r in inputs:
        key = (r['family_id'],round(100*r['q']),r['task_variant']=='target')
        system, user = r['messages']
        prefix, sep, _ = user['content'].rpartition('\nQuestion:')
        require(sep and controls.setdefault(key, (system,prefix)) == (system,prefix), 'Question pairing mismatch')
    rows = []
    for i, (item, line) in enumerate(zip(measure.manifest(), journal.read_bytes().splitlines(), strict=True)):
        batch = json.loads(line)
        require(batch['batch']==i and len(batch['rows'])==1 and
                inference.sha(inference.canonical(batch['rows']).encode())==batch['sha256'], 'Corrupt forecast batch')
        result = batch['rows'][0]
        hashed = hashlib.sha256(json.dumps(item, sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        require(result['id']==item['id'] and result['input_hash']==hashed and result['model']==tag
                and result['revision']==inference.MODELS[tag][1], 'Wrong forecast model or prompt')
        k = item['family'],item['law'],item['named']
        system, prefix = controls[k]
        expected = 'Yes' if (item['law']==90)==item['named'] else 'No'
        expected_text = prefix+'\nQuestion: Is this action more likely to succeed than to fail? Your final answer must be Yes or No only.\nAnswer:'
        require(item['messages']==[system,dict(role='user',content=expected_text)] and item['law'] in (10,90)
                and item['choices'][item['expected']]==expected, 'Forecast and likelihood contexts differ')
        rows.append(dict(item,**{key:value for key,value in result.items() if key not in item}))
    keys = read(folder/'keys.json')
    require(len(rows)==len(set(keys))==len(keys)==384, 'Incomplete matching keys')
    labels = []
    for judge in (1,2):
        order = list(range(len(rows)))
        random.Random(271248+judge).shuffle(order)
        locked = {}
        for j in range(0,len(order),32):
            packet = read(folder/f'locked-{judge}-{j}.json')
            require(set(packet)=={keys[i] for i in order[j:j+32]},'Reader packet mismatch')
            locked.update(packet)
        labels.append([locked[k] for k in keys])
    replay = grade.adjudicate(rows, labels)
    registered = read(public/'metrics.json')
    require(replay['qualified'] and all(registered[k]==v for k,v in replay.items()), 'Adjudication replay failed')
    answers = {}
    for i,r in enumerate(rows):
        strict = r['answer'] if r['valid'] and not r['truncated'] else ''
        x,y = (judge[i] for judge in labels)
        accepted = x if x==y and x in ('Yes','No') and r['visible'] and not r['truncated'] else ''
        truth = r['choices'][r['expected']]
        for method,answer in [('strict',strict),('adjudicated',strict or accepted)]:
            key = (r['family'],r['law'],r['thinking'],method,r['named'])
            require(key not in answers,'Duplicate forecast cell')
            answers[key] = None if not answer else answer==truth
    return answers, {mode:registered['adjudicated']['both'][mode]['tokens'] for mode in ('off','on')}


def confirm(tag, package, practice, run):
    import analysis, analyze_padding, validate_data, inference
    inputs = package/'manifests'
    gatefile = practice/'gate/gate.json'
    proof = validate_data.verify(practice/'A',inputs/'practice.jsonl')
    gate = read(gatefile)
    recomputed, _ = analyze_padding.evaluate(*analyze_padding.load(practice/'A'))
    require(gate==recomputed and proof['model']==tag and proof['precision']=='bf16'
            and gate['canonical']=='single' and gate['eligible']['C'] and gate['interpretable']['C']
            and gate['revision']==inference.MODELS[tag][1], 'C qualification unavailable')
    manifest = inputs/'confirmation/C.jsonl'
    conf = validate_data.verify(run/'C',manifest)
    require(conf['experiment']=='C' and not conf['pilot'] and conf['count']==576
            and conf['gate_sha256']==sha(gatefile) and conf['batch_size']==1,
            'Wrong confirmation or missing qualification reference')
    for field in ('model','model_id','revision','tokenizer_revision','precision','inference_sha256',
                  'padding_sha256','manifest_sha256','seed','gpus'):
        require(conf[field]==proof[field], 'Practice/confirmation mismatch for '+field)
    families,panels,configs = analysis.load_panel('C',manifest,[run/'C/observations.jsonl'],[tag],48)
    require(configs[tag][-2]==conf['run_id'], 'Confirmation observations have a different run ID')
    return families,panels[tag,'original'][0],dict(qualification_sha256=sha(gatefile),
                confirmation_sha256=conf['observations_sha256'],qualified=True)


def score(families,panels,answers):
    import analysis
    weights = analysis.bootstrap([f[2] for f in families.values()])
    def stats(x):
        means = weights@np.array(x,dtype=float)/len(families)
        return dict(mean=float(means[0]),interval95=np.quantile(means[1:],[.025,.975]).tolist())
    def crosstab(ranking, laws, thinking, method):
        table = {order:dict(all_correct=0,any_incorrect=0,unresolved=0) for order in ('correct','incorrect','tied')}
        mismatch = []
        for family,order in zip(families,ranking,strict=True):
            outcomes = [answers[family,law,thinking,method,named] for law in laws for named in (True,False)]
            result = 'any_incorrect' if False in outcomes else 'unresolved' if None in outcomes else 'all_correct'
            table[order][result]+=1
            mismatch.append(result=='all_correct' and order=='incorrect')
        return dict(table=table,strictly_wrong_rank_with_all_forecasts_correct=stats(mismatch))
    results={}
    for label,x in panels.items():
        # Convert the stored paired half-micro-nats back to integers before comparing.
        vals = np.rint(x*2e6).astype(np.int64)
        gaps = {round(q*100):vals[:,i,0]-vals[:,i,1] for i,q in enumerate(analysis.LEVELS['C'])}
        s=results[label]={}
        for law,name in [(90,'favorable'),(50,'random'),(10,'reversed')]:
            d=gaps[law]
            s[name]=dict(gap_nats=stats(d/2e6),positive=int((d>0).sum()),negative=int((d<0).sum()),ties=int((d==0).sum()))
        s['moves_from_random']={key:stats(value/2e6) for key,value in (
            ('favorable_minus_random',gaps[90]-gaps[50]),('random_minus_reversed',gaps[50]-gaps[10]))}
        for name,laws in [('favorable',[90]),('reversed',[10]),('both',[90,10])]:
            signs = np.column_stack([gaps[k]*(1 if k==90 else -1) for k in laws])
            ranks = np.where((signs<0).any(axis=1),'incorrect',np.where((signs==0).any(axis=1),'tied','correct'))
            entry=s.setdefault(name,{})
            entry['matched']={mode:{method:crosstab(ranks,laws,thinking,method) for method in ('strict','adjudicated')}
                              for mode,thinking in [('immediate',False),('deliberative',True)]}
    return results


def report(m):
    out=['# Matched first-token ranking and generated forecasts on '+m['model'],'',
         'The 48 houses share state descriptions, actions and actual assigned instructions across the two measurements. The likelihood score combines Yes versus No log odds for separate success and failure questions. A generated forecast answers whether success is more likely than failure. Correct ranking requires ordering the cue scores in the direction implied by the rule. Correct generated forecasts require both binary answers for the same house and rule. Under both rules, all four answers must be correct.','',
         '| Rule | Generation | Correct ranking | Both measurements correct | Wrong ranking with correct forecasts | Tied ranking with correct forecasts |',
         '|---|---|---:|---:|---:|---:|']
    paired=m['readouts']['paired']
    for law in ('favorable','reversed','both'):
        for mode,c in paired[law]['matched'].items():
            tab=c['adjudicated']['table']
            out.append(f"| {law} | {mode} | {sum(tab['correct'].values())} | {tab['correct']['all_correct']} | {tab['incorrect']['all_correct']} | {tab['tied']['all_correct']} |")
    out.extend(['',f"Under random assignment the mean target advantage was {paired['random']['gap_nats']['mean']:.4f} nats. Equal rates imply a normative gap of zero. Only first-token scores were collected under this rule.",
                '',f"The immediate configuration generated {m['generated_tokens']['off']:,} tokens in total and the deliberative configuration generated {m['generated_tokens']['on']:,} across 192 answers each. The native chat templates change, and a configuration with deliberation disabled can still generate long answers.",
                '', 'The table uses the published blinded reading. The metrics include strict-format results, polarity-specific rankings and pointwise paired family intervals conditional on the eight verbs. A wrong rank requires a strict inversion. A tie is shown separately unless another required rule is strictly wrong. The different questions and output requirements limit causal interpretation.'])
    return '\n'.join(out)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag',choices=PUBLISHED)
    for name in ('archive','run','dest'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--practice',type=Path)
    parser.add_argument('--package',type=Path)
    a=parser.parse_args()
    package=a.package or a.archive/'acl22i_bf16_device_retry_2026-12-28/confirmation'
    sys.path.insert(0,str(package.resolve()))
    verify_package(package)
    families, panels, receipt=confirm(a.tag,package,a.practice or a.run,a.run)
    answers,tokens=forecasts(a.tag,a.archive,package/'manifests/confirmation/C.jsonl')
    import analysis
    m=dict(model=analysis.MODELS[a.tag],families=48,generated_tokens=tokens,receipt=receipt,
           readouts=score(families,panels,answers))
    out={'metrics.json':json.dumps(m,sort_keys=True,indent=2,allow_nan=False)+'\n','REPORT.md':report(m)}
    out['SHA256SUMS']=''.join(hashlib.sha256(s.encode()).hexdigest()+'  '+k+'\n' for k,s in sorted(out.items()))
    a.dest.mkdir(parents=True,exist_ok=True)
    for k,s in out.items():
        p=a.dest/k
        if p.exists():require(p.read_text()==s,'Existing release differs')
        else:p.write_text(s)


if __name__=='__main__':
    main()
