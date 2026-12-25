"""Check the item-level evidence and accounting in one published core API release."""
import argparse
from collections import Counter
from decimal import Decimal
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from check_public import check


def require(value, message):
    if not value:
        raise ValueError(message)


def verify(folder):
    expected = {'matrix.json', 'accounting.json', 'observations.jsonl.gz', 'MATRIX.md', 'estimates.json'}
    hashes = {}
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        require(name in expected and name not in hashes, 'Unexpected checksum entry')
        require(sha256((folder/name).read_bytes()).hexdigest() == digest, 'Checksum mismatch in '+name)
        hashes[name] = digest
    require(set(hashes) == expected, 'Incomplete checksum inventory')
    def read(name):
        return json.loads((folder/name).read_text(), parse_float=Decimal)
    matrix, accounting = read('matrix.json'), read('accounting.json')
    totals = check(matrix, accounting)
    panels = {(m,e,s):p for v in matrix.values() for m,model in v['models'].items()
              for e,effort in model['efforts'].items() for s,p in effort['panels'].items()}
    roster_path=folder/'core_item_roster.json.gz'
    data=roster_path.read_bytes()
    require(sha256(data).hexdigest()=='1cb2603f98c63fb8287baaa7bebd8cb02de64648caef168352324d568f56b0de','Incorrect frozen item roster')
    roster=json.loads(gzip.decompress(data))
    ids={}
    for (_,_,stem),panel in panels.items():
        require(roster[stem]['manifest_sha256']==panel['manifest_sha256'],'Panel hash disagrees with roster')
        ids.setdefault(stem,set(roster[stem]['ids']))
        require(len(ids[stem])==panel['scheduled'],'Scheduled denominator differs from frozen roster')
    seen = set()
    counts = Counter()
    with gzip.open(folder/'observations.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            panel = (row['model'], row['effort'], row['panel'])
            key = (*panel, row['id'])
            require(panel in panels and key not in seen,'Unknown panel or duplicate observation')
            require(row['id'] in ids[row['panel']],'Item absent from frozen roster')
            seen.add(key)
            accepted_tokens={'input_tokens','output_tokens','total_tokens','completion_tokens','prompt_tokens','reasoning_tokens'}
            require(set(row.get('tokens',{}))<=accepted_tokens,'Unexpected coded token field')
            require(all(type(x) is int and x>=0 for x in row.get('tokens',{}).values()),'Invalid token count')
            lp = row['exact_candidate_logprobs']
            require(set(lp) <= {'Yes','No'} and all(-9999 < x <= 0 for x in lp.values()), 'Invalid candidate log probability')
            low, high = row['answer_mass_bounds']
            require(0 <= low <= high <= 1.00000001, 'Invalid answer mass')
            low, high = row['log_odds_bounds']
            require(low is None or high is None or low <= high,'Reversed log-odds bounds')
            if row['aligned'] and set(lp)=={'Yes','No'}:
                reference=lp['Yes']-lp['No']
                require(all(isinstance(x,(int,float)) and math.isfinite(x) and math.isclose(x,reference,abs_tol=1e-10) for x in row['log_odds_bounds']),
                        'Candidate log odds do not reproduce')
                mass=min(1.,math.exp(lp['Yes'])+math.exp(lp['No']))
                require(all(math.isclose(x,mass,abs_tol=1e-10) for x in row['answer_mass_bounds']),
                        'Candidate mass does not reproduce')
            counts[panel,'attempted'] += 1
            if row['status'] == 'completed':
                counts[panel,'completed'] += 1
                counts[panel,'answer_tokens_observed'] += int(row['aligned'] and bool(lp))
                counts[panel,'exact_answer_scores'] += int(row['aligned'] and len(lp)==2)
    for panel, record in panels.items():
        for field in ('attempted','completed','answer_tokens_observed','exact_answer_scores'):
            require(record.get(field, 0) == counts[panel,field], 'Item/summary mismatch '+str((panel,field)))
    estimates = read('estimates.json')
    for key in estimates:
        m,e,s = key.split('/')
        if s == 'closed_loop':
            require(any(a['models'].get(m, {}).get('efforts',{}).get(e,{}).get('closed_loop',{}).get('state')=='complete'
                        for a in matrix.values()),'Trajectory estimate lacks a completed execution')
        else:
            require((m,e,s) in panels and panels[m,e,s]['finalized'] and panels[m,e,s]['stage']=='main',
                    'Estimate lacks a finalized main panel')
    from render_matrix import render
    def normalized(text):
        lines=[]
        for line in text.splitlines():
            if line.startswith(('| deepseek |','| openai |')):
                parts=line.split('|')
                parts[-2]=','.join(sorted(t.strip() for t in parts[-2].split(',')))
                line='|'.join(parts)
            lines.append(line)
        return sorted(lines)
    matrix_plain=json.loads((folder/'matrix.json').read_bytes())
    estimates_plain=json.loads((folder/'estimates.json').read_bytes())
    require(normalized(render(matrix_plain,estimates_plain))==normalized((folder/'MATRIX.md').read_text()),'Stale matrix narrative')
    from verify_science import verify as replay_science
    design=folder/'scientific_design.json.gz'
    require(sha256(design.read_bytes()).hexdigest()=='8a574965550901d7bea0f61739831f41fbac7981cfb63f53634d483b496ae8d4','Scientific labels changed')
    replayed=replay_science(folder)
    summary = dict(scientific_replay=replayed,verified_files=len(hashes), core_panel_memberships=len(seen), panels=len(panels),
                main_analysis_entries=len(estimates), **totals)
    from result_note import render as render_findings
    require((folder/'FINDINGS.md').read_text() == render_findings(folder,summary),
            'Readable findings disagree with the verified scientific checkpoint')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    print(json.dumps(verify(parser.parse_args().folder),sort_keys=True,indent=2))
