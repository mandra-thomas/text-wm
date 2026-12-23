"""Validate audit coverage and render human-readable cards and TSVs from the JSON records."""
import argparse
import csv
import json
import re
from pathlib import Path

STATUSES = {'supported and unchanged', 'supported but requires narrower interpretation',
            'strengthened by additional evidence', 'previously underestimated or overlooked',
            'undermined by the new analysis', 'unresolved', 'not assessable'}


def source_link(value):
    value = str(value)
    match = re.match(r'^([a-f0-9]{7,40}):([^\s]+)(.*)$', value)
    if not match:
        return value
    commit, path, rest = match.groups()
    return f'[{commit}:{path}](https://github.com/mandra-thomas/text-wm/blob/{commit}/{path}){rest}'


def render(root, name, id_key, title_key, label, fields):
    records = json.loads((root / f'{name}.json').read_text())
    ids = [r[id_key] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f'Duplicate {id_key}')
    for row in records:
        if row['status'] not in STATUSES:
            raise ValueError(f'Unknown status: {row[id_key]}')
        for field, _ in fields:
            if field not in row:
                raise ValueError(f'Missing field {field}: {row[id_key]}')
    columns = list(records[0])
    columns += sorted(set().union(*(set(r) for r in records)) - set(columns))
    with (root / f'{name}.tsv').open('w') as stream:
        writer = csv.DictWriter(stream, columns, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    lines = [f'# {label}', '', 'Each status is an audit interpretation; historical frozen decisions remain unchanged. Record counts do not count independent datasets.', '']
    for row in records:
        lines += [f'## {row[id_key]}: {row[title_key]}', '', f'**Status:** {row["status"]}.', '']
        for field, heading in fields:
            value = row[field]
            value = '; '.join(map(str, value)) if isinstance(value, list) else str(value)
            lines += [f'**{heading}.** {value}', '']
        sources = row['evidence_sources']
        if not isinstance(sources, list):
            sources = [sources]
        lines += ['**Sources.** ' + '; '.join(source_link(s) for s in sources), '']
    (root / f'{name}.md').write_text('\n'.join(lines) + '\n')
    return set(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    experiments = render(args.root, 'experiment_matrix', 'record_id', 'study', 'Experiment audit matrix', [
        ('question', 'Question'), ('hypothesis', 'Original hypothesis'),
        ('data_models_environments_readouts', 'Data and readout'),
        ('estimand_and_reference', 'Estimand and reference'),
        ('qualification_and_numerics', 'Qualification and numerical requirements'),
        ('historical_result', 'Historical result'), ('interpretation_now', 'Current interpretation'),
        ('reanalysis_feasibility', 'Archive availability and feasibility'),
        ('existing_reanalysis', 'Already analyzed'), ('dependence_group', 'Dependence'),
        ('limitations', 'Limits')])
    claims = render(args.root, 'claims_register', 'claim_id', 'original_claim', 'Revised claims register', [
        ('reason', 'Assessment'), ('related_experiments', 'Related experiment records'),
        ('frozen_verdict_preserved', 'Historical verdict preserved'),
        ('next_identifying_test', 'Next identifying test')])
    for row in json.loads((args.root / 'claims_register.json').read_text()):
        missing_links = set(row['related_experiments']) - experiments
        if missing_links:
            raise ValueError(f"Unknown experiment references in {row['claim_id']}: {sorted(missing_links)}")
        if row['frozen_verdict_preserved'] is not True:
            raise ValueError(f"Historical verdict preservation not affirmed: {row['claim_id']}")
    source = json.loads((args.root / 'source_index.json').read_text())
    missing_e = {r['record_id'] for r in source['experiment_sources']} - experiments
    missing_c = {r['claim_id'] for r in source['claim_sources']} - claims
    if missing_e or missing_c:
        raise ValueError(f'Missing source records: {sorted(missing_e)}, {sorted(missing_c)}')
    print(f'Validated {len(experiments)} experiment records and {len(claims)} claim records.')


if __name__ == '__main__':
    main()
