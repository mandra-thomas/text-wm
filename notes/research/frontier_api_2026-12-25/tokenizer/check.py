"""Recheck the direct text-mode aggregates without importing the reference encoders."""
from pathlib import Path
import argparse
import json
import tokenizers
from audit import PINS, read_panels, verify, HERE


def main(cache,root,report_dir):
    report=json.loads((report_dir/'measurement.json').read_text())
    totals=json.loads((report_dir/'lengths.json').read_text())
    prompts,panels=read_panels(root)
    assert set(totals)==set(panels)
    assert len(prompts)==report['unique_messages']
    for family,pin in PINS.items():
        raw=(cache/family/'tokenizer.json').read_bytes()
        verify(raw,pin['files']['tokenizer.json'])
        d=json.loads(raw)
        markers={entry['content']:entry['id'] for entry in d['added_tokens']}
        assert markers['<｜Assistant｜>']==128804 and markers['</think>']==128822
        assert markers['<think>']==128821 and markers['<｜User｜>']==128803
        assert markers['<｜begin▁of▁sentence｜>']==0 and markers['<｜end▁of▁sentence｜>']==1
        backend=tokenizers.Tokenizer.from_str(raw.decode())
        # Each roster prompt consists of system text and user text only. Count
        # those two ordinary sequences separately, then add the verified markers.
        overhead=4+int('<｜System｜>' in markers)
        sizes={}
        for key,prompt in prompts.items():
            assert [m['role'] for m in prompt]==['system','user']
            sizes[key]=overhead+sum(len(backend.encode(m['content'],add_special_tokens=False).ids)
                                    for m in prompt)
        for name,panel in panels.items():
            numbers=[sizes[k] for k in panel['keys']]
            target=totals[name][family+'_chat']
            assert (sum(numbers),max(numbers),min(numbers))==(target['total'],target['maximum'],target['minimum'])
    print(json.dumps(dict(direct_panels_checked=len(panels)*2,unique_inputs_checked=len(prompts)*2,
                          method='Independent text and marker counts',status='pass'),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('--campaign',type=Path,default=HERE.parent)
    p.add_argument('--reports',type=Path,default=HERE)
    args=p.parse_args()
    main(args.cache,args.campaign,args.reports)
