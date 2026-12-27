from pathlib import Path
import os,sys,json,time
import core,register
tag,stage=sys.argv[1:]
hours=core.LIMIT[tag][stage]
here=core.ROOT
out=here.parent/stage/tag
out.mkdir(parents=True,exist_ok=True)
parent=Path.home()/'house26/final_agenda_1226/science-v2'
if core.sha(parent/'SHA256SUMS')!='8378c83284bee67ce1efb3d7ed81a1ac8aa8430aa4183f131e31c90d669c1327':raise ValueError('Unexpected source')
sys.path.insert(0,str(parent/'final_assignment'))
import engine
reg=core.read(here/(tag+'.json'))
assert reg['sha256']==register.seal(reg['policy']) and reg['policy']['model'].endswith(engine.original.MODELS[tag][1])
deadline=int(os.environ['SLURM_JOB_END_TIME'])
remaining=deadline-time.time()
if stage=='validation':
    practice=core.read(parent.parent/'results'/tag/'iv/practice/report.json')['qualification']
    seconds=practice['seconds']
    projection=1200+1.3*seconds
else:
    disposition=core.read(here.parent/(tag+'-disposition.json'))
    assert disposition['tag']==tag and disposition['seal']==core.sha(here/'SHA256SUMS')
    projection=disposition['evaluation_forecast_seconds']
assert os.environ['SLURM_JOB_NAME']==f'iv27-{stage[:3]}-{tag}'
checks=dict(identity=dict(passed=True,receipt=core.sha(here/'SHA256SUMS')),capacity=dict(passed=projection<remaining<=3600*hours+2,receipt=os.environ['SLURM_JOB_ID'],projection_seconds=projection))
decision=register.decide(reg['policy'],checks)
register.publish_once(out/'admission.json',decision)
if not decision['can_collect']:raise SystemExit(3)
import torch
assert 'H100' in torch.cuda.get_device_name()
print('Loading',tag,stage,flush=True)
tok,model=engine.load(tag)
parser=engine.parse_final
answer_span=None
def parse(tag,body,thinking,ended,choices):
    global answer_span
    answer_span=core.visible(tag,body,thinking) if ended or not thinking else None
    return parser(tag,body,thinking,ended,choices)
engine.parse_final=parse
rows=core.items(stage)
journal=out/'answers.jsonl'
for i,row in enumerate(rows):
    answer_span=None
    outcome=engine.infer(tok,model,tag,row)
    semantic=core.extract(answer_span) if not outcome['truncated'] else ''
    outcome.update(id=row['id'],input_hash=engine.digest(row),semantic=semantic)
    if stage=='validation':outcome['visible']=answer_span
    engine.original.append_batch(journal,i,[outcome])
    print('Durable',i+1,'/',len(rows),flush=True)
register.publish_once(out/'DONE.json',dict(tag=tag,stage=stage,n=len(rows),journal=core.sha(journal),seal=core.sha(here/'SHA256SUMS'),job=os.environ['SLURM_JOB_ID']))
