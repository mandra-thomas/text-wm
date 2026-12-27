import sys,os,time
from pathlib import Path
import measure,previous,register
tag=sys.argv[1];assert tag in ('gemma','qwen')
root=measure.ROOT;out=root.parent/tag;out.mkdir(exist_ok=True)
parent=Path.home()/'house26/final_agenda_1226/science-v2'
assert measure.sha(parent/'SHA256SUMS')=='8378c83284bee67ce1efb3d7ed81a1ac8aa8430aa4183f131e31c90d669c1327'
sys.path.insert(0,str(parent/'final_assignment'));import engine
reg=measure.read(root/(tag+'.json'))
assert reg['sha256']==register.seal(reg['policy']) and reg['policy']['model'].endswith(engine.original.MODELS[tag][1])
assert os.environ['SLURM_JOB_NAME']=='acl48-'+tag
secs=int(os.environ['SLURM_JOB_END_TIME'])-time.time()
forecast={'gemma':32165,'qwen':12710}[tag]
decision=register.decide(reg['policy'],dict(identity=dict(passed=True,receipt=measure.sha(root/'SHA256SUMS')),capacity=dict(passed=forecast<secs<=3600*reg['policy']['gpu_hour_ceiling']+2,receipt=os.environ['SLURM_JOB_ID'])))
register.publish_once(out/'admission.json',decision)
if not decision['can_collect']:raise SystemExit(3)
import torch
assert 'H100' in torch.cuda.get_device_name()
print('Loading',tag,flush=True);tok,model=engine.load(tag)
parser=engine.parse_final
span=None
def parse(tag,body,thinking,ended,choices):
    global span
    span=previous.visible(tag,body,thinking) if ended else None
    return parser(tag,body,thinking,ended,choices)
engine.parse_final=parse
rows=measure.manifest();journal=out/'answers.jsonl'
for i,row in enumerate(rows):
    span=None
    outcome=engine.infer(tok,model,tag,row)
    outcome.update(id=row['id'],input_hash=engine.digest(row),visible=span)
    engine.original.append_batch(journal,i,[outcome])
    print('Durable',i+1,'/',len(rows),flush=True)
register.publish_once(out/'DONE.json',dict(tag=tag,n=len(rows),journal=measure.sha(journal),seal=measure.sha(root/'SHA256SUMS'),job=os.environ['SLURM_JOB_ID']))
