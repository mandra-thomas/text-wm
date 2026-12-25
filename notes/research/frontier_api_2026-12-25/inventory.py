"""Shapes of public numerical outputs; fixture values are discarded."""
import gzip,json,math
from pathlib import Path
SKIP={'cutoffs','families','unit_bounds','fits','settings','version','rendering_order','game_ids'}
def shape(x):
    if isinstance(x,dict):return {k:shape(v) for k,v in x.items() if k not in SKIP}
    if isinstance(x,list):return [0]*len(x) if len(x)<=2 else 'omit'
    return 0 if type(x) in (int,float,bool) else 'omit'
def generate(root,path):
    pkg={}
    for group,files in [('house',['score','behavior_effort_selectivity']),('worlds',['alf','craft','source','matched'])]:
        for name in files:pkg[name]=shape(json.loads((root/group/'schema_samples'/(name+'.json')).read_bytes()))
    path.write_bytes(gzip.compress(json.dumps(pkg,sort_keys=True,separators=(',',':')).encode(),mtime=0))
def project(x,form):
    if isinstance(x,dict) and isinstance(form,dict):
        result={k:y for k in x.keys()&form.keys() if (y:=project(x[k],form[k])) is not None}
        return result or None
    if isinstance(x,(list,tuple)) and isinstance(form,list) and len(x)==len(form)<=2:
        return [None if isinstance(v,(int,float)) and not math.isfinite(v) else v for v in x] if all(v is None or type(v) in (int,float,bool) for v in x) else None
    if type(x) in (int,float,bool) and type(form) in (int,float,bool):return x if math.isfinite(x) else None
    return None
