"""Compare later controls with the original grid at shared first menus."""
from cross import *
def run_parity():
    data=json.loads((out/'openings.json').read_text())
    opening={(r['model'],r['game'],r['arm']):r for r in data}
    results=[];digs={}
    for p in [src/'core.py',src/'audit.py',*sorted((src/'d3').rglob('*.py'))]:
        digs[str(p)]=c.sha(p)
    for m in c.MODELS[:-1]:
        folder=runs/'dscl_depdag_sham'
        records=[line.split('  ') for line in (folder/'SHA256SUMS.txt').read_text().splitlines()]
        assert len(records)==len(set(p for h,p in records))
        assert {p for h,p in records if p.startswith('./'+m+'/')}=={'./'+m+'/'+p.name for p in (folder/m).iterdir()}
        cc=controls(m)
        for k in 'AB':
            v=[]
            for s in c.SPEC:
                o=opening[m,s.game_id,k]
                assert c.menu(c.start(s))==o['actions']
                a=np.array(o['scores']);t=o['cut']
                u=[r['trace'][0] for r in cc[s.game_id].values()]
                assert all(j['cands']==o['actions'] and j['feas']==o['feas'] for j in u)
                z=[j['scores']['L'+k.lower()] for j in u]
                assert z[0]==z[1]==z[2]
                b=np.array(z[0]);x=(a>t);y=(b>t)
                v.append([len(a),sum(a!=b),sum(x!=y),int(x.argmax()!=y.argmax()),int(x.any()!=y.any()),float(max(abs(a-b)))])
            vs=np.array(v)
            results.append(dict(model=m,prompt=k,**dict(zip(['candidates','different','pass_changed','choice_changed','default_changed'],vs[:,:5].sum(0).astype(int))),max_abs=vs[:,5].max()))
    save('parity',results)
    (out/'helpers.json').write_text(json.dumps(digs,indent=2))
if __name__=='__main__':run_parity()
