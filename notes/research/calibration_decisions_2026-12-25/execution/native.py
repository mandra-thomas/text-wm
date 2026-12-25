"""Offline diagonal verification only."""
from core import *
SOURCE=HERE/'results'/MODEL
TAU=cutoffs(MODEL)
def inventory():
    tables=read(SOURCE/'cache.json');diag=read(SOURCE/'diagonals.json')
    req(len(tables)==len(diag)==len(SPEC)==180,'missing games')
    for sp,item,pairs in zip(SPEC,tables,diag):
        req(item['game']==sp.game_id and set(pairs)=={'BB','AA','NN'},'wrong cache')
        for p,r in pairs.items():
            req(r['game_id']==sp.game_id and r['trace']==rollout(sp,p,TAU,Replay(item['table']))['trace'],'stale diagonal')
    return [x['table'] for x in tables],diag
