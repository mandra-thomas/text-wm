"""Exploratory CED forecast replay on the original game-disjoint partitions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

PIN = '217ac6eb306670eb0e5d4e8e489c64217c906ca2'
RESULTS = 'notes/research/ced_craft_2026-12-24/results/'
COMPARISONS = (('aware','neutral'),('swapped','neutral'),('neutral','blind'),
               ('aware','blind'),('swapped','blind'))
N_RANK = 5
INDEX = np.arange(N_RANK)


def require(test, message):
    if not test:
        raise ValueError(message)


def game_weights(games):
    _, index, n = np.unique(games, return_inverse=True, return_counts=True)
    return 1/n[index]


def select(score, threshold):
    # First accepted action, with index zero for an empty acceptance set.
    return np.argmax(score>threshold,axis=-1)


def rank_probs(chosen, weights):
    return np.average(chosen[...,None]==INDEX,axis=1,weights=weights)


def ridge(x, y, w, new):
    w = w/w.sum()
    z, new_z = scale(x,w,new)
    intercept = w@y
    beta = np.linalg.solve(z.T@(w[:,None]*z)+np.eye(z.shape[1]), z.T@(w*(y-intercept)))
    return intercept+new_z@beta


def scale(x, w, new):
    center = w@x
    sd = np.sqrt(w@((x-center)**2))
    sd = np.where(sd>1e-12, sd, 1)
    return (x-center)/sd,(new-center)/sd


def categorical(x,y,w,new,n):
    if not len(w) or w.sum()==0:
        return np.full((len(new),n), 1/n)
    w = w/w.sum()
    z,new_z = scale(x,w,new)
    z = np.column_stack((np.ones(len(z)),z))
    new_z = np.column_stack((np.ones(len(new_z)),new_z))
    labels = np.eye(n)[y]
    # Small symmetric intercept prior keeps sparse conditional heads finite.
    pseudo = .01

    def objective(flat):
        beta = flat.reshape(z.shape[1],n)
        linear = z@beta
        norm = logsumexp(linear,axis=1)
        prior = logsumexp(beta[0])
        penalty = .5*np.sum(beta[1:]**2)
        value = w@(norm-np.einsum('ij,ij->i',linear,labels))+penalty
        value += pseudo*(prior-beta[0].mean())
        gradient = z.T@(w[:,None]*(np.exp(linear-norm[:,None])-labels))
        gradient[1:] += beta[1:]
        gradient[0] += pseudo*(np.exp(beta[0]-prior)-1/n)
        return value,gradient.ravel()
    fit = minimize(objective,np.zeros(z.shape[1]*n),jac=True,method='L-BFGS-B',
                   options={'ftol':1e-10,'gtol':1e-7,'maxiter':100})
    require(fit.success, f'categorical optimization: {fit.message}')
    raw = new_z@fit.x.reshape(z.shape[1],n)
    return np.exp(raw-logsumexp(raw,axis=1)[:,None])


def arrays(rows):
    action = np.asarray([r['actions'] for r in rows])
    game = np.asarray([r['game'] for r in rows])
    verbs = np.char.startswith(action,'craft ')
    game_depth = np.asarray([sum(line.startswith('- craft ') for line in r['history'].splitlines())//2
                             for r in rows])
    history = [r['history'] for r in rows]
    step = np.asarray([sum(s.startswith('> ') for s in h.splitlines()) for h in history])
    mention = {}
    for line in ('aware','swapped','neutral','blind'):
        item = ['craft '+r['tasks'][line].split('craft a ')[-1].rstrip('.') for r in rows]
        mention[line] = action==np.asarray(item)[:,None]
    return dict(game=game,verb=verbs,depth=game_depth,step=step,mention=mention)


def features(view,target,score,cut):
    margins = score-cut
    selected = select(score,cut)
    i = np.arange(len(score))
    geom = np.column_stack((margins,np.sort(np.abs(margins),axis=1)[:,:2],
                            (margins>0).sum(1),selected,np.take_along_axis(margins,selected[:,None],axis=1)))
    structure = np.column_stack((view['depth'],view['step'],view['verb'],view['mention'][target]))
    candidates = np.stack((margins,view['verb'],view['mention'][target],
                           np.broadcast_to(view['step'][:,None],score.shape),
                           np.broadcast_to(view['depth'][:,None],score.shape),
                           np.broadcast_to(INDEX,score.shape)),axis=-1)
    return geom, structure, candidates, selected


def score_arrays(rows,model,line):
    return np.asarray([r['scores'][model][line] for r in rows],float)


def independent_probabilities(accepted):
    before = np.concatenate((np.ones((len(accepted),1)),np.cumprod(1-accepted,axis=1)),axis=1)
    probs = accepted*before[:,:-1]
    probs[:,0] += before[:,-1]
    return probs


def build(learner, reference, model, target, ref, cuts, common=False, counts=None):
    x,x0 = arrays(learner),arrays(reference)
    fit_ref, fit_target = [score_arrays(learner,model,line) for line in (ref,target)]
    base = score_arrays(reference,model,ref)
    cut0, cut1 = cuts[ref], cuts[ref if common else target]
    a,b,c,j_fit = features(x,target,fit_ref,cut0)
    u,v,z,j_ref = features(x0,target,base,cut0)
    w = game_weights(x['game'])
    if counts is not None:
        unique, game_index = np.unique(x['game'],return_inverse=True)
        w = w*counts[game_index]
    costs = np.asarray([r['outcome']['regret'] for r in learner])
    observed_rank = select(fit_target,cut1)
    y = costs[np.arange(len(costs)),observed_rank]-costs[np.arange(len(costs)),j_fit]
    switch = j_fit!=observed_rank
    changed = y!=0
    combined = np.column_stack((a,b))
    future = np.column_stack((u,v))
    event = []
    for subset,label in ((np.ones(len(y),bool),switch),(switch,changed),(changed,y>0)):
        event.append(categorical(combined[subset],label[subset].astype(int),w[subset],future,2)[:,1])
    ps, pc, ph = event
    event_dist = np.column_stack((1-ps,ps*(1-pc),ps*pc*ph,ps*pc*(1-ph)))
    candidate_cost = categorical(c.reshape(-1,c.shape[-1]),costs.ravel(),
                                 np.repeat(w,N_RANK),z.reshape(-1,z.shape[-1]),2)[:,1]
    candidate_cost = candidate_cost.reshape(-1,N_RANK)
    rank = {'margin_rank':categorical(a,observed_rank,w,u,N_RANK),
            'structure_rank':categorical(b,observed_rank,w,v,N_RANK),
            'combined_rank':categorical(combined,observed_rank,w,future,N_RANK)}
    shift = fit_target-fit_ref
    constant = np.average(shift.mean(1),weights=w)
    rank['constant_shift'] = np.eye(N_RANK)[select(base+constant,cut1)]
    rank['no_score_shift'] = np.eye(N_RANK)[select(base,cut1)]
    accepted = base[:,None,:]+shift[None,:,:]>cut1
    rank['intact_donor'] = rank_probs(np.argmax(accepted,axis=-1),w)
    rank['independent_donor'] = independent_probabilities(np.average(accepted,axis=1,weights=w))
    n = len(reference)
    direct = {
        'zero':np.zeros(n),
        'mean':np.full(n,np.average(y,weights=w)),
        'margin_only':ridge(a,y,w,u),
        'structure_only':ridge(b,y,w,v),
        'direct_ridge':ridge(combined,y,w,future),
        'event_decomposition':event_dist[:,2]-event_dist[:,3],
    }
    for method, p in rank.items():
        direct[method+'_visible_cost'] = (p*candidate_cost).sum(1)-candidate_cost[np.arange(n),j_ref]
    support = {}
    for label, subset in (('switch',switch),('same_action',~switch),('changed',changed),
                          ('tie_switch',switch & ~changed),('harmful',y>0),('beneficial',y<0)):
        support[label] = dict(rows=int(subset.sum()),games=len(set(x['game'][subset])))
    return dict(j_ref=j_ref,rank=rank,direct=direct,event=event_dist,support=support,
                mean_score_shift=float(constant),threshold_difference=float(cut1-cut0))


def event_distribution(rank,cost,j_ref):
    same = INDEX==j_ref[:,None]
    delta = cost-cost[np.arange(len(cost)),j_ref,None]
    return np.column_stack((rank[same],(rank*(~same & (delta==0))).sum(1),
                            (rank*(delta>0)).sum(1),(rank*(delta<0)).sum(1)))


def stats(p,y,w):
    valid = np.unique(y)
    edges = [(0,.1),(.1,.3),(.3,.5),(.5,.7),(.7,.9),(.9,1.00000001)]
    calibration = []
    for lo,hi in edges:
        selected = (p>=lo)&(p<hi)
        if selected.any():
            calibration.append([lo,min(hi,1),int(selected.sum()),float(w[selected].sum()/w.sum()),
                                float(np.average(p[selected],weights=w[selected])),
                                float(np.average(y[selected],weights=w[selected]))])
    auc = None
    if len(valid)>1:
        pos = y.astype(bool)
        credit = (p[pos,None]>p[None,~pos]).astype(float)+.5*(p[pos,None]==p[None,~pos])
        auc = float((w[pos]@credit@w[~pos])/(w[pos].sum()*w[~pos].sum()))
    pc = np.clip(p,1e-12,1-1e-12)
    return dict(n=len(y), auc=auc, brier=float(np.average((p-y)**2,weights=w)),
                log_loss=float(np.average(-y*np.log(pc)-(1-y)*np.log1p(-pc),weights=w)),
                reliability=calibration)


def score_forecast(predict, actual_rank, cost, games, locked=None):
    jj = predict['j_ref']
    w = game_weights(games)
    _,group = np.unique(games,return_inverse=True)
    y = cost[np.arange(len(jj)),actual_rank]-cost[np.arange(len(jj)),jj]
    switch = jj!=actual_rank
    dist = dict(decomposition=predict['event'])
    direct = dict(predict['direct'])
    rank_metrics, rank_losses = {}, {}
    for name,p in predict['rank'].items():
        require(np.allclose(p.sum(1),1) and (p>=-1e-12).all(),'invalid rank distribution')
        dist[name+'_oracle_cost'] = event_distribution(p,cost,jj)
        direct[name+'_oracle_cost'] = dist[name+'_oracle_cost'][:,2]-dist[name+'_oracle_cost'][:,3]
        brier = np.sum((p-np.eye(N_RANK)[actual_rank])**2,axis=1)
        logloss = -np.log(np.clip(p[np.arange(len(p)),actual_rank],1e-12,1))
        rank_losses[name] = dict(action=brier,switch=(1-p[np.arange(len(p)),jj]-switch)**2)
        rank_metrics[name] = dict(brier=float(np.average(brier,weights=w)),
                                  log_loss=float(np.average(logloss,weights=w)),
                                  accuracy=float(np.average(p.argmax(1)==actual_rank,weights=w)),
                                  switch=stats(1-p[np.arange(len(p)),jj],switch.astype(float),w))
    if locked:
        direct.update(locked)
    groups = np.unique(games)
    bootstrap = np.random.default_rng(2026122503).integers(len(groups),size=(4000,len(groups)))
    def paired(delta):
        bygame = np.bincount(group,weights=w*delta,minlength=len(groups))
        ci = np.quantile(bygame[bootstrap].mean(1),[.025,.975])
        return [float(bygame.mean()),*ci.tolist()]
    for name, losses in rank_losses.items():
        rank_metrics[name]['paired_brier'] = {
            other:{key:paired(value-rank_losses[other][key]) for key,value in losses.items()}
            for other in ('structure_rank','margin_rank','intact_donor','independent_donor')}
    signed = {}
    for method,p in direct.items():
        mse = (p-y)**2
        signed[method] = dict(
            mse=float(np.average(mse,weights=w)), predicted=float(np.average(p,weights=w)),
            absolute_bias=float(abs(np.average(p-y,weights=w))),
            mae=float(np.average(abs(p-y),weights=w)),
            paired_mse={})
        for ref in ('zero','mean','direct_ridge','ced_structure','ced_donor_geometry',
                    'intact_donor_oracle_cost','independent_donor_oracle_cost'):
            if ref in direct:
                signed[method]['paired_mse'][ref] = paired(mse-(direct[ref]-y)**2)
    events = {}
    event_label = np.eye(4)[np.where(y>0,2,np.where(y<0,3,switch.astype(int)))]
    base_event = ((dist['decomposition']-event_label)**2).sum(1)
    for name,d in dist.items():
        ps=d[:,1:].sum(1)
        pc=np.divide(d[:,2:].sum(1),ps,out=np.full(len(d),.5),where=ps>0)
        ph=np.divide(d[:,2],d[:,2:].sum(1),out=np.full(len(d),.5),where=d[:,2:].sum(1)>0)
        # A conditional factor with zero predicted conditioning mass is undefined.
        mids = switch & (ps>0)
        signs = (y!=0) & (d[:,2:].sum(1)>0)
        events[name] = dict(brier_four_outcome=float(np.average(((d-event_label)**2).sum(1),weights=w)),
                            brier_minus_decomposition=paired(((d-event_label)**2).sum(1)-base_event),
                            switch=stats(ps,switch.astype(float),w),
                            harmful=stats(d[:,2],(y>0).astype(float),w),
                            beneficial=stats(d[:,3],(y<0).astype(float),w),
                            change_given_switch=stats(pc[mids],(y[mids]!=0).astype(float),w[mids]) if mids.any() else None,
                            harm_given_change=stats(ph[signs],(y[signs]>0).astype(float),w[signs]) if signs.any() else None,
                            n_switch_zero_mass=int((switch&~mids).sum()),
                            n_change_zero_mass=int(((y!=0)&~signs).sum()))
    return dict(observed=float(np.average(y,weights=w)),n_switch=int(switch.sum()),
                n_worse=int((y>0).sum()),n_better=int((y<0).sum()),signed=signed,rank=rank_metrics,events=events)


def git_json(repo,name):
    return json.loads(subprocess.check_output(['git','-C',str(repo),'show',PIN+':'+RESULTS+name]))


def read_panel(root,role,hashes):
    raw = (root/role/'panel.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==hashes[role],f'unexpected {role} digest')
    panel = json.loads(raw)
    require(panel['role']==role and not panel['synthetic'],f'wrong {role} panel')
    return panel


def run(repo, panels, refits):
    pins = git_json(repo,'input_pins.json')['pins']
    fit = read_panel(panels,'fit',pins)
    roster = fit['roster']
    learner = [r for r in fit['rows'] if r['game'] in roster['learner']]
    require(len(learner)==272 and len(set(roster['learner']))==42,'learner roster')
    require({c for r in learner for c in r['outcome']['regret']}=={0,1},'binary cost requirement')
    ref_panels, locked, predicted = {}, {}, {}
    for ref in ('blind','neutral'):
        rows = read_panel(panels,ref,pins)['rows']
        require(len(rows)==552 and len({r['game'] for r in rows})==81 and
                not {r['game'] for r in rows}&set(roster['learner']+roster['calibration']),
                'overlapping partitions')
        ref_panels[ref] = rows
        lock = locked[ref] = git_json(repo,'locks/'+ref+'.json')
        require(lock['view_sha256']==pins[ref] and lock['fit_sha256']==pins['fit'], 'lock pins')
        for model, prior in lock['models'].items():
            for target, reference in COMPARISONS:
                if ref==reference:
                    for common in (False,True):
                        predicted[model,target,ref,common] = build(
                            learner,rows,model,target,ref,prior['tau'],common)
    named = read_panel(panels,'current',pins)['rows']
    labels = read_panel(panels,'outcomes',pins)['rows']
    costs = np.asarray([r['outcome']['regret'] for r in labels])
    require(set(costs.ravel())=={0,1},'binary cost requirement')
    ids = [r['id'] for r in named]
    require(ids==[r['id'] for r in labels] and
            all(ids==[r['id'] for r in rows] for rows in ref_panels.values()) and
            all(ids==lock['ids'] for lock in locked.values()),'unaligned evaluation')
    games = [r['game'] for r in named]
    result = {}
    for (model,target,ref,common), p in predicted.items():
        key = target+'-'+ref
        tau = locked[ref]['models'][model]['tau']
        act = select(score_arrays(named,model,target),tau[ref if common else target])
        comparators = None
        if not common:
            anchor = locked[ref]['models'][model]['forecasts'][key]['targets']['cost']['estimates']
            comparators = {'ced_'+name:np.asarray(anchor[name]) for name in
                           ('mean','structure','donor_geometry')}
        out = score_forecast(p,act,costs,games,comparators)
        out.update(mean_score_shift=p['mean_score_shift'],threshold_difference=p['threshold_difference'],
                   learner_support=p['support'])
        if refits and target=='aware' and not common:
            out['paired_refit'] = refit_intervals(learner,ref_panels[ref],model,target,ref,tau,
                                                  act,costs,games,refits)
        result.setdefault(model,{}).setdefault(key,{})['common' if common else 'native'] = out
    return dict(commit=PIN,pins=pins,learner_games=42,test_games=81,refit_draws=refits,models=result)


def refit_intervals(learner,reference,model,target,ref,tau,actual,cost,games,n):
    gf = sorted({r['game'] for r in learner})
    gt,group = np.unique(games,return_inverse=True)
    # Resample learner and evaluation games independently. Cutoff estimation
    # remains the original held calibration procedure.
    rng = np.random.default_rng(2026122512)
    test = rng.integers(len(gt),size=(n,len(gt)))
    train = rng.integers(len(gf),size=(n,len(gf)))
    w = game_weights(games)
    losses = {}
    for f,t in zip(train,test,strict=True):
        out = build(learner,reference,model,target,ref,tau,False,np.bincount(f,minlength=len(gf)))
        jj = out['j_ref']
        y = cost[np.arange(len(jj)),actual]-cost[np.arange(len(jj)),jj]
        pred = dict(out['direct'])
        for method in ('combined_rank','intact_donor','independent_donor'):
            pred[method+'_oracle_cost'] = (out['rank'][method]*cost).sum(1)-cost[np.arange(len(jj)),jj]
        for m in ('event_decomposition','combined_rank_oracle_cost','combined_rank_visible_cost',
                  'intact_donor_oracle_cost','independent_donor_oracle_cost','direct_ridge'):
            for baseline in ('mean','direct_ridge'):
                delta = (pred[m]-y)**2 - (pred[baseline]-y)**2
                by_game = np.bincount(group,weights=w*delta,minlength=len(gt))
                losses.setdefault(m+'_minus_'+baseline,[]).append(float(by_game[t].mean()))
    return {key:np.quantile(value,[.025,.975]).tolist() for key,value in losses.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('repo',type=Path)
    ap.add_argument('panels',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--refits',type=int,default=200)
    arg = ap.parse_args()
    data = run(arg.repo,arg.panels,arg.refits)
    arg.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
