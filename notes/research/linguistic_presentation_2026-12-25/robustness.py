"""Paired comparisons and transfer on the archived housing families."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.stats import t

N = 96
DRAWS = 2000
SEED = 202612251
ARMS = ("goal", "card", "label")
GROUPS = ("verb", "card", "label_noun", "room")
LEVELS = {"-2": 2, "-1": 5, "0": 10, "1": 15, "2": 18, "v": 10}


def law(history, level):
    """Joint incremental payoff divided by denominator, conditional on history."""
    occupied, empty = {"H0": (1, 1), "Hn": (3, 10),
                       "Hs": (1, 0), "Hf": (0, 1)}[history]
    a = LEVELS[level]
    gain = occupied * np.array([a, 20-a]) - empty * np.array([20-a, a])
    return gain, 40*(occupied+empty)


def read(path):
    models, meta = {}, {}
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as source:
        for r in csv.DictReader(source):
            if r["level"] not in LEVELS:
                continue
            i = int(r["item"].split("-")[-1])
            info = {key:r[key] for key in (*GROUPS, "target", "other")}
            assert meta.setdefault(i, info) == info
            k = r["arm"], r["level"], r["hist"]
            a = models.setdefault(r["model"], {}).setdefault(k, np.full((N, 2), np.nan))
            assert np.isnan(a[i]).all()
            a[i] = [float(r[col]) for col in ("SA", "SB")]
    assert len(meta) == N and len(models) == 7
    for data in models.values():
        assert all(np.isfinite(scores).all() for scores in data.values())
    return models, [meta[i] for i in range(N)]


def splits(meta, key):
    vocab = [{r["target"], r["other"]} for r in meta]
    groups = np.array([r[key] for r in meta])
    for group in np.unique(groups):
        test = np.flatnonzero(groups == group)
        excluded = set.union(*(vocab[i] for i in test))
        train = np.array([i for i in range(N) if not vocab[i] & excluded and groups[i] != group])
        assert train.size and not set(train) & set(test)
        yield train, test


def fit(scores, gains, weights, sign):
    """Fit one strict oriented cutoff per bootstrap draw. Always allow both constants."""
    oriented = sign*scores.ravel()
    order = np.argsort(oriented, kind="stable")
    knots, starts = np.unique(oriented[order], return_index=True)
    mass = weights[:, order//scores.shape[1]]
    gain = np.add.reduceat(mass*gains[order % len(gains)], starts, axis=1)
    present = np.add.reduceat(mass, starts, axis=1) > 0
    total = gain.sum(axis=1)
    value = total[:, None]-np.cumsum(gain, axis=1)
    value[~present] = -10**8
    best = np.maximum.reduce([value.max(axis=1), total, np.zeros(len(total), dtype=int)])
    # Same tie convention as the existing orientation study for uninspected cells.
    ix = np.argsort(abs(knots), kind="stable")
    cut = knots[ix[np.argmax(value[:, ix] == best[:, None], axis=1)]]
    cut = np.where((total == best) & (total > 0) & ~(value == best[:, None]).any(axis=1), -np.inf, cut)
    return np.where(best == 0, np.inf, cut), best


def evaluate(scores, cut, sign, gain, den, weights):
    decisions = sign*scores > cut[:, None, None]
    return ((decisions @ gain)*weights).sum(axis=1)/den


def fit_test(data, source, targets, folds, weights):
    arm, levels, hist = source
    scores = np.column_stack([data[arm, l, hist] for l in levels])
    gains = np.concatenate([law(hist, l)[0] for l in levels])
    values = {k:np.zeros((3, len(weights))) for k in targets}
    for train, test in folds:
        up, uv = fit(scores[train], gains, weights[:,train], 1)
        down, dv = fit(scores[train], gains, weights[:,train], -1)
        for k in targets:
            gain, den = law(k[2], k[1])
            s, w = data[k][test], weights[:,test]
            plus = evaluate(s, up, 1, gain, den, w)
            minus = evaluate(s, down, -1, gain, den, w)
            values[k] += np.stack([plus, minus, np.where(uv >= dv, plus, minus)])
    return {k:0.5 + v/N for k,v in values.items()}


def summarize(x):
    out = {"value":x[0]}
    if len(x)>1:
        out["lo"], out["hi"] = np.quantile(x[1:], [.025,.975])
    return out


def save(path, rows):
    with path.open("w") as dest:
        w = csv.DictWriter(dest, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def sensitivities(model, contrast, d, meta, rows):
    for key in GROUPS:
        groups = np.array([r[key] for r in meta])
        labels = np.unique(groups)
        G = len(labels)
        mean = np.mean(d)
        sums = [np.sum(d[groups == g]-mean) for g in labels]
        radius = t.ppf(.975, G-1) * np.sqrt(G/(G-1)*np.sum(np.square(sums)))/N
        loo = [d[groups != g].mean() for g in labels]
        rows.append(dict(model=model,contrast=contrast,group=key,n=G,mean=mean,
                         lo=mean-radius,hi=mean+radius,delete_min=min(loo),delete_max=max(loo)))
    nouns = sorted({r[k] for r in meta for k in ("target","other")})
    leave = [np.mean([v for v,r in zip(d,meta) if noun not in (r["target"],r["other"])]) for noun in nouns]
    # Dyadic sandwich includes covariance of any two families sharing either noun.
    centered = d-d.mean()
    sums = [sum(v for r,v in zip(meta,centered) if n in (r["target"],r["other"])) for n in nouns]
    variance = (np.dot(sums,sums)-np.dot(centered,centered))/N**2
    radius = 1.96*np.sqrt(max(0,variance))
    rows.append(dict(model=model,contrast=contrast,group="either noun",n=len(nouns),mean=d.mean(),
                     lo=d.mean()-radius,hi=d.mean()+radius,delete_min=min(leave),delete_max=max(leave)))


def main(path, out):
    out.mkdir(parents=True,exist_ok=True)
    models, meta = read(path)
    weights = np.vstack([np.ones(N,int),np.random.default_rng(SEED).multinomial(N,np.full(N,1/N),size=DRAWS)]).astype(np.int32)
    folds = {k:list(splits(meta,k)) for k in GROUPS}
    transfer, absolute, penalties, interactions, clusters, wording = [],[],[],[],[],[]
    for model, data in models.items():
        point, boot, inds = {}, {}, {}
        for arm in ARMS:
            for level in ("-2","2"):
                k = (arm,level,"H0")
                gain,den = law("H0",level)
                fixed = .5 + (data[k]>0)@gain/den
                d = {"zero":weights@fixed/N}
                inds[arm,level] = fixed
                for orient,name in ((1,"up"),(-1,"down")):
                    _, gain_opt = fit(data[k],gain,weights[:1],orient)
                    d["ceiling_"+name] = .5 + gain_opt/(N*den)
                values = fit_test(data,(arm,[level],"H0"),[k],folds["verb"],weights)[k]
                wording_key = {"goal":"verb", "label":"label_noun", "card":"card"}[arm]
                actual = values if wording_key=="verb" else fit_test(data,(arm,[level],"H0"),[k],folds[wording_key],weights)[k]
                for tag,v in zip(("fit_up","fit_down","fit_either"),actual):
                    wording.append(dict(model=model,arm=arm,level=level,group=wording_key,rule=tag,**summarize(v)))
                for tag,v in zip(("fit_up","fit_down","fit_either"),values):
                    d[tag] = v
                for tag,vec in d.items():
                    boot[arm,level,tag] = vec
                    absolute.append(dict(model=model,arm=arm,level=level,rule=tag,**summarize(vec)))
            tags = list(d)
            for tag in tags:
                vec = boot[arm,"2",tag]-boot[arm,"-2",tag]
                point[arm,tag] = vec
                penalties.append(dict(model=model,arm=arm,rule=tag,**summarize(vec)))
        for ctrl in ("card","label"):
            for tag in tags:
                vec = point["goal",tag]-point[ctrl,tag]
                interactions.append(dict(model=model,control=ctrl,rule=tag,**summarize(vec)))
            d = inds["goal","2"]-inds["goal","-2"]-inds[ctrl,"2"]+inds[ctrl,"-2"]
            sensitivities(model,"goal_minus_"+ctrl,d,meta,clusters)
            for sign in ("-2","2"):
                sensitivities(model,"goal_minus_"+ctrl+"_level_"+sign,inds["goal",sign]-inds[ctrl,sign],meta,clusters)
        # All native and transfer panels: one training source, untouched test families
        # and both nouns removed. Strong H0 fits additionally cross every presentation,
        # law and history. Shared-law training weights the three common regimes equally.
        for arm in ARMS:
            for hist in ("H0","Hn","Hf","Hs"):
                levels = [k[1] for k in data if k[0]==arm and k[2]==hist]
                for train_levels in [[l] for l in levels]+[["-2","0","2"]]:
                    targets = list(data) if hist=="H0" and train_levels in (["-2"],["2"]) else [
                        (arm,l,hist) for l in train_levels]
                    src = (arm,train_levels,hist)
                    splitkeys = GROUPS if hist=="H0" and train_levels in (["-2"],["2"]) else ("verb",)
                    for group in splitkeys:
                        test = targets if group=="verb" else [(arm,l,hist) for l in train_levels]
                        vals = fit_test(data,src,test,folds[group],weights[:1])
                        for (a,l,h), v in vals.items():
                            transfer.append(dict(model=model,train_arm=arm,train_levels="/".join(train_levels),train_history=hist,
                                holdout=group,test_arm=a,test_level=l,test_history=h,up=v[0,0],down=v[1,0],either=v[2,0]))
        save(out/"transfer.csv",transfer)
    for name, rows in (("absolute",absolute),("wording",wording),("penalties",penalties),("interactions",interactions),("groups",clusters)):
        save(out/(name+".csv"),rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.pairs,args.out)
