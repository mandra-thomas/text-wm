"""Retrospective CPU diagnostics. No fits use a goal-conditioned score."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def curves(y, score, weight=None):
    """Thresholds include complete tie blocks. Average precision is step-integrated."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    if not y.any() or y.all() or not np.isfinite(score).all():
        raise ValueError("Both outcome classes and finite scores are required")
    w = np.ones(len(y)) if weight is None else np.asarray(weight, float)
    order = np.argsort(-score, kind="stable")
    s, y, w = score[order], y[order], w[order]
    block = np.r_[s[1:] != s[:-1], True]
    tp, fp = np.cumsum(y * w)[block], np.cumsum(~y * w)[block]
    tpr, fpr = np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]]
    precision = np.r_[1, tp / (tp + fp)]
    return {"auc": float(np.trapezoid(tpr, fpr)),
            "ap": float(np.diff(tpr) @ precision[1:]),
            "fpr": fpr.tolist(), "tpr": tpr.tolist(), "precision": precision.tolist()}


def grouped_weights(group):
    _, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    return 1 / counts[inverse]


def within(y, score, group):
    """Mean within-menu AUROC; every mixed menu receives one vote."""
    vals = []
    for g in np.unique(group):
        ix = group == g
        if y[ix].any() and not y[ix].all():
            p, n = score[ix & y], score[ix & ~y]
            vals.append(np.mean((p[:, None] > n) + 0.5 * (p[:, None] == n)))
    return {"auc": float(np.mean(vals)) if vals else None, "mixed_menus": len(vals)}


def cutoff(failure, alpha):
    """Largest number of strict exceedances allowed, with all ties rejected."""
    f = np.sort(failure)[::-1]
    return f[int(np.floor(len(f) * alpha))]


def operating(y, accepted):
    fpr, tpr = float(accepted[~y].mean()), float(accepted[y].mean())
    return {"fpr": fpr, "tpr": tpr, "balanced_accuracy": (tpr + 1 - fpr) / 2,
            "accepted_failure": int(accepted[~y].sum()), "accepted_success": int(accepted[y].sum())}


def folds(group):
    keys = np.unique(group)
    if len(keys) < 5:
        raise ValueError("Five distinct games are required for cross-fitting")
    rng = np.random.default_rng(20261225)
    assignment = dict(zip(rng.permutation(keys), np.arange(len(keys)) % 5))
    return np.array([assignment[g] for g in group])


def crossfit(y, score, group, verb):
    """Split by game, learn thresholds and fresh outcome maps on the training games."""
    fold = folds(group)
    targets = (0.05, 0.10, 0.20)
    accepted = {str(a): np.zeros(len(y), bool) for a in targets}
    thresholds = {str(a): [] for a in targets}
    probs = {k: np.zeros(len(y)) for k in ("logistic", "prevalence", "verb")}
    params = []
    for j in np.unique(fold):
        hold = fold == j
        train = ~hold
        for a in targets:
            t = cutoff(score[train & ~y], a)
            accepted[str(a)][hold] = score[hold] > t
            thresholds[str(a)].append(float(t))
        center = score[train].mean()
        scale = max(score[train].std(), 1e-8)
        x = (score[train] - center) / scale
        design = np.column_stack((x, np.ones(len(x))))
        yt = y[train].astype(float)
        def objective(beta):
            z = design @ beta
            return np.mean(np.logaddexp(0, z) - yt * z), design.T @ (expit(z) - yt) / len(yt)
        fit = minimize(objective, [0., 0.], jac=True, method="L-BFGS-B",
                       bounds=[(0, None), (None, None)])
        if not fit.success:
            raise RuntimeError(fit.message)
        slope = float(fit.x[0] / scale)
        intercept = float(fit.x[1] - slope * center)
        params.append({"slope": slope, "intercept": intercept})
        probs["logistic"][hold] = expit(slope * score[hold] + intercept)
        probs["prevalence"][hold] = (yt.sum() + 0.5) / (len(yt) + 1)
        for v in np.unique(verb[hold]):
            support = train & (verb == v)
            probs["verb"][hold & (verb == v)] = ((y[support].sum() + 0.5) / (support.sum() + 1)
                                                   if support.any() else probs["prevalence"][hold][0])
    losses = {}
    for k, p in probs.items():
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        losses[k] = {"brier": float(np.mean((p - y) ** 2)),
                     "log_loss": float(-np.mean(np.where(y, np.log(pc), np.log1p(-pc))))}
    p = probs["logistic"]
    bins = np.minimum((10 * p).astype(int), 9)
    reliability = [{"n": int(ix.sum()), "mean": float(p[ix].mean()), "observed": float(y[ix].mean())}
                   for j in range(10) if (ix := bins == j).any()]
    return {"operating": {k: operating(y, v) for k, v in accepted.items()},
            "thresholds": thresholds, "losses": losses, "reliability": reliability,
            "parameters": params}, accepted


def bootstrap(y, group, outcomes, draws, seed=1127):
    """Candidate-weighted metrics under whole-game resampling, with fixed OOF predictions."""
    keys, inv = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(keys), np.repeat(1 / len(keys), len(keys)), size=draws)
    result = {}
    for k, (population, values) in outcomes.items():
        top = np.bincount(inv[population], weights=values[population], minlength=len(keys))
        bot = np.bincount(inv[population], minlength=len(keys))
        num, den = counts @ top, counts @ bot
        valid = den > 0
        result[k] = {"ci95": np.quantile(num[valid] / den[valid], [.025, .975]).tolist(),
                     "usable_draws": int(valid.sum())}
    return result


def auc_uncertainty(y, score, group, draws=2000):
    """Cluster bootstrap and leave-one-game-out for pooled AUROC."""
    _, inv = np.unique(group, return_inverse=True)
    order = np.argsort(-score, kind="stable")
    y, inv, score = y[order], inv[order], score[order]
    blocks = np.r_[0, np.flatnonzero(score[1:] != score[:-1]) + 1]
    ng = int(inv.max()) + 1
    rng = np.random.default_rng(1127)
    def auc_for(counts):
        rows = counts[:, inv]
        tp = np.add.reduceat(rows * y, blocks, axis=1)
        fp = np.add.reduceat(rows * ~y, blocks, axis=1)
        pairs = (tp * (fp.sum(axis=1, keepdims=True) - np.cumsum(fp, axis=1) + .5 * fp)).sum(axis=1)
        denom = tp.sum(axis=1) * fp.sum(axis=1)
        return pairs[denom > 0] / denom[denom > 0]
    samples = []
    for j in range(0, draws, 100):
        counts = rng.multinomial(ng, np.repeat(1 / ng, ng), size=min(100, draws-j))
        samples.extend(auc_for(counts))
    leave = auc_for(np.ones((ng, ng), dtype=int) - np.eye(ng, dtype=int))
    return {"ci95": np.quantile(samples, [.025, .975]).tolist(),
            "usable_draws": len(samples), "leave_one_game_out_range": [float(min(leave)), float(max(leave))]}
