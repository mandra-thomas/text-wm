"""Paired training forecast audit. Array axes start with seed, then fixed probe ID."""
import numpy as np
from scipy.stats import t

from pb_inputs import ARMS, FIELDS, WORLDS, SEEDS, close, finite, require, tld_seeds

COMPONENTS = ARMS + ("increment20", "increment50", "interaction")
ROLES = ("named_neutral", "other_neutral", "named_other")
CONTROLS = ("step", "zero", "length")
FORECASTS = ("episode", *CONTROLS, "length_band")
GAINS = (*CONTROLS, "length_band", "finer_over_length")
PARTITIONS = ("length", "band")
PANELS = (*WORLDS, "equal_world")
TYPICAL = "average_seed_summaries"
PATTERN = "seed_mean_pattern"


def dimensions(items):
    return {k: np.array([i[k] for i in items]) for k in PARTITIONS}


def references(items):
    p = np.array([i["probabilities"] for i in items])
    return np.log(p) - np.log1p(-p)


def role_shifts(a):
    return np.stack((a[..., 0]-a[..., 2], a[..., 1]-a[..., 2], a[..., 0]-a[..., 1]), -1)


def read_shifts(raw, refs):
    """Raw scores (..., item, arm, role). Release derived neutral contrasts only."""
    r = role_shifts(raw)
    x = r - role_shifts(refs)[:, None, :]
    close(x[..., 0]-x[..., 1], x[..., 2], "named-other decomposition")
    # Compute each raw change directly from arm differences in the original role scores.
    a = raw[..., 0, :] - raw[..., 1, :]
    b = raw[..., 2, :] - raw[..., 3, :]
    check = expand(x.swapaxes(-2, -1)).swapaxes(-2, -1)
    close(check[..., 4:, :], role_shifts(np.stack((a, b, a-b), -2)),
          "raw arm differences vs excess increments and interaction")
    return r[..., :2]


def excess(shifts, refs):
    x = shifts - role_shifts(refs)[:, None, :2]
    return np.concatenate((x, (x[..., 0]-x[..., 1])[..., None]), -1)


def reproduce(x, length, w, pub):
    """Historical comparisons only. No cross-rate interaction evaluated here."""
    old = tld_seeds(pub["tld"], w)
    checks = {}

    def check(key, actual, expected):
        close(actual, finite(expected), key, 1e-8)
        checks[key] = dict(actual=actual, published=expected)

    for k, s in enumerate(SEEDS):
        for a, name in enumerate(("E_M", "E_S")):
            check(f"{w}|{s}|{name}", x[k, :, a, 2].mean(), old[s][name])
    for a in (2, 3):
        key = f"{w}|{ARMS[a]}"
        for label, idx in (("overall", length >= 0), ("len1to5", length > 0)):
            check(f"{key}|{label}", x[:, idx, a, 2].mean(),
                  pub["e3a"]["mean_excess_nats"][key][label])
    return checks


def expand(a):
    """Arm axis last. Append increments at 20% and 50%, then their difference."""
    u, v = a[..., 0]-a[..., 1], a[..., 2]-a[..., 3]
    return np.concatenate((a, np.stack((u, v, u-v), -1)), -1)


def cell_means(f, group):
    labels, inverse = np.unique(group, return_inverse=True)
    return np.array([f[group == g].mean() for g in labels])[inverse]


def prediction(items, dims):
    components = {name: expand(np.array([[i["predictions"][f] for f in fields]
                                          for i in items])) for name, fields in FIELDS.items()}
    f = components["episode"][:, -1]
    length, band = dims["length"], dims["band"]
    pred = dict(episode=f, step=components["step"][:, -1], zero=np.zeros_like(f),
                length=cell_means(f, length), length_band=cell_means(f, 3*length+band))
    return components, pred


def quantities(shifts, x, components):
    raw = np.concatenate((shifts, (shifts[..., 0]-shifts[..., 1])[..., None]), -1)
    q = {}
    for typ, values in (("raw", raw), ("excess", x)):
        z = expand(values.swapaxes(-1, -2))
        close(z[..., 0, :]-z[..., 1, :], z[..., 2, :], f"{typ} neutral components")
        for j, role in enumerate(ROLES):
            for k, c in enumerate(COMPONENTS):
                q[f"{typ}.{role}.{c}"] = z[..., j, k]
    observed = expand(x[..., 2])
    for name, theory in components.items():
        error = observed-theory
        close(error, expand(x[..., 2]-theory[..., :4]), f"{name} residuals")
        for k, c in enumerate(COMPONENTS):
            q[f"error.{name}.{c}"] = error[..., k]
    return q


def movement(a):
    """One row per seed and a separate row for the pattern of item means."""
    ab = np.abs(a)
    q = np.quantile(a, [.05, .25, .50, .75, .95], axis=1, method="linear")
    out = dict(signed=a.mean(1), absolute=ab.mean(1), rms=np.sqrt((a*a).mean(1)),
               positive=np.maximum(a, 0).mean(1), negative=np.maximum(-a, 0).mean(1),
               q05=q[0], q25=q[1], median=q[2], q75=q[3], q95=q[4],
               ge025=(ab >= .25).mean(1), ge050=(ab >= .5).mean(1), ge100=(ab >= 1).mean(1))
    out["cancellation"] = out["absolute"] - np.abs(out["signed"])
    close(out["positive"]+out["negative"], out["absolute"], "absolute contributions")
    close(out["positive"]-out["negative"], out["signed"], "signed contributions")
    return out


def normalize(d):
    b, m = d["signed"], d["absolute"]
    if m <= .01:
        return dict(d, direction=None, normalized_cancellation=None, reason="absolute_mean_at_or_below_0.01")
    direction = b/m
    require(-1 <= direction <= 1, "direction outside range")
    return dict(d, direction=direction, normalized_cancellation=1-abs(direction))


def summarize(q, mask):
    a = np.stack(list(q.values()), -1)[:, mask, :]
    m = movement(with_mean(a))
    records, summaries = {}, {}
    for k, name in enumerate(q):
        def row(j):
            return normalize({key: v[j, k] for key, v in m.items()})
        avg = {key: v[:-1, k].mean() for key, v in m.items()}
        avg["mean_within_seed_cancellation"] = avg["cancellation"]
        avg["between_seed_cancellation"] = np.abs(m["signed"][:-1, k]).mean()-abs(avg["signed"])
        avg["cancellation"] = avg["absolute"]-abs(avg["signed"])
        close(avg["cancellation"], avg["mean_within_seed_cancellation"]+avg["between_seed_cancellation"],
              "seed cancellation")
        summaries[name] = {TYPICAL: normalize(avg), PATTERN: row(-1)}
        records[name] = [row(j) for j in range(a.shape[0])]
    return summaries, records


def with_mean(a):
    return np.concatenate((a, a.mean(0, keepdims=True)), 0)


def partition(q, groups):
    """Decompose each seed before averaging. Last row is the item mean pattern."""
    a = with_mean(np.stack(list(q.values()), -1))
    overall = np.abs(a).mean(1)-np.abs(a.mean(1))
    within, between = np.zeros_like(overall), -np.abs(a.mean(1))
    for g in np.unique(groups):
        keep = groups == g
        v = a[:, keep, :]
        within += keep.mean()*(np.abs(v).mean(1)-np.abs(v.mean(1)))
        between += keep.mean()*np.abs(v.mean(1))
    close(overall, within+between, "partition cancellation")
    out = {}
    for k, name in enumerate(q):
        vals = np.stack([within[:, k], between[:, k], overall[:, k]], -1)
        out[name] = dict(average_within_seed=vals[:-1].mean(0), by_seed=vals[:-1], seed_mean_pattern=vals[-1])
    return out


def interval(values, test=False):
    x = np.array(values, dtype=float)
    n = len(x)
    require(n >= 2 and np.isfinite(x).all(), "invalid seed vector")
    m, sd = x.mean(), x.std(ddof=1)
    constant = sd <= 1e-12*max(1., np.abs(x).max())
    h = None if constant else t.ppf(.975, n-1)*sd/np.sqrt(n)
    out = dict(mean=m, sd=sd, constant=bool(constant), half_width=h,
               ci95=None if constant else [m-h, m+h])
    if test:
        hb = None if constant else t.ppf(1-.025/9, n-1)*sd/np.sqrt(n)
        p = None if constant else 2*t.sf(abs(m)*np.sqrt(n)/sd, n-1)
        out.update(bonferroni_half_width=hb, bonferroni_ci=None if constant else [m-hb, m+hb],
                   p=p, adjustment_input=1. if constant else p)
    return out


def magnitude(x):
    """Mixture minus same-information magnitude. Use paired seed intervals."""
    out = {}
    for j, role in enumerate(ROLES):
        values = with_mean(x[..., j])
        d20 = np.abs(values[..., 0])-np.abs(values[..., 1])
        d50 = np.abs(values[..., 2])-np.abs(values[..., 3])
        changes = expand(values)[..., 4:]
        out[role] = {}
        for k, d in enumerate((d20, d50, d20-d50)):
            v = dict(net=d.mean(1), gross_increase=np.maximum(d, 0).mean(1),
                     gross_decrease=np.maximum(-d, 0).mean(1),
                     mean_absolute_movement=np.abs(changes[..., k]).mean(1))
            close(v["net"], v["gross_increase"]-v["gross_decrease"], "gross change")
            out[role][COMPONENTS[4+k]] = {
                key: dict(by_seed=z[:-1], seed_mean_pattern=z[-1], **interval(z[:-1]))
                for key, z in v.items()}
    return out


def losses(y, pred):
    """Itemwise losses, including a separately evaluated pattern of seed means."""
    y = with_mean(y)
    e = {k: y-v for k, v in pred.items()}
    sq, ae = {k: v*v for k, v in e.items()}, {k: np.abs(v) for k, v in e.items()}
    f, h = pred["episode"], pred["length"]
    out = {f"mse.{k}": v for k, v in sq.items()} | {f"mae.{k}": v for k, v in ae.items()}
    for control in GAINS:
        better, baseline = ("length_band", "length") if control == "finer_over_length" else ("episode", control)
        a, b = pred[better], pred[baseline]
        g = sq[baseline]-sq[better]
        close(g, (a-b)*(2*y-a-b), "factored gain", rtol=1e-10)
        close(g[-1], g[:-1].mean(0), "seed mean gain", rtol=1e-10)
        out["gain."+control] = g
        out["absolute_gain."+control] = ae[baseline]-ae[better]
    out["twice_alignment"] = 2*(y-h)*(f-h)
    out["amplitude_penalty"] = np.broadcast_to((f-h)**2, y.shape)
    close(out["gain.length"], out["twice_alignment"]-out["amplitude_penalty"],
          "within length gain", rtol=1e-10)
    close(out["gain.length"], out["gain.length_band"]+out["gain.finer_over_length"],
          "finer forecast telescoping", rtol=1e-10)
    return out


def aggregate(loss, masks):
    """Renormalize subsets within worlds before weighting worlds equally."""
    require(len(loss) == len(masks) and all(m.any() for m in masks), "empty loss cell")
    out = {}
    for key in loss[0]:
        v = np.mean([d[key][:, mask].mean(1) for d, mask in zip(loss, masks)], 0)
        out[key] = dict(by_seed=v[:-1], average_seed_loss=v[:-1].mean(), seed_mean_pattern=v[-1])
        if key.startswith("gain."):
            close(v[:-1].mean(), v[-1], "grouped seed mean gain", rtol=1e-10)
        if key.startswith("mse."):
            out["rmse."+key[4:]] = dict(by_seed=np.sqrt(v[:-1]), root_of_average_mse=np.sqrt(v[:-1].mean()),
                                        seed_mean_pattern=np.sqrt(v[-1]))
    return out


def holm(ps):
    ps = np.array(ps)
    require(np.all((ps >= 0) & (ps <= 1)), "invalid p value")
    order = np.argsort(ps)
    adjusted = np.empty(len(ps))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1)))
    return adjusted


def sensitivity(x, omit_length):
    m = x.mean()
    drop = [(x.sum()-v)/(len(x)-1) for v in x]
    return dict(by_seed=x, positive=int((x > 0).sum()), negative=int((x < 0).sum()),
                tied=int((x == 0).sum()), leave_one_seed_out=drop, leave_one_length_out=omit_length,
                reversing_seeds=[s for s, v in zip(SEEDS, drop) if m*v < 0],
                reversing_lengths=[k for k, v in enumerate(omit_length) if m*v < 0])


def family(all_loss, dims):
    tests = {}
    for panel in PANELS:
        keys = WORLDS if panel == "equal_world" else [panel]
        loss = [all_loss[w] for w in keys]
        length = [dims[w]["length"] for w in keys]
        full = aggregate(loss, [x >= 0 for x in length])
        omit = [aggregate(loss, [x != k for x in length]) for k in range(6)]
        for c in CONTROLS:
            key = "gain."+c
            x = full[key]["by_seed"]
            require(len(x) == 12, "paired seed count")
            row = interval(x, test=True)
            row.update(sensitivity(x, [o[key]["average_seed_loss"] for o in omit]))
            key = "absolute_gain."+c
            row["absolute_error"] = dict(mean=full[key]["average_seed_loss"],
                                         **sensitivity(full[key]["by_seed"], [o[key]["average_seed_loss"] for o in omit]))
            tests[panel+"."+c] = row
    require(len(tests) == 9, "test family size")
    for row, p in zip(tests.values(), holm([x["adjustment_input"] for x in tests.values()])):
        row["holm"] = p
        row["decision"] = ("constant" if row["constant"] else "unresolved" if p >= .05
                           else "win" if row["mean"] > 0 else "loss")
    wins = {p: all(tests[p+"."+c]["decision"] == "win" for c in CONTROLS) for p in PANELS}
    return dict(tests=tests, pooled_advantage=wins["equal_world"],
                pooled_and_each_world_advantage=all(wins.values()))
