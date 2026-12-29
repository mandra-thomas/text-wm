"""Reconstruct the score contrasts. All resampling is over entire blocks."""

import collections as c
import csv
import functools
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

out = Path("tables")
out.mkdir(exist_ok=True)
tables = c.defaultdict(list)
record = lambda name, d: tables[name].append(d)


def save():
    for name, t in tables.items():
        with (out / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(k for row in t for k in row)),
                lineterminator="\n",
            )
            w.writeheader()
            w.writerows(t)


@functools.lru_cache(None)
def weights(b):
    rng = np.random.default_rng(291231)
    return rng.multinomial(b, np.ones(b) / b, 5000) / b


def summary(key, block, measures):
    keys = list(measures)
    a = np.array(list(measures.values()), float).T
    u = np.unique(block)
    n = len(u)
    means = np.stack([a[block == b].mean(0) for b in u])
    assert np.allclose(means.mean(0), a.mean(0))
    mu = means.mean(0)
    loo = (mu * n - means) / (n - 1)
    ci = np.quantile(weights(n) @ means, [0.025, 0.975], axis=0)
    q = np.quantile(a, [0, 0.25, 0.5, 0.75, 1], axis=0)
    for j, name in enumerate(keys):
        record(
            "estimates",
            dict(
                **key,
                metric=name,
                n=len(a),
                blocks=n,
                mean=mu[j],
                lo=ci[0, j],
                hi=ci[1, j],
                omit_min=loo[:, j].min(),
                omit_max=loo[:, j].max(),
                max_abs_change=abs(loo[:, j] - mu[j]).max(),
                minimum=q[0, j],
                q25=q[1, j],
                median=q[2, j],
                q75=q[3, j],
                maximum=q[4, j],
            ),
        )
    if n == 8:
        for b, v in zip(u, loo):
            record("omissions", dict(**key, omitted=b, **dict(zip(keys, v))))


def exactmean(a, axis, canonical=True):
    if canonical:
        scaled = a * 4e6
        assert np.allclose(scaled, np.rint(scaled), atol=1e-6, rtol=0, equal_nan=True)
        return np.rint(scaled).mean(axis) / 4e6
    return a.mean(axis)


def factors(x):
    f, n, r = x.T
    m = (f + r) / 2
    o = (f - r) / 2
    return dict(F=f, N=n, R=r, M=m, O=o, margin=o - abs(m))


def patterns(a, b):
    return np.select(
        [(a > 0) & (b < 0), (a < 0) & (b > 0), (a > 0) & (b > 0), (a < 0) & (b < 0)],
        ["directed", "reverse", "positive", "negative"],
        default="tie",
    )


def rank(x):
    f, n, r = x.T
    return (f > 0) & (r < 0)


def counts(x):
    f, n, r = x.T
    return dict(
        n=len(f),
        F_correct=sum(f > 0),
        F_error=sum(f < 0),
        F_tie=sum(f == 0),
        R_correct=sum(r < 0),
        R_error=sum(r > 0),
        R_tie=sum(r == 0),
        both=sum(rank(x)),
        any_strict_error=sum((f < 0) | (r > 0)),
        tie_only=sum(((f == 0) & (r <= 0)) | ((f >= 0) & (r == 0))),
    )


def pairsum(key, ids, blocks, x, slots):
    # x is [item, presentation, rule] with the same presentation for F and R.
    n, p, _ = x.shape
    pool = exactmean(
        x, 1, not key["study"].startswith(("old_card_", "old_instruction_"))
    )
    q = factors(pool)
    z = rank(x.reshape(-1, 3)).reshape(n, p)
    win = rank(pool)
    m = (x[:, :, 0] + x[:, :, 2]) / 2
    individual = np.minimum(x[:, :, 0], -x[:, :, 2])
    cancel = abs(m).mean(1) - abs(q["M"])
    cancel[abs(cancel) < 1e-12] = 0
    assert np.allclose(q["margin"], np.minimum(pool[:, 0], -pool[:, 2]))
    assert (
        np.allclose(cancel, q["margin"] - individual.mean(1), atol=1e-12)
        and min(cancel) > -1e-12
    )
    opposite = (m.min(1) < 0) & (m.max(1) > 0)
    if p == 2:
        assert np.allclose(
            cancel, np.where(opposite, np.min(abs(m), axis=1), 0), atol=1e-12
        )
    outcomes = dict(
        **key,
        scenarios=n,
        presentations=p,
        random_correct=z.sum(),
        random_total=z.size,
        random_rate=z.mean(),
        ensemble=win.sum(),
        ensemble_rate=win.mean(),
        all_individual=z.all(1).sum(),
        any_individual=z.any(1).sum(),
        rescued_only=(~z.any(1) & win).sum(),
        lost_despite_some=(z.any(1) & ~win).sum(),
        opposing=opposite.sum(),
        mean_cancel=cancel.mean(),
        nonpositive_O=sum(q["O"] <= 0),
        positive_O_insufficient=sum((q["O"] > 0) & ~win),
        opposing_but_fail=sum(opposite & ~win),
        no_opposition_fail=sum(~opposite & ~win),
    )
    record("performance", outcomes)
    for label, t in zip(
        slots + ["random", "ensemble"],
        [x[:, j] for j in range(p)] + [x.reshape(-1, 3), pool],
    ):
        record("rankings", dict(**key, order=label, **counts(t)))
    d = dict(
        random=z.mean(1),
        ensemble=win,
        all_individual=z.all(1),
        rescue=~z.any(1) & win,
        opposition=opposite,
        cancellation=cancel,
        single_margin=individual.mean(1),
        abs_residual=abs(q["M"]),
        **{k: v for k, v in q.items() if np.isfinite(v).all()},
    )
    for j, slot in enumerate(slots):
        for name, v in factors(x[:, j]).items():
            if np.isfinite(v).all():
                d[slot + "_" + name] = v
        d[slot + "_win"] = z[:, j]
    if slots == ["A", "B"]:
        for k in "FNRMO":
            if "A_" + k in d:
                d["position_" + k] = (d["A_" + k] - d["B_" + k]) / 2
    for i, h in enumerate(ids):
        record(
            "items",
            dict(
                **key,
                house=h,
                block=blocks[i],
                **{k: float(v[i]) for k, v in d.items()},
            ),
        )
    summary(key, blocks, d)
    return d


def compare(key, blocks, a, b):
    d = {k: b[k].astype(float) - a[k].astype(float) for k in a.keys() & b.keys()}
    for k in sorted(d):
        if k.endswith("_win") or k in ["ensemble", "all_individual"]:
            x, y = a[k].astype(bool), b[k].astype(bool)
            record(
                "overlap",
                dict(
                    **key,
                    metric=k,
                    both=sum(x & y),
                    either=sum(x | y),
                    gains=sum(~x & y),
                    losses=sum(x & ~y),
                    neither=sum(~x & ~y),
                ),
            )
    if (
        len(np.unique(blocks)) == 8
        and key["arm"] == "aligned_minus_bare"
        and key["study"] in ("original", "revised")
    ):
        for metric in ["random", "ensemble"]:
            y = np.array([d[metric][blocks == b].mean() for b in np.unique(blocks)])
            t = np.array(list(itertools.product([-1, 1], repeat=8))) @ y / 8
            record(
                "sign_flip",
                dict(
                    **key,
                    metric=metric,
                    estimate=y.mean(),
                    at_least_as_extreme=sum(abs(t) >= abs(y.mean())),
                    assignments=256,
                    descriptive_p=float(np.mean(abs(t) >= abs(y.mean()))),
                ),
            )
    summary(key, blocks, {k: d[k] for k in sorted(d)})


def coefficients(key, ids, blocks, x, bare=None):
    # item, mapping, entry, listing, rule
    dim = x.shape[2]
    assert dim in (1, 2)
    terms = {"mu": 1, "B": 2, "P": 4, "I_mo": 8}
    if dim == 2:
        terms.update(K=16, I_md=32, I_od=64, I_mod=128)
    b = {}
    matrix = np.empty_like(x)
    matrix.fill(0)
    for t in terms:
        w = np.ones(x.shape[1:4])
        if t == "B" or (t.startswith("I_") and "m" in t):
            w[1] *= -1
        if t == "P" or (t.startswith("I_") and "o" in t):
            w[:, :, 1] *= -1
        if t == "K" or (t.startswith("I_") and "d" in t):
            w[:, 1] *= -1
        beta = (x * w[None, ..., None]).mean((1, 2, 3))
        b[t] = beta
        matrix += beta[:, None, None, None, :] * w[None, ..., None]
    assert np.allclose(matrix, x, atol=1e-11, equal_nan=True)
    if bare is not None:
        b["bare_P"] = (bare[:, 0] - bare[:, 1]) / 2
        b["change_P"] = b["P"] - b["bare_P"]
    b["aligned_P"] = b["P"] + b["I_mo"]
    b["swapped_P"] = b["P"] - b["I_mo"]
    d = {}
    for term, beta in b.items():
        for k, v in factors(beta).items():
            if k != "margin" and np.isfinite(v).all():
                d[term + "_" + k] = v
    summary(dict(**key, arm="coefficients"), blocks, d)
    for i, h in enumerate(ids):
        record(
            "coefficients",
            dict(**key, house=h, block=blocks[i], **{k: v[i] for k, v in d.items()}),
        )


def switches(key, ids, blocks, x):
    # item, mapping, rule
    a, b = x[:, 0], x[:, 1]
    z = patterns(a[:, ::2], b[:, ::2])
    ag = np.stack([a[:, 0] > 0, b[:, 2] < 0], 1)
    co = np.stack([b[:, 0] > 0, a[:, 2] < 0], 1)
    d = dict(
        agree=ag.mean(1),
        conflict=co.mean(1),
        penalty=ag.mean(1) - co.mean(1),
        directed=(z == "directed").mean(1),
        reverse=(z == "reverse").mean(1),
        tie=(z == "tie").mean(1),
    )
    for k, v in factors((a - b) / 2).items():
        if k != "margin" and np.isfinite(v).all():
            d["B_" + k] = v
    summary(dict(**key, arm="switches"), blocks, d)
    for sel, rule in [(slice(None), "pooled_rules"), (0, "F"), (1, "R")]:
        q = z[:, sel]
        record(
            "switches",
            dict(
                **key,
                rule=rule,
                total=q.size,
                **{
                    k: (q == k).sum()
                    for k in ["directed", "reverse", "positive", "negative", "tie"]
                },
                agree=ag[:, sel].sum(),
                conflict=co[:, sel].sum(),
                agree_ties=((np.stack([a[:, 0], b[:, 2]], 1)[:, sel]) == 0).sum(),
                conflict_ties=((np.stack([b[:, 0], a[:, 2]], 1)[:, sel]) == 0).sum(),
                penalty=ag[:, sel].mean() - co[:, sel].mean(),
                B_M=d["B_M"].mean(),
                B_O=d["B_O"].mean(),
            ),
        )
    for i, h in enumerate(ids):
        record(
            "switch_items",
            dict(
                **key,
                house=h,
                block=blocks[i],
                F=z[i, 0],
                R=z[i, 1],
                **{k: v[i] for k, v in d.items()},
            ),
        )


def views(x, canonical=True):
    # item, mapping, d, o, rule
    for d in ["A", "B", "mean"] if x.shape[2] == 2 else ["as_shown"]:
        z = (
            exactmean(x, 2, canonical)
            if d in ("mean", "as_shown")
            else x[:, :, "AB".index(d)]
        )
        for j, o in enumerate(["A", "B", "mean"]):
            yield (
                d,
                o,
                exactmean(x, (2, 3), canonical)
                if d in ("mean", "as_shown") and j == 2
                else exactmean(z, 2, False)
                if j == 2
                else z[:, :, j],
            )


def numerical(key, ids, x, y):
    for (d, o, a), (_, _, b) in zip(
        views(
            x,
            key["comparison"] not in ["bf16_to_fp32_unrounded", "bf16_to_fp32_logits"],
        ),
        views(y, key["comparison"] == "bf16_to_fp32_stored"),
    ):
        for i, h in enumerate(ids):
            for j, r in enumerate("FNR"):
                t = dict(**key, entry=d, order=o, house=h, rule=r)
                u, v = a[i, :, j], b[i, :, j]
                if not np.isfinite(v).any():
                    continue
                if len(u) == 2 and np.isfinite(v).all():
                    t.update(
                        before=str(patterns(*u)),
                        after=str(patterns(*v)),
                        delta_B=(v[0] - v[1] - u[0] + u[1]) / 2,
                    )
                for g in range(len(u)):
                    if not np.isfinite(v[g]):
                        continue
                    record(
                        "numeric",
                        dict(
                            **t,
                            side=g,
                            first=u[g],
                            second=v[g],
                            absolute=abs(u[g] - v[g]),
                            margin=abs(u[g]),
                            relative_to_margin=abs(u[g] - v[g]) / abs(u[g])
                            if u[g] != 0
                            else None,
                            changed_sign=int(np.sign(u[g]) != np.sign(v[g])),
                            first_tie=int(u[g] == 0),
                            second_tie=int(v[g] == 0),
                        ),
                    )


def run():
    cols, rows = json.load(gzip.open("scores.json.gz"))
    groups = c.defaultdict(dict)
    blocks = {}
    ds = {}
    pc = {}
    for (
        model,
        s,
        arm,
        h,
        bl,
        d,
        o,
        r,
        cue,
        pol,
        prec,
        micro,
        y,
        n,
        ly,
        ln,
        mass,
        top,
        rounded,
        saved,
    ) in rows:
        k = (model, s, prec)
        t = groups[k].setdefault(arm, {}).setdefault(h, {})
        assert blocks.setdefault((model, s, h), bl) == bl
        ds[model, s, h, arm] = d
        assert (d, o, r, cue, pol) not in t
        t[d, o, r, cue, pol] = [
            micro,
            y - n if not rounded else np.nan,
            ly - ln if ly is not None else np.nan,
            saved,
        ]
    for (model, s, prec), arms in list(groups.items()):
        if s in ["reverse_card", "reverse_pickup"]:
            parent = "original" if s == "reverse_card" else "pickup"
            g = groups[model, s + "_crossed", prec] = {}
            for m, a in arms.items():
                g[m] = {}
                for h, v in a.items():
                    w = groups[model, parent, prec][m][h]
                    assert not v.keys() & w.keys()
                    g[m][h] = {**v, **w}
                    blocks[model, s + "_crossed", h] = blocks[model, parent, h]
    for (model, s, prec), arms in groups.items():
        ids = sorted(next(iter(arms.values())))
        block = np.array([blocks[model, s, h] for h in ids])
        base = dict(model=model, study=s, precision=prec)
        vals = {}
        comp = {}
        for arm, t in arms.items():
            assert sorted(t) == ids

            def cube(h):
                z = t[h]
                entries = sorted(set(k[0] for k in z))
                return [
                    [
                        [
                            [
                                [z.get((d, o, r, c, p), [np.nan] * 4) for p in "sf"]
                                for c in "AB"
                            ]
                            for r in (18, 10, 2)
                        ]
                        for o in "AB"
                    ]
                    for d in entries
                ]

            a = np.array([cube(h) for h in ids], float)
            a = a[..., 0, :] - a[..., 1, :]
            v = a[..., 0, :] - a[..., 1, :]
            v /= np.array([2e6, 2, 2, 2])
            assert np.isfinite(v[:, :, :, ::2, 0]).all(), (s, arm)
            if s.startswith(("old_card_", "old_instruction_")):
                v[..., 0] = v[..., 1]
            vals[arm] = v
            if v.shape[1] == 2:
                for i, d in enumerate("AB"):
                    pairsum(
                        dict(**base, entry=d, arm=arm),
                        ids,
                        block,
                        v[:, i, :, :, 0],
                        ["A", "B"],
                    )
                for j, l in enumerate("AB"):
                    pairsum(
                        dict(**base, entry="vary_entry_fixed_listing_" + l, arm=arm),
                        ids,
                        block,
                        v[:, :, j, :, 0],
                        ["dA", "dB"],
                    )
                pairsum(
                    dict(**base, entry="entry_mean", arm=arm),
                    ids,
                    block,
                    exactmean(v[..., 0], 1),
                    ["A", "B"],
                )
                comp[arm] = pairsum(
                    dict(**base, entry="four", arm=arm),
                    ids,
                    block,
                    v[..., 0].reshape(len(ids), 4, 3),
                    ["AA", "AB", "BA", "BB"],
                )
            else:
                comp[arm] = pairsum(
                    dict(**base, entry="as_shown", arm=arm),
                    ids,
                    block,
                    v[:, 0, :, :, 0],
                    ["A", "B"],
                )
        if "bare" in comp:
            for arm, meas in comp.items():
                if arm != "bare":
                    compare(
                        dict(**base, entry="as_shown", arm=arm + "_minus_bare"),
                        block,
                        comp["bare"],
                        meas,
                    )
        for a, b in [("name", "code"), ("aligned", "swapped")]:
            if a in comp and b in comp:
                compare(
                    dict(
                        **base,
                        entry="as_shown" if vals[a].shape[1] == 1 else "four",
                        arm=b + "_minus_" + a,
                    ),
                    block,
                    comp[a],
                    comp[b],
                )
        if not {"aligned", "swapped"} <= vals.keys():
            continue
        x = np.stack([vals["aligned"], vals["swapped"]], 1)
        raw = x[..., 0]
        if raw.shape[2] == 1:
            assert all(
                ds[model, s, h, "aligned"] == ds[model, s, h, "swapped"] for h in ids
            )
        coefficients(
            base,
            ids,
            block,
            raw,
            vals["bare"][:, 0, :, :, 0] if "bare" in vals else None,
        )
        if raw.shape[2] == 2:
            for j, dictionary in enumerate("AB"):
                coefficients(
                    dict(**base, entry=dictionary), ids, block, raw[:, :, j : j + 1]
                )
        for d, o, a in views(raw):
            switches(dict(**base, entry=d, order=o), ids, block, a)
        for j, kind in enumerate(["unrounded", "logits", "archived"], 1):
            numerical(dict(**base, comparison=kind), ids, raw, x[..., j])
        if s.startswith("numeric_"):
            if prec == "bf16":
                pc[model, s] = x
            else:
                for j, kind in enumerate(["stored", "unrounded", "logits"]):
                    numerical(
                        dict(**base, comparison="bf16_to_fp32_" + kind),
                        ids,
                        pc[model, s][..., j],
                        x[..., j],
                    )
    # Paired differences in retrieval versus each matched exploration control.
    lookup = {
        (r["model"], r["study"], r["arm"], r["house"]): r
        for r in tables["items"]
        if r["entry"] == "as_shown"
    }
    for m in ["gemma", "qwen"]:
        for s, t in [
            ("original", "pickup"),
            ("long", "pickup"),
            ("reverse_card", "reverse_pickup"),
            ("table_card", "table_pickup"),
        ]:
            for arm in ["aligned", "swapped"]:
                a = [r for k, r in lookup.items() if k[:3] == (m, s, arm)]
                b = [lookup[m, t, arm, r["house"]] for r in a]
                key = dict(
                    model=m,
                    study=t + "_minus_" + s,
                    arm=arm,
                    precision="bf16",
                    entry="as_shown",
                )
                d = {
                    k: np.array([v[k] - u[k] for u, v in zip(a, b)])
                    for k in a[0]
                    if k
                    in (
                        "M",
                        "O",
                        "F",
                        "N",
                        "R",
                        "margin",
                        "cancellation",
                        "ensemble",
                        "random",
                        "position_M",
                        "position_O",
                    )
                    and k in b[0]
                }
                summary(key, np.array([r["block"] for r in a]), d)
                for i, r in enumerate(a):
                    record(
                        "goals",
                        dict(
                            **key,
                            house=r["house"],
                            block=r["block"],
                            **{k: v[i] for k, v in d.items()},
                        ),
                    )
    probes = c.defaultdict(dict)
    for *k, truth, y, n in json.load(gzip.open("recognition.json.gz")):
        assert truth not in probes[tuple(k)]
        probes[tuple(k)][truth] = round(y, 6) - round(n, 6)
    grouped = c.defaultdict(list)
    for k, p in probes.items():
        grouped[k[:3]].append([p[True], p[False]])
    for (m, task, form), p in grouped.items():
        a, b = np.array(p).T
        record(
            "recognition",
            dict(
                model=m,
                task=task,
                form=form,
                contexts=len(p),
                true_correct=sum(a > 0),
                false_correct=sum(b < 0),
                both=sum((a > 0) & (b < 0)),
                ties=sum((a == 0) | (b == 0)),
            ),
        )
    save()


if __name__ == "__main__":
    run()
