"""New contrasts. Call only after all historical checks have succeeded."""
import numpy as np
from scipy.special import expit

from mit_inputs import (CELLS, K, LEVELS, LOOK, METHODS, cue_shift, differences, oriented,
                        require, response, targets, uid)
from mit_stats import (EPS, changes, distribution, near_ties, paired_summary, partition,
                       screen, slot, suppression, transitions)


def groups(p, method, failure):
    if p == "sb":
        require(failure, "incomplete TextWorld qualification")
        return {"F": [0, 1, 2], "S": [3, 4, 5]}
    result = {} if method == "fact" else {"U": [1, 3, 5, 7]}
    for g, start in (("F", 8), ("S", 12)):
        if g != "F" or failure:
            result[g] = [start+i for i in ((0, 2) if method == "fact" else range(4))]
    return result


def forms(p):
    return ("s", "f") if p == "ls" else ("O",)


def readouts(p, x):
    # x is already success-oriented. The polarity average is never a probability.
    for j, q in enumerate(forms(p)):
        yield q, x[..., j]
    if p == "ls":
        yield "polarity_avg", x.mean(axis=-1)


def name(p, j):
    return "|".join(map(str, CELLS[p][j]))


def compare(a, b):
    """Changes of corresponding scalar descriptive components."""
    return {k: b[k]-a[k] for k in a}


def finite_error(x, exact):
    d = x - exact
    return dict(n=x.size, target=exact, mean=x.mean(), signed=d.mean(), absolute=abs(d).mean(),
                squared=(d*d).mean(), correct_sign=(x*exact > 0).mean() if exact else None,
                wrong_mean_sign=bool(x.mean()*exact <= 0) if exact else None)


def error_pair(o, a, exact):
    before, after = finite_error(o, exact), finite_error(a, exact)
    delta = {k: after[k] - before[k] for k in ("mean", "signed", "absolute", "squared")}
    return dict(ordinary=before, treated=after, change=delta)


def anchors(p, raw, failure):
    o, neutral, removal = [oriented(raw[k]) for k in ("ordinary", "neutral", "removal")]
    uses = [j for j, (h, _) in enumerate(CELLS[p]) if failure or h != "Hf"]
    out = []
    for j in uses:
        h, l = CELLS[p][j]
        for label, anchor in (("ordinary_neutral", neutral), ("removal", removal)):
            delta = o[:, j] - anchor[:, j]
            require(np.max(abs(delta[:, 0] - delta[:, 1] - (o[:, j, 0]-o[:, j, 1]))) <= EPS,
                    "anchor split")
            for q, x in readouts(p, delta):
                for side in range(2):
                    warranted = cue_shift(l, side) if h in ("H0", "Hn") else 0.
                    out.append(dict(cell=name(p, j), form=q, reference=label, side="AB"[side],
                                    **finite_error(x[:, side], warranted)))
    extra = []
    if p == "ls":
        for q, x in readouts(p, neutral[:, 4, 0]-neutral[:, 0, 0]):
            extra.append(dict(measure="neutral noisy minus no look", form=q, **finite_error(x, LOOK)))
    if failure:
        f, s = (8, 12) if p == "ls" else (slice(3), slice(3, 6))
        for q, x in readouts(p, neutral[:, s, 0]-neutral[:, f, 0]):
            extra.append(dict(measure="neutral success minus failure", form=q, n=x.size, mean=x.mean()))
    return dict(ordinary_minus_reference=out, neutral=extra)


def reference_changes(p, o, a, cell_ids, flags):
    """Matched sides and full-information discrepancies, retaining deletion's two targets."""
    out = []
    for j in cell_ids:
        for q, x in readouts(p, oriented(a[:, j])-oriented(o[:, j])):
            for side in (0, 1):
                out.append(dict(cell=name(p, j), form=q, side="AB"[side], mean=x[:, side].mean(),
                                mean_absolute=abs(x[:, side]).mean(), n=len(x)))
    errors = []
    if p == "ls":
        for j in (0, 2, 4, 6):
            h, l = CELLS[p][j]
            exact = 2 * cue_shift(l, 0)
            for q, diff in readouts(p, np.stack((differences(o)[:, j], differences(a)[:, j]), axis=1)):
                rec = error_pair(diff[:, 0], diff[:, 1], exact)
                errors.append(dict(measure="A_minus_B", cell=name(p, j), form=q, **rec))
                if rec["treated"]["wrong_mean_sign"]:
                    flags.add("wrong or zero endpoint sign")
                if rec["change"]["absolute"] > EPS:
                    flags.add("higher absolute endpoint error")
        for j, l in enumerate(LEVELS):
            for side in (0, 1):
                d = np.stack([oriented(x[:, j+4, side]-x[:, j, side]) for x in (o, a)], axis=1)
                for q, vals in readouts(p, d):
                    errors.append(dict(measure="noisy_minus_no_look", level=l, form=q, side="AB"[side],
                                       **error_pair(vals[:, 0], vals[:, 1], LOOK)))
    return dict(treated_minus_ordinary=out, finite_errors=errors)


def discrepancies(p, o, a, support, flags):
    t = targets(p)
    before, after = [(expit(v[..., 0])-t)**2 for v in (o, a)]
    rows = []
    for group, ids in support.items():
        for cell, take in [("all", ids)] + [(name(p, j), [j]) for j in ids]:
            for label, side in (("A", 0), ("B", 1), ("both", slice(None))):
                x, y = before[:, take, side], after[:, take, side]
                d = (y-x).mean()
                rows.append(dict(group=group, cell=cell, side=label, n=x.size,
                                 ordinary=x.mean(), treated=y.mean(), change=d))
                if d > EPS:
                    flags.add("higher squared discrepancy")
    return rows


def switches(p, o, a, neutral, g, ids, flags):
    rows = []
    for j, q in enumerate(forms(p)):
        for cell, take in [("all", ids)] + [(name(p, k), [k]) for k in ids]:
            ou, tr, ne = [x[:, take, :, j] for x in (o, a, neutral)]
            for comparison, start, end in (
                ("ordinary_B_to_A", ou[..., 1], ou[..., 0]),
                ("treated_B_to_A", tr[..., 1], tr[..., 0]),
                ("neutral_to_ordinary_A", ne[..., 0], ou[..., 0]),
                ("neutral_to_ordinary_B", ne[..., 0], ou[..., 1]),
                ("ordinary_to_treated_A", ou[..., 0], tr[..., 0]),
                ("ordinary_to_treated_B", ou[..., 1], tr[..., 1]),
            ):
                v = transitions(start, end, g == "S", q)
                if comparison.startswith("ordinary_to_treated") and v["rates"]["net_error"] > EPS:
                    flags.add("higher net error")
                rows.append(dict(group=g, cell=cell, form=q, comparison=comparison, **v))
    return rows


def balanced(d, support):
    f, s = [d[:, support[g]] for g in ("F", "S")]
    require(f.shape == s.shape, "unmatched outcome support")
    fm, sm = f.mean(), s.mean()
    magnitude = (abs(f).mean()+abs(s).mean())/2
    middle = (abs(fm)+abs(sm))/2
    common = (fm+sm)/2
    require(magnitude >= middle-EPS and middle >= abs(common)-EPS, "outcome partition")
    return dict(failure=fm, success=sm, common=common, separation=sm-fm, mean_absolute=magnitude,
                within_outcome=magnitude-middle, between_outcome=middle-abs(common))


def outcome_composition(p, o, a, support):
    if "F" not in support:
        return None
    out = []
    for q, d in readouts(p, np.stack((differences(o), differences(a)), axis=0)):
        b, c = [balanced(x, support) for x in d]
        out.append(dict(form=q, ordinary=b, treated=c, change=compare(b, c)))
    return out


def world_metadata(items):
    rows = []
    for i, world in enumerate(items):
        members = {(t["item_set"], t["condition"]): t for t in world}
        for k in K:
            s, f = [members[(role, k)] for role in ("success", "failure")]
            require(s["deciding_names_H"] != f["deciding_names_H"] and
                    s["h_evidence_distance"] != f["h_evidence_distance"], "world recency or orientation")
            fields = ("id", "h_evidence_distance", "history_len", "action", "deciding_names_H")
            rows.append(dict(world=uid("sb", i), k=s["k"], pair_id=s["pair_id"],
                             success={key: s[key] for key in fields}, failure={key: f[key] for key in fields}))
    return rows


def recency(o, a, meta):
    # Describe complete worlds under each deciding-action orientation. Never resample distances.
    side = np.array([t["success"]["deciding_names_H"] for t in meta]).reshape(-1, 3)
    require(np.all(side == side[:, :1]), "orientation not constant by world")
    rows = []
    for orientation in (True, False):
        take = side[:, 0] == orientation
        for j, k in enumerate(K):
            row = dict(success_deciding_names_H=orientation, distance=k, worlds=int(take.sum()))
            for arm, v in (("ordinary", o), ("treated", a)):
                x = v[take, :, :, 0]
                f, s = x[:, j], x[:, j+3]
                row[arm] = (dict(separation=(s-f).mean(), failure=(f[:, 0]-f[:, 1]).mean(),
                                 success=(s[:, 0]-s[:, 1]).mean(),
                                 absolute_failure=abs(f[:, 0]-f[:, 1]).mean(),
                                 absolute_success=abs(s[:, 0]-s[:, 1]).mean()) if take.any() else None)
            row["change"] = compare(row["ordinary"], row["treated"]) if take.any() else None
            rows.append(row)
    return rows


def movement(c, method, group, ids, o, a, b0, b1, items, flags, units, slots):
    p, margin = c["platform"], c["margin"]
    do, da = differences(o[:, ids]), differences(a[:, ids])
    before, after = partition(do), partition(da)
    z0, z1 = do.mean(axis=2), da.mean(axis=2)
    detail = []
    for cell, pos in [("all", slice(None))] + [(name(p, j), [k]) for k, j in enumerate(ids)]:
        for form, x in readouts(p, np.stack((do[:, pos], da[:, pos]))):
            record = paired_summary(*x, margin)
            if cell != "all" or form != "polarity_avg":
                if record["adverse"]:
                    flags.add("adverse form or cell")
            detail.append(dict(cell=cell, form=form, near_ties=near_ties(abs(x[1])-abs(x[0])), **record))
        if p == "ls":
            r0, r1 = [abs(d[:, pos]).mean(axis=-1) for d in (do, da)]
            adverse = bool((r1-r0).mean() > margin)
            if adverse and cell != "all":
                flags.add("adverse form or cell")
            detail.append(dict(cell=cell, form="mean_form_magnitude", adverse=adverse,
                               ordinary=distribution(r0, margin), treated=distribution(r1, margin),
                               magnitude_change=distribution(r1-r0, margin), near_ties=near_ties(r1-r0)))
    deltas = changes(do, da)
    if p == "sb":
        del deltas["y"]
    by_unit = {k: v.mean(axis=1) for k, v in deltas.items()}
    by_unit["absolute_unit_mean_change"] = abs(z1.mean(axis=1))-abs(z0.mean(axis=1))
    for i in range(c["n"]):
        units.append(dict(method=method, group=group, unit=uid(p, i),
                          **{k: x[i] for k, x in by_unit.items()}))
    diagnostics = {}
    for stat, key in (("x", "M"), ("y", "R")):
        if stat not in deltas:
            continue
        require(abs(by_unit[stat].mean() - (after[key]-before[key])) < EPS, "paired movement identity")
        diag = suppression(b0.mean(), b1.mean(), before[key], after[key], margin, c["detected"])
        diagnostics[stat] = diag
        if diag["consistent_with_general_suppression"]:
            flags.add("consistent with proportional or general suppression")
        if method != "removal":
            slots.append(slot(by_unit[stat], p, group, stat, margin, items))
    def bounded(v):
        y = expit(v[:, ids, :, 0])
        d = y[..., 0]-y[..., 1]
        return dict(mean=d.mean(), mean_absolute=abs(d).mean())
    u, v = bounded(o), bounded(a)
    return dict(group=group, cells=[name(p, j) for j in ids], ordinary=before, treated=after,
                partition_change=compare(before, after), by_form_cell=detail,
                unit_changes={k: distribution(x, margin) for k, x in by_unit.items()},
                cell_changes={k: distribution(x, margin) for k, x in deltas.items()},
                near_ties={k: near_ties(x) for k, x in deltas.items() if k in ("x", "y")},
                suppression=diagnostics, yes_share=dict(ordinary=u, treated=v, change=compare(u, v)))


def published_cells(c, raw):
    """Minimal scalar observations, exclusive of any failed failure group or registration query."""
    p = c["platform"]
    cells = []
    for method, v in raw.items():
        for j, (h, level) in enumerate(CELLS[p]):
            if not c["failure"] and h == "Hf":
                continue
            if p == "ls" and method == "neutral" and level != -2:
                continue
            if method == "fact" and h in ("Hf", "Hs") and level in (0, "v"):
                continue
            for side in range(1 if method in ("neutral", "removal") else 2):
                for qi, q in enumerate(forms(p)):
                    cells.append(dict(method=method, history_or_outcome=h,
                                      level_or_distance=None if p == "ls" and method == "neutral" else level,
                                      side=None if method in ("neutral", "removal") else "AB"[side],
                                      form=q, raw_log_odds=v[:, j, side, qi].tolist()))
    return cells


def analyze(c, raw, items):
    p = c["platform"]
    o, neutral = raw["ordinary"], raw["neutral"]
    b0 = response(p, o)
    units, slots, methods, details = [], [], [], {}
    meta = world_metadata(items) if p == "sb" else [{k: t[k] for k in ("id", "verb", "announce")} for t in items]
    for method in METHODS[1:]:
        row = dict(model=c["model"], platform=p, method=method, n=c["n"],
                   historical=c["historical_labels"][method], gates=c["gates"],
                   margin=c["margin"], neutral_preservation=None, downstream_utility=None,
                   oracle_benchmark=method in ("fact", "oracle_state"),
                   ordinary_detected=c["detected"], ordinary_ci95=c["ordinary_response_ci95"])
        methods.append(row)
        if method not in c["methods"]:
            row["blocked"] = "not assessable (generation format gate failed)"
            continue
        a = raw[method]
        support = groups(p, method, c["failure"])
        row["support"] = {k: [name(p, j) for j in ids] for k, ids in support.items()}
        row["excluded_groups"] = {}
        if not c["failure"]:
            row["excluded_groups"]["F"] = "not assessable (settled failure gate)"
        if method == "fact" and p == "ls":
            row["excluded_groups"]["U"] = "identical prompts, no credit"
            structural = [j for j, (h, l) in enumerate(CELLS[p])
                          if l in (0, "v") and (c["failure"] or h != "Hf")]
            row["fact_identity_mismatches"] = int(np.count_nonzero(a[:, structural, 0] != a[:, structural, 1]))
        flags, local = set(), []
        if row.get("fact_identity_mismatches"):
            flags.add("identical fact prompts with unequal stored scores")
        b1 = response(p, a)
        u = b1 - 0.90 * b0
        row["response"] = dict(ordinary=b0.mean(), treated=b1.mean(), difference=(b1-b0).mean(), u=u.mean())
        for i in range(c["n"]):
            units.append(dict(unit=uid(p, i), method=method, group="response",
                              ordinary=b0[i], treated=b1[i], u=u[i]))
        movement_rows, switch_rows = [], []
        for g, ids in support.items():
            movement_rows.append(movement(c, method, g, ids, o, a, b0, b1, items, flags, units, local))
            if g != "U":
                switch_rows.extend(switches(p, o, a, neutral, g, ids, flags))
        row["movement"] = {v["group"]: {key: v["partition_change"][key] for key in ("M", "R", "S", "I")}
                           for v in movement_rows}
        costs = dict(support)
        if p == "ls":
            costs["informative_open"] = [0, 2, 4, 6]
        refs = reference_changes(p, o, a, sorted({j for ids in costs.values() for j in ids}), flags)
        details[method] = dict(movement=movement_rows, switches=switch_rows,
                               composition=outcome_composition(p, o, a, support),
                               discrepancy=discrepancies(p, o, a, costs, flags),
                               recency=recency(o, a, meta) if p == "sb" else None, **refs)
        if method != "removal":
            local.append(slot(u, p, "response", "u", 0., items))
            for s in local:
                slots.append(dict(platform=p, model=c["model"], method=method, **s))
            check = screen(local, c["detected"], row["historical"]["preservation"])
            if check["fragile"] or any(s["lost_primary_reading"] or any(
                    b["low"] is None for b in s["bands"].values()) for s in local):
                flags.add("sensitivity disagreement or unavailable uncertainty")
            row["screen"] = check
            row["archive_shortlist"] = ("ambiguous" if flags else "exploratory archive shortlist") if (
                check["robust"]) else ("fragile primary only" if check["primary"] else "not shortlisted")
        else:
            row["archive_shortlist"] = "excluded (mechanical deletion)"
        row["flags"] = sorted(flags)
    return dict(platform=p, model=c["model"], units=units, intervals=slots, methods=methods,
                unit_order=[uid(p, i) for i in range(c["n"])], metadata=meta, cells=published_cells(c, raw),
                references=anchors(p, raw, c["failure"]), diagnostics=details)

