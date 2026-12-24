"""Validate complete prior-stage structures before admitting another release."""
import numpy as np

from .common import ARMS, Data, MODELS, PAIRS, TARGETS, fields, number, require, sha, valid_id
from .correction import apply

WIDTH = dict(margin=16, structure=33, donor_shifts=43, donor_geometry=52,
             observed_shifts=43, observed_geometry=51)


def vector(x, n, probability=False):
    require(type(x) is list and len(x) == n, "invalid prediction or parameter length")
    for v in x:
        value = number(v)
        require(not probability or 0 <= value <= 1, "event prediction outside probability range")


def fitted(x, width, mixture=False):
    columns = ("center", "scale", "keep", "coefficients")
    fields(x, (*columns, "starts", "selected") if mixture else columns)
    vector(x["center"], width)
    vector(x["scale"], width)
    keep = x["keep"]
    require(type(keep) is list and len(keep) == width and all(type(k) is bool for k in keep)
            and all(v > 0 if k else v >= 0 for k,v in zip(keep, x["scale"])), "invalid scaling mask")
    vector(x["coefficients"], 1+sum(keep))


def forecast_records(records, phase, n):
    current = phase == "current"
    pairs = [a+"-"+b for a,b in PAIRS if current or b == phase]
    fields(records, pairs)
    designs = {"observed_shifts", "observed_geometry"} if current else {
        "margin", "structure", "donor_shifts", "donor_geometry"}
    for group in records.values():
        fields(group, ("targets", "backoff"))
        fields(group["backoff"], ("learner", "evaluation"))
        for key, table in group["backoff"].items():
            fields(table, () if current else ("exact", "verb", "overall"))
            for v in table.values():
                fields(v, ("n", "supporting_games"))
                require(type(v["n"]) is int and v["n"] >= 0 and type(v["supporting_games"]) is dict
                        and all(k.isdecimal() and 1 <= int(k) <= (41 if key == "learner" else 42)
                                and type(x) is int and x > 0 for k,x in v["supporting_games"].items())
                        and sum(v["supporting_games"].values()) == v["n"], "invalid backoff counts")
            if not current and key == "evaluation":
                require(sum(v["n"] for v in table.values()) == 5*n, "incomplete evaluation support")
        fields(group["targets"], TARGETS)
        for name, d in group["targets"].items():
            if "unavailable" in d:
                fields(d, ("unavailable", "rate", "count", "menus"))
                require(name != "cost" and d["unavailable"] == "one learner class"
                        and type(d["menus"]) is int and d["menus"] > 0
                        and d["count"] in (0, d["menus"])
                        and abs(number(d["rate"])-d["count"]/d["menus"]) < 1e-12,
                        "unsupported single-class hold")
                continue
            fields(d, ("fits", "estimates", "rate"))
            number(d["rate"])
            fields(d["fits"], designs)
            methods = set(designs)
            if current:
                if name == "switch":
                    methods.add("reconstruction")
                if name == "cost":
                    methods.add("observed_zero_same")
            else:
                methods.add("mean")
                if name == "cost":
                    methods.add("zero")
            fields(d["estimates"], methods)
            for k, fit in d["fits"].items():
                fitted(fit, WIDTH[k])
            for x in d["estimates"].values():
                vector(x, n, name != "cost")


def correction_records(corr, tau, data):
    fields(corr, ("calibration", "blocked_maps", "mixture", "thresholds", "methods", "detector"))
    maps, blocked, mix = (corr[k] for k in ("calibration", "blocked_maps", "mixture"))
    require(set(maps).isdisjoint(blocked) and (set(maps)|set(blocked)) == set(ARMS)
            and all(valid_id(v) for v in blocked.values()), "incomplete calibration")
    for fit in maps.values():
        fitted(fit, 1)
        require(fit["keep"] == [True] and fit["coefficients"][1] > 0, "invalid calibration")
    controls = set()
    if "blind" in maps:
        controls.add("platt_omitted")
    if "aware" in maps:
        controls.add("platt_context")
    if len(controls) == 2:
        both = ("learned", "ablation")
        if "unavailable" in mix:
            fields(mix, (*both, "unavailable"))
            require(mix["unavailable"] == "no mixed learner menus for grid selection", "invalid grid hold")
        else:
            fields(mix, (*both, "fixed_weight", "fixed_grid_auc", "gate_percentile",
                         "gate_cutoff", "gate_grid_auc"))
            vector(mix["fixed_grid_auc"], 11, True)
            vector(mix["gate_grid_auc"], 4, True)
            require(number(mix["fixed_weight"]) == int(np.argmax(mix["fixed_grid_auc"]))/10
                    and number(mix["gate_percentile"]) == [.5,.75,.9,.95][np.argmax(mix["gate_grid_auc"])]
                    and number(mix["gate_cutoff"]) >= 0, "wrong control choice")
            controls.update(("fixed", "gate"))
        for name, width in (("learned", 5), ("ablation", 3)):
            d = mix[name]
            require(len(d["starts"]) == 3, "missing optimizer diagnostics")
            for start, t in zip(d["starts"], (-2., 0., 2.)):
                fields(start, ("start", "success", "gradient", "objective", "boundary"))
                require(start["start"] == t and type(start["success"]) is bool
                        and type(start["boundary"]) is bool, "wrong optimization starts")
                if start["success"]:
                    require(0 <= number(start["gradient"]) < 1e-6, "large projected gradient")
                    number(start["objective"])
            if "unavailable" in d:
                fields(d, ("center", "scale", "keep", "starts", "unavailable"))
                require(not all(s["success"] for s in d["starts"]), "unsupported mixture hold")
                continue
            fitted(d, width, True)
            require(all(s["success"] for s in d["starts"]), "failed mixture start")
            best = min(s["objective"] for s in d["starts"])
            require(d["selected"] == next(i for i,s in enumerate(d["starts"])
                                         if s["objective"] <= best+1e-12), "invalid selected start")
            controls.add(name)
    else:
        fields(mix, ("unavailable",))
        require(mix["unavailable"] == "missing component map", "wrong mixture hold")
    fields(corr["thresholds"], controls)
    for t in corr["thresholds"].values():
        number(t)
    fields(corr["methods"], ("aware", "swapped"))
    for line, methods in corr["methods"].items():
        expected = apply(data, line, maps, mix, corr["thresholds"], tau)
        require(sha(expected) == sha(methods), "correction or committed choices changed")
    det = corr["detector"]
    if "unavailable" in det:
        fields(det, ("unavailable", "positive", "n"))
        require(valid_id(det["unavailable"]) and type(det["n"]) is int and det["n"] > 0
                and type(det["positive"]) is int and 0 <= det["positive"] <= det["n"]
                and (det["positive"] in (0,det["n"]) or not {"blind", "aware"} <= maps.keys()),
                "invalid detector hold")
    else:
        fields(det, ("two_scores", "disagreement"))
        for name, record in det.items():
            fields(record, ("fit", "predictions"))
            fitted(record["fit"], 14 if name == "two_scores" else 16)
            require(len(record["predictions"]) == data.n, "incomplete detector coverage")
            for row in record["predictions"]:
                vector(row, 5, True)


def check_models(models, phase, panel):
    fields(models, MODELS)
    for model, record in models.items():
        fields(record, ("tau", "forecasts", "correction") if phase == "current" else ("tau", "forecasts"))
        fields(record["tau"], ARMS)
        for v in record["tau"].values():
            number(v)
        forecast_records(record["forecasts"], phase, len(panel["rows"]))
        if phase == "current":
            correction_records(record["correction"], record["tau"], Data(panel["rows"], model))
