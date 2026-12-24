"""A prediction stage consumes exactly one allowed view and previous immutable locks."""
from pathlib import Path

from wf.conditional_forecast import publish

from .common import (Data, MODELS, PAIRS, PHASES, VIEWS, fields, identity, read_pin, require, roster, sha,
                     threshold, validate)
from .correction import correction
from .forecast import predict
from .locks import check_models


def projection(panel, phase):
    """Digest a narrower view without allowing any target scores into that view."""
    rows = [{**r, "scores": {m: {a: r["scores"][m][a] for a in VIEWS[phase]} for m in MODELS}}
            for r in panel["rows"]]
    return sha({**panel, "role": phase, "rows": rows})


def roster_hash(panel):
    return sha([r["id"] for r in panel["rows"]])


def verify_prior(phase, panel, fit_pin, previous, fit_roster=None):
    prior = {}
    needed = PHASES[:PHASES.index(phase)] if phase in PHASES else PHASES
    require(len(previous) == len(needed), "incomplete prediction chain")
    locks = {}
    for key, (path, pin) in zip(needed, previous, strict=True):
        rec = read_pin(path, pin)
        fields(rec, ("phase", "identity", "synthetic", "fit_sha256", "roster_sha256", "prior_pins",
                     "view_sha256", "ids", "split", "split_sha256", "repeated_evaluation_history_count",
                     "histories_shared_across_evaluation_games", "models", "models_sha256"))
        split = rec["split"]
        expected = roster(split["learner"]+split["calibration"], True, panel["synthetic"])
        require(split == {**expected, **panel["roster"]} and rec["split_sha256"] == sha(split)
                and (fit_roster is None or fit_roster == expected)
                and rec["models_sha256"] == sha(rec["models"]), "altered split or model payload")
        require(rec["phase"] == key and rec["synthetic"] is panel["synthetic"]
                and rec["identity"] == identity() and rec["prior_pins"] == prior
                and rec["fit_sha256"] == fit_pin and rec["roster_sha256"] == roster_hash(panel)
                and rec["ids"] == [r["id"] for r in panel["rows"]], "wrong prediction panel")
        if panel["role"] == "current":
            require(rec["view_sha256"] == projection(panel, key), "reference projection drift")
        check_models(rec["models"], key, panel)
        if locks:
            for model in MODELS:
                require(rec["models"][model]["tau"] == locks["blind"]["models"][model]["tau"],
                        "cutoff changed across prediction stages")
        prior[key] = pin
        locks[key] = rec
    return locks, prior


def commit(phase, fit_file, view_file, previous, out):
    require(phase in PHASES, "invalid prediction access")
    sources = [Path(f[0]).stat() for f in [fit_file, view_file, *previous]]
    require(len({(p.st_dev, p.st_ino) for p in sources}) == len(sources), "shared panel file")
    fit, panel = read_pin(*fit_file), read_pin(*view_file)
    train, test = validate(fit, "fit"), validate(panel, phase)
    require(fit["synthetic"] is panel["synthetic"], "mixed synthetic and native inputs")
    for key in ("history_sha", "game", "state"):
        require({r[key] for r in train}.isdisjoint(r[key] for r in test), "split leakage: "+key)
    _, prior = verify_prior(phase, panel, fit_file[1], previous, fit["roster"])
    cal_rows, learn_rows = ([r for r in train if r["game"] in fit["roster"][part]]
                            for part in ("calibration", "learner"))
    results = {}
    for model in MODELS:
        cal, learner, future = Data(cal_rows, model, True), Data(learn_rows, model, True), Data(test, model)
        tau = {a: threshold(s, cal.y) for a, s in cal.s.items()}
        forecasts = {}
        for a, b in PAIRS:
            if phase in (b, "current"):
                forecasts[a+"-"+b] = predict(learner, future, a, b, tau, phase == "current")
        rec = dict(tau=tau, forecasts=forecasts)
        if phase == "current":
            rec["correction"] = correction(cal, learner, future, tau)
        results[model] = rec
    check_models(results, phase, panel)
    future_roster = panel["roster"]["evaluation"]
    history_duplicates = len(test)-len({r["history_sha"] for r in test})
    cross_game = {}
    for r in test:
        cross_game.setdefault(r["history_sha"], set()).add(r["game"])
    result = dict(phase=phase, identity=identity(), synthetic=fit["synthetic"], fit_sha256=fit_file[1],
                  roster_sha256=roster_hash(panel), prior_pins=prior, view_sha256=view_file[1],
                  ids=[r["id"] for r in test], split={**fit["roster"], "evaluation": future_roster},
                  split_sha256=sha({**fit["roster"], "evaluation": future_roster}),
                  repeated_evaluation_history_count=history_duplicates,
                  histories_shared_across_evaluation_games=sum(len(g)>1 for g in cross_game.values()),
                  models=results, models_sha256=sha(results))
    return publish(out, result)
