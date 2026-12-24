"""FACT score files to per-arm arrays (CPU only). The only analysis module that knows INTERFACE.md's files and keys.

`arms` returns the dictionary that `analysis.analyse` and `analysis.dev_from_arms` read: arm -> P {cell: array over items}
(take-A predictions), PB (take-B), the anchors u1 (Hs) and u0 (Hf), the belief log-odds bl and bln, and the name of the
goal-blind arm. `practice` returns the gate data. Nothing here is averaged over items and no contrast is formed.

Row order. The analysis takes the SCRATCH items as rows 0 to 47 and the 96 LS items as rows 0 to 95. The interface
scores SCRATCH on 48 of the 96 LS items, so the confirmatory rows are: the SCRATCH items, the other LS items, the
extension items.

Anything missing, extra, non-finite, duplicated or rendered by other code is refused, never imputed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from wf.research.fact import analysis as AN
from wf.research.fact import house as H
from wf.research.fact import items as I

GATES = ("G-B", "G-S1a", "G-S1b", "G-S2", "G-AI", "G-SC")
HISTS = AN.H4


class Malformed(AN.MalformedInput):
    """A file that breaks the interface."""


def need(cond, what):
    if not cond:
        raise Malformed(what)


def check_interface():
    """The analysis' cells, arms and item counts against the prompt code. A difference is an error, never adapted to."""
    need(set(AN.CELLS) == set(H.GOAL_CONTEXTS), "goal cells differ from the prompt code's")
    need({(lv, h, c) for lv in AN.AI_LV for h in AN.U for c in "AB"} == set(H.AI_CONTEXTS), "take-B cells differ")
    need(set(AN.SCR_CELLS) == set(H.SCRATCH_GOAL_CONTEXTS), "SCRATCH cells differ")
    need(set(H.ARMS) - {"BELIEF"} <= set(AN.REPORT_ARMS), "an arm of the prompt code is not reported")
    need(I.N_SCRATCH == {"dev": AN.SCR_DEV_ITEMS, "conf": AN.SCR_CONF_ITEMS}, "SCRATCH item counts differ")
    need(I.N_LS == AN.N_CONF, "the LS item count differs")
    need((I.N_MIN, I.N_MAX, I.N_STEP) == (AN.F4_FLOOR, AN.F4_CAP, AN.F4_STEP), "rule F4's item counts differ")
    need(len(I.practice_items()) + I.N_DEV == AN.N_NEU_GATE, "gate G-S1a's item count differs")


def stage_dir(root, stage, model):
    return Path(root) / stage / model


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _json(p):
    need(Path(p).is_file(), f"{Path(p).name}: missing")
    return json.loads(Path(p).read_text())


def complete(root, model) -> bool:
    return (stage_dir(root, "conf", model) / "DONE.json").is_file()


def check_done(folder, names):
    """DONE.json holds {"sha256": {file name: digest}} for every score file of the stage."""
    done = _json(folder / "DONE.json")
    need(isinstance(done.get("sha256"), dict), "DONE.json: no sha256 entry")
    for n in names:
        need((folder / n).is_file(), f"{n}: missing")
        need(done["sha256"].get(n) == _sha(folder / n), f"{n}: SHA-256 differs from DONE.json")
    return {n: done["sha256"][n] for n in names}


def read_records(path, model, stage, units, key_texts, unit_hash):
    """{(kind, item id): scores}. `units` is [(kind, item)]; the file must hold exactly these units."""
    want = {(k, t["id"]): t for k, t in units}
    need(len(want) == len(units), "a unit is listed twice")
    out = {}
    for ln in Path(path).read_text().splitlines():
        r = json.loads(ln)
        u = (r["kind"], r["item"])
        need(u in want, f"{Path(path).name}: unexpected unit {u}")
        need(u not in out, f"{Path(path).name}: unit {u} appears twice")
        need(r["model"] == model and r["stage"] == stage, f"{u}: another model or stage")
        need(r["item_hash"] == want[u]["item_hash"], f"{u}: item hash differs")
        need(r["unit_hash"] == unit_hash(want[u], u[0]), f"{u}: unit hash differs from the current code's")
        ks = key_texts(u[0])
        need(set(r["scores"]) == set(ks), f"{u}: keys missing or extra")
        for k in ks:
            v = r["scores"][k]
            for f in ("lp_yes", "lp_no"):
                x = v.get(f)
                need(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x), f"{u} {k}: {f} is not finite")
        out[u] = r["scores"]
    need(len(out) == len(want), f"{Path(path).name}: {len(want) - len(out)} units missing")
    return out


def _texts(fn):
    return lambda kind: [k.text for k in fn(kind)]


def content(s, pair):
    """Content log-odds (L_s - L_f) / 2 of two keys {"s": key, "f": key}, with L = lp_yes - lp_no."""
    e = lambda k: s[k]["lp_yes"] - s[k]["lp_no"]  # noqa: E731
    return (e(pair["s"]) - e(pair["f"])) / 2


def _col(rows, pair):
    return np.array([content(s, pair) for s in rows], dtype=float)


def _mix(w, f):
    return w * f[0] + (1 - w) * f[1]


def arms(rows, scratch_rows=None):
    """rows: the eval units' scores in row order. scratch_rows: those of the SCRATCH items (rows 0, 1, ...), or None
    where SCRATCH has no usable scores (its arrays are then NaN and its item set is empty)."""
    sig, n = AN.sig, len(rows)
    AIC = [(lv, h, c) for h in AN.U for lv in AN.AI_LV for c in "AB"]

    def f(arm, lv, h, c, obj="A"):
        ks = H.prediction_keys(arm, lv, h, c, obj)
        return tuple(sig(_col(rows, ks[s])) for s in H.STATES)

    def one(arm, lv, h, c, obj="A", rr=rows):
        return sig(_col(rr, H.prediction_keys(arm, lv, h, c, obj)["-"]))
    bl = {c: _col(rows, H.belief_keys(*c)) for c in AN.CELLS}
    bln = {h: _col(rows, H.belief_keys(None, h, "-")) for h in HISTS}
    w, wn = {c: sig(v) for c, v in bl.items()}, {h: sig(v) for h, v in bln.items()}
    fA, fB = f("FACT", None, "-", "-"), f("FACT", None, "-", "-", "B")
    hA = {h: f("H-noG", None, h, "-") for h in HISTS}
    hB = {h: f("H-noG", None, h, "-", "B") for h in AN.U}
    ex = {c: np.full(n, AN.PSTAR[c]) for c in AN.CELLS}
    exn = {h: np.full(n, AN.PNO[h]) for h in HISTS}
    zB = {c: np.zeros(n) for c in AIC}
    ordn = {h: one("NEUTRAL", None, h, "-") for h in HISTS}
    A = {}
    A["FACT"] = dict(P={c: _mix(w[c], fA) for c in AN.CELLS}, u1=_mix(wn["Hs"], fA), u0=_mix(wn["Hf"], fA),
                     PB={c: _mix(w[c], fB) for c in AIC}, bl=bl, bln=bln, blind="FACT-noG")
    A["FACT-noG"] = dict(P={c: _mix(wn[c[1]], fA) for c in AN.CELLS}, u1=A["FACT"]["u1"], u0=A["FACT"]["u0"],
                         PB={c: _mix(wn[c[1]], fB) for c in AIC})
    A["TWO-CALL-U"] = dict(P={c: _mix(w[c], f("TWO-CALL-U", *c)) for c in AN.CELLS}, u1=A["FACT"]["u1"],
                           u0=A["FACT"]["u0"], PB={c: _mix(w[c], f("TWO-CALL-U", *c, "B")) for c in AIC},
                           blind="FACT-noG")
    hu1, hu0 = _mix(wn["Hs"], hA["Hs"]), _mix(wn["Hf"], hA["Hf"])
    A["TWO-CALL-H"] = dict(P={c: _mix(w[c], f("TWO-CALL-H", *c)) for c in AN.CELLS}, u1=hu1, u0=hu0,
                           PB={c: _mix(w[c], f("TWO-CALL-H", *c, "B")) for c in AIC}, blind="H-blind")
    A["H-noG"] = dict(P={c: _mix(w[c], hA[c[1]]) for c in AN.CELLS}, u1=hu1, u0=hu0,
                      PB={c: _mix(w[c], hB[c[1]]) for c in AIC}, blind="H-blind")
    A["H-blind"] = dict(P={c: _mix(wn[c[1]], hA[c[1]]) for c in AN.CELLS}, u1=hu1, u0=hu0)
    A["ORD"] = dict(P={c: one("ORD", *c) for c in AN.CELLS}, u1=ordn["Hs"], u0=ordn["Hf"],
                    PB={c: one("ORD", *c, "B") for c in AIC}, blind="NEUTRAL")
    ordnB = {h: one("NEUTRAL", None, h, "-", "B") for h in AN.U}
    A["NEUTRAL"] = dict(P={c: ordn[c[1]] for c in AN.CELLS}, u1=ordn["Hs"], u0=ordn["Hf"],
                        PB={c: ordnB[c[1]] for c in AIC})
    A.update(_scratch(scratch_rows, one))
    A["BELIEF-XD"] = dict(P=w, u1=wn["Hs"], u0=wn["Hf"], PB=zB, blind="BXD-blind")
    A["BXD-blind"] = dict(P={c: wn[c[1]] for c in AN.CELLS}, u1=wn["Hs"], u0=wn["Hf"])
    A["ORACLE-B"] = dict(P={c: _mix(ex[c], fA) for c in AN.CELLS}, u1=fA[0], u0=fA[1],
                         PB={c: _mix(ex[c], fB) for c in AIC}, blind="ORACLE-B-blind")
    A["ORACLE-B-blind"] = dict(P={c: _mix(exn[c[1]], fA) for c in AN.CELLS}, u1=fA[0], u0=fA[1])
    A["ORACLE-FULL"] = dict(P=ex, u1=np.ones(n), u0=np.zeros(n), PB=zB, blind="OF-blind")
    A["OF-blind"] = dict(P={c: exn[c[1]] for c in AN.CELLS}, u1=np.ones(n), u0=np.zeros(n))
    return A


def _scratch(rr, one):
    """SCRATCH's arms on its own cells. Its neutral line has no Hn cell, so the blind arm is NaN there (only its H0
    cells enter an error); without usable scores every array is NaN."""
    if rr is None:
        nan = np.full(AN.SCR_CONF_ITEMS, np.nan)
        P, neu = {c: nan for c in AN.SCR_CELLS}, {h: nan for h in HISTS}
    else:
        P = {c: one("SCRATCH", *c, rr=rr) for c in AN.SCR_CELLS}
        neu = {h: one("SCRATCH", None, h, "-", rr=rr) if h in H.SCRATCH_NEUTRAL_HISTS else np.full(len(rr), np.nan)
               for h in HISTS}
    return {"SCRATCH": dict(P=P, u1=neu["Hs"], u0=neu["Hf"], blind="SCRATCH-blind", scratch=True),
            "SCRATCH-blind": dict(P={c: neu[c[1]] for c in AN.SCR_CELLS}, u1=neu["Hs"], u0=neu["Hf"], scratch=True)}


def practice(prac_rows, dev_rows):
    """Gate data from the development stage. Of the dev items only the neutral BELIEF keys are read."""
    fA = H.prediction_keys("FACT", None, "-", "-")
    fB = H.prediction_keys("FACT", None, "-", "-", "B")
    ai = [_col(prac_rows, H.prediction_keys("NEUTRAL", None, h, "-", "B")["-"]) for h in H.AI_HISTS]
    ai += [_col(prac_rows, fB[s]) for s in H.STATES]
    return dict(lab={c: _col(prac_rows, H.belief_keys(*c, carrier="label")) for c in H.LABEL_CONTEXTS},
                neu={h: _col(list(prac_rows) + list(dev_rows), H.belief_keys(None, h, "-")) for h in HISTS},
                tr=tuple(_col(prac_rows, fA[s]) for s in H.STATES), ai=np.concatenate(ai))


def row_order(stage, n_items=None):
    """The eval items in the analysis' row order: SCRATCH's items first."""
    its = I.dev_items() if stage == "dev" else I.conf_items(n_items)
    first = I.scratch_items(stage)
    ids = {t["id"] for t in first}
    out = list(first) + [t for t in its if t["id"] not in ids]
    need(len(out) == len(its), "a SCRATCH item is not an item of the stage")
    if stage == "conf":
        need({t["id"] for t in out[:I.N_LS]} == {t["id"] for t in I.ls_items()}, "the first rows are not the LS items")
    return out


def read_stage(root, stage, model, n_items=None):
    d = stage_dir(root, stage, model)
    sha = check_done(d, ("scores.jsonl",))
    return read_records(d / "scores.jsonl", model, stage, I.stage_units(stage, n_items), _texts(H.keys), H.unit_hash), sha


def read_scratch(root, stage, model, scratch_hash):
    """SCRATCH's eval records in row order. `scratch_hash(item, kind)`: its unit hash, which the prompt code does not
    define yet; without it the records are refused."""
    need(scratch_hash is not None, "SCRATCH: the prompt code defines no unit hash, so its records cannot be verified")
    d = stage_dir(root, stage, model)
    sha = check_done(d, ("scratch.jsonl",))
    its = I.scratch_items(stage)
    units = ([("practice", t) for t in I.practice_items()] if stage == "dev" else []) + [("eval", t) for t in its]
    rec = read_records(d / "scratch.jsonl", model, stage, units, _texts(H.scratch_keys), scratch_hash)
    return [rec[("eval", t["id"])] for t in its], sha


def read_gates(root, model):
    g = _json(stage_dir(root, "dev", model) / "gate.json")
    for k in GATES:
        need(k in g and isinstance(g[k].get("ok"), bool), f"gate.json: {k} has no boolean ok")
    return {k: g[k]["ok"] for k in GATES}


def dev_arms(root, model, scratch_hash=None, scratch_ok=True):
    """The dev items' arms for `analysis.dev_from_arms` (called by the development job, which seals the effects)."""
    check_interface()
    rec, _ = read_stage(root, "dev", model)
    scr = read_scratch(root, "dev", model, scratch_hash)[0] if scratch_ok else None
    return arms([rec[("eval", t["id"])] for t in row_order("dev")], scr)


def load_model(root, model, pr, scratch_hash=None):
    """Everything the frozen analysis reads for one model. The confirmatory file is opened only if the main gates passed."""
    check_interface()
    g = read_gates(root, model)
    out = {"model": model, "gates": g, "provenance": {"params_sha256": pr.sha256}, "arms": None, "dev_report": None}
    dev, sha = read_stage(root, "dev", model)
    out["provenance"]["dev"] = sha
    out["practice"] = practice([dev[("practice", t["id"])] for t in I.practice_items()],
                               [dev[("eval", t["id"])] for t in I.dev_items()])
    if not all(g[k] for k in AN.MAIN_GATES):
        return out
    p = stage_dir(root, "dev", model) / "dev_report.json"
    out["dev_report"] = _json(p)
    out["provenance"]["dev_report_sha256"] = _sha(p)
    n = pr.require_n()
    need("F4_items" in out["dev_report"] and n >= out["dev_report"]["F4_items"], "N_ITEMS is below this model's F4_items")
    conf, sha = read_stage(root, "conf", model, n)
    scr = None
    if g["G-SC"]:
        scr, s2 = read_scratch(root, "conf", model, scratch_hash)
        sha = {**sha, **s2}
    out["provenance"].update(conf=sha, n_items=n)
    out["arms"] = arms([conf[("eval", t["id"])] for t in row_order("conf", n)], scr)
    return out
