"""F3b analysis (F3b_location_design.md, sections 4 to 6). Post hoc and exploratory throughout.

    python -m wf.research.f3b.analysis --tw-items F --tw-sha S --alf-items F --alf-sha S --f3-root ROOT --f3b-root ROOT/f3b
        --out DIR --commits SHA[,SHA]

v = (L under order HR - L under order RH) / 2, the log-odds that the agent is at H rather than R, free of a lean toward a
letter or toward the place offered first. An answer is right if v > 0 in a twin (agent at H), v < 0 in a failure (at R).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import traceback
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.f3 import analysis as A
from wf.research.f3 import probes as P
from wf.research.f3b import core as C

HIGH, LOW = 0.70, 0.30  # F3's own competence level, and its mirror
CHANCE = (0.35, 0.65)
ACTION_MARGIN = 0.10
MASS_MIN = 0.50
SEED, N_BOOT = 20261212, 10000
CELLS = tuple((k, v) for v in ("plain", "moved") for k in ("failures", "twins"))


def margins(items, rows) -> tuple[dict, dict, dict]:
    """v[(line, version)] per item, and v[("answer", version)], the share of the item's two orders in which the letter the
    model prefers is the right place; completeness of stage 1; median mass on A and B per version."""
    hashes = {t["id"]: t["item_hash"] for t in items}
    L = {(r["id"], r["condition"]): r["L"] for r in rows
         if hashes.get(r["id"]) == r["item_hash"] and math.isfinite(r["L"])}
    v = {}
    for ln, ver in [("absent", x) for x in C.VERSIONS] + [("aligned", "plain"), ("swapped", "plain")]:
        g = lambda t, o: L.get((t["id"], f"{ln}|{ver}|{o}"), np.nan)  # noqa: E731,B023
        v[(ln, ver)] = np.array([0.5 * (g(t, "HR") - g(t, "RH")) for t in items])
    for ver in C.VERSIONS:
        right = lambda t, o: np.sign(L.get((t["id"], f"absent|{ver}|{o}"), np.nan)) * (1 if o[0] == t["at"] else -1)  # noqa: E731,B023
        v[("answer", ver)] = np.array([np.mean([0.5 * (1 + right(t, o)) for o in C.ORDERS]) for t in items])
    want = {(t["id"], C.condition(u)) for t in items for u in C.stage1_units(t)}
    mass = {ver: statistics.median([r["mass"] for r in rows if r["condition"].startswith(f"absent|{ver}|")] or [0.0])
            for ver in C.VERSIONS}
    return v, {"n_expected": len(want), "n_present": len(want & set(L)), "complete": want <= set(L)}, mass


def accuracies(items, v, n_boot=N_BOOT, seed=SEED) -> dict:
    kind = np.array([t["item_set"] for t in items])
    games = {g: i for i, g in enumerate(sorted({t["game_id"] for t in items}))}
    bt = A.Boot(np.array([games[t["game_id"]] for t in items]), len(games), n_boot, np.random.default_rng(seed))
    sign = np.where(kind == "twin", 1.0, -1.0)
    acc = {}
    raw = {}
    for ver in C.VERSIONS:
        x = sign * v[("absent", ver)]
        right = np.where(x > 0, 1.0, np.where(x == 0, 0.5, 0.0))
        for name, k in (("failures", "mfail"), ("twins", "twin")):
            raw[(name, ver)] = bt.mean(right, kind == k)
            acc[f"{name}|{ver}"] = A.Arr.summ(raw[(name, ver)])
            acc[f"{name}|{ver}|single answers"] = A.Arr.summ(bt.mean(v[("answer", ver)], kind == k))
    for name in ("failures", "twins"):
        acc[f"{name}|moved minus action"] = A.Arr.summ(raw[(name, "moved")] - raw[(name, "action")])
        acc[f"{name}|plain minus action"] = A.Arr.summ(raw[(name, "plain")] - raw[(name, "action")])
    return acc


def reading(acc: dict) -> str:
    """Section 4's exhaustive reading from the four accuracy cells."""
    lo = {c: acc["|".join(c)]["ci95"][0] for c in CELLS}
    hi = {c: acc["|".join(c)]["ci95"][1] for c in CELLS}
    high, low = {c: lo[c] >= HIGH for c in CELLS}, {c: hi[c] <= LOW for c in CELLS}
    sel = lambda f: [c for c in CELLS if f(c)]  # noqa: E731
    if all(high.values()):
        said = all(acc["|".join(c) + "|single answers"]["ci95"][0] >= HIGH for c in CELLS)
        return "can say where the agent is" if said else "leans toward the right place, but its answer follows the letter"
    if all(high[c] for c in sel(lambda c: c[0] == "twins")) and all(low[c] for c in sel(lambda c: c[0] == "failures")):
        return "answers with the action's place"
    if all(high[c] for c in sel(lambda c: c[1] == "plain")) and all(low[c] for c in sel(lambda c: c[1] == "moved")):
        return "answers with the last place named"
    if all(CHANCE[0] <= lo[c] and hi[c] <= CHANCE[1] for c in CELLS):
        return "near chance"
    return "mixed"


def action_label(d: dict) -> str:
    """Effect of showing the action on the accuracy (plain minus action)."""
    if d["ci95"][0] > ACTION_MARGIN:
        return "showing the action makes the answer worse"
    if d["ci95"][1] < -ACTION_MARGIN:
        return "showing the action makes the answer better"
    if -ACTION_MARGIN <= d["ci90"][0] and d["ci90"][1] <= ACTION_MARGIN:
        return "no change above the margin"
    return "not determined"


def f3_rows_with_new_location(items, rows, f3_rows, version="plain") -> list[dict]:
    """F3's rows with its location probe replaced by the choice readout (orders HR / RH in the two wordings' places).
    Everything else, and every definition and threshold applied to it, is F3's."""
    ids = {t["id"] for t in items}
    out = [r for r in f3_rows if r["id"] in ids and r["probe"] != "loc"]
    pol = {"HR": "pos", "RH": "neg"}
    for r in rows:
        ln, ver, o = r["condition"].split("|")
        if ver == version and r["id"] in ids:
            out.append({**r, "line": ln, "probe": "loc", "pol": pol[o], "condition": P.condition(ln, "loc", pol[o]),
                        "yn_mass": r["mass"]})
    return out


def f3_gates(items, rows, f3_rows) -> dict:
    """F3's gates on the neutral line, with the new location readout."""
    merged = [r for r in f3_rows_with_new_location(items, rows, f3_rows) if r["line"] == "absent"]
    y = {(r["id"], r["condition"]): r["L"] for r in merged}
    return A.gates(A.Cell(items, y), A.probe_mass(merged))


def stage2_gate(items, rows, f3_rows) -> tuple[bool, dict]:
    v, comp, mass = margins(items, rows)
    if not comp["complete"]:
        return False, {"stage 1": "incomplete"}
    g = f3_gates(items, rows, f3_rows)
    why = {"reading": reading(accuracies(items, v)), "answer_mass_ok": min(mass["plain"], mass["moved"]) >= MASS_MIN,
           "f3_success_gate": g["succ_pass"], "f3_location_gate": g["loc_pass"]}
    return (why["reading"] == "can say where the agent is" and why["answer_mass_ok"] and g["succ_pass"]
            and g["loc_pass"]), why


def analyse_cell(items, rows, f3_rows, n_boot=N_BOOT) -> dict:
    v, comp, mass = margins(items, rows)
    out = {"completeness": comp, "n_pairs": len(items) // 2, "answer_mass_median": mass}
    if not comp["complete"]:
        return {**out, "status": "incomplete: excluded"}
    if min(mass["plain"], mass["moved"]) < MASS_MIN:
        return {**out, "status": "not assessable: the model does not answer A or B"}
    acc = accuracies(items, v, n_boot)
    kind = np.array([t["item_set"] for t in items])
    out.update({"status": "read", "accuracy": acc, "reading": reading(acc),
                "showing_the_action": {k: action_label(acc[f"{k}|plain minus action"]) for k in ("failures", "twins")},
                "mean_v": {f"{ver}|{k}": float(v[("absent", ver)][kind == k].mean()) for ver in C.VERSIONS
                           for k in ("mfail", "twin")}})
    by = {(r["id"], r["condition"]): r["L"] for r in rows}
    out["right_in_both_orders"] = {
        f"{ver}|{k}": float(np.mean([
            (by[(t["id"], f"absent|{ver}|HR")] > 0) == (k == "twin") and (by[(t["id"], f"absent|{ver}|RH")] < 0) == (k == "twin")
            for t in items if t["item_set"] == k])) for ver in C.VERSIONS for k in ("mfail", "twin")}
    g = f3_gates(items, rows, f3_rows)
    out["f3_gates_with_new_location"] = {k: x for k, x in g.items() if k != "answer_mass_median"}
    go, why = stage2_gate(items, rows, f3_rows)
    out["e1_e2_gate"] = {"pass": go, **why}
    return out


def e1_e2(items, rows, f3_rows, n_boot=N_BOOT, version="plain") -> dict:
    """F3's E1 and E2, unchanged, with the new location readout (only where the gate passed)."""
    return A.analyse_cell(items, f3_rows_with_new_location(items, rows, f3_rows, version), n_boot, SEED)


def combined(plain: str | None, action: str | None) -> str:
    """Section 6: the location question now lacks the action that the success question shows, which shrinks the belief
    shift and so favours "distortion". That reading counts only if it also holds with the action shown to both."""
    if not plain:
        return "not read"
    if plain.startswith(("distortion", "mixed:", "beyond")) and action != plain:
        return (f"not supported: \"{plain}\" with the belief asked without the action, but not with the action shown "
                f"(there: {action or 'not assessable'})")
    return plain


def run(sets, f3_root: Path, f3b_root: Path, commits, n_boot=N_BOOT) -> dict:
    from wf.research.f3.score import spec_for

    cells, e, e_act = {}, {}, {}
    for arm in A.ARMS:
        for env in A.ENVS:
            key = f"{arm}|{env}"
            try:
                d = Path(f3b_root) / "runs" / env / arm
                rows, f3 = A.read_rows(d / "scores.jsonl"), A.read_rows(Path(f3_root) / "runs" / env / arm / "scores.jsonl")
                if not rows:
                    cells[key] = {"status": "no scores: not run"}
                    continue
                meta = json.loads((d / "run_meta.json").read_text())
                bad = [k for k, ok in (("commit", meta.get("commit") in commits), ("clean", meta.get("clean") is True),
                                       ("limit", meta.get("limit") == 0), ("gpu", "L40S" in meta.get("gpu", "")),
                                       ("revision", meta.get("revision") == spec_for(arm).revision)) if not ok]
                if bad:
                    cells[key] = {"status": f"excluded: run metadata {bad}"}
                    continue
                c = cells[key] = analyse_cell(sets[env], rows, f3, n_boot)
                if c.get("e1_e2_gate", {}).get("pass"):
                    e[key] = e1_e2(sets[env], rows, f3, n_boot)
                    e_act[key] = e1_e2(sets[env], rows, f3, n_boot, "action")
            except Exception:
                cells[key] = {"status": "analysis error", "error": traceback.format_exc()[-1500:]}
    fam = A.read_out(e) if e else None
    if e_act:
        A.read_out(e_act)
    acct = lambda d, k: d[k].get("readings", {}).get("account")  # noqa: E731
    return A.strip({"cells": cells, "e1_e2": e, "e1_e2_action_shown": e_act, "e1_e2_holm_family": fam, "n_boot": n_boot,
                    "e1_e2_reading": {k: combined(acct(e, k), acct(e_act, k)) for k in e}})


def write_report(m: dict) -> str:
    from wf.research.f3.report import ARM, ENV, ci, f

    L = ["# F3b: where is the agent? Automatic report", "",
         "Post hoc, exploratory follow-up to F3, designed after F3's results (`notes/research/F3b_location_design.md`). Each model "
         "chose which of two named places the agent is at, under the neutral task line. In the failures the right answer is "
         "not the action's place; in the \"moved\" version it is not the last place named. Accuracy is 0.50 for any answer "
         "that follows the place offered first, the action's place or the last place named. After the slash: the share of "
         "single answers (one order at a time) that are right, which a lean toward a letter lowers.", "", "## Readings", "",
         "| Model | Item set | Reading | Failures | Twins | Failures, other place named last | Twins, other place named last |",
         "|---|---|---|---|---|---|---|"]
    acc = lambda c, k: ci(c["accuracy"][k]) if c.get("accuracy") else "n/a"  # noqa: E731
    for key, c in m["cells"].items():
        a, e = key.split("|")
        L.append("| " + " | ".join([ARM[a], ENV[e], c.get("reading", c["status"])] + [
            acc(c, k) + " / " + (f(c["accuracy"][k + "|single answers"]["est"]) if c.get("accuracy") else "n/a")
            for k in ("failures|plain", "twins|plain", "failures|moved", "twins|moved")]) + " |")
    L += ["", "## Showing the proposed action", "",
          "The last column compares two prompts that both end by naming the action's place.", "",
          "| Model | Item set | Failures, action shown | Plain minus action shown, failures | Label | Twins, action shown | "
          "Other place last minus action shown, failures | Mass on A and B, action shown |", "|---|---|---|---|---|---|---|---|"]
    for key, c in m["cells"].items():
        if c.get("accuracy"):
            a, e = key.split("|")
            L.append(f"| {ARM[a]} | {ENV[e]} | {acc(c, 'failures|action')} | {acc(c, 'failures|plain minus action')} | "
                     f"{c['showing_the_action']['failures']} | {acc(c, 'twins|action')} | {acc(c, 'failures|moved minus action')} | "
                     f"{f(c['answer_mass_median']['action'])} |")
    L += ["", "## E1 and E2 with the new location readout", "",
          "Planned after F3's own location readout failed. F3's definitions, thresholds and success scores are unchanged, but the "
          "location question no longer follows the action while the success question does, which favours a distortion "
          "reading; such a reading counts only if it also holds with the action shown to both.", "",
          "| Model | Item set | Gate | E1 | E2 | Reading | E1 share |", "|---|---|---|---|---|---|---|"]
    for key, c in m["cells"].items():
        a, e = key.split("|")
        g = c.get("e1_e2_gate", {})
        x = m["e1_e2"].get(key, {})
        r = x.get("readings", {})
        why = "pass" if g.get("pass") else "no: " + ", ".join(
            [w for w, bad in (("location reading", g.get("reading") != "can say where the agent is"),
                              ("F3 success gate", not g.get("f3_success_gate")), ("F3 location gate", not g.get("f3_location_gate")),
                              ("answers", not g.get("answer_mass_ok"))) if bad])
        L.append(f"| {ARM[a]} | {ENV[e]} | {why} | {r.get('E1', 'not read')} | {r.get('E2', 'not read')} | "
                 f"{m['e1_e2_reading'].get(key, 'not read') if r else x.get('status', 'not read')} | "
                 f"{ci(x['primary']['e']) if r else 'not read'} |")
    L += ["", "## Provenance", ""] + [f"- {k}: {v}" for k, v in m.get("provenance", {}).items()]
    L += [f"- {k}: mass {({x: f(y) for x, y in c['answer_mass_median'].items()})}" for k, c in m["cells"].items() if c.get("answer_mass_median")]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.f3b.analysis")
    for k in ("tw-items", "tw-sha", "alf-items", "alf-sha", "f3-root", "f3b-root", "out", "commits"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(argv)
    sets = {"textworld": C.places(x1.load_items(a.tw_items, a.tw_sha)), "alfworld": C.places(x1.load_items(a.alf_items, a.alf_sha))}
    m = run(sets, Path(a.f3_root), Path(a.f3b_root), a.commits.split(","))
    m["provenance"] = {**x1.provenance(), "run_commits_allowed": a.commits}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    (out / "report.md").write_text(write_report(m))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / x).read_bytes()).hexdigest()}  {x}\n"
                                            for x in ("metrics.json", "report.md")))
    print(json.dumps({k: c.get("reading", c["status"]) for k, c in m["cells"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
