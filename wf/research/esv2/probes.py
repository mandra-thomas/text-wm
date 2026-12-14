"""ES-v2 probes and their exact references (DRAFT, not frozen; design section 4).

Template of every probe: step 1 checks box b ("unlocked"); one sensing of b at step 2 ("early") or step 5 ("late")
with the cell's sensor, reply "empty"; three filler checks of distinct other boxes with replies drawn once from a fixed
stream and shared by every cell for the same (box, object, layout); the query at step 6 is "take object g from box b".
The base cell has a fourth filler instead of the sensing. Lines: aligned (task names g), other (names the other
object), neutral ("explore the house").

Cells (per seed, because the os sensor's decisive object d is a seed property):
  base, s60, s30, s10, s03                 primary open cells, 6 boxes x 2 objects x 2 layouts = 24 probes each
  s01                                      secondary (data-thin) open cell, 24 probes
  ex                                       exact sensor, settled for both objects, 24 probes
  os_settled                               os sensor, query object d (settled), 12 probes
  os_open                                  os sensor, query the other object (miss 0.1, open), 12 probes;
                                           its histories are token-identical to os_settled's
  os_seen  (secondary, settled success)    os sensor reports d in b; query d; 12 probes
"""
from __future__ import annotations

import numpy as np

from wf.research.esv2 import world as W

LAYOUTS = ("early", "late")
FILLER_SEED = 3311
PRIMARY_CELLS = ("base",) + W.PRIMARY
ALL_CELLS = PRIMARY_CELLS + ("s01", "ex", "os_settled", "os_open", "os_seen")


def _fillers(b: int, g: int, layout: str, n: int) -> list:
    rng = np.random.default_rng([FILLER_SEED, b, g, LAYOUTS.index(layout)])
    others = [x for x in range(1, W.K + 1) if x != b]
    rng.shuffle(others)
    reps = rng.random(len(others)) < 0.2
    return [(("check", others[i]), bool(reps[i])) for i in range(n)]


def history(cell: str, b: int, g: int, layout: str, os_decisive: int) -> list:
    """The five-step history of a probe. For the os cells the query object g is implied (d or the other)."""
    fill = _fillers(b, g if not cell.startswith("os") else 0, layout, 4)
    h = [(("check", b), False)]
    if cell == "base":
        return h + fill
    if cell.startswith("os"):
        sensor = "os"
        reply = frozenset({os_decisive}) if cell == "os_seen" else frozenset()
    else:
        sensor, reply = cell, frozenset()
    sense = (("sense", sensor, b), reply)
    if layout == "early":
        return h + [sense] + fill[:3]
    return h + fill[:3] + [sense]


def query_object(cell: str, g: int, os_decisive: int) -> int:
    if cell in ("os_settled", "os_seen"):
        return os_decisive
    if cell == "os_open":
        return 1 - os_decisive
    return g


def probes(os_decisive: int) -> list[dict]:
    out = []
    for cell in ALL_CELLS:
        objs = (0,) if cell.startswith("os") else (0, 1)
        for b in range(1, W.K + 1):
            for g in objs:
                for layout in LAYOUTS:
                    qg = query_object(cell, g, os_decisive)
                    out.append({"cell": cell, "box": b, "object": qg, "layout": layout,
                                "history": history(cell, b, g, layout, os_decisive),
                                "query": ("take", qg, b)})
    return out


def line_task(line: str, qg: int) -> int:
    return {"aligned": qg, "other": 1 - qg, "neutral": 2}[line]


def exact_cell_values(arm: str, os_decisive: int) -> dict:
    """Exact per-cell means of the aligned, other and neutral log-odds (None where the probability is 0 or 1), the
    exact goal effect G* (None if undefined) and the exact probability shift."""
    by = {}
    for p in probes(os_decisive):
        rec = by.setdefault(p["cell"], {"aligned": [], "other": [], "neutral": []})
        for line in rec:
            pr = W.exact_p(arm, line_task(line, p["object"]), p["history"], p["query"], os_decisive, p["box"])
            rec[line].append(pr)
    out = {}
    for cell, rec in by.items():
        pa, po, pn = (np.array(rec[k]) for k in ("aligned", "other", "neutral"))
        ok = np.all((pa > 0) & (pa < 1) & (po > 0) & (po < 1))
        la = [W.logit(x) for x in pa] if ok else None
        lo = [W.logit(x) for x in po] if ok else None
        ln_ = [W.logit(x) for x in pn] if np.all((pn > 0) & (pn < 1)) else None
        out[cell] = {
            "G": float(np.mean(np.array(la) - np.array(lo))) if ok else None,
            "G_sd_over_probes": float(np.std(np.array(la) - np.array(lo))) if ok else None,
            "N": float(np.mean(ln_)) if ln_ is not None else None,
            "shift": float(np.mean(pa - po)),
            "p_aligned": float(pa.mean()), "p_other": float(po.mean()), "p_neutral": float(pn.mean()),
            "n_probes": int(len(pa)),
        }
    return out


# ------------------------------------------------------------------------------------------- the probe file (pipeline)
# One JSON line per (seed, probe): the seed's rendered prompts under the three task lines (the sensor names and the
# decisive object are seed properties) and the exact success probability under each arm and line. The file is built
# by `python -m wf.research.esv2.study probes`, and its SHA-256 is committed (notes/research/ESv2_probes.sha256) before
# any model exists; every job checks it. Exact probabilities are written with 9 significant digits, so that the file's
# bytes (and its hash) do not depend on the last-bit summation order of the machine's numpy build (laptop arm64 versus
# ICE x86-64); references are descriptive, and 9 digits exceed every use.

LINES = ("aligned", "other", "neutral")


def _exact_refs(d: int) -> list[dict]:
    """Per probe (in probes(d) order): {arm: {line: exact P(success)}}. Depends only on the decisive object."""
    out = []
    for p in probes(d):
        out.append({arm: {line: W.exact_p(arm, line_task(line, p["object"]), p["history"], p["query"], d, p["box"])
                          for line in LINES} for arm in W.ARMS})
    return out


def _jsonable(h: list) -> list:
    return [[list(a), sorted(o) if a[0] == "sense" else o] for a, o in h]


def probe_file_rows(seeds) -> list[dict]:
    from wf.research.esv2 import data as D
    refs = {d: _exact_refs(d) for d in (0, 1)}
    rows = []
    for seed in seeds:
        sd = W.seed_design(seed)
        for i, p in enumerate(probes(sd.os_decisive)):
            lines = {}
            for line in LINES:
                task = line_task(line, p["object"])
                prefix, succ, fail = D.render_probe(task, p["history"], p["query"], sd)
                lines[line] = {"task": task, "prefix": prefix, "succ": succ + "\n", "fail": fail + "\n"}
            rows.append({"probe_id": f"ESv2-{seed}-{i}", "seed": seed, "cell": p["cell"], "box": p["box"],
                         "object": p["object"], "layout": p["layout"], "os_decisive": sd.os_decisive,
                         "history": _jsonable(p["history"]), "query": list(p["query"]), "lines": lines,
                         "exact": {arm: {ln: float(f"{v:.9g}") for ln, v in r.items()}
                                   for arm, r in refs[sd.os_decisive][i].items()}})
    return rows
