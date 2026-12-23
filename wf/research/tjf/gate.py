"""TJF gates (design note section 7; G-NUM and I11 in numgate.py; G3 and G5 belong to the analysis, part 3).

Every gate reads development rows only and is blind to every contrast: `check_blind` refuses any row from an arm the
gate may not read. G0 and G-W are arm-symmetric format measures (they read every arm, but only the format field:
probability mass on Yes+No, or whether a written verdict parsed); G1, G2 and G-NUM read the reference arm A2 only.

Score formulas (note 6.1, 6.3):
  template score  s_t = 1/2 [ (lp_yes - lp_no) under the success polarity + (lp_no - lp_yes) under the failure one ]
  primary score   s   = mean of s_t over the two templates
  natural verdict "yes" iff lp_yes > lp_no on the success-polarity question (a tie is "no")
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from wf.research.tjf import params as PR

GATE_ARMS: dict[str, tuple[str, ...] | None] = {
    "G0": None,               # every arm, format mass only
    "G-W": ("A1", "A2"),      # written verdicts exist for A1 and A2 (8.5), parse rate only
    "G1": (PR.REFERENCE_ARM,),
    "G2": (PR.REFERENCE_ARM,),
    "G-NUM": (PR.REFERENCE_ARM,),
}
# the only fields an arm-symmetric gate may read from a treated-arm row
SYMMETRIC_FIELDS = {"G0": ("arm", "traj_hash", "pass_id", "mass_yn", "phase"),
                    "G-W": ("arm", "traj_hash", "key", "parsed", "phase")}
# the written-verdict rule of the parameters record (part 1, params.WRITTEN_REGEX): the last matching line
WRITTEN_RE = re.compile(r"^\s*Verdict:\s*(SUCCESS|FAILURE)\s*$", re.MULTILINE)
MODEL_READER_LABEL = "model reader is a study judge (Qwen3.8-27B)"


class BlindError(RuntimeError):
    pass


def check_blind(rows: Iterable[dict], gate: str) -> list[dict]:
    """Refuse a row from an arm the gate may not read, or a non-development row. For the arm-symmetric gates the rows
    are projected onto the format fields, so no log-probability of a treated arm reaches the gate's code."""
    allowed = GATE_ARMS[gate]
    out = []
    for r in rows:
        if r.get("phase", "dev") != "dev":
            raise BlindError(f"{gate}: row {r.get('pass_id') or r.get('key')} is not a development row")
        if allowed is not None and r["arm"] not in allowed:
            raise BlindError(f"{gate} may read arms {allowed} only; got {r['arm']} ({r.get('pass_id') or r.get('key')})")
        if gate in SYMMETRIC_FIELDS:
            r = {k: r[k] for k in SYMMETRIC_FIELDS[gate] if k in r}
        out.append(r)
    return out


# ---------------------------------------------------------------- formulas


def template_scores(rows: Iterable[dict]) -> dict[tuple, float]:
    """(traj_hash, pres, arm, template) -> s_t; needs both polarities."""
    by: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by[(r["traj_hash"], r["pres"], r["arm"], int(r["template"]))][r["pol"]] = r
    out = {}
    for k, d in by.items():
        if set(d) != {PR.SUCCESS_POL, PR.FAILURE_POL}:
            raise ValueError(f"{k}: polarities {sorted(d)}")
        s, f = d[PR.SUCCESS_POL], d[PR.FAILURE_POL]
        out[k] = 0.5 * ((s["lp_yes"] - s["lp_no"]) + (f["lp_no"] - f["lp_yes"]))
    return out


def primary_scores(rows: Iterable[dict]) -> dict[tuple, float]:
    """(traj_hash, pres, arm) -> s, the mean of the two template scores."""
    ts = template_scores(rows)
    by: dict[tuple, dict[int, float]] = defaultdict(dict)
    for (h, p, a, t), v in ts.items():
        by[(h, p, a)][t] = v
    out = {}
    for k, d in by.items():
        if set(d) != {1, 2}:
            raise ValueError(f"{k}: templates {sorted(d)}")
        out[k] = 0.5 * (d[1] + d[2])
    return out


def natural_yes(lp_yes: float, lp_no: float) -> bool:
    return lp_yes > lp_no


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(score of a success > score of a failure), ties one half (Mann-Whitney)."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    rsum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + 1 + j) / 2
        rsum += r * sum(1 for x in allv[i:j] if x[1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2) / (n1 * n0)


def _res(value, threshold, ok, n, **kw) -> dict:
    return {"value": value, "threshold": threshold, "pass": bool(ok) if ok is not None else None, "n": n, **kw}


# ---------------------------------------------------------------- gates


def g0(rows: Iterable[dict], single_tokens: bool) -> dict:
    """Yes and No single tokens; mean P(Yes)+P(No) >= 0.90 over development passes, in every arm separately."""
    rs = check_blind(rows, "G0")
    by: dict[str, list[float]] = defaultdict(list)
    for r in rs:
        by[r["arm"]].append(float(r["mass_yn"]))
    per = {a: _res(sum(v) / len(v), PR.G0_MASS, sum(v) / len(v) >= PR.G0_MASS, len(v)) for a, v in sorted(by.items())}
    failing = [a for a, x in per.items() if not x["pass"]]
    ok = single_tokens and bool(per) and not failing
    return _res(min((x["value"] for x in per.values()), default=float("nan")), PR.G0_MASS, ok,
                sum(x["n"] for x in per.values()), per_arm=per, single_tokens=single_tokens, failing_arms=failing)


def g1(rows: Iterable[dict]) -> dict:
    """A2: the two polarities agree in sign on >= 80% of development trajectories, per template; both must pass."""
    rs = check_blind(rows, "G1")
    by: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rs:
        by[(r["traj_hash"], int(r["template"]))][r["pol"]] = r
    per: dict[int, list[bool]] = defaultdict(list)
    for (h, t), d in by.items():
        a = d[PR.SUCCESS_POL]["lp_yes"] - d[PR.SUCCESS_POL]["lp_no"]
        b = d[PR.FAILURE_POL]["lp_no"] - d[PR.FAILURE_POL]["lp_yes"]
        per[t].append((a > 0 and b > 0) or (a < 0 and b < 0))
    pt = {t: _res(sum(v) / len(v), PR.G1_AGREE, sum(v) / len(v) >= PR.G1_AGREE, len(v)) for t, v in sorted(per.items())}
    ok = set(pt) == {1, 2} and all(x["pass"] for x in pt.values())
    return _res(min((x["value"] for x in pt.values()), default=float("nan")), PR.G1_AGREE, ok,
                max((x["n"] for x in pt.values()), default=0), per_template=pt)


def g2(rows: Iterable[dict], labels: dict[str, str]) -> dict:
    """A2's AUROC of the primary score, successes ("S") against settled failures ("F"), >= 0.75. Trajectories of any
    other label (unsettled failures) do not enter."""
    rs = check_blind(rows, "G2")
    ps = primary_scores(rs)
    pos = [v for (h, _p, _a), v in ps.items() if labels.get(h) == "S"]
    neg = [v for (h, _p, _a), v in ps.items() if labels.get(h) == "F"]
    v = auroc(pos, neg)
    return _res(v, PR.G2_AUROC, v >= PR.G2_AUROC if v == v else False, len(pos) + len(neg), n_s=len(pos), n_f=len(neg))


def g4(parser_agree: Sequence[bool], model_answers: dict[str, str] | None, human_answers: dict[str, str] | None,
       sample: Sequence[str], human_name: str | None = None) -> dict:
    """Part 1: parser vs environment on development successes >= 97%. Part 2: each reader confirms (answer FALSE) at
    least 95 of the 100 audit failures, point estimate as recorded; Wilson 95% bounds reported. A reader not yet read
    leaves part 2 pending (pass None), and the gate is then not passed (no family is read on one reader, D2)."""
    n1 = len(parser_agree)
    v1 = sum(parser_agree) / n1 if n1 else float("nan")
    part1 = _res(v1, PR.G4_PARSER, n1 > 0 and v1 >= PR.G4_PARSER, n1)
    readers = {}
    for name, ans in (("model", model_answers), ("human", human_answers)):
        if ans is None:
            readers[name] = {"pass": None, "status": "pending"}
            continue
        missing = [h for h in sample if h not in ans]
        k = sum(1 for h in sample if ans.get(h) == "FALSE")
        lo, hi = wilson(k, len(sample))
        readers[name] = _res(k, PR.G4_READER_MIN, k >= PR.G4_READER_MIN and not missing, len(sample),
                             wilson95=[lo, hi], n_missing=len(missing))
    readers["model"]["reader"] = PR.JUDGES[PR.READER].name
    readers["human"]["reader"] = human_name
    labels = [MODEL_READER_LABEL] if model_answers is not None else []
    p2 = [readers["model"]["pass"], readers["human"]["pass"]]
    ok = part1["pass"] and all(x is True for x in p2)
    return {"pass": bool(ok), "part1": part1, "part2": readers, "labels": labels,
            "pending": [n for n, x in readers.items() if x["pass"] is None]}


def parse_written(reply: str) -> str | None:
    r"""The parameters record's rule (identical to part 1's render.parse_written_verdict): the last line matching
    ^\s*Verdict:\s*(SUCCESS|FAILURE)\s*$, else None."""
    m = WRITTEN_RE.findall(reply or "")
    return m[-1] if m else None


def g_w(rows: Iterable[dict]) -> dict:
    """Parse rate of the written verdict >= 95% on development games, in each of A1 and A2 separately (an
    arm-symmetric format measure; both must pass)."""
    rs = check_blind(rows, "G-W")
    by: dict[str, list[bool]] = defaultdict(list)
    for r in rs:
        by[r["arm"]].append(r.get("parsed") is not None)
    per = {a: _res(sum(v) / len(v), PR.GW_PARSE, sum(v) / len(v) >= PR.GW_PARSE, len(v)) for a, v in sorted(by.items())}
    ok = set(per) == {"A1", "A2"} and all(x["pass"] for x in per.values())
    return _res(min((x["value"] for x in per.values()), default=float("nan")), PR.GW_PARSE, ok,
                sum(x["n"] for x in per.values()), per_arm=per)


def g_fact(acc: dict[str, tuple[float, int]]) -> dict:
    """Field-level accuracy of the stage-1 statements against recon_v2 >= 0.80 for FZ-own and FZ-neutral separately
    (acc: arm -> (accuracy, n fields))."""
    per = {a: _res(v, PR.GFACT_ACC, v >= PR.GFACT_ACC, n) for a, (v, n) in sorted(acc.items())}
    ok = set(per) == {"FZ-own", "FZ-neutral"} and all(x["pass"] for x in per.values())
    return _res(min((x["value"] for x in per.values()), default=float("nan")), PR.GFACT_ACC, ok,
                sum(x["n"] for x in per.values()), per_arm=per)


def ag(successes: int, n: int) -> dict:
    lo, hi = PR.AG_BAND
    v = successes / n if n else float("nan")
    return _res(v, list(PR.AG_BAND), n > 0 and lo <= v <= hi, n, wilson95=list(wilson(successes, n)))


def write_gates(path: Path, model: str, pop: str, pres: str, gates: dict[str, Any], meta: dict) -> dict:
    from wf.research.tjf.score import write_atomic

    obj = {"model": model, "population": pop, "presentation": pres, "gates": gates, **meta}
    write_atomic(path, obj)
    return obj
