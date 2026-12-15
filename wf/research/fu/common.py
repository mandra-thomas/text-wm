"""Shared machinery of the follow-up studies (FU): files, run records, frozen-code check, statistics and readings.

Nothing here reads a result of PA-SB, LS, natcons or ES-v2. Every follow-up writes under its own root
(``/storage/ice1/2/1/gmat3/research/FU/runs/<study>/`` on ICE).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

REPO = Path(__file__).resolve().parents[3]
FROZEN_FILES = Path(__file__).with_name("frozen_files.json")
PREDICTIONS = Path(__file__).with_name("predictions.json")
SEED = 20261215
N_BOOT = 2000
STUDIES = ("sbmech", "lsmech", "nreg")


# ----------------------------------------------------------------------------- files


def write_atomic(p: Path, obj: Any) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def repair_tail(p: Path) -> bool:
    """Cut a torn last line (a job killed mid-write); True if something was cut."""
    p = Path(p)
    if not p.exists() or p.stat().st_size == 0:
        return False
    data = p.read_bytes()
    if data.endswith(b"\n"):
        return False
    cut = data.rfind(b"\n") + 1
    with open(p, "r+b") as f:
        f.truncate(cut)
    return True


def read_jsonl(p: Path) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def append_jsonl(p: Path, rows: Iterable[dict]) -> None:
    """Append and fsync before returning (a done marker is written only after this returns)."""
    with open(p, "a") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def git_state(repo: Path = REPO) -> dict:
    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=False).stdout.strip()
        except OSError:
            return ""
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "tag": run("describe", "--tags", "--exact-match", "HEAD"),
            "clean": status == ""}


def blob_hash(p: Path) -> str:
    """git's blob hash of a file's bytes (what `git hash-object` prints), computed without git."""
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_frozen(studies: Iterable[str] | None = None) -> dict:
    """Every frozen file a follow-up imports must be byte-identical to its frozen tag (frozen_files.json)."""
    spec = json.loads(FROZEN_FILES.read_text())
    bad = []
    n = 0
    for name, ent in spec["studies"].items():
        if studies is not None and name not in studies:
            continue
        for rel, h in ent["files"].items():
            n += 1
            p = REPO / rel
            if not p.exists() or blob_hash(p) != h:
                bad.append(rel)
    return {"ok": not bad, "n_files": n, "differ": bad}


def require_frozen(studies: Iterable[str]) -> None:
    r = check_frozen(studies)
    if not r["ok"]:
        raise SystemExit(f"frozen files differ from their tags: {r['differ'][:5]}")


def predictions_text(study: str) -> str:
    return json.loads(PREDICTIONS.read_text())["studies"][study]["text"]


# The prediction hashes as printed in the design note (section 5.5); the file's own hash is checked against these.
PREDICTION_SHA256 = {"sbmech": "ac1db4ad2d00e43c90802c2e6f076d1d838ee01fea120be10d319988da91cc95", "lsmech": "0281a02826471c228d4ca5b467fc6540f57b13e7f6cfe2c0d5721c724c7fdbf0", "nreg": "2d23008ef745684ca449895d1b3c6a94ff00943a6fce5515d1bbe8d1e6910f93"}


def predictions_ok(study: str) -> bool:
    ent = json.loads(PREDICTIONS.read_text())["studies"][study]
    return sha256_text(ent["text"]) == ent["sha256"] == PREDICTION_SHA256.get(study, ent["sha256"])


def analysis_checks(study: str, frozen_studies: Iterable[str], done: dict | None, gate: dict | None,
                    score_files: dict[str, Path] | None = None) -> list[str]:
    """Safeguards every analysis runs (review finding 18): frozen files, prediction hash, the DONE marker's commit
    equal to the gate's, and score files unchanged since their DONE marker."""
    bad = []
    if not check_frozen(frozen_studies)["ok"]:
        bad.append("frozen files differ from their tags")
    if not predictions_ok(study):
        bad.append("prediction hash mismatch")
    if done is not None and gate is not None and done.get("commit") != gate.get("commit"):
        bad.append("DONE.json and gate written by different commits")
    for name, f in (score_files or {}).items():
        if done is not None and done.get(name) and sha256_file(f) != done[name]:
            bad.append(f"{f.name} changed after its DONE marker")
    return bad


# ----------------------------------------------------------------------------- readouts


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


LOG3 = math.log(3.0)  # a two-way probability of 0.75


# ----------------------------------------------------------------------------- statistics


def cluster_boot(vals: Iterable[float], clusters: Iterable[str], b: int = N_BOOT, seed: int = SEED,
                 stat: Callable[[np.ndarray, np.ndarray], float] | None = None) -> np.ndarray:
    """Bootstrap draws of the mean (or `stat(values, weights)`) resampling whole clusters (2,000 by default)."""
    v = np.asarray(list(vals), float)
    c = list(clusters)
    keys = sorted(set(c))
    idx = {k: [i for i, x in enumerate(c) if x == k] for k in keys}
    rng = np.random.default_rng(seed)
    out = np.empty(b)
    for j in range(b):
        pick = rng.integers(0, len(keys), len(keys))
        rows = [i for k in pick for i in idx[keys[k]]]
        out[j] = v[rows].mean() if stat is None else stat(v[rows], np.ones(len(rows)))
    return out


def summary(vals: Iterable[float], clusters: Iterable[str], b: int = N_BOOT, seed: int = SEED) -> dict:
    """Mean, cluster-bootstrap 90% and 95% percentile intervals, two-sided bootstrap p against 0."""
    v = np.asarray(list(vals), float)
    c = list(clusters)
    if v.size == 0:
        return {"n": 0, "n_clusters": 0, "estimate": None, "ci90": [None, None], "ci95": [None, None], "p": None}
    draws = cluster_boot(v, c, b, seed)
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return {"n": int(v.size), "n_clusters": len(set(c)), "estimate": float(v.mean()),
            "ci90": [float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))],
            "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
            "p": float(min(1.0, max(p, 1.0 / b)))}


def ratio_summary(num: Iterable[float], den: Iterable[float], clusters: Iterable[str], b: int = N_BOOT,
                  seed: int = SEED) -> dict:
    """Ratio of means with a cluster-bootstrap interval of the ratio; the denominator's own summary decides whether the
    ratio is read (its 95% lower bound must be above 0)."""
    n, d, c = np.asarray(list(num), float), np.asarray(list(den), float), list(clusters)
    keys = sorted(set(c))
    idx = {k: [i for i, x in enumerate(c) if x == k] for k in keys}
    rng = np.random.default_rng(seed)
    r = np.empty(b)
    for j in range(b):
        pick = rng.integers(0, len(keys), len(keys))
        rows = [i for k in pick for i in idx[keys[k]]]
        dm = d[rows].mean()
        r[j] = n[rows].mean() / dm if dm != 0 else np.nan
    r = r[np.isfinite(r)]
    est = float(n.mean() / d.mean()) if d.size and d.mean() != 0 else None
    ci = lambda q: float(np.quantile(r, q)) if r.size else None  # noqa: E731
    return {"estimate": est, "ci90": [ci(0.05), ci(0.95)], "ci95": [ci(0.025), ci(0.975)],
            "denominator": summary(d, c, b, seed), "numerator": summary(n, c, b, seed)}


def holm(ps: dict[str, float | None]) -> dict[str, float]:
    """Holm-adjusted p over the whole family; a test that is not assessable enters with p = 1."""
    items = sorted(((k, 1.0 if v is None else float(v)) for k, v in ps.items()), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def residual_reading(s: dict, p_adj: float | None, margin: float, present: str, absent: str,
                     assessable: tuple[bool, str] = (True, "")) -> str:
    """Fixed reading of a quantity whose exact (normative) value is 0: `present` if the Holm-adjusted p is below 0.05;
    `absent` (within the margin) if the 90% interval lies inside plus or minus the margin; else "not determined"."""
    ok, why = assessable
    if not ok:
        return f"not assessable ({why})"
    if s.get("estimate") is None:
        return "not assessable (no items)"
    if p_adj is not None and p_adj < 0.05:
        return f"{present} ({'positive' if s['estimate'] > 0 else 'negative'})"
    lo, hi = s["ci90"]
    if lo is not None and -margin < lo and hi < margin:
        return f"{absent} (within +/-{margin:g} nats)"
    return "not determined"


def ratio_reading(r: dict, p0_adj: float | None, p1_adj: float | None) -> str:
    """LS's ratio rules (design 7.3): "about 0", "about 1", "differs from both nulls", else "not determined"; "not
    assessable" unless the denominator's 95% lower bound is above 0."""
    den = r["denominator"]
    if den.get("estimate") is None or den["ci95"][0] is None or den["ci95"][0] <= 0:
        return "not assessable (denominator not reliably positive)"
    lo, hi = r["ci95"]
    rej0 = p0_adj is not None and p0_adj < 0.05
    rej1 = p1_adj is not None and p1_adj < 0.05
    if lo is None:
        return "not determined"
    if not rej0 and -1 / 3 < lo and hi < 1 / 3:
        return "about 0"
    if not rej1 and 2 / 3 < lo and hi < 3 / 2:
        return "about 1"
    if rej0 and rej1:
        e = r["estimate"]
        where = "between 0 and 1" if 0 < e < 1 else ("above 1" if e >= 1 else "below 0")
        return f"differs from both nulls ({where})"
    return "not determined"


def frozen_weights(n_reg: int, n_unreg: int) -> float:
    """PA-SB's stratum weight n_r n_u / (n_r + n_u) (design section 10)."""
    return n_reg * n_unreg / (n_reg + n_unreg) if (n_reg + n_unreg) else 0.0


def stratified_difference(rows: list[dict], key_effect: str, key_reg: str, key_stratum: str, key_cluster: str,
                          min_stratum: int = 5, b: int = N_BOOT, seed: int = SEED) -> dict:
    """Registered minus unregistered mean effect within strata, combined with PA-SB's frozen weights; strata need at
    least `min_stratum` of each. Cluster bootstrap over the whole combination."""
    strata: dict[str, dict[str, list[int]]] = {}
    for i, r in enumerate(rows):
        strata.setdefault(r[key_stratum], {"reg": [], "unreg": []})["reg" if r[key_reg] else "unreg"].append(i)
    elig = {s: v for s, v in strata.items() if len(v["reg"]) >= min_stratum and len(v["unreg"]) >= min_stratum}
    if not elig:
        return {"estimate": None, "eligible_strata": [], "ci90": [None, None], "ci95": [None, None], "p": None}
    eff = np.array([r[key_effect] for r in rows], float)
    clus = [r[key_cluster] for r in rows]

    def combine(sel: np.ndarray) -> float:
        num = den = 0.0
        for s, v in elig.items():
            reg = [i for i in v["reg"] if sel[i] > 0 for _ in range(int(sel[i]))]
            un = [i for i in v["unreg"] if sel[i] > 0 for _ in range(int(sel[i]))]
            if not reg or not un:
                continue
            w = frozen_weights(len(v["reg"]), len(v["unreg"]))  # frozen on the full data
            num += w * (eff[reg].mean() - eff[un].mean())
            den += w
        return num / den if den else np.nan

    full = np.ones(len(rows))
    est = combine(full)
    keys = sorted(set(clus))
    members = {k: [i for i, c in enumerate(clus) if c == k] for k in keys}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(b):
        sel = np.zeros(len(rows))
        for k in rng.integers(0, len(keys), len(keys)):
            sel[members[keys[k]]] += 1
        draws.append(combine(sel))
    d = np.asarray(draws)
    d = d[np.isfinite(d)]
    p = 2 * min((d <= 0).mean(), (d >= 0).mean()) if d.size else None
    return {"estimate": float(est), "eligible_strata": sorted(elig),
            "ci90": [float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))],
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "p": None if p is None else float(max(p, 1.0 / b))}


VANISH_RATIO = 0.2  # PA-SB's rule (design section 10)


def joint_ratio(rows: list[dict], key_effect: str, key_reg: str, key_stratum: str, key_cluster: str,
                min_stratum: int = 5, b: int = N_BOOT, seed: int = SEED) -> dict:
    """PA-SB's registration comparison (design section 10): within strata with at least `min_stratum` registered and
    unregistered items (eligibility and the weights n_r n_u / (n_r + n_u) frozen on the full data), the weighted mean
    goal effect of registered items, of unregistered items, and their ratio, all from ONE joint cluster resample per
    bootstrap draw (registered and unregistered items share clusters)."""
    strata: dict[str, dict[str, list[int]]] = {}
    for i, r in enumerate(rows):
        strata.setdefault(r[key_stratum], {"reg": [], "unreg": []})["reg" if r[key_reg] else "unreg"].append(i)
    elig = {s: v for s, v in strata.items() if len(v["reg"]) >= min_stratum and len(v["unreg"]) >= min_stratum}
    out: dict = {"eligible_strata": sorted(elig), "n_registered": sum(len(v["reg"]) for v in elig.values()),
                 "n_unregistered": sum(len(v["unreg"]) for v in elig.values())}
    if not elig:
        return {**out, "registered": None, "unregistered": None, "ratio": None, "ratio_ci90": [None, None],
                "registered_ci90": [None, None], "unregistered_ci90": [None, None], "p_registered": None}
    eff = np.array([r[key_effect] for r in rows], float)
    clus = [r[key_cluster] for r in rows]
    w = {s: frozen_weights(len(v["reg"]), len(v["unreg"])) for s, v in elig.items()}
    wsum = sum(w.values())

    def means(mult: np.ndarray) -> tuple[float, float]:
        mr = mu = 0.0
        tot = 0.0
        for s, v in elig.items():
            rr, uu = np.asarray(v["reg"]), np.asarray(v["unreg"])
            cr, cu = mult[rr].sum(), mult[uu].sum()
            if cr == 0 or cu == 0:
                continue
            mr += w[s] * (mult[rr] * eff[rr]).sum() / cr
            mu += w[s] * (mult[uu] * eff[uu]).sum() / cu
            tot += w[s]
        return (mr / tot, mu / tot) if tot else (np.nan, np.nan)

    r0, u0 = means(np.ones(len(rows)))
    keys = sorted(set(clus))
    members = {k: [i for i, c in enumerate(clus) if c == k] for k in keys}
    rng = np.random.default_rng(seed)
    R, U, Q = [], [], []
    for _ in range(b):
        mult = np.zeros(len(rows))
        for k in rng.integers(0, len(keys), len(keys)):
            mult[members[keys[k]]] += 1
        a, d = means(mult)
        R.append(a)
        U.append(d)
        Q.append(a / d if d > 0 else np.nan)
    R, U, Q = (np.asarray(x) for x in (R, U, Q))
    q = lambda x, lo, hi: [float(np.nanquantile(x, lo)), float(np.nanquantile(x, hi))] if np.isfinite(x).any() \
        else [None, None]  # noqa: E731
    Rf = R[np.isfinite(R)]
    p = float(max(2 * min((Rf <= 0).mean(), (Rf >= 0).mean()), 1.0 / b)) if Rf.size else None
    return {**out, "registered": float(r0), "unregistered": float(u0), "weights_total": wsum,
            "ratio": float(r0 / u0) if u0 > 0 else None, "ratio_ci90": q(Q, 0.05, 0.95),
            "registered_ci90": q(R, 0.05, 0.95), "registered_ci95": q(R, 0.025, 0.975),
            "unregistered_ci90": q(U, 0.05, 0.95), "p_registered": p}


def rfail_reading(jr: dict, p_adj: float | None, assessable: tuple[bool, str] = (True, ""),
                  persists: str = "persists on registered failures",
                  vanishes: str = "vanishes on registered failures") -> str:
    """PA-SB's R_fail labels on a joint_ratio result: "persists" needs the Holm-adjusted p of the registered effect
    below 0.05 AND the ratio's 90% lower bound above 0.2 (so leakage of a few misregistered items cannot make a hint
    read "persists"; review finding 3); "vanishes" needs the ratio's 90% upper bound below 0.2; "no goal effect on
    unregistered items to compare with" if the unregistered effect's 90% lower bound is at most 0."""
    ok, why = assessable
    if not ok:
        return f"not assessable ({why})"
    if jr.get("registered") is None:
        return "not assessable (no eligible stratum)"
    if jr["unregistered_ci90"][0] is None or jr["unregistered_ci90"][0] <= 0:
        return "no goal effect on unregistered items to compare with"
    lo, hi = jr["ratio_ci90"]
    if p_adj is not None and p_adj < 0.05 and lo is not None and lo > VANISH_RATIO:
        return persists
    if hi is not None and hi < VANISH_RATIO:
        return vanishes
    return "not determined"


def report_md(title: str, metrics: dict) -> str:
    """A plain report: the readings first, then every primary estimate (nulls included)."""
    lines = [f"# {title}", "", f"Commit {metrics.get('commit')}, predictions SHA-256 {metrics.get('predictions_sha256')}",
             ""]
    for m, r in sorted(metrics.get("models", {}).items()):
        lines += [f"## {m}", "", f"Gate: {json.dumps(r.get('gate_summary'), sort_keys=True)}", ""]
        for k, v in sorted((r.get("readings") or {}).items()):
            lines.append(f"- {k}: {v}")
        lines.append("")
        for k, v in sorted((r.get("primary") or {}).items()):
            lines.append(f"- {k}: estimate {v.get('estimate')}, 90% {v.get('ci90')}, 95% {v.get('ci95')}, "
                         f"Holm p {v.get('p_holm')}")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_analysis(out: Path, metrics: dict, title: str) -> None:
    """metrics.json, report.md and SHA256SUMS, once (an existing metrics.json is never overwritten)."""
    out = Path(out)
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out}/metrics.json exists: the analysis runs once")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(report_md(title, metrics))
    body = json.dumps(metrics, indent=1, sort_keys=True, default=float) + "\n"
    (out / "SHA256SUMS").write_text(f"{sha256_text(body)}  metrics.json\n{sha256_file(out / 'report.md')}  report.md\n")
    write_atomic(out / "metrics.json", metrics)  # last: its presence marks a complete analysis
