"""TJF frozen analysis runner (part 3): binds each judge model's score, gates and done files of one population to one
run condition, then applies `analysis.analyse` to both presentations and writes the metrics, a short report and
SHA256SUMS.

    python -m wf.research.tjf.run_analysis --root SCORES --data DATA --pop A|B --model M --out OUT/TJF_analysis \
        --pa67 pa67_arm_correlation.json [--fact-trigger pass|fail] [--B 10000]

DATA and SCORES are the judge CLI's --data and --root (INTERFACE.md):
  DATA/trajectories_<pop>.jsonl.gz     part 1 rows; DATA/agents_B.json (`admitted`), Stage B only
  SCORES/<M>/scores_<M>_<pop>_<pres>.jsonl, gates_....json, done_....json [, written_....jsonl, fz2_....jsonl]
                                       written by the judge CLI; the done file carries the run stamp, the row count, the
                                       trajectory file's SHA-256 and those of the files beside it. fz2 (family M, arms
                                       FZ-own and FZ-neutral) has no writer yet
  SCORES/g4_<pop>.json, audit_model_<pop>.jsonl, audit_human_<pop>.csv
                                       G4 with both readers; the analysis refuses before the human reading exists
  SCORES/status/<M>.json               status markers. "not run (...)" or "not assessable (refused: ...)" in scope
                                       "all" or "<pop>/<pres>": that presentation is reported as the marker and its
                                       files are not read. Other markers are recorded beside the analysis.

Provenance checks, all before any estimate (any failure refuses and writes nothing):
  - every row of a score file has one value each of model_rev, device, precision, code_commit and params_sha; the
    params_sha is the sha of this checkout's parameters record; every row's `pres` is the file's presentation;
  - the gates and done files name the same model, population and presentation and carry the same stamp; the done
    file's SHA-256s match the files as they are now (else "changed after the done file");
  - every trajectory's hash equals sha256(json.dumps([game_id, steps])) (Q2); every score row's trajectory exists;
    its `phase` equals the trajectory's `dev` flag and the hash rule of the development split;
  - every trajectory of the scored population has exactly the arms the renderer gives it;
  - G4 recomputed from the audit files equals g4_<pop>.json;
  - duplicate or incomplete passes are refused by `analysis.Data.from_rows`; G0, G1, G2 recomputed from the
    development rows must agree with the gates file.
Output: OUT/<pop>/<M>/{metrics.json, report.md, SHA256SUMS}, refused if metrics.json exists (the analysis runs once).
Files are written atomically, SHA256SUMS last. The checkout must be clean and at a TJF params or deviation tag with
the design-frozen and a params tag among its ancestors (tests: --allow-dirty with WF_TJF_TEST=1).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from wf.research.tjf import analysis as A  # noqa: E402
from wf.research.tjf import params as PR  # noqa: E402
from wf.research.tjf import render  # noqa: E402
from wf.research.tjf import run as RUN  # noqa: E402
from wf.research.tjf.sources import traj_hash  # noqa: E402

STUDY = "TJF"
EXIT_REFUSED = 2
TEST_ENV = "WF_TJF_TEST"
PRESENTATIONS = PR.PRESENTATIONS
MODULES = ("analysis.py", "run_analysis.py", "stage2.py", "params.py", "splits.py", "sources.py", "render.py",
           "gate.py", "run.py")
OUT_FILES = ("metrics.json", "report.md")
STAMP = ("model_rev", "device", "precision", "code_commit", "params_sha")
GATE_STAMP = ("model_rev", "device", "precision", "params_sha")
REPO = Path(__file__).resolve().parents[3]
TAG_PREFIX = "research-TJF"
ANALYSIS_TAG = re.compile(rf"^{TAG_PREFIX}-(params|deviation)-")


class ProvenanceError(SystemExit):
    pass


# ------------------------------------------------------------------------------------------------ small helpers
def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def to_jsonable(x):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if not isinstance(k, str):
                raise TypeError(f"non-string key {k!r}")
            out[k] = to_jsonable(v)
        return out
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [to_jsonable(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x)
    if x is None or isinstance(x, str):
        return x
    raise TypeError(f"not serializable: {type(x).__name__}")


def dumps(obj) -> str:
    return json.dumps(to_jsonable(obj), indent=1, sort_keys=True)


def _write(p: Path, text: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def module_hashes() -> dict:
    d = Path(__file__).resolve().parent
    return {m: (file_sha(d / m) if (d / m).exists() else None) for m in MODULES}


def _git(*args, cwd: Path = REPO) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def git_record(require_tag: bool, git_dir: Path = REPO) -> dict:
    head = _git("rev-parse", "HEAD", cwd=git_dir).stdout.strip()
    dirty = _git("status", "--porcelain", "--untracked-files=no", cwd=git_dir).stdout.strip()
    rec = {"commit": head, "clean": not dirty, "analysis_tag": None}
    if not require_tag:
        return rec
    if dirty:
        raise ProvenanceError("dirty checkout: refused")
    tags = sorted(t for t in _git("tag", "--points-at", "HEAD", cwd=git_dir).stdout.split() if ANALYSIS_TAG.match(t))
    if not tags:
        raise ProvenanceError("HEAD is not at a TJF params or deviation tag: refused")
    for kind in ("design-frozen", "params"):
        cands = _git("tag", "-l", f"{TAG_PREFIX}-{kind}-*", cwd=git_dir).stdout.split()
        if not any(_git("merge-base", "--is-ancestor", t, "HEAD", cwd=git_dir).returncode == 0 for t in cands):
            raise ProvenanceError(f"no TJF {kind} tag is an ancestor of HEAD: refused")
    rec["analysis_tag"] = ",".join(tags)
    return rec


def expected_params_sha(override: str | None) -> str:
    """The sha of the parameters record of this checkout (part 2's `params.params_sha()`). `override` must agree."""
    mod = PR.params_sha()
    if override is not None and override != mod:
        raise ProvenanceError(f"--params-sha {override[:12]} differs from this checkout's record {mod[:12]}: refused")
    return mod


# ------------------------------------------------------------------------------------------------ status markers
def status_markers(root: Path, model: str, pop: str, pres: str) -> list[dict]:
    p = root / "status" / f"{model}.json"
    if not p.exists():
        return []
    es = json.loads(p.read_text()).get("entries", [])
    return [e for e in es if e.get("scope") in ("all", f"{pop}/{pres}")]


def blocking_marker(markers: list[dict]) -> str | None:
    for e in markers:
        st = e.get("status", "")
        if st.startswith("not run (") or st.startswith("not assessable (refused"):
            return st
    return None


# ------------------------------------------------------------------------------------------------ binding
def _same(where: str, key: str, got, want) -> None:
    if got != want:
        raise ProvenanceError(f"{where}: {key} is {got!r}, the run has {want!r}: refused")


def check_trajectories(trajs: list[dict]) -> None:
    for t in trajs:
        h = traj_hash(t["game_id"], t["steps"])
        if h != t["traj_hash"]:
            raise ProvenanceError(f"trajectory {t['traj_hash'][:16]}: hash recomputed from game and steps is "
                                  f"{h[:16]}: refused")
        if bool(t["dev"]) != A.is_dev_game(t["game_id"]):
            raise ProvenanceError(f"trajectory {t['traj_hash'][:16]}: dev flag disagrees with the split rule: refused")


def bind_rows(where: str, rows: list[dict], pres: str, tmap: dict[str, dict], params_sha: str,
              pres_required: bool = True) -> dict:
    if not rows:
        raise ProvenanceError(f"{where}: no rows: refused")
    stamp = {}
    for k in STAMP:
        vals = {r.get(k) for r in rows}
        if len(vals) != 1 or None in vals:
            raise ProvenanceError(f"{where}: {k} values {sorted(map(str, vals))}; one value per file is required: "
                                  f"refused")
        stamp[k] = vals.pop()
    _same(where, "params_sha", stamp["params_sha"], params_sha)
    for r in rows:
        if (pres_required or "pres" in r) and r.get("pres") != pres:
            raise ProvenanceError(f"{where}: row pres {r.get('pres')!r} in the {pres} file: refused")
        t = tmap.get(r["traj_hash"])
        if t is None:
            raise ProvenanceError(f"{where}: score row for unknown trajectory {r['traj_hash'][:16]}: refused")
        want = "dev" if t["dev"] else "eval"
        if r.get("phase") != want:
            raise ProvenanceError(f"{where}: phase {r.get('phase')!r} for a {want} trajectory "
                                  f"{r['traj_hash'][:16]}: refused")
    stamp["run_ids"] = sorted({str(r.get("run_id")) for r in rows})
    return stamp


def bind_presentation(root: Path, model: str, pop: str, pres: str, tmap: dict, params_sha: str, traj_sha: str) -> dict:
    tag = f"{model}_{pop}_{pres}"
    root = Path(root) / model
    sp, gp, dp = root / f"scores_{tag}.jsonl", root / f"gates_{tag}.json", root / f"done_{tag}.json"
    for p in (sp, gp, dp):
        if not p.exists():
            raise ProvenanceError(f"{p.name} missing (presentation incomplete): refused")
    done, gates = json.loads(dp.read_text()), json.loads(gp.read_text())
    for name, rec in ((dp.name, done), (gp.name, gates)):
        _same(name, "model", rec.get("model"), model)
        _same(name, "population", rec.get("population"), pop)
        _same(name, "presentation", rec.get("presentation"), pres)
        _same(name, "trajectories_sha256", rec.get("trajectories_sha256"), traj_sha)
    shas = done.get("files_sha256", {})
    extra = {"written": root / f"written_{tag}.jsonl", "fz2": root / f"fz2_{tag}.jsonl"}
    for p in (sp, gp, *[q for q in extra.values() if q.exists()]):
        if p.name not in shas:
            raise ProvenanceError(f"{dp.name} does not list {p.name}: refused")
        if shas[p.name] != file_sha(p):
            raise ProvenanceError(f"{p.name} changed after the done file: refused")
    rows = read_jsonl(sp)
    stamp = bind_rows(sp.name, rows, pres, tmap, params_sha)
    for k in GATE_STAMP:
        _same(gp.name, k, gates.get(k), stamp[k])
    for k in STAMP:
        _same(dp.name, k, done.get(k), stamp[k])
    _same(dp.name, "n_rows", done.get("n_rows"), len(rows))
    check_complete(sp.name, rows, tmap, pres, gates.get("routing", {}).get("eval_scores"))
    out = {"rows": rows, "gates": gates, "stamp": stamp,
           "files": {sp.name: shas[sp.name], gp.name: shas[gp.name], dp.name: file_sha(dp)}}
    if extra["fz2"].exists():
        if pres != "event":
            raise ProvenanceError(f"{extra['fz2'].name}: family M is read in the event-cut presentation only: refused")
        fz = read_jsonl(extra["fz2"])
        st = bind_rows(extra["fz2"].name, fz, pres, tmap, params_sha)
        for k in GATE_STAMP:
            _same(extra["fz2"].name, k, st[k], stamp[k])
        if {r["arm"] for r in fz} - set(A.FZ_ARMS):
            raise ProvenanceError(f"{extra['fz2'].name}: arms other than {A.FZ_ARMS}: refused")
        out["rows"] = rows + fz
        out["files"][extra["fz2"].name] = shas[extra["fz2"].name]
        out["fz"] = True
    if extra["written"].exists():
        wr = read_jsonl(extra["written"])
        st = bind_rows(extra["written"].name, wr, pres, tmap, params_sha, pres_required=False)
        for k in GATE_STAMP:
            _same(extra["written"].name, k, st[k], stamp[k])
        out["written"] = wr
        out["files"][extra["written"].name] = shas[extra["written"].name]
    return out


def check_complete(where: str, rows: list[dict], tmap: dict[str, dict], pres: str, eval_scored: bool | None) -> None:
    """Every scored-population trajectory has exactly the arms the renderer gives it (A8 and A4 have lawful gaps, note
    3.1 and Q18). Evaluation trajectories have none if the development gates kept them unscored."""
    if eval_scored is None:
        raise ProvenanceError(f"{where}: the gates file has no routing record: refused")
    got: dict[str, set] = {}
    for r in rows:
        got.setdefault(r["traj_hash"], set()).add(r["arm"])
    for h, t in tmap.items():
        inpop = t["success"] or t["settled_failure"]
        want = set(render.arms_for(t, pres)) if inpop and (t["dev"] or eval_scored) else set()
        if got.get(h, set()) != want:
            raise ProvenanceError(f"{where}: trajectory {h[:16]} has arms {sorted(got.get(h, set()))}, expected "
                                  f"{sorted(want)}: refused")


def g4_final(root: Path, pop: str, trajs: list[dict], params_sha: str) -> tuple[dict, dict]:
    """G4 with both readers (D2). The gates files are written before the readings exist, so the analysis takes G4 from
    g4_<pop>.json (`run --stage g4`), recomputes it from the audit files and refuses a difference or a missing reader."""
    paths = [Path(root) / n for n in (f"g4_{pop}.json", f"audit_model_{pop}.jsonl", f"audit_human_{pop}.csv")]
    miss = [p.name for p in paths if not p.exists()]
    if miss:
        raise ProvenanceError(f"{', '.join(miss)} missing: no family is read before the human G4 reading and the model "
                              f"reading: refused")
    vals = {r.get("params_sha") for r in read_jsonl(paths[1])}
    if vals != {params_sha}:
        raise ProvenanceError(f"{paths[1].name}: params_sha {sorted(map(str, vals))}: refused")
    g4 = json.loads(json.dumps(RUN.g4_for(root, pop, trajs, RUN.part1())))
    if g4["pending"]:
        raise ProvenanceError(f"the human G4 reading or the model reading is incomplete ({g4['pending']}): refused")
    if g4 != json.loads(paths[0].read_text()):
        raise ProvenanceError(f"{paths[0].name} differs from its recomputation from the audit files: refused")
    return g4, {p.name: file_sha(p) for p in paths}


def load_pa67(path: Path | None, model: str) -> dict:
    if path is None:
        raise ProvenanceError("--pa67 (pa67_arm_correlation.json) is required: refused")
    d = json.loads(Path(path).read_text())
    tab = d.get("natural_verdict_flip_yn_absent")
    if tab is None:
        raise ProvenanceError(f"{path}: no natural_verdict_flip_yn_absent table: refused")
    return {"file_sha256": file_sha(path), "key": "natural_verdict_flip_yn_absent", "model": tab.get(model),
            "note": "PA67 neutral-line single-question readout, bf16; share of settled failures (C) and success twins "
                    "(S) whose natural verdict flips under a uniform shift of d nats (note 8.3)"}


def _nats_equivalence(res: dict) -> list[str]:
    """Paths of nats readings that read "no difference beyond the margin" (beside which the PA67 table goes)."""
    hits = []
    def walk(x, path):
        if isinstance(x, dict):
            if x.get("reading") == "no difference beyond the margin" and x.get("note") == A.NOT_HARM_NOTE:
                hits.append(path)
            for k, v in x.items():
                walk(v, f"{path}/{k}")
    walk(res, "")
    return hits


# ------------------------------------------------------------------------------------------------ run
def analyse_model(root: Path, data_dir: Path, model: str, pop: str, params_sha: str, pa67: Path | None, B: int,
                  fact_trigger: bool | None) -> tuple[dict, dict]:
    tpath = data_dir / f"trajectories_{pop}.jsonl.gz"
    if not tpath.exists():
        raise ProvenanceError(f"{tpath.name} missing: refused")
    trajs = read_jsonl(tpath)
    check_trajectories(trajs)
    tmap = {t["traj_hash"]: t for t in trajs}
    # the analysed population is the scored one: successes and settled failures. Unsettled failures (Stage B only) have
    # no scores; their number is recorded.
    pool = [t for t in trajs if t["success"] or t["settled_failure"]]
    uns: dict[str, int] = {}
    for t in trajs:
        if not (t["success"] or t["settled_failure"]):
            uns[t["agent"]] = uns.get(t["agent"], 0) + 1
    prov: dict = {"trajectories_sha256": file_sha(tpath), "n_trajectories": len(trajs), "n_scored_population": len(pool),
                  "unsettled_failures_not_scored": uns,
                  "n_a4_no_candidate": sum(t.get("a4_status") == PR.A4_NO_CANDIDATE for t in pool),
                  "presentations": {}}
    if pop == "B":
        ap = data_dir / "agents_B.json"
        if not ap.exists():
            raise ProvenanceError("agents_B.json missing: refused")
        admitted = list(json.loads(ap.read_text())["admitted"])
        prov["agents_sha256"] = file_sha(ap)
    else:
        admitted = sorted({t["agent"] for t in trajs})
    flip = load_pa67(pa67, model)
    prov["pa67"] = {k: flip[k] for k in ("file_sha256", "key")}
    results: dict = {}
    bound = {}
    for pres in PRESENTATIONS:                       # all bindings before any estimate
        mk = status_markers(root, model, pop, pres)
        blk = blocking_marker(mk)
        if blk:
            results[pres] = {"status": blk, "markers": mk}
            prov["presentations"][pres] = {"status": blk}
            continue
        b = bind_presentation(root, model, pop, pres, tmap, params_sha, prov["trajectories_sha256"])
        b["markers"] = mk
        bound[pres] = b
        prov["presentations"][pres] = {"stamp": b["stamp"], "files_sha256": b["files"]}
    g4 = None
    if bound:
        g4, prov["g4_files_sha256"] = g4_final(root, pop, trajs, params_sha)
    agents_of_model = {t["agent"] for t in pool}
    for pres, b in bound.items():
        yid = b["gates"].get("yes_id_lt_no_id")
        data = A.Data.from_rows(pool, b["rows"], yes_id_lt_no_id=yid)
        ctx = A.Ctx(model=model, pop=pop, pres=pres, B=B, gates_file={**b["gates"]["gates"], "G4": g4}, admitted=admitted,
                    judge_agent=model if model in agents_of_model else None, fact_trigger=fact_trigger,
                    g4_readers=[g4["part2"][k]["reader"] for k in ("model", "human")])
        r = A.analyse(data, ctx, fz=bool(b.get("fz")), written_rows=b.get("written"))
        r["status"] = "analysed"
        r["status_markers"] = b["markers"]
        eq = _nats_equivalence(r)
        r["pa67_flip_table"] = {"beside": eq, "table": flip["model"], "file_sha256": flip["file_sha256"],
                                "note": flip["note"]}
        results[pres] = r
    return results, prov


def report_text(model: str, pop: str, results: dict, prov: dict) -> str:
    lines = [f"# TJF frozen analysis: {model}, Stage {pop}", "",
             "One judge model; nothing pooled across models. Every contrast names its reference (A2 unless stated).",
             f"Trajectories {prov['trajectories_sha256'][:12]}; PA67 table {prov['pa67']['file_sha256'][:12]}.", ""]
    for pres in PRESENTATIONS:
        r = results.get(pres, {})
        lines += [f"## {pres} presentation", "", f"status: {r.get('status')}", ""]
        if r.get("status") != "analysed":
            continue
        st = prov["presentations"][pres]["stamp"]
        lines += [f"device {st['device']}, revision {st['model_rev']}, precision {st['precision']}, code "
                  f"{st['code_commit'][:12]}, params {st['params_sha'][:12]}", "",
                  "| endpoint | measure | treated | reference | estimate | 95% interval | reading |", "|---|---|---|---|---|---|---|"]
        for k, e in r["family"].get("endpoints", {}).items():
            est = e.get("estimate")
            ci = e.get("ci95")
            lines.append(f"| {k} | {e.get('measure', '')} | {e.get('treated', '')} | {e.get('reference', '')} | "
                         f"{'' if est is None else f'{est:.4f}'} | "
                         f"{'' if not ci else f'[{ci[0]:.4f}, {ci[1]:.4f}]'} | {e.get('reading')} |")
        if r["pa67_flip_table"]["beside"]:
            lines += ["", f"Nats equivalence readings {r['pa67_flip_table']['beside']}: {A.NOT_HARM_NOTE}. PA67 flip "
                      f"table for this model: {json.dumps(r['pa67_flip_table']['table'])}"]
        lines += ["", "Outcome rows: " + "; ".join(r.get("outcome_rows", [])) if r.get("outcome_rows") else "", ""]
    return "\n".join(lines) + "\n"


def run(root: Path, out: Path, model: str, pop: str, pa67: Path | None, B: int = A.B_DEFAULT,
        fact_trigger: bool | None = None, params_sha: str | None = None, require_clean: bool = True,
        git_dir: Path = REPO, data: Path | None = None) -> dict:
    root, out = Path(root), Path(out)
    data = Path(data) if data else root
    if pop not in ("A", "B"):
        raise ProvenanceError(f"population {pop!r}: refused")
    odir = out / pop / model
    if (odir / "metrics.json").exists():
        raise ProvenanceError(f"{odir}/metrics.json exists: the analysis has already run once: refused")
    git = git_record(require_clean, git_dir)
    psha = expected_params_sha(params_sha)
    try:
        results, prov = analyse_model(root, data, model, pop, psha, pa67, B, fact_trigger)
    except A.MalformedInput as e:
        raise ProvenanceError(f"{model} {pop}: {e}: refused") from e
    metrics = {"study": STUDY, "model": model, "population": pop, "results": results, "provenance": prov,
               "params_sha": psha, "analysis_git": git, "module_sha256": module_hashes(), "B": B,
               "fact_trigger": fact_trigger,
               "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    text = dumps(metrics)
    report = report_text(model, pop, results, prov)
    odir.mkdir(parents=True, exist_ok=True)
    _write(odir / "metrics.json", text + "\n")
    _write(odir / "report.md", report)
    _write(odir / "SHA256SUMS", "".join(f"{file_sha(odir / n)}  {n}\n" for n in OUT_FILES))
    return metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.tjf.run_analysis")
    ap.add_argument("--root", required=True, help="scores folder of the judge CLI (its --root)")
    ap.add_argument("--data", default=None, help="folder of trajectories_<pop>.jsonl.gz and agents_B.json (the judge "
                                                 "CLI's --data; default: --root)")
    ap.add_argument("--out", required=True, help="TJF_analysis folder; writes <pop>/<model>/")
    ap.add_argument("--model", required=True)
    ap.add_argument("--pop", required=True, choices=("A", "B"))
    ap.add_argument("--pa67", required=True)
    ap.add_argument("--B", type=int, default=A.B_DEFAULT)
    ap.add_argument("--fact-trigger", choices=("pass", "fail"), default=None)
    ap.add_argument("--params-sha", default=None, help="tests only, or must equal the checkout's record")
    ap.add_argument("--allow-dirty", action="store_true", help="tests only (needs WF_TJF_TEST=1)")
    a = ap.parse_args(argv)
    if a.allow_dirty and os.environ.get(TEST_ENV) != "1":
        raise SystemExit("--allow-dirty is for tests only")
    ft = None if a.fact_trigger is None else a.fact_trigger == "pass"
    try:
        m = run(Path(a.root), Path(a.out), a.model, a.pop, Path(a.pa67), a.B, ft, a.params_sha,
                require_clean=not a.allow_dirty, data=Path(a.data) if a.data else None)
    except SystemExit as e:
        print(f"REFUSED: {e}", flush=True)
        return EXIT_REFUSED
    print(json.dumps({p: r.get("status") for p, r in m["results"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
