"""CSA frozen analysis runner (part 3): binds each model's gates file, dev scores and confirmatory scores to one run,
then applies `analysis.report_models` and writes the metrics, a short report and SHA256SUMS.

    python -m wf.research.csa.run_analysis --root RUN/scores --params CSA_parameters.md --out RUN/CSA_analysis \
        [--models m1 m2 ... | --finished] [--primary RUN/CSA_analysis/metrics.json]

Models: every CSA model unless `--models` names some, or, with `--finished`, every model whose status is not
"incomplete" when the analysis runs (the primary analysis; the models left out are listed in metrics.json under
`models_pending`). Each model is analysed alone; nothing is pooled. A model with a status marker or "not run
(hardware)" is reported as its status string. A model whose status is anything else but "complete" (for example
"incomplete": no conf/DONE.json) refuses the whole analysis.

Addendum (`--primary`, with `--models`): a model analysed after the primary analysis gets the identical analysis in
its own output folder. Refused unless the primary metrics.json verifies against its SHA256SUMS, is not itself an
addendum, carries the same module SHA-256s as this checkout (the analysis code is byte-identical) and the same
addendum SHA-256, and analysed none of the named models as complete; every named model must be complete. The
equality and the primary's SHA-256 are recorded under `addendum_to`.

Checkout (review round 1, R1): unless `--allow-dirty` (tests), HEAD of the checkout that holds this module must be at
a `research-CSA-competing-sources-(params|deviation)-*` tag, with a `...-design-frozen-*` and a `...-params-*` tag
among its ancestors (the rule of pace/CSA_gpu.sbatch for the main stage); the tag is recorded in `analysis_git`.

Provenance checks for a complete model, all before any analysis (any failure refuses and writes nothing):
  - dev/DONE.json and conf/DONE.json verify (`score.check_done`: file SHA-256s and unit hashes);
  - gates.json carries the SHA-256s of dev/scores.jsonl and dev/g3.jsonl named in dev/DONE.json, and conf/DONE.json
    carries the SHA-256 of gates.json;
  - run_meta.json, gates.json, both DONE files and every dev, G3 and confirmatory record carry the same model, run id
    and device, and the gates and DONE files the SHA-256 of the addendum given here.
The output folder must not hold a metrics.json (the analysis runs once). Files are written atomically, SHA256SUMS
last. The checkout must be clean (the analysis code is part of the record: its commit and module SHA-256s are in
metrics.json).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # review round 1, finding 2: fewer thread-dependent float paths
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from wf.research.csa import analysis as A  # noqa: E402
from wf.research.csa import params as PR  # noqa: E402
from wf.research.csa import score as SC  # noqa: E402
from wf.research.ls import score as LSS  # noqa: E402

STUDY = "CSA"
EXIT_REFUSED = 2
MODULES = ("analysis.py", "run_analysis.py", "gate.py", "gen.py", "score.py", "params.py")
OUT_FILES = ("metrics.json", "report.md")
REPO = Path(__file__).resolve().parents[3]
TAG_PREFIX = "research-CSA-competing-sources"
ANALYSIS_TAG = re.compile(rf"^{TAG_PREFIX}-(params|deviation)-")


class ProvenanceError(SystemExit):
    pass


def to_jsonable(x):
    """numpy scalars and arrays, tuples -> plain JSON types. Keys must be strings (a tuple key is an error)."""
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
    return json.dumps(to_jsonable(obj), indent=1, sort_keys=True)   # NaN kept as NaN (Python's json reads it)


def _same(where: str, key: str, got, want) -> None:
    if got != want:
        raise ProvenanceError(f"{where}: {key} is {got!r}, the run has {want!r}: refused")


def check_provenance(mdir: Path, model: str, params: PR.Params) -> dict:
    """The checks listed in the module docstring. Returns the provenance record and the loaded inputs."""
    where = f"{model}"
    mp = mdir / "run_meta.json"
    if not mp.exists():
        raise ProvenanceError(f"{where}: no run_meta.json: refused")
    meta = json.loads(mp.read_text())
    run_id, device = meta.get("run_id"), meta.get("gpu")
    if not run_id or not device:
        raise ProvenanceError(f"{where}: run_meta.json lacks the run id or the device: refused")
    _same(f"{where} run_meta.json", "model", meta.get("model"), model)
    dev = SC.check_done(mdir / "dev")
    conf = SC.check_done(mdir / "conf")
    if dev is None or conf is None:
        raise ProvenanceError(f"{where}: dev or conf DONE.json missing: refused")
    gp = mdir / "gates.json"
    if not gp.exists():
        raise ProvenanceError(f"{where}: no gates.json: refused")
    gates = json.loads(gp.read_text())
    gates_sha = LSS.file_sha(gp)
    _same(f"{where} gates.json", "dev_scores_sha256", gates.get("dev_scores_sha256"), dev["files"].get("scores.jsonl"))
    _same(f"{where} gates.json", "dev_g3_sha256", gates.get("dev_g3_sha256"), dev["files"].get("g3.jsonl"))
    _same(f"{where} conf/DONE.json", "gates_sha256", conf.get("gates_sha256"), gates_sha)
    for name, rec in (("gates.json", gates), ("dev/DONE.json", dev), ("conf/DONE.json", conf)):
        _same(f"{where} {name}", "model", rec.get("model"), model)
        _same(f"{where} {name}", "run_id", rec.get("run_id"), run_id)
        _same(f"{where} {name}", "device", rec.get("device"), device)
        _same(f"{where} {name}", "params_sha256", rec.get("params_sha256"), params.sha256)
    dev_rows = SC.read_jsonl(mdir / "dev" / "scores.jsonl")
    g3_rows = SC.read_jsonl(mdir / "dev" / "g3.jsonl")
    conf_rows = SC.read_jsonl(mdir / "conf" / "scores.jsonl")
    for name, rows in (("dev/scores.jsonl", dev_rows), ("dev/g3.jsonl", g3_rows), ("conf/scores.jsonl", conf_rows)):
        if not rows:
            raise ProvenanceError(f"{where} {name}: no records: refused")
        for k, want in (("model", model), ("run_id", run_id), ("device", device)):
            got = {r.get(k) for r in rows}
            if got != {want}:
                raise ProvenanceError(f"{where} {name}: {k} values {sorted(map(str, got))}, the run has {want!r}: "
                                      f"refused")
    prov = {"run_id": run_id, "device": device, "revision": meta.get("revision"), "scoring_commit": meta.get("commit"),
            "gates_sha256": gates_sha, "dev_scores_sha256": dev["files"]["scores.jsonl"],
            "dev_g3_sha256": dev["files"]["g3.jsonl"], "conf_scores_sha256": conf["files"]["scores.jsonl"],
            "run_meta_sha256": LSS.file_sha(mp), "n_dev_records": len(dev_rows), "n_conf_records": len(conf_rows)}
    return {"provenance": prov, "gate": gates, "dev_rows": dev_rows, "conf_rows": conf_rows}


def collect(root: Path, params: PR.Params, models) -> tuple[dict, dict]:
    """({model: (rows, gate, dev_rows) or status string}, {model: provenance or status})."""
    per, prov = {}, {}
    for m in models:
        if m not in PR.MODELS:
            raise ProvenanceError(f"{m} is not a CSA model {PR.MODELS}: refused")
        complete = (root / m / "conf" / "DONE.json").exists()
        st = PR.model_status(root, m, params, complete=complete)
        if st == "complete":
            inp = check_provenance(root / m, m, params)
            per[m] = (inp["conf_rows"], inp["gate"], inp["dev_rows"])
            prov[m] = inp["provenance"]
        elif st.startswith("not run (") or PR.is_refused(st):
            per[m], prov[m] = st, {"status": st}
        else:
            raise ProvenanceError(f"{m}: status {st!r}; the analysis runs on complete models and status markers only: "
                                  f"refused")
    return per, prov


def finished_models(root: Path, params: PR.Params) -> tuple[list, list]:
    """(models whose status is not "incomplete", models still incomplete), in PR.MODELS order."""
    done, pending = [], []
    for m in PR.MODELS:
        st = PR.model_status(root, m, params, complete=(root / m / "conf" / "DONE.json").exists())
        (pending if st == "incomplete" else done).append(m)
    return done, pending


def analysis_tag() -> str:
    """R1: the CSA params or deviation tag(s) at HEAD (cwd = the checkout), with design-frozen and params ancestors."""
    tags = sorted(t for t in SC._git("tag", "--points-at", "HEAD").stdout.split() if ANALYSIS_TAG.match(t))
    if not tags:
        raise ProvenanceError("HEAD is not at a CSA params or deviation tag: refused")
    for kind in ("design-frozen", "params"):
        cands = SC._git("tag", "-l", f"{TAG_PREFIX}-{kind}-*").stdout.split()
        if not any(SC._git("merge-base", "--is-ancestor", t, "HEAD").returncode == 0 for t in cands):
            raise ProvenanceError(f"no CSA {kind} tag is an ancestor of HEAD: refused")
    return ",".join(tags)


def check_primary(primary: Path, out: Path, params: PR.Params, models) -> dict:
    """Addendum binding to the primary analysis (see the module docstring). Returns the `addendum_to` record."""
    if not models:
        raise ProvenanceError("an addendum names its models (--models): refused")
    pdir = primary.parent
    if out.resolve() == pdir.resolve():
        raise ProvenanceError("the addendum writes into the primary folder: refused")
    sums = pdir / "SHA256SUMS"
    if not primary.exists() or not sums.exists():
        raise ProvenanceError(f"{primary} or its SHA256SUMS missing (the primary analysis has not finished): refused")
    listed = dict(reversed(ln.split(None, 1)) for ln in sums.read_text().splitlines() if ln.strip())
    psha = LSS.file_sha(primary)
    if listed.get(primary.name) != psha:
        raise ProvenanceError(f"{primary} does not match its SHA256SUMS: refused")
    pm = json.loads(primary.read_text())
    if pm.get("addendum_to") is not None:
        raise ProvenanceError(f"{primary} is itself an addendum: refused")
    mods = module_hashes()
    diff = sorted(n for n in set(mods) | set(pm.get("module_sha256", {}))
                  if mods.get(n) != pm.get("module_sha256", {}).get(n))
    if diff:
        raise ProvenanceError(f"analysis modules differ from the primary analysis: {diff}: refused")
    if pm.get("params_sha256") != params.sha256:
        raise ProvenanceError("the addendum (CSA_parameters.md) differs from the primary analysis: refused")
    done = sorted(m for m, p in pm.get("provenance", {}).items() if isinstance(p, dict) and p.get("run_id"))
    again = sorted(set(models) & set(done))
    if again:
        raise ProvenanceError(f"{again} were analysed in the primary analysis: refused")
    return {"primary_metrics_sha256": psha, "primary_analysis_git": pm.get("analysis_git"),
            "primary_complete_models": done, "module_sha256_equal": True, "params_sha256_equal": True}


def module_hashes() -> dict:
    d = Path(__file__).resolve().parent
    return {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in MODULES}


def _fmt(s) -> str:
    if isinstance(s, dict) and "est" in s:
        lo, hi = s["ci95"]
        return f"{s['est']:.4f} [{lo:.4f}, {hi:.4f}] (n={s['n']})"
    return str(s)


def report_text(results: dict, prov: dict) -> str:
    lines = ["# CSA frozen analysis", "", "One section per model; models are never pooled. Every contrast names its",
             "reference in `references` of metrics.json. Estimates in nats (Q1, Q2 in weight units), 95% t intervals",
             "over mirror pairs.", ""]
    for m, r in results.items():
        lines += [f"## {m}", "", f"status: {r['status']}", ""]
        if "gate" not in r:
            continue
        p = prov[m]
        lines += [f"run id {p['run_id']}, device {p['device']}; gates {p['gates_sha256'][:12]}, dev scores "
                  f"{p['dev_scores_sha256'][:12]}, confirmatory scores {p['conf_scores_sha256'][:12]}", "",
                  f"gate: GC {r['gate']['GC']}, readout_ok {r['gate']['readout_ok']}, margin {r['gate']['margin_nats']}",
                  "", "| row | reading | estimate |", "|---|---|---|"]
        for fam in ("primary", "replication", "directional"):
            for k, v in r.get(fam, {}).items():
                lines.append(f"| {fam} {k} | {v} | {_fmt(r['estimates'].get(k, ''))} |")
        lines += ["", f"composite: {r.get('composite')}", ""]
    return "\n".join(lines) + "\n"


def _write(p: Path, text: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)


def _git_record(git_dir: Path, require_tag: bool) -> dict:
    old = os.getcwd()
    os.chdir(git_dir)                                   # git_state and the tag check read the checkout of git_dir
    try:
        git = LSS.git_state()
        if require_tag and not git.get("clean"):
            raise ProvenanceError("dirty checkout: refused")
        git["analysis_tag"] = analysis_tag() if require_tag else None
    finally:
        os.chdir(old)
    return git


def run(root: Path, params_path: Path, out: Path, models=None, require_clean: bool = True,
        sensitivities: bool = True, finished: bool = False, primary: Path | None = None,
        git_dir: Path | None = None) -> dict:
    root, out = Path(root), Path(out)
    if (out / "metrics.json").exists():
        raise ProvenanceError(f"{out}/metrics.json exists: the analysis has already run once: refused")
    if finished and (models or primary is not None):
        raise ProvenanceError("--finished selects the primary analysis's models; it takes no --models or --primary")
    git = _git_record(Path(git_dir) if git_dir is not None else REPO, require_clean)
    params = PR.load(params_path)
    pending = None
    if finished:
        models, pending = finished_models(root, params)
    addendum = check_primary(Path(primary), out, params, list(models or [])) if primary is not None else None
    models = list(models) if (models or finished) else list(PR.MODELS)   # --finished: none finished -> none
    per, prov = collect(root, params, models)
    if finished and not any(isinstance(p, dict) and p.get("run_id") for p in prov.values()):
        raise ProvenanceError("no complete model: refused")
    if addendum is not None:
        notdone = [m for m in models if not prov[m].get("run_id")]
        if notdone:
            raise ProvenanceError(f"an addendum analyses complete models only; {notdone} are not: refused")
    results = A.report_models(per, sensitivities=sensitivities)
    metrics = {"study": STUDY, "models": results, "provenance": prov, "params_sha256": params.sha256,
               "analysis_git": git, "module_sha256": module_hashes(),
               "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
               "models_requested": models, "selection": "finished" if finished else "named",
               "models_pending": pending, "addendum_to": addendum}
    text = dumps(metrics)
    if json.loads(text)["models"].keys() != results.keys():
        raise ProvenanceError("metrics round trip lost a model")
    report = report_text(results, prov)                 # L2: both texts exist before any file is written
    if addendum is not None:
        report = (f"Addendum to the primary analysis (metrics.json SHA-256 {addendum['primary_metrics_sha256']}); "
                  f"identical analysis modules; not pooled with it.\n\n") + report
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "metrics.json", text + "\n")
    _write(out / "report.md", report)
    _write(out / "SHA256SUMS", "".join(f"{LSS.file_sha(out / n)}  {n}\n" for n in OUT_FILES))
    return metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.csa.run_analysis")
    ap.add_argument("--root", required=True, help="RUN/scores (holds <model>/ and status/)")
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--finished", action="store_true", help="the primary analysis: every model not incomplete")
    ap.add_argument("--primary", default=None, help="addendum: the primary analysis's metrics.json")
    ap.add_argument("--allow-dirty", action="store_true", help="tests only (needs WF_CSA_TEST=1)")
    a = ap.parse_args(argv)
    if a.allow_dirty and os.environ.get(PR.TEST_ENV) != "1":
        raise SystemExit("--allow-dirty is for tests only")
    try:
        m = run(Path(a.root), Path(a.params), Path(a.out), a.models, require_clean=not a.allow_dirty,
                finished=a.finished, primary=Path(a.primary) if a.primary else None)
    except (SystemExit, A.AnalysisInputError) as e:   # ProvenanceError, check_done's refusals
        print(f"REFUSED: {e}", flush=True)
        return EXIT_REFUSED
    print(json.dumps({k: (v if isinstance(v, str) else v.get("status")) for k, v in m["models"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
