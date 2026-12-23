"""CLI for the frozen exploratory paired training forecast audit.

From a checkout containing the pinned git objects, run
python code/pb_audit.py --archive-root /path/to/research_2026-12 --output /new/directory
Append --verify-only for input integrity and eligibility without opening score fields.
"""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import scipy

import pb_analysis as stats
import pb_inputs as src
from pb_inputs import ARMS, WORLDS, SEEDS, STUDY, require, verified, close


def portable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def encode(d):
    return json.dumps(d, allow_nan=False, sort_keys=True, default=portable,
                      separators=(",", ":")).encode()+b"\n"


def atomic(path, data):
    """Use a hard link to install a fully written file without replacing another run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    try:
        os.link(f.name, path)
    except FileExistsError:
        require(path.read_bytes() == data, f"existing artifact differs: {path.name}")
    finally:
        Path(f.name).unlink()


def write_json(path, d):
    data = encode(d)
    atomic(path, gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def binding(allowed):
    import matplotlib
    plan = src.BUNDLE/"plans/PB_PLAN.md"
    verified(plan.read_bytes(), src.PLAN, "frozen plan")
    code = {file.name: sha256(file.read_bytes()).hexdigest()
            for file in sorted(Path(__file__).parent.glob("pb_*.py"))}
    return dict(code=code, plan=src.PLAN, manifests=src.MANIFESTS, allowed=allowed, probes=src.PROBES,
                public=src.PUBLIC, seeds=SEEDS, arms=ARMS, worlds=WORLDS, roles=src.ROLES,
                python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                matplotlib=matplotlib.__version__)


def hashes(out):
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n"
                   for p in sorted(out.rglob("*")) if p.is_file() and p != out/"SHA256SUMS").encode()


def prepare(out, bind):
    file = out/"inputs.json"
    require(not out.exists() or file.exists() or not any(out.iterdir()), "unbound output directory")
    write_json(file, bind)
    if (out/"SHA256SUMS").exists():
        require(hashes(out) == (out/"SHA256SUMS").read_bytes(), "completed output drift")
        return True
    return False


def checkpoint(path, key, payload=None):
    if payload is not None:
        blob = dict(key=key, payload=payload)
        write_json(path, dict(data=blob, sha256=sha256(encode(blob)).hexdigest()))
    record = src.decode(gzip.decompress(path.read_bytes()))
    data = record["data"]
    verified(encode(data), record["sha256"], "checkpoint")
    require(data["key"] == key, "checkpoint binding")
    return data["payload"]


def diagnostics(mass, straddles):
    quantiles = np.quantile(mass, [0., .05, .25, .50, .75, .95, 1.])
    return dict(rows=mass.size, straddles=int(straddles.sum()), mass_mean=mass.mean(),
                mass_min_p05_p25_median_p75_p95_max=quantiles)


def read_block(root, allowed, w, s, selected, universe):
    raw, diag = [], {}
    for a in ARMS:
        name = STUDY[a]+"/"+src.relative(w, a, s)
        b = verified((root/name).read_bytes(), allowed[name], name)
        try:
            val, mass, straddles = src.scores(b, selected, universe)
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{name}: {e}") from e
        raw.append(val)
        diag[a] = diagnostics(mass, straddles)
    return np.stack(raw, axis=1), diag


def collect(root, out, bind, worlds, universe, public):
    """Reproduce every historical level globally before new contrasts or checkpoints."""
    fingerprint = sha256(encode(bind)).hexdigest()
    observed, pending, reproduction, diag = {}, {}, {}, {}
    for w in WORLDS:
        items = list(worlds[w].values())
        refs = stats.references(items)
        shifts = []
        diag[w] = {}
        for s in SEEDS:
            file = out/"blocks"/f"{w}_seed{s}.json.gz"
            key = dict(inputs=fingerprint, world=w, seed=s)
            if file.exists():
                payload = checkpoint(file, key)
                shift, d = np.array(payload["raw_neutral_shifts"]), payload["diagnostics"]
            else:
                raw, d = read_block(root, bind["allowed"], w, s, worlds[w], universe[w])
                shift = raw[..., :2]-raw[..., 2:3]
                pending[w, s] = (file, key, raw)
            require(shift.shape == (900, 4, 2) and np.isfinite(shift).all(), "checkpoint shape")
            shifts.append(shift)
            diag[w][s] = d
        obs = np.stack(shifts)
        x = stats.excess(obs, refs)
        reproduction.update(stats.reproduce(x, stats.dimensions(items)["length"], w, public))
        observed[w] = obs, x
    require(sum(d["rows"] for by_seed in diag.values() for by_arm in by_seed.values()
                for d in by_arm.values()) == 259200, "selected row total")
    require(len(reproduction) == 56, "historical level count")
    for (w, s), (file, key, raw) in pending.items():
        shifts = stats.read_shifts(raw, stats.references(list(worlds[w].values())))
        close(shifts, observed[w][0][SEEDS.index(s)], "checkpoint shifts")
        checkpoint(file, key, dict(raw_neutral_shifts=shifts, diagnostics=diag[w][s]))
    return observed, reproduction, diag


def groups(d):
    length = d["length"]
    yield "all", length >= 0
    yield "nonempty", length > 0
    for key, n in (("length", 6), ("band", 3)):
        for j in range(n):
            yield f"{key}{j}", d[key] == j


def analyze(worlds, observed):
    dims, loss, results, by_seed, plot = {}, {}, {}, {}, {}
    for w in WORLDS:
        items = list(worlds[w].values())
        shifts, x = observed[w]
        dims[w] = stats.dimensions(items)
        comps, forecasts = stats.prediction(items, dims[w])
        q = stats.quantities(shifts, x, comps)
        y = q["excess.named_other.interaction"]
        loss[w] = stats.losses(y, forecasts)
        cells, by_seed[w] = {}, {}
        for key, mask in groups(dims[w]):
            require(mask.any(), "empty marginal group")
            dist, by_seed[w][key] = stats.summarize(q, mask)
            cells[key] = dict(count=int(mask.sum()), movement=dist,
                              loss=stats.aggregate([loss[w]], [mask]))
        joints = {}
        for l in range(6):
            for b in range(3):
                take = (dims[w]["length"] == l) & (dims[w]["band"] == b)
                joints[f"{l}|{b}"] = dict(count=int(take.sum()),
                                          prediction=forecasts["length_band"][take][0] if take.any() else None)
        results[w] = dict(groups=cells, joint_forecast_cells=joints, magnitude=stats.magnitude(x),
                          partition={k: stats.partition(q, g) for k, g in dims[w].items()},
                          theory={name: dict(zip(stats.COMPONENTS, arr.mean(0))) for name, arr in comps.items()})
        plot[w] = (forecasts["episode"], y.mean(0), dims[w]["length"])
    masks = [dict(groups(dims[w])) for w in WORLDS]
    results["equal_world"] = {key: stats.aggregate(list(loss.values()), [m[key] for m in masks])
                              for key in masks[0]}
    return dict(results=results, **stats.family(loss, dims)), by_seed, plot


def run(root, out, verify_only=False):
    pub = src.load_public()
    gate = src.attest(pub["e3a"])
    raw = verified((root/"B2/probes/probes.jsonl").read_bytes(), src.PROBES, "probes")
    worlds, universe = src.panel(raw)
    for w in WORLDS:
        src.tld_seeds(pub["tld"], w)
    prediction_checks = src.attach_predictions(worlds, pub["pred"], pub["op"])
    require(len(prediction_checks) == 12, "prediction count")
    bound = binding(src.admit(root))
    if verify_only:
        print("Input files, published gate, metadata and prediction checks passed. No score fields read.")
        return
    if prepare(out, bound):
        print("Completed output checksums verified.")
        return
    observed, reproduction, diag = collect(root, out, bound, worlds, universe, pub)
    metrics, seeds, plot = analyze(worlds, observed)
    metrics.update(gate=gate, historical=reproduction, prediction_checks=prediction_checks,
                   diagnostics=diag, distinct_pairs=dict(LR1=748, LR9=738),
                   selected_rows=259200, model="OLMo-2-0425-1B", seed_order=SEEDS)
    write_json(out/"metrics.json", metrics)
    write_json(out/"probe_metadata.json.gz", {w: list(m.values()) for w, m in worlds.items()})
    write_json(out/"movement_by_seed.json.gz", seeds)
    from pb_display import report, figure
    atomic(out/"report.md", report(metrics).encode())
    atomic(out/"forecast.png", figure(metrics, plot))
    atomic(out/"SHA256SUMS", hashes(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    try:
        run(args.archive_root, args.output, args.verify_only)
    except Exception as exc:
        raise SystemExit(f"Stopped without a new completion seal: {exc}") from exc
