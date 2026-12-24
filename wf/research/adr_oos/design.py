"""Prepare both partitions and the paired resampling arrays without scores."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from wf.research.adr import items, params, score
from wf.research.ls.models import ROSTER

ADR_COMMIT = "6339ae42b9e8f0d7f143747e0a6b6128503e9b18"
PROTOCOL = "bc1325d76f7fdf841129a2582578416fc71e45f689abb8d98c361000e20eee35"
ADDENDUM = Path(__file__).resolve().parents[3] / "notes/research/paperA_cpu/designs/ADR_parameters.md"
ARMS = ("goal", "rand")
LINES = ("own", "other")
MODES = ("p8", "p4", "z0", "m4", "m8")
K = np.array([0.8, 0.4, 0., -0.4, -0.8])
B = np.array([[0.3, -0.3], [0., 0.]])
REPS = 10_000
N = 209


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",", ":"), default=float) + "\n").encode()


def save(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical(value))


def partition():
    families = items.families("conf")
    targets = sorted({f["T"] for f in families},
                     key=lambda t: (sha256(("ADR-OOS-v1|" + t).encode()).hexdigest(), t))
    if len(targets) != 2*N or set(Counter(f["T"] for f in families).values()) != {2}:
        raise ValueError("unexpected target or family counts")
    rank = {t: i for i, t in enumerate(targets)}
    rows = []
    for f in sorted(families, key=lambda f: (rank[f["T"]], f["id"])):
        i = rank[f["T"]]
        rows.append(dict(fid=f["id"], T=f["T"], U=f["U"], target_index=f["target_index"],
                         order=i % N, side="train" if i < N else "test", mappings=[0, 1],
                         restricted=(i < N) == (rank[f["U"]] < N)))
    summary = {}
    for side in ("train", "test"):
        group = [r for r in rows if r["side"] == side]
        same = Counter(r["order"] for r in group if r["restricted"])
        summary[side] = dict(cross_side_families=sum(not r["restricted"] for r in group),
                             distinct_cross_side_partners=len({r["U"] for r in group if not r["restricted"]}),
                             kept_families_per_target=[sum(same[i] == n for i in range(N)) for n in range(3)])
    return dict(rows=rows, counts=summary)


def cell(stage, **kwargs):
    return dict(stage=stage, r=5, **kwargs)


def references():
    for a, arm in enumerate(ARMS):
        for j, line in enumerate((*LINES, "neutral")):
            cue = dict(arm=arm, line=line)
            shift = B[a, j] if j < 2 else 0.
            if abs(items.exact(cell("B", **cue)) - .5 - shift) > 1e-14:
                raise ValueError("belief reference disagrees with enumeration")
            for i, mode in enumerate(MODES):
                if abs(items.exact(cell("O", **cue, mode=mode)) - .5 - K[i]*shift) > 1e-14:
                    raise ValueError("output reference disagrees with enumeration")
                stated = [items.exact(cell("S", arm="goal", line="neutral", mode=mode, z=z))
                          for z in (1, 0)]
                if abs(stated[0] - stated[1] - K[i]) > 1e-14:
                    raise ValueError("kernel disagrees with enumeration")


def draws():
    rng = np.random.Generator(np.random.PCG64(20261223))
    return tuple(rng.integers(N, size=(REPS, N), dtype=np.int64) for _ in range(2))


def bindings():
    package = Path(__file__).parent
    dependencies = [*package.glob("*.py"), *(package.parent / "adr").glob("*.py"),
                    package.parent / "ls/models.py"]
    return dict(protocol=PROTOCOL, scoring_commit=ADR_COMMIT, items=score.items_sha256(),
                params=digest(ADDENDUM), numpy=np.__version__,
                revisions={m: ROSTER[m].revision for m in params.MODELS},
                code={str(p.relative_to(package.parent)): digest(p) for p in dependencies})


def prepare(dest):
    references()
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    split = partition()
    save(dest / "split.json", split)
    for kind, array in zip(("train", "test"), draws()):
        np.save(dest / f"{kind}.npy", array, allow_pickle=False)
    locks = dict(bindings=bindings(), files={f.name: digest(f) for f in dest.iterdir()})
    save(dest / "design.json", locks)
    return digest(dest / "design.json"), split["counts"]


def verify(dest, expected):
    dest = Path(dest)
    if digest(dest / "design.json") != expected:
        raise ValueError("design receipt differs from the independently recorded hash")
    d = json.loads((dest / "design.json").read_text())
    if d["bindings"] != bindings() or set(d["files"]) != {"split.json", "train.npy", "test.npy"}:
        raise ValueError("design or implementation changed since preparation")
    for name, value in d["files"].items():
        if digest(dest / name) != value:
            raise ValueError(f"design file changed: {name}")
    split = json.loads((dest / "split.json").read_text())
    if split != partition():
        raise ValueError("invalid split")
    arrays = tuple(np.load(dest / f"{s}.npy", allow_pickle=False) for s in ("train", "test"))
    if not all(a.dtype == np.int64 and np.array_equal(a, b) for a, b in zip(arrays, draws())):
        raise ValueError("incorrect bootstrap array")
    return split["rows"], arrays
