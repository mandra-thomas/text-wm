"""PB_SC runner (design, section 6): stage-1 starts, then every training run, each scored as it finishes. CPU.

    python -m wf.research.pb_sc.run prep  --out ROOT
    python -m wf.research.pb_sc.run train --out ROOT --runlist main|calib --workers 24 --stop-at EPOCH_SECONDS

The model, the loss, the optimiser, the schedule and the loop are W6's (wf.research.w6), with two changes that do not
alter the arithmetic: episodes are held as one array (every episode has 14 tokens), and an episode set can be a mixture
of sources. Training episodes are never stored: they are regenerated from (source, seed, N) and their hash is recorded.
Each run is one compressed file, written whole (temporary name, then rename); a finished run is skipped on resumption.
The job stops starting runs at --stop-at and when ROOT holds more than --cap-gb.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.pb_sc import cells as Z
from wf.research.w6 import data as D

GEN = "LR1"
N_STAGE1, T_STAGE1, LR_STAGE1 = 80_000, 4_000, 3e-4            # W6's stage 1
LR = 1e-3                                                       # W6's stage 2
BS = 128
CKPT = (1 / 16, 1 / 8, 1 / 4, 1 / 2)
PROBE_SEED, EVENT_SEED, EPISODE_SEED = 20_261_215, 5_150_000, 31_001
N_EVENTS = 400                                                  # held-out take events per source
N_PER_STRATUM = 150
CALIB_SEED = 690
CONFIGS = {"xs": (1, 32, 2), "d1": (1, 128, 4), "s": (2, 64, 4), "ref": (2, 128, 4), "l": (4, 256, 8)}

# ------------------------------------------------------------------------------------------------ episodes


def source_episodes(src: str, n: int, seed: int) -> list:
    """W6's trajectories for one source; PR5 is W6's replay rule applied to P5."""
    if src in ("P", "P5", "PR", "S", "rand", "hist"):
        return D.trajectories(GEN, src, n, seed)
    assert src == "PR5"
    rep = np.random.default_rng([seed, 6, BD._gen_id(GEN)])
    out = []
    for task, steps in D.trajectories(GEN, "P5", n, seed):
        lay, carried, new = W.sample_layout(GEN, task, rep), set(), []
        for a, _ in steps:
            o = W.step(lay, carried, a, rep)
            if a[0] == "take" and o:
                carried.add(a[1])
            new.append((a, o))
        out.append((task, new))
    return out


def assignment(mix: dict, n: int, seed: int) -> dict:
    """Which episode index comes from which source: exact counts, random places. The places depend on the seed and the
    shares only, so a privileged arm and its replayed control use the same places."""
    order = {"P": 0, "PR": 0, "P5": 0, "PR5": 0, "S": 1, "rand": 2, "hist": 3}
    srcs = sorted(mix, key=lambda s: order[s])
    perm = np.random.default_rng([seed, 41]).permutation(n)
    cuts = np.round(np.cumsum([mix[s] for s in srcs]) * n).astype(int)
    cuts[-1] = n
    return {s: np.sort(perm[a:b]) for s, a, b in zip(srcs, np.r_[0, cuts[:-1]], cuts)}


def encode(eps: list) -> np.ndarray:
    return np.array([D.sym_encode(t, s)[0] for t, s in eps], dtype=np.int16)


def dataset(mix: dict, n: int, seed: int) -> np.ndarray:
    out = np.zeros((n, 2 + 2 * D.N_STEPS), dtype=np.int16)
    for s, idx in assignment(mix, n, seed).items():
        if len(idx):
            out[idx] = encode(source_episodes(s, int(idx[-1]) + 1, seed))[idx]
    return out


# ------------------------------------------------------------------------------------------------ what is scored


def prefix_ids(task: int, hist, q) -> list:
    return D.sym_encode(task, list(hist))[0] + [D.SYM_ACT0 + W.ACTION_INDEX[tuple(q)]]


def prep(root: Path):
    """The fixed evaluation material, made once: probes, held-out take events per source, planner episodes."""
    from wf.research.pb_sc import plan as P
    ev = root / "eval"
    if (ev / "DONE").exists():
        return
    ev.mkdir(parents=True, exist_ok=True)
    pr = [r for r in BD.build_probes(GEN, PROBE_SEED, 1200, 2) if r["set"] == "int"]
    with open(ev / "probes.jsonl", "w") as f:
        f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in pr)
    events = {}
    for k, s in enumerate(("P", "P5", "PR", "PR5", "S", "rand", "hist")):
        rng, rows, n_take, n_ep = np.random.default_rng([EVENT_SEED, k]), [], 0, 4000
        for task, steps in source_episodes(s, n_ep, EVENT_SEED):
            for i, (a, o) in enumerate(steps):
                if a[0] == "take":
                    n_take += 1
                    rows.append([task, [[list(x), sorted(y) if x[0] == "look" else bool(y)] for x, y in steps[:i]],
                                 list(a), bool(o)])
        pick = rng.permutation(len(rows))[:N_EVENTS]
        events[s] = {"takes_per_episode": n_take / n_ep, "rows": [rows[i] for i in sorted(pick)]}
    json.dump(events, open(ev / "events.json", "w"))
    P.save_episodes(ev / "episodes.json", P.build_episodes(EPISODE_SEED, N_PER_STRATUM))
    (ev / "DONE").write_text("ok\n")


def hist_of(js) -> list:
    return [(tuple(a), frozenset(o) if a[0] == "look" else bool(o)) for a, o in js]


def probe_rows(ev: Path) -> list:
    """(task, history, query) for each probe under the lines naming the object, the other object, and neither."""
    out = []
    for l in open(ev / "probes.jsonl"):
        r = json.loads(l)
        out += [(r["cues"][c]["task"], hist_of(r["hist"]), tuple(r["query"])) for c in ("aligned", "other", "neutral")]
    return out


def event_rows(ev: Path) -> list:
    e = json.load(open(ev / "events.json"))
    return [(t, hist_of(h), tuple(a)) for s in ("P", "P5", "PR", "PR5", "S", "rand", "hist") for t, h, a, _ in e[s]["rows"]]


class Eval:
    """Token arrays of everything scored."""

    def __init__(self, ev: Path):
        import torch
        from wf.research.pb_sc import plan as P
        self.torch = torch
        self.probes = self._pack([prefix_ids(*r) for r in probe_rows(ev)])
        self.events = self._pack([prefix_ids(*r) for r in event_rows(ev)])
        rec = json.load(open(ev / "episodes.json"))
        from wf.research.dr3p import episodes as E
        from wf.research.w8c import core as C
        so = E.specs_of(rec)
        root, info, child = [], [], []
        for _, sp in so:
            g, h = sp.task, C.freeze_hist(sp.prefix)
            root += [prefix_ids(g, h, ("take", g, b)) for b in range(1, 7)]
            for a in P.INFO:
                info.append(prefix_ids(g, h, a))
                for o in C.outcomes(a):
                    child += [prefix_ids(g, h + ((a, o),), ("take", g, b)) for b in range(1, 7)]
        self.root, self.info, self.child = self._pack(root), self._pack(info), self._pack(child)
        self.info_look = np.array([a[0] == "look" for _ in so for a in P.INFO])

    def _pack(self, seqs):
        n = np.array([len(s) for s in seqs])
        out = []
        for L in np.unique(n):
            ix = np.flatnonzero(n == L)
            out.append((ix, self.torch.tensor([seqs[i] for i in ix], dtype=self.torch.long)))
        return len(seqs), out

    def logprob(self, model, pack, toks, bs=2048) -> np.ndarray:
        """log-softmax restricted to the listed next tokens, (rows, len(toks))."""
        t = self.torch
        n, groups = pack
        out = np.zeros((n, len(toks)), np.float32)
        model.eval()
        with t.no_grad():
            for ix, ids in groups:
                for i in range(0, len(ix), bs):
                    lp = t.log_softmax(model(ids[i:i + bs])[:, -1].float(), -1)[:, toks]
                    out[ix[i:i + bs]] = lp.numpy()
        model.train()
        return out

    def takes(self, model, pack) -> np.ndarray:
        lp = self.logprob(model, pack, [D.SYM_OK, D.SYM_FAIL])
        return lp[:, 0] - lp[:, 1]

    def full(self, model) -> dict:
        o = D.SYM_OBS0
        nm = D.SYM_OBS_NAMES.index
        look = [o + nm(x) for x in ("LOOK_NONE", "LOOK_0", "LOOK_1", "LOOK_01")]
        chk = [o + nm(x) for x in ("CHECK_LOCKED", "CHECK_UNLOCKED")]
        lp = self.logprob(model, self.info, look + chk)
        return {"probes": self.takes(model, self.probes), "events": self.takes(model, self.events),
                "root": self.takes(model, self.root), "child": self.takes(model, self.child).astype(np.float16),
                "info": lp}


# ------------------------------------------------------------------------------------------------ training


def new_model(cfg: str):
    from wf.research.w6.model import TinyGPT
    from wf.research.w6.run import MAX_LEN
    n, d, h = CONFIGS[cfg]
    return TinyGPT(D.VOCAB["sym"], n, d, h, MAX_LEN["sym"])


def val_nll(model, x, bs=1024) -> float:
    import torch
    from wf.research.w6.run import nll
    w = _mask(len(x))
    model.eval()
    with torch.no_grad():
        num = sum(float(nll(model, torch.from_numpy(x[i:i + bs].astype(np.int64)), w[:len(x[i:i + bs])])[0])
                  for i in range(0, len(x), bs))
    model.train()
    return num / (len(x) * D.N_STEPS)


def _mask(n):
    import torch
    m = torch.zeros((n, 2 + 2 * D.N_STEPS))
    m[:, 3::2] = 1.0
    return m


def train(model, x, steps, lr, seed, at=None):
    """W6's loop: AdamW, 3% warm-up then cosine, clipping at 1, batches of 128 from reshuffled passes."""
    import torch
    from wf.research.w6.run import nll
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    rng = np.random.default_rng([seed, 5])
    w = _mask(BS)
    ck = {max(1, int(round(f * steps))): k for k, f in enumerate(CKPT)}
    perm, pos = rng.permutation(len(x)), 0
    model.train()
    for step in range(1, steps + 1):
        if pos + BS > len(perm):
            perm, pos = rng.permutation(len(x)), 0
        num, den = nll(model, torch.from_numpy(x[perm[pos:pos + BS]].astype(np.int64)), w)
        pos += BS
        (num / den).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if at is not None and step in ck:
            at(ck[step])


def out_path(root: Path, r: dict, seed: int) -> Path:
    return root / "runs" / r["id"] / f"seed{seed}.npz"


def save_npz(path: Path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **kw)
    os.replace(tmp, path)


_EV = None


def _init(root):
    global _EV
    import torch
    torch.set_num_threads(1)
    _EV = Eval(Path(root) / "eval")


def stage1(root: str, cfg: str, seed: int):
    import torch
    p = Path(root) / "stage1" / cfg / f"seed{seed}.pt"
    if p.exists():
        return
    t0 = time.time()
    torch.manual_seed(seed)
    m = new_model(cfg)
    x = dataset({"hist": 1.0}, N_STAGE1, seed)
    train(m, x, T_STAGE1, LR_STAGE1, seed)
    s = _EV.full(m)
    if not all(np.isfinite(v).all() for v in s.values()):
        raise RuntimeError("non-finite scores")
    save_npz(p.with_suffix(".npz"), **s, sec=time.time() - t0)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    torch.save({k: v.half() for k, v in m.state_dict().items()}, tmp)
    os.replace(tmp, p)


def one(root: str, r: dict, seed: int, commit: str):
    import torch
    p = out_path(Path(root), r, seed)
    if p.exists():
        return 0.0
    t0 = time.time()
    m = new_model(r["config"])
    sd = torch.load(Path(root) / "stage1" / r["config"] / f"seed{seed}.pt", map_location="cpu")
    m.load_state_dict({k: v.float() for k, v in sd.items()})
    x = dataset(r["mix"], r["n"], seed)
    va = dataset(r["mix"], 1000, 10_000 + seed)
    t1 = time.time()
    ck = np.zeros((len(CKPT), _EV.probes[0]), np.float32)
    ckv = np.zeros(len(CKPT))

    def at(k):
        ck[k] = _EV.takes(m, _EV.probes); ckv[k] = val_nll(m, va)
    train(m, x, r["steps"], LR, seed, at)
    t2 = time.time()
    s = _EV.full(m)
    if not all(np.isfinite(v).all() for v in s.values()):
        raise RuntimeError("non-finite scores")
    meta = {"run": r, "seed": seed, "commit": commit, "host": platform.node(), "torch": torch.__version__,
            "numpy": np.__version__, "data_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
            "sec_data": t1 - t0, "sec_train": t2 - t1, "sec_score": time.time() - t2,
            "val_nll": val_nll(m, va), "train_nll": val_nll(m, x[:1000]), "job": os.environ.get("SLURM_JOB_ID")}
    save_npz(p, **s, ck=ck, ck_val=ckv, meta=json.dumps(meta))
    return time.time() - t0


def cost(r) -> float:
    return r["steps"] * {"xs": .3, "d1": .6, "s": .5, "ref": 1.0, "l": 9.0}[r["config"]] + r["n"] / 100


def run_set(name: str) -> tuple:
    rs = Z.runs()
    if name == "main":
        return rs, Z.SEEDS
    # calibration: competence and timing only, on a seed outside the study, no replayed or same-information contrast
    keep = {"ref", "N2500", "N320000", "T8000", "cap_l", "cap_xs"}
    return [r for r in rs if r["cell"] in keep and r["arm"] == "P"], (CALIB_SEED,)


def size_gb(root: Path) -> float:
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e9


def pool(fn, jobs, workers, root, stop_at, cap, errors):
    """Submit in order, at most `workers` at a time, so that nothing new starts after the stop time or over the cap."""
    it = iter(jobs)
    n = 0
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(root),)) as ex:
        live: dict = {}
        halted = None
        while True:
            while halted is None and len(live) < workers:
                if time.time() > stop_at:
                    halted = "time"
                elif n % 50 == 0 and size_gb(root) > cap:
                    halted = "size"
                if halted:
                    print("no new runs:", halted, flush=True)
                    break
                try:
                    j = next(it)
                except StopIteration:
                    halted = "end"
                    break
                live[ex.submit(fn, *j)] = j; n += 1
            if not live:
                break
            fu = next(as_completed(live))
            j = live.pop(fu)
            try:
                fu.result()
            except Exception:  # noqa: BLE001
                errors.append(str(j)); print("ERROR", j, traceback.format_exc(), flush=True)
    return halted == "end"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runlist", choices=["main", "calib"], default="main")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--stop-at", type=float, default=float("inf"))
    ap.add_argument("--cap-gb", type=float, default=0.9)
    a = ap.parse_args(argv)
    root = Path(a.out)
    if a.mode == "prep":
        prep(root); return 0
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    rs, seeds = run_set(a.runlist)
    errors: list = []
    st1 = [(str(root), c, s) for c in ("l", "ref", "s", "d1", "xs") if any(r["config"] == c for r in rs) for s in seeds
           if not (root / "stage1" / c / f"seed{s}.pt").exists()]
    pool(stage1, st1, a.workers, root, a.stop_at, a.cap_gb, errors)
    todo = [(str(root), r, s, commit) for s in seeds for r in rs if not out_path(root, r, s).exists()]
    # seed-major (one seed after another), longest first within a seed, so a stop costs whole late seeds and no
    # condition is left with fewer seeds than another
    todo.sort(key=lambda j: (seeds.index(j[2]), -cost(j[1])))
    print(len(todo), "runs to do", flush=True)
    t = time.time()
    ended = pool(one, todo, a.workers, root, a.stop_at, a.cap_gb, errors)
    n = sum(out_path(root, r, s).exists() for s in seeds for r in rs)
    print(f"{n} of {len(rs) * len(seeds)} runs done; {len(errors)} errors; {time.time() - t:.0f} s; "
          f"{size_gb(root):.3f} GB", flush=True)
    if ended and not errors and n == len(rs) * len(seeds):
        (root / f"COMPLETE_{a.runlist}").write_text("ok\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
