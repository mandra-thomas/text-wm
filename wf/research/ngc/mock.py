"""Planted mock scores for NGC4666 (design EXP2, section 11). Test use only: nothing here is a score.

Two generators.

Calibrated (every `stored_truth`; implementation clarification 8, review finding B1). The item-level scores follow
a condition tree rooted at the neutral line, each condition = its parent + one contrast D:

    neutral = b_i;  swapped = neutral + D[swapped_vs_neutral];  real = swapped + G_i;
    swapped+assert C = swapped + D[carrier_assert];  swapped+assert X = swapped+assert C + D[assert];
    swapped+word C = swapped + D[carrier_word];  swapped+word X = swapped+word C + D[word];
    swapped+both = swapped + D[swapped_both];  real+both = swapped+both + D[role];
    neutral+both = swapped+both - D[both_vs_neutral];  no task = swapped + D[no_task];
    real+assert X = swapped+assert X + D[single_pair];  neutral+assert X = swapped+assert X + D[neutral_assert_x];
    real+assert Y = swapped+assert X + D[both_named].

G_i = G + (game part, variance icc_G sd^2) + (item part, variance (1 - icc_G) sd^2). Each D = its planted mean
(from `Truth.means()`) + at the game level beta_g * (G's game part) + an independent residual, and the same at the
item level, so that D has the item SD (sd_ratio * sd), the intraclass correlation and the game- and item-level
correlations with G of its stored analog. The D's are conditionally independent given G (an assumption: the stored
data give each contrast's covariance with G, not with each other). The structure (G's SD and ICC; per contrast
sd_ratio, icc, rho_item, rho_game) is read from EXP2_mock/NGC4666_mock_calibration.json, written by
EXP2_mock/calibrate_mock.py from stored per-item scores (wave B G2 targets, rq1_score, lexsem), with the transfer
rule fixed there for a model and readout without its own analog. Planted G = the stored G on the sample; sd = the
stored sample item SD of G. Gaussian components throughout.

Legacy (a `Truth` built without a structure, e.g. `Truth(G=0.0, sd=1.0)` in the gate tests): every condition
L_i(c) = b_i + mu_c + u_{g(i),c} + v_{i,c}, var(u) = icc sd^2 / 2, var(v) = (1 - icc) sd^2 / 2, independent across
conditions (the mock of clarification 8 before 2026-12-20; its numerators are uncorrelated with G).

The game sizes are the frozen sample's (1,594 items in 125 games), the population's (4,666), or given explicitly.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .params import ALL_CONDITIONS, MODELS, READOUTS

GAME_COUNTS = Path(__file__).resolve().parents[3] / "tests" / "data" / "ngc_game_counts.json"
CALIBRATION = (Path(__file__).resolve().parents[3] / "notes" / "research" / "paperA_cpu" / "designs" / "EXP2_mock"
               / "NGC4666_mock_calibration.json")

# (planted G, item SD of G) per model and readout: the stored wave B G2 targets on the frozen sample (G = real minus
# swapped; SD from the one-way game ANOVA, as in the calibration file; `stored_truth` reads the exact values there)
STORED = {"qwen3-8b": {"cand": (6.076, 5.925), "yn": (2.686, 3.051)},
          "llama3.1-8b": {"cand": (1.660, 1.954), "yn": (2.175, 1.936)},
          "qwen3.5-9b": {"cand": (0.878, 0.843), "yn": (1.366, 1.302)},
          "ministral3-8b-it": {"cand": (1.198, 1.760), "yn": (1.145, 1.527)}}
STORED_SAMPLE_SD_CAND = {m: v["cand"][1] for m, v in STORED.items()}

# the condition tree of the calibrated generator: child -> (parent, mock contrast, sign); child = parent + sign * D
TREE = {"swapped": ("neutral", "swapped_vs_neutral", 1), "real": ("swapped", "G", 1),
        "swapped_assert_c": ("swapped", "carrier_assert", 1), "swapped_assert_x": ("swapped_assert_c", "assert", 1),
        "swapped_word_c": ("swapped", "carrier_word", 1), "swapped_word_x": ("swapped_word_c", "word", 1),
        "swapped_both": ("swapped", "swapped_both", 1), "real_both": ("swapped_both", "role", 1),
        "neutral_both": ("swapped_both", "both_vs_neutral", -1), "no_task": ("swapped", "no_task", 1),
        "real_assert_x": ("swapped_assert_x", "single_pair", 1),
        "neutral_assert_x": ("swapped_assert_x", "neutral_assert_x", 1),
        "real_assert_y": ("swapped_assert_x", "both_named", 1)}

_CAL: dict | None = None


def calibration() -> dict:
    """The calibration file (loaded once)."""
    global _CAL
    if _CAL is None:
        _CAL = json.loads(CALIBRATION.read_text())
    return _CAL


def calibration_sha256() -> str:
    return hashlib.sha256(CALIBRATION.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Truth:
    """Planted values, as shares of G unless named in G units. Defaults: a moderate, fully specified world."""
    G: float = 1.0
    sd: float = 1.0
    role: float = 0.0  # (real+both - swapped+both) / G
    assert_share: float = 1.0  # carrier-controlled
    word_share: float = 0.5
    assert_carrier: float = 0.1  # (swapped+assert C - swapped) / G
    word_carrier: float = 0.05
    swapped_vs_neutral: float = 0.4  # (swapped - neutral) / G: G split same direction, both raise
    both_swapped_vs_neutral: float = 0.3  # (swapped+both - neutral+both) / G
    swapped_both_shift: float = 0.6  # (swapped+both - swapped) / G
    no_task: float = -0.6  # (no task - swapped) / G
    single_pair: float = 0.3  # (12 - 4) / G
    neutral_assert_x: float = -0.3  # (13 - 4) / G
    both_named: float = -0.1  # (14 - 4) / G
    # calibrated covariance structure ({"G": {"sd", "icc"}, "contrasts": {name: {sd_ratio, icc, rho_item,
    # rho_game}}}); None = the legacy independent-noise generator
    structure: dict | None = field(default=None, compare=False, hash=False, repr=False)

    def means(self) -> dict[str, float]:
        G = self.G
        sax = (self.assert_carrier + self.assert_share) * G
        sb = self.swapped_both_shift * G
        return {"swapped": 0.0, "real": G, "neutral": -self.swapped_vs_neutral * G,
                "swapped_assert_x": sax, "swapped_assert_c": self.assert_carrier * G,
                "swapped_word_x": (self.word_carrier + self.word_share) * G, "swapped_word_c": self.word_carrier * G,
                "swapped_both": sb, "real_both": sb + self.role * G, "neutral_both": sb - self.both_swapped_vs_neutral * G,
                "no_task": self.no_task * G, "real_assert_x": sax + self.single_pair * G,
                "neutral_assert_x": sax + self.neutral_assert_x * G, "real_assert_y": sax + self.both_named * G}


def stored_truth(model: str, readout: str, **kw) -> Truth:
    """Planted G = the stored G on the sample, sd = its stored item SD, and the calibrated structure of this model
    and readout (keywords override the planted shares)."""
    st = calibration()["structures"][model][readout]
    return Truth(G=STORED[model][readout][0], sd=st["G"]["sd"], structure=st, **kw)


def game_sizes(items: str = "sample") -> list[int]:
    d = json.loads(GAME_COUNTS.read_text())["sample" if items == "sample" else "population"]
    return [d[g] for g in sorted(d)]


_game_sizes = game_sizes  # `simulate` has a parameter of the same name


@dataclass
class MockData:
    """One model's planted item-level data: games, meta and L[readout][cond] (failures); success scores."""
    ids: list[str]
    games: np.ndarray
    states: np.ndarray
    meta: dict[str, np.ndarray]
    L: dict[str, dict[str, np.ndarray]]
    mass: dict[str, np.ndarray] = field(default_factory=dict)  # per condition, yes/no mass
    succ_L: dict[str, np.ndarray] = field(default_factory=dict)  # neutral line, per readout


def _contrast(rng, st: dict, sd: float, G_icc: float, gG: np.ndarray, gI: np.ndarray, games: np.ndarray
              ) -> np.ndarray:
    """Random part of one contrast D (mean 0): game and item parts, each = beta * G's part + independent residual."""
    vGg, vGi = G_icc * sd ** 2, (1 - G_icc) * sd ** 2
    s2 = (st["sd_ratio"] * sd) ** 2
    out = []
    for vD, vG, rho, x in ((st["icc"] * s2, vGg, st["rho_game"], gG), ((1 - st["icc"]) * s2, vGi, st["rho_item"], gI)):
        if vG <= 0 or vD <= 0:
            beta, res = 0.0, vD
        else:
            beta, res = rho * np.sqrt(vD / vG), vD * (1 - rho ** 2)
        out.append(beta * x + rng.normal(0, np.sqrt(max(res, 0.0)), len(x)))
    return out[0][games] + out[1]


def _calibrated(rng, tr: Truth, games: np.ndarray, K: int, n: int, base: np.ndarray) -> dict[str, np.ndarray]:
    st = tr.structure
    mu = tr.means()
    G_icc = st["G"]["icc"]
    gG = rng.normal(0, np.sqrt(G_icc) * tr.sd, K)
    gI = rng.normal(0, np.sqrt(1 - G_icc) * tr.sd, n)
    R = {"neutral": np.zeros(n)}
    for child, (parent, con, sign) in TREE.items():  # parents precede children in TREE's order
        d = gG[games] + gI if con == "G" else _contrast(rng, st["contrasts"][con], tr.sd, G_icc, gG, gI, games)
        R[child] = R[parent] + sign * d
    return {c: base + (mu[c] - mu["neutral"]) + R[c] for c in R}


def simulate(truths: dict[str, Truth], items: str = "sample", icc: float = 0.2, seed: int = 0,
             control_coverage: float = 1.0, conds: tuple[str, ...] = ALL_CONDITIONS,
             mass_collapse: dict[str, float] | None = None, n_successes: int = 292,
             game_sizes: list[int] | None = None) -> MockData:
    """Planted data for one model (both readouts). `icc` is used only by the legacy generator (a calibrated Truth
    carries its own ICCs); `game_sizes` overrides `items`."""
    rng = np.random.default_rng(seed)
    sizes = list(game_sizes) if game_sizes is not None else _game_sizes(items)
    games = np.repeat(np.arange(len(sizes)), sizes)
    n, K = len(games), len(sizes)
    ids = [f"m_{i:06d}" for i in range(n)]
    states = games * 1000 + rng.integers(0, 6, n)
    meta = {"x_first": np.array([hashlib.sha256(f"NGC4666-order|{i}".encode()).digest()[0] % 2 == 0 for i in ids]),
            "step0": rng.random(n) < 165 / 1594,
            "verb": rng.choice(["take", "move", "clean", "cool", "heat"], n, p=[.521, .284, .091, .060, .044]),
            "lexsem": rng.random(n) < 142 / 1594,
            "control": rng.random(n) < control_coverage}
    meta["names_x"] = ~meta["step0"] & (rng.random(n) < 108 / 1429)
    L: dict[str, dict[str, np.ndarray]] = {}
    succ: dict[str, np.ndarray] = {}
    for r in READOUTS:
        tr = truths[r]
        mu = tr.means()
        if tr.structure is None:  # legacy generator, draw for draw as before
            b = rng.normal(0, 2.0, n) + (-1.0 - mu["neutral"] if r == "yn" else 2.0 - mu["neutral"])
            su, sv = np.sqrt(icc * tr.sd ** 2 / 2), np.sqrt((1 - icc) * tr.sd ** 2 / 2)
            L[r] = {c: b + mu[c] + rng.normal(0, su, K)[games] + rng.normal(0, sv, n) for c in conds}
        else:  # neutral level as in the legacy generator (G1b's failure-success separation unchanged)
            base = rng.normal(0, 2.0, n) + (-1.0 if r == "yn" else 2.0)
            full = _calibrated(rng, tr, games, K, n, base)
            L[r] = {c: full[c] for c in conds}
        succ[r] = rng.normal((8.0 if r == "cand" else 3.0), 2.0, n_successes)
    mass = {c: np.clip(rng.normal(0.85, 0.05, n), 0, 1) for c in conds}
    for c, v in (mass_collapse or {}).items():
        mass[c] = np.clip(rng.normal(v, 0.05, n), 0, 1)
    return MockData(ids, games, states, meta, L, mass, succ)


def item_hash(i: str) -> str:
    return hashlib.sha256(i.encode()).hexdigest()[:16]


def fingerprint(model: str, **over) -> dict:
    fp = {"commit": "frozen", "gpu_name": "NVIDIA L40S", "cuda_driver": "570.1", "torch_build": "2.14.1|cuda=12.8",
          "transformers_version": "5.23.0", "dtype": "bfloat16", "model_revision": MODELS[model].revision,
          "tokenizer_template_sha256": "t" * 64, "host": "node1", "cached_routine": False}
    return {**fp, **over}


def item_lists(data: MockData) -> tuple[list[dict], list[dict]]:
    f = [{"id": i, "item_hash": item_hash(i), "control": bool(data.meta["control"][k]), "game_id": f"g{data.games[k]}"}
         for k, i in enumerate(data.ids)]
    s = [{"id": f"s_{k:06d}", "item_hash": item_hash(f"s_{k:06d}"), "game_id": f"sg{k % 40}"}
         for k in range(len(next(iter(data.succ_L.values()))))]
    return f, s


def to_rows(data: MockData, model: str, conds: tuple[str, ...], with_successes: bool = True,
            fp_override: dict | None = None) -> list[dict]:
    """Runner-format rows (the analysis reads these exactly as it reads a real run)."""
    rows = []
    fails, succs = item_lists(data)
    fp = fingerprint(model, **(fp_override or {}))
    for k, t in enumerate(fails):
        meta = {m: (v[k].item() if hasattr(v[k], "item") else v[k]) for m, v in data.meta.items()}
        for c in conds:
            if c in ("swapped_assert_c", "swapped_word_c") and not t["control"]:
                continue
            for r in READOUTS:
                x = float(data.L[r][c][k])
                row = {"id": t["id"], "game_id": t["game_id"], "state": f"s{data.states[k]}", "item_hash": t["item_hash"],
                       "set": "failure", "cond": c, "readout": r, "L": x, "fingerprint": fp, "routine": "plain",
                       "model": model, "mock_meta": meta}
                if r == "yn":
                    row["mass"] = float(data.mass[c][k])
                rows.append(row)
    if with_successes:
        for k, t in enumerate(succs):
            for r in READOUTS:
                row = {"id": t["id"], "game_id": t["game_id"], "item_hash": t["item_hash"], "set": "success",
                       "cond": "neutral", "readout": r, "L": float(data.succ_L[r][k]), "fingerprint": fp,
                       "routine": "plain", "model": model}
                if r == "yn":
                    row["mass"] = 0.85
                rows.append(row)
    return rows


def write_job(out_root: Path, job: str, model: str, rows: list[dict], status: str = "complete") -> None:
    d = Path(out_root) / f"{job}_{model}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    (d / "status.json").write_text(json.dumps({"status": status}))


__all__ = ["Truth", "MockData", "simulate", "stored_truth", "to_rows", "write_job", "item_lists", "replace",
           "write_stored_target", "calibration", "calibration_sha256", "TREE"]


STORED_NAME = {("real", "cand"): "aligned", ("swapped", "cand"): "swapped", ("neutral", "cand"): "absent",
               ("real", "yn"): "yn_aligned", ("swapped", "yn"): "yn_swapped", ("neutral", "yn"): "yn_absent"}


def write_stored_target(rows: list[dict], model: str, path: Path,
                        edit: "callable | None" = None) -> str:
    """A fake G2 target in the stored serve2 format (conditions 1 to 3, both readouts) made from mock rows, each
    record optionally changed by `edit(record) -> record`. Returns the file's SHA-256 (test use only)."""
    spec = MODELS[model]
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for r in rows:
        if r["set"] != "failure" or (r["cond"], r["readout"]) not in STORED_NAME:
            continue
        rec = {"transition_id": r["id"], "condition": STORED_NAME[(r["cond"], r["readout"])], "L": r["L"],
               "model": spec.stored_model, "item_hash": r["item_hash"], "game_id": r["game_id"]}
        out.append(edit(rec) if edit else rec)
    path.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in out))
    return hashlib.sha256(path.read_bytes()).hexdigest()
