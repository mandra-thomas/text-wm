"""ES-v3 identifiability simulation (design only; notes/research/ESv3_design.md sections 3 to 5).

Question: with which controls can a trained world model's settled-cell behaviour be attributed to one of
  attenuation   the goal term is a smooth function of the model's own registered evidence (linear, exponential or
                accelerating), the same at open and settled cells;
  saturation    a readout floor F on the log-odds of each line compresses the goal effect wherever both lines are near
                F, whatever the cell;
  data support  the goal term is learned only where training constrains it: at cells where the training signal says
                nothing about the aligned-minus-other difference ("unconstrained" cells: every settled failure, and any
                open cell whose goal takes were held out of training) it falls toward a default fraction rho of the
                learned term (rho = 0: back to the base model's 0);
  suppression   a drop specific to settled cells (factor 1 - delta), beyond the level curve and beyond the
                unconstrained default, i.e. present even when an open cell at the same level is equally unconstrained.

Per training seed and arm the simulated model gives, for every cell, the neutral level N and the goal effect G (aligned
minus other log-odds), after its readout floor and with seed noise. Arms (all "soft": take replies supervised by the
exact probability, the take losses reweighted so that every cell carries equal Fisher information about its log-odds;
design section 3):
  CS  coupled arm, every cell's goal takes kept (deep open cells constrained)
  CH  coupled arm, the aligned-line goal takes after the deep open sensors AND after the object-specific sensor's open
      object held out of training (those open cells unconstrained, like settled cells); other and neutral lines kept,
      so their level stays learned
Cells: an open ladder of sensors (miss 0.6 down to 1e-7; exact registration -ln f), the object-specific sensor's open
query at miss OS_DEEP (deep, same token as its settled query), and three settled cells (os_settled, ex, lock) whose
registration is the model's own (mu_s, seed SD 1).

Estimands (per seed, then over seeds):
  D_CS, D_CH  level-matched settled gate: the open-cell goal effect interpolated (never extrapolated) at the settled
              cell's neutral level, minus the settled cell's goal effect, averaged over the unclamped settled cells
              (a settled cell below every open cell's level is clamped and dropped for that seed)
  S_CH        same-token settlement contrast in CH: G(os_open) - G(os_settled), both unconstrained, levels close
  H           support contrast: mean G over the deep open cells in CS minus in CH (seed-paired)
"""
from __future__ import annotations

import math

import numpy as np

LN8 = math.log(8.0)
N0 = -2.398                         # base cell's neutral log-odds, logit(1/12)
OPEN_F = (0.6, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)   # deep anchors bracket DR3's settled levels
DEEP_MIN_X = -math.log(1e-3)        # open cells at or beyond this registration are "deep" (held out in CH)
OS_DEEP = 1e-4                      # the object-specific sensor's miss probability for its open object
SETTLED = ("os_settled", "ex", "lock")
X_OPEN = np.array([-math.log(f) for f in OPEN_F])
X_OS = -math.log(OS_DEEP)
DEEP = X_OPEN >= DEEP_MIN_X - 1e-9

# noise inputs (from ES-v2 design section 7: settled cells 0.80, open cells rising as they thin; soft labels are
# assumed NOT to reduce seed noise, which is conservative)
SD_N = 0.25
SD_G_OPEN = np.array([0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.80])
SD_G_OS = 0.75
SD_G_SETTLED = 0.80
G_SEED_SD = 0.15


def softfloor(L, F, w=1.0):
    """A smooth readout floor at F: about L well above F, about F well below."""
    return F + w * np.logaddexp(0.0, (L - F) / w)


def g_curve(R, kind: str, par: float, g: float = LN8):
    """Goal term as a function of registered evidence R (attenuation accounts)."""
    if kind == "flat":
        return np.full_like(R, g, dtype=float)
    if kind == "linear":
        return np.maximum(g + par * R, 0.0)
    if kind == "exp":
        return g * np.exp(-par * R)
    if kind == "accel":
        return np.maximum(g - par * R ** 2, 0.0)
    raise ValueError(kind)


def seed_arm(rng, arm: str, acc: dict, seed_shift: float) -> dict:
    """One seed, one arm: arrays of neutral level and goal effect for open cells, the os open cell and settled cells.
    acc keys: curve (flat/linear/exp/accel), par, F (floor), read (reading slope), mu_s (settled registration),
    rho (unconstrained default fraction; 1 = no data-support effect), delta (suppression at settled cells)."""
    read, F = acc.get("read", 1.0), acc.get("F", -40.0)
    rho, delta = acc.get("rho", 1.0), acc.get("delta", 0.0)
    g = LN8 + seed_shift
    R_open = read * X_OPEN
    R_os = read * X_OS
    R_set = acc.get("mu_s", 10.0) + rng.normal(0, 1.0, len(SETTLED))
    G_open = g_curve(R_open, acc.get("curve", "flat"), acc.get("par", 0.0), g)
    G_os = g_curve(np.array([R_os]), acc.get("curve", "flat"), acc.get("par", 0.0), g)[0]
    G_set = g_curve(R_set, acc.get("curve", "flat"), acc.get("par", 0.0), g)
    # data support: settled cells are always unconstrained; in CH the deep open cells and the os open query too
    G_set = G_set * rho * (1.0 - delta)
    if arm == "CH":
        G_open = np.where(DEEP, G_open * rho, G_open)
        G_os = G_os * rho
    def obs(R, G, sdg):
        Lo = N0 - R
        La = Lo + G
        No = softfloor(Lo, F)
        Go = softfloor(La, F) - No
        return No + rng.normal(0, SD_N, np.shape(R)), Go + rng.normal(0, sdg, np.shape(R))
    No, Go = obs(R_open, G_open, SD_G_OPEN)
    Nos, Gos = obs(np.array([R_os]), np.array([G_os]), SD_G_OS)
    Ns, Gs = obs(R_set, G_set, SD_G_SETTLED)
    return {"N_open": No, "G_open": Go, "N_os": float(Nos[0]), "G_os": float(Gos[0]), "N_set": Ns, "G_set": Gs}


def gate_D(r: dict) -> tuple[float, int]:
    """Level-matched settled gate for one seed: mean over unclamped settled cells of (interpolated open G at the
    settled cell's N) - G_settled, with the os open query as one more open cell. Returns (D or nan, n unclamped)."""
    N = np.append(r["N_open"], r["N_os"])
    G = np.append(r["G_open"], r["G_os"])
    o = np.argsort(N)
    N, G = N[o], G[o]
    vals = [float(np.interp(ns, N, G)) - gs for ns, gs in zip(r["N_set"], r["G_set"]) if ns >= N[0]]
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def ttest(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    n = len(x)
    if n < 3:
        return {"n": n, "mean": float("nan"), "se": float("nan")}
    return {"n": n, "mean": float(x.mean()), "se": float(x.std(ddof=1) / math.sqrt(n))}


def tcrit(q: float, df: int) -> float:
    from wf.research.esv2.analysis import t_ppf
    return t_ppf(q, df)


def classify(st: dict, m: int, margin: float, alpha: float = 0.05, p_holm: float | None = None) -> str:
    """ES's rule: 'no difference' if the interval at 1 - 2 alpha / m lies inside the margin (wins); 'difference' if the
    Holm-adjusted p is at most alpha; else 'not determined'."""
    from wf.research.esv2.analysis import t_sf2
    if not st["n"] >= 3 or not np.isfinite(st["se"]) or st["se"] == 0:
        return "not determined"
    q = tcrit(1 - alpha / m, st["n"] - 1)
    lo, hi = st["mean"] - q * st["se"], st["mean"] + q * st["se"]
    if -margin < lo and hi < margin:
        return "no difference"
    p = p_holm if p_holm is not None else t_sf2(st["mean"] / st["se"], st["n"] - 1)
    return ("difference+" if st["mean"] > 0 else "difference-") if p <= alpha else "not determined"


MARGIN = 0.5            # nats: a quarter of the coupled goal term
CLAMP_MAX = 0.2         # more than a fifth of seeds with every settled cell clamped: the gate is not readable


def study(rng, n: int, acc: dict) -> dict:
    """One simulated study with n seeds: the primary family (D_CH, S_CH, H; Holm over three) and D_CS (secondary),
    the clamped share, and the outcome row."""
    from wf.research.esv2.analysis import holm, t_sf2
    dcs, dch, sch, hh, clamped, floored = [], [], [], [], 0, 0
    for _ in range(n):
        sh = rng.normal(0, G_SEED_SD)
        cs = seed_arm(rng, "CS", acc, sh)
        ch = seed_arm(rng, "CH", acc, sh)
        d1, k1 = gate_D(cs)
        d2, k2 = gate_D(ch)
        clamped += (k2 == 0)
        floored += (cs["N_open"][-1] - cs["N_open"][-4]) > -1.0     # exact gap 6.9 nats: the readout has hit a floor
        dcs.append(d1); dch.append(d2)
        sch.append(ch["G_os"] - ch["G_set"][0])
        hh.append(float(np.mean(cs["G_open"][DEEP]) - np.mean(ch["G_open"][DEEP])))
    sts = {"D_CH": ttest(dch), "S_CH": ttest(sch), "H": ttest(hh)}
    ps = {k: (t_sf2(v["mean"] / v["se"], v["n"] - 1) if v["n"] >= 3 and v["se"] > 0 else 1.0) for k, v in sts.items()}
    ph = holm(ps)
    cls = {k: classify(v, 3, MARGIN, p_holm=ph[k]) for k, v in sts.items()}
    cls["D_CS"] = classify(ttest(dcs), 1, MARGIN)
    share, fshare = clamped / n, floored / n
    return {"cls": cls, "clamped_share": share, "floor_share": fshare, "row": route(cls, share, fshare),
            "means": {k: v["mean"] for k, v in sts.items()}}


def route(cls: dict, clamped_share: float, floor_share: float = 0.0) -> str:
    """Outcome rows (first match). V.0: the gate is not readable (clamping). V.1 selective suppression: a settled drop
    beyond the level curve with the comparison cells equally unconstrained (D_CH and S_CH 'difference+'), and no support
    effect at deep open cells (H 'no difference'). V.2 data support: no settled drop beyond equally unconstrained open
    cells (D_CH 'no difference'), and a support effect (H 'difference+'). V.3 level-driven (attenuation or saturation,
    counteraction included): D_CH, S_CH and H all 'no difference'. V.0f: more than a fifth of seeds have the deepest
    open cells on a readout floor (their neutral levels within 1 nat over an exact gap of 6.9): not testable. V.4 both suppression and a support effect (D_CH and
    S_CH 'difference+', H 'difference+'). V.5 otherwise: not determined."""
    d, s, h = cls["D_CH"], cls["S_CH"], cls["H"]
    if clamped_share > CLAMP_MAX:
        return "V.0"
    if floor_share > CLAMP_MAX:
        return "V.0f"           # the deep open cells sit on a readout floor: no settled-specific drop can be shown
    if d == "difference+" and s == "difference+":
        return "V.4" if h == "difference+" else ("V.1" if h == "no difference" else "V.1h")
    if d == "no difference" and h == "difference+":
        return "V.2"
    if d == "no difference" and s == "no difference" and h == "no difference":
        return "V.3"
    return "V.5"
