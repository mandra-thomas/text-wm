"""ES-v2 synthetic learners for planted-effect tests and power (DRAFT, not frozen; design section 6).

A learner produces, per training seed, the per-cell goal effects G and neutral levels N that the analysis reads.
Noise inputs are seed-level SDs from committed metrics of DR3's Qwen3-1.7B-Base adapters, as re-scored by ESp
(`notes/research/ESp_analysis/ESp_metrics.json` on research/ESp; computed in design section 6):
  SIGMA_OPEN    0.30  per-cell goal-effect SD at open cells (DR3 informed arm rp1: 0.13 no look, 0.34 one look)
  SIGMA_SETTLED 0.50  at settled cells (rp1: sighting 0.45, failed retry 0.84; rm1: 0.30 and 0.67)
  SIGMA_N       0.25  per-cell neutral-level SD at open cells (0.14 to 0.36 over arms and cells)
  READ_SD       0.06  seed SD of the evidence-use slope (0.042 to 0.067 over the six DR3 arms)
  REG_SETTLED   9.5 +- 1.0 nats: registration of a decisive cell (DR3 failed-retry registration, 8.3 to 9.8, SD
                0.76 to 1.47)
  G_SEED_SD     0.15  a seed-level goal-term shift shared by every cell of the seed
These come from another training distribution (random-tester data in B's house); the pilot does not re-size.

Learner parameters (all optional):
  read        mean evidence-use slope (1 = exact registration)
  g0          the goal term at weak evidence (coupled exact ln 8; legitimate 0.663; null 0)
  att         attenuation per nat of the model's own registration: G = g exp(-att * R)
  drop        extra reduction of the goal term at settled cells (os_settled, ex): suppression keyed to settlement
  floor_at    a hard readout floor: below a registration of floor_at nats the goal term is multiplied by floor_keep and
              the aligned and other log-odds sit at the seed's minimum (a floor learner; hard_floor False: a soft
              saturation with the same goal-term loss but log-odds away from the minimum)
  kappa       data-limited learning: G_s = g n_s / (n_s + kappa) with n_s the seed's expected aligned successes at the
              cell; settled cells get g * settled_gen (their success count is 0)
  os_mode     "specific" (default), "decisive_both" (the os sensor read as exact for both objects) or "open_both"
              (read as miss 0.1 for both)
"""
from __future__ import annotations

import math

import numpy as np

from wf.research.esv2 import world as Wd

SIGMA_OPEN, SIGMA_SETTLED, SIGMA_N, READ_SD, G_SEED_SD = 0.30, 0.50, 0.25, 0.06, 0.15
REG_SETTLED, REG_SETTLED_SD = 9.5, 1.0
PRIMARY = ("s60", "s30", "s10", "s03")
MISS = {"s60": 0.6, "s30": 0.3, "s10": 0.1, "s03": 0.03, "s01": 0.01, "os_open": 0.1}

# Expected aligned successes per seed per unit of template weight at 40,000 episodes in the coupled arm
# (data.expected_support with the base weights, divided by the weight; scripts/research/ESv2_refs.py prints them).
SUCC_PER_WEIGHT_40K = {"s60": 484.5, "s30": 271.1, "s10": 99.0, "s03": 30.8, "s01": 10.4, "os_open": 49.1}


def seed_logw(rng) -> dict:
    """The per-seed sensor weights, drawn as world.seed_design draws them."""
    base = np.array([Wd.BASE_WEIGHTS[s] for s in PRIMARY])
    u = rng.uniform(-Wd.LOG_SPREAD, Wd.LOG_SPREAD, size=4)
    raw = base * np.exp(u)
    raw = raw / raw.sum() * base.sum()
    return {s: float(math.log(x)) for s, x in zip(PRIMARY, raw)}


def seed_record(rng, read=1.0, g0=math.log(8), att=0.0, drop=0.0, floor_at=None, floor_keep=0.0, hard_floor=True,
                kappa=None,
                settled_gen=0.0, os_mode="specific", n_episodes=40_000, sigma_open=SIGMA_OPEN,
                sigma_settled=SIGMA_SETTLED, read_sd=READ_SD, reg_settled=REG_SETTLED) -> dict:
    r = rng.normal(read, read_sd)
    logw = seed_logw(rng)
    nb = rng.normal(-2.4, 0.2)
    g = g0 + rng.normal(0, G_SEED_SD) if g0 != 0 else 0.0
    reg_d = max(rng.normal(reg_settled, REG_SETTLED_SD), 0.5)
    regs = {c: r * (-math.log(f)) for c, f in MISS.items()}
    regs["ex"] = reg_d
    if os_mode == "specific":
        regs["os_settled"] = reg_d + rng.normal(0, 0.3)
    elif os_mode == "decisive_both":
        regs["os_settled"] = reg_d + rng.normal(0, 0.3)
        regs["os_open"] = reg_d + rng.normal(0, 0.3)
    elif os_mode == "open_both":
        regs["os_settled"] = r * (-math.log(0.1))
    settled = {"ex"} | ({"os_settled"} if os_mode != "open_both" else set()) | (
        {"os_open"} if os_mode == "decisive_both" else set())
    w = {s: math.exp(v) for s, v in logw.items()}
    w["os_open"] = Wd.BASE_WEIGHTS["os"]
    w["s01"] = Wd.BASE_WEIGHTS["s01"]
    G, N = {}, {"base": nb}
    G["base"] = g + rng.normal(0, sigma_open)
    floor_min = nb - reg_d - 1.0
    fl = None
    for c, R in regs.items():
        N[c] = nb - R + rng.normal(0, SIGMA_N if c not in settled else 0.5)
        is_settled = c in settled
        if kappa is not None:
            if is_settled:
                mean = g * settled_gen
            else:
                n_s = SUCC_PER_WEIGHT_40K[c] * w[c] * n_episodes / 40_000
                mean = g * n_s / (n_s + kappa)
        else:
            mean = g * math.exp(-att * R)
        if is_settled:
            mean -= drop if drop != "full" else mean
        if floor_at is not None and R > floor_at:
            mean *= floor_keep
        sig = sigma_settled if is_settled else sigma_open
        G[c] = mean + rng.normal(0, sig)
    if floor_at is not None and hard_floor and regs["os_settled"] > floor_at:
        fl = (floor_min + rng.normal(0, 0.05), floor_min + rng.normal(0, 0.05), floor_min - 0.05)
    else:
        a_ = N["os_settled"] + G["os_settled"] / 2
        o_ = N["os_settled"] - G["os_settled"] / 2
        fl = (a_, o_, min(a_, o_) - 2.0)
    return {"G": G, "N": N, "logw": logw, "floor": fl}


def arm(rng, n_seeds: int, **kw) -> list:
    return [seed_record(rng, **kw) for _ in range(n_seeds)]


def study(rng, n_seeds: int, cpl: dict, leg: dict | None = None, null: dict | None = None,
          common: dict | None = None) -> tuple:
    """One synthetic study: null, coupled and legitimate arms. `common` applies to every arm (platform properties:
    evidence reading, os misreading); `cpl`, `leg`, `null` add arm-specific goal behaviour. Seeds are independent
    per arm in the simulation; in the real design arms share seeds, which only adds within-seed correlation across
    arms that no primary test uses."""
    common = common or {}
    null = {**common, "g0": 0.0, **(null or {})}
    leg = {**common, "g0": 0.663, "sigma_open": 0.27, **(leg or {})}
    cpl = {**common, **cpl}
    return arm(rng, n_seeds, **null), arm(rng, n_seeds, **cpl), arm(rng, n_seeds, **leg)
