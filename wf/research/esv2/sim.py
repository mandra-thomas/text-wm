"""ES-v2 synthetic learners for planted-effect tests and power (DRAFT).

A learner is described per arm by:
  read      mean evidence-reading slope (1 = exact registration)
  read_sd   seed SD of that slope (ESp DR3 arms: 0.04 to 0.07)
  g0        goal term at the base cell (coupled exact: ln 8 = 2.079)
  att       attenuation of the goal term per nat of registered evidence
            (G_s = g0 * exp(-att * registration_s)); 0 = counteraction
  drop      extra reduction of the goal term at settled cells (suppression)
  cell_sd   per-cell seed noise on G (default 0.36 nats: the seed SD of ESp's
            ladder attenuation in DR3's strongly anti-informed arm, the largest
            of the six arms; ESp_analysis/ESp_metrics.json, per_seed A)
  n_sd      per-cell seed noise on N (default 0.25; ESp one-look cells 0.20 to 0.35)
Decisive registration is taken as `read * 8` nats (a stand-in; the pilot measures it).
"""
from __future__ import annotations

import math

import numpy as np

from wf.research.esv2.analysis import SENSORS


def seed_cells(rng, read=1.0, read_sd=0.06, g0=2.079, att=0.0, drop=0.0,
               cell_sd=0.36, n_sd=0.25, decisive_reg=8.0):
    r = rng.normal(read, read_sd)
    nb = rng.normal(-2.5, 0.3)
    N, G = {"base": nb}, {}
    g_seed = g0 + rng.normal(0, 0.1)
    G["base"] = g_seed + rng.normal(0, cell_sd)
    for s, f in SENSORS.items():
        reg = r * (-math.log(f))
        N[s] = nb - reg + rng.normal(0, n_sd)
        G[s] = g_seed * math.exp(-att * reg) + rng.normal(0, cell_sd)
    reg_d = r * decisive_reg
    N["exact"] = nb - reg_d + rng.normal(0, n_sd)
    G["exact"] = g_seed * math.exp(-att * reg_d) - drop + rng.normal(0, cell_sd)
    reg_open = r * (-math.log(0.1))
    G["os_open"] = g_seed * math.exp(-att * reg_open) + rng.normal(0, cell_sd)
    G["os_settled"] = g_seed * math.exp(-att * reg_d) - drop + rng.normal(0, cell_sd)
    N["os_open"] = nb - reg_open + rng.normal(0, n_sd)
    N["os_settled"] = nb - reg_d + rng.normal(0, n_sd)
    return G, N


def arm(rng, n_seeds, **kw):
    out = [seed_cells(rng, **kw) for _ in range(n_seeds)]
    return [g for g, _ in out], [n for _, n in out]
