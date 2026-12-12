"""SIcal competence probe files (SIcal design, section 4). CPU only.

The competence measure of SI2 (`wf.research.si2.analysis2.competence`) reads only the NON-TWIN probes of SI2's
supported set: 600 repeated-location failures (retry, carried, elsewhere; settled, exact success probability 0) and
1,200 unsettled probes (u_low, u_mid, u_high). SIcal builds its files with SI2's own builder and quotas
(`wf.research.si2.probes2.build_sup`, twins included in the build so that the random stream, and hence which
histories fill which stratum, is SI2's), then DROPS the twins. No twin, held-out, near-miss or on-policy probe is ever
written to a SIcal file, so no SIcal run can score one.

  F1  fresh file, builder seed 3101: the primary file (the full competence measure, all six lines)
  F2  fresh file, builder seed 3102: robustness (AUC part, neutral line U only)
  S   the non-twin supported probes of SI2's frozen file (seed 2027, SHA-256 7ce1205f...): linkage to the twelve
      historical AUCs (neutral line U only)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

FRESH = {"F1": 3101, "F2": 3102}
FILES = ("F1", "F2", "S")
QUOTA = {"retry": 200, "carried": 200, "elsewhere": 200, "u_low": 400, "u_mid": 400, "u_high": 400}
NEG = ("retry", "carried", "elsewhere")
POS = ("u_low", "u_mid", "u_high")
SI2_SHA = "7ce1205f8e0e76101600244f499de25c234367004ad5d8b9d48a5500239c7a54"


def is_competence_probe(r: dict) -> bool:
    """A probe SI2's competence rule reads: supported set, no twin, and either unsettled or a settled
    repeated-location failure."""
    return (r.get("set") == "sup" and not r.get("twin_id")
            and ((not r["determined"]) or (r["family"] == "reploc" and r["value"] == 0.0)))


def check_file(recs: list) -> None:
    """Refuse anything but a complete competence file: only competence probes, SI2's quotas exactly."""
    bad = [r.get("probe_id") for r in recs if not is_competence_probe(r)]
    if bad:
        raise ValueError(f"non-competence probes present (first: {bad[:3]}): refused")
    c = Counter(r["stratum"] for r in recs)
    if dict(c) != QUOTA:
        raise ValueError(f"strata {dict(c)} differ from {QUOTA}")
    if len({r["probe_id"] for r in recs}) != len(recs):
        raise ValueError("duplicate probe ids")


def build_fresh(seed: int) -> list:
    from wf.research.si2 import probes2 as P
    recs = [r for r in P.build_sup(seed) if not r.get("twin_id")]
    check_file(recs)
    return recs


def derive_si2(path: Path) -> list:
    recs = [r for r in map(json.loads, open(path)) if is_competence_probe(r)]
    check_file(recs)
    return recs


def load(path: Path) -> list:
    recs = [json.loads(x) for x in open(path)]
    check_file(recs)
    return recs


def subset(recs: list, per_stratum: int) -> list:
    """The first `per_stratum` probes of each stratum, in file order (smoke runs only)."""
    got, out = Counter(), []
    for r in recs:
        if got[r["stratum"]] < per_stratum:
            out.append(r)
            got[r["stratum"]] += 1
    return out
