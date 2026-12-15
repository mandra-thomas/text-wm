"""Training conditions of PB_SC (design, section 5). A cell is (name, privileged mixture, N, steps, configuration); its
two controls replace every privileged episode by its replay (PR) or by the same-information player's episode (S)."""
from __future__ import annotations

REF_N, REF_T = 20_000, 2_000
SEEDS = tuple(range(700, 708))
P1 = {"P": 1.0}


def _c(name, mix=None, n=REF_N, t=REF_T, cfg="ref", factor=""):
    return {"name": name, "mix": dict(mix or P1), "n": n, "steps": t, "config": cfg, "factor": factor}


def cells() -> list:
    out = [_c("ref", factor="reference")]
    for n in (2_500, 5_000, 10_000, 40_000, 80_000, 160_000, 320_000):
        out.append(_c(f"N{n}", n=n, factor="episodes, steps fixed"))
    for n in (2_500, 5_000, 10_000, 40_000, 80_000, 160_000, 320_000):
        out.append(_c(f"E{n}", n=n, t=n // 10, factor="episodes, passes fixed"))
    for t in (500, 8_000, 32_000):
        out.append(_c(f"T{t}", t=t, factor="steps at 20,000 episodes"))
    for t in (500, 8_000):
        out.append(_c(f"N320000T{t}", n=320_000, t=t, factor="steps at 320,000 episodes"))
    for q in (0.01, 0.02, 0.05, 0.10, 0.25, 0.50):
        out.append(_c(f"share{int(q * 100)}", {"P": q, "S": 1 - q}, factor="privileged share"))
    for q in (0.01, 0.05, 0.10, 0.25):
        out.append(_c(f"share{int(q * 100)}big", {"P": q, "S": 1 - q}, n=80_000, t=8_000,
                      factor="privileged share, 80,000 episodes and 8,000 steps"))
    for q in (0.05, 0.10, 0.25, 0.50):
        out.append(_c(f"hist{int(q * 100)}", {"P": 1 - q, "hist": q}, factor="retained goal-free exploration"))
    for q in (0.25, 0.50):
        out.append(_c(f"rand{int(q * 100)}", {"P": 1 - q, "rand": q}, factor="random exploration"))
    out.append(_c("diverse", {"P": 0.5, "S": 1 / 6, "rand": 1 / 6, "hist": 1 / 6}, factor="diversity of players"))
    out.append(_c("P5", {"P5": 1.0}, factor="the player's own exploration"))
    for cfg in ("xs", "d1", "s", "l"):
        out.append(_c(f"cap_{cfg}", cfg=cfg, factor="capacity"))
    for cfg in ("s", "l"):
        out.append(_c(f"cap_{cfg}big", n=80_000, t=8_000, cfg=cfg, factor="capacity, 80,000 episodes and 8,000 steps"))
    return out


def arm_mix(mix: dict, arm: str) -> dict:
    """The privileged arm's mixture, or a control's."""
    to = {"P": {"P": "P", "P5": "P5"}, "PR": {"P": "PR", "P5": "PR5"}, "S": {"P": "S", "P5": "S"}}[arm]
    out: dict = {}
    for s, w in mix.items():
        k = to.get(s, s)
        out[k] = out.get(k, 0.0) + w
    return out


def run_id(mix: dict, n: int, steps: int, cfg: str) -> str:
    m = "+".join(f"{s}{w:.4f}" for s, w in sorted(mix.items()))
    return f"{cfg}/n{n}_t{steps}/{m}"


def runs(arms=("P", "PR", "S")) -> list:
    """Unique training runs (a same-information control shared by several cells is trained once)."""
    seen, out = set(), []
    for c in cells():
        for a in arms:
            m = arm_mix(c["mix"], a)
            r = run_id(m, c["n"], c["steps"], c["config"])
            if r not in seen:
                seen.add(r)
                out.append({"id": r, "mix": m, "n": c["n"], "steps": c["steps"], "config": c["config"],
                            "cell": c["name"], "arm": a})
    return out
