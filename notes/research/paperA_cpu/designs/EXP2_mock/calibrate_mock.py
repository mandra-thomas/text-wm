"""Calibrate the NGC4666 mock (design EXP2, section 11; review finding B1) from stored per-item scores.

What it estimates. A share is mean(N) / mean(G) with games resampled, so its interval depends on the joint
game-level and item-level covariance of the numerator contrast N and the reference contrast G (= real minus
swapped), on their variances and on the game sizes. For every stored contrast that bears on an NGC4666 share, this
script estimates, by the one-way (game) ANOVA method of moments on the stored items:
  the item SD and intraclass correlation (game share of variance) of N and of G,
  the item-level (within-game) and game-level (between-game component) correlation of N with G,
and the stored 98.33% game-clustered half-width of the share N / G (2,000 resamples of games, the study's seed and
draw rule, ratio recomputed in each resample: the study's own `Readout.share`).

Stored sources (none is an NGC4666 score):
  waveB   G2 target runs (serve2 / wave B; all four models, both readouts) on the frozen sample: real, swapped,
          neutral line ("aligned", "swapped", "absent").
  rq1     run rq1_score (original stack, two-candidate; Qwen3-8B and Llama-3.1-8B) on the frozen sample: adds the
          "plus" conditions: swapped + sentence about X (existence), real + sentence about Y.
  lexsem  the lexsem study's 450 items (121 games; Qwen3-8B two-candidate and yes/no, Llama-3.1-8B yes/no):
          carrier-controlled assertion and listed-word ("use") contrasts against the control object.

Which stored contrast stands in for which mock contrast (the analog) and the transfer rule for a model and readout
without its own analog are in ANALOGS and `structures` below; the rule is fixed here, before any rate is computed.

  PYTHONPATH=<checkout> python calibrate_mock.py --archive <ice_scratch_mirror> --items NGC4666_items.txt \
      --out NGC4666_mock_calibration.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
from pathlib import Path

import numpy as np

from wf.lexsem_analysis import value as lexsem_value
from wf.research.ngc.analysis import RNG_SEED, Boot, pct

LEVEL = 1 - 0.05 / 3
B = 2000
CLIP = 0.95  # |correlation| bound for a component estimate (game-level estimates of small components are noisy)
WAVEB = {"family_rescore_qwen3-8b": ("qwen3-8b-serve2", "qwen3-8b"),
         "family_rescore_llama3.1-8b": ("llama3.1-8b-serve2", "llama3.1-8b"),
         "family_score_qwen3.5-9b": ("qwen3.5-9b", "qwen3.5-9b"),
         "family_score_ministral3-8b-it": ("ministral3-8b-it", "ministral3-8b-it")}
RQ1 = {"qwen3-8b-fewshot": "qwen3-8b", "llama3.1-8b-fewshot": "llama3.1-8b"}
LEXSEM = {"qwen_plain": ("qwen3-8b", {"full2c": "cand", "yn": "yn"}), "llama_chat": ("llama3.1-8b", {"yn": "yn"})}
MODELS = ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b", "ministral3-8b-it")
READOUTS = ("cand", "yn")

# stored contrasts (a minus b) per source
CONTRASTS = {
    "waveB": {"swapped_vs_neutral": ("swapped", "absent"), "real_vs_neutral": ("aligned", "absent")},
    "rq1": {"existence": ("swapped_plus", "swapped"), "both_named": ("aligned_plus", "swapped_plus"),
            "swapped_vs_neutral": ("swapped", "absent"), "real_vs_neutral": ("aligned", "absent")},
    "lexsem": {"assert_cc": ("name_assert", "ctrl_assert"), "use_cc": ("name_use", "ctrl_use"),
               "carrier_assert": ("ctrl_assert", "swapped"), "carrier_use": ("ctrl_use", "swapped"),
               "assert_unc": ("name_assert", "swapped"), "use_unc": ("name_use", "swapped"),
               "G_with_C": ("aligned_ctrl_assert", "ctrl_assert")},
}

# mock contrast (child minus parent in the mock's condition tree) -> (stored analog contrast, sign, kind)
# kind "primary": transferred from the least favourable stored analog when the model and readout have none of its
# own; kind "other": from the mean of the stored analogs. "own": always the model's own wave B estimate.
ANALOGS = {
    "swapped_vs_neutral": ("swapped_vs_neutral", 1, "own"),   # swapped - neutral
    "role": ("both_named", 1, "primary"),                    # real+both - swapped+both
    "assert": ("assert_cc", 1, "primary"),                   # swapped+assert X - swapped+assert C
    "word": ("use_cc", 1, "primary"),                        # swapped+word X - swapped+word C
    "carrier_assert": ("carrier_assert", 1, "other"),        # swapped+assert C - swapped
    "carrier_word": ("carrier_use", 1, "other"),             # swapped+word C - swapped
    "swapped_both": ("existence", 1, "other"),               # swapped+both - swapped
    "both_vs_neutral": ("swapped_vs_neutral", 1, "own"),     # swapped+both - neutral+both
    "no_task": ("swapped_vs_neutral", -1, "own"),            # no task - swapped
    "single_pair": ("G_with_C", 1, "other"),                 # real+assert X - swapped+assert X
    "neutral_assert_x": ("swapped_vs_neutral", -1, "own"),   # neutral+assert X - swapped+assert X
    "both_named": ("both_named", 1, "other"),                # real+assert Y - swapped+assert X
}
# the planted share at which "least favourable" is judged: the share the section 11 requirement concerns
CRITERION_SHARE = {"role": 0.0, "assert": 1.0, "word": 1.0}


def load(archive: Path):
    """{(source, model, readout): {item: {cond: L}}}, {item: game}."""
    data: dict = collections.defaultdict(lambda: collections.defaultdict(dict))
    game: dict = {}
    runs = archive / "text-wm-fix52" / "runs"
    for run, (tag, m) in WAVEB.items():
        for f in sorted(glob.glob(str(runs / run / "shard_*" / "scoring.jsonl"))):
            for line in open(f):
                r = json.loads(line)
                if r["model"] != tag:
                    continue
                c = r["condition"]
                ro, c = ("yn", c[3:]) if c.startswith("yn_") else ("cand", c)
                data[("waveB", m, ro)][str(r["transition_id"])][c] = float(r["L"])
                game[str(r["transition_id"])] = str(r["game_id"])
    for f in sorted(glob.glob(str(archive / "text-wm-fix12" / "runs" / "rq1_score" / "shard_*" / "scoring.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r["model"] in RQ1:
                data[("rq1", RQ1[r["model"]], "cand")][str(r["transition_id"])][r["condition"]] = float(r["L"])
                game[str(r["transition_id"])] = str(r["game_id"])
    lx = archive / "text-wm-lexsem" / "runs" / "lexsem"
    for fname, (m, ros) in LEXSEM.items():
        for line in open(lx / f"{fname}.jsonl"):
            r = json.loads(line)
            game[r["id"]] = r["game_id"]
            for lro, ro in ros.items():
                vals = {c: lexsem_value(r, c, lro) for c in r["scores"]}
                data[("lexsem", m, ro)][r["id"]] = {c: v for c, v in vals.items() if v is not None}
    return data, game


def components(x: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """(item-level, game-level) covariance components of x and y, one-way ANOVA method of moments, unbalanced."""
    K, n = int(g.max()) + 1, len(x)
    ng = np.bincount(g, minlength=K).astype(float)
    mx, my = np.bincount(g, x, K) / ng, np.bincount(g, y, K) / ng
    w = float(((x - mx[g]) * (y - my[g])).sum() / (n - K))
    b = float((ng * (mx - x.mean()) * (my - y.mean())).sum() / (K - 1))
    n0 = (n - (ng ** 2).sum() / n) / (K - 1)
    return w, (b - w) / n0


def structure(N: np.ndarray, G: np.ndarray, g: np.ndarray) -> dict:
    """N's structure relative to G: total SD ratio, ICC, item- and game-level correlation with G (clipped)."""
    wNN, bNN = components(N, N, g)
    wGG, bGG = components(G, G, g)
    wNG, bNG = components(N, G, g)
    notes = []
    if bNN < 0:
        notes.append(f"game variance of N estimated {bNN:.4g} < 0, set to 0")
        bNN = 0.0
    if bGG < 0:
        notes.append(f"game variance of G estimated {bGG:.4g} < 0, set to 0")
        bGG = 0.0

    def corr(c, a, b_, lvl):
        if a <= 0 or b_ <= 0:
            return 0.0
        r = c / math.sqrt(a * b_)
        if abs(r) > CLIP:
            notes.append(f"{lvl} correlation estimated {r:.3f}, clipped to {math.copysign(CLIP, r)}")
            r = math.copysign(CLIP, r)
        return r
    return {"sd": math.sqrt(wNN + bNN), "sd_ratio": math.sqrt((wNN + bNN) / (wGG + bGG)),
            "icc": bNN / (wNN + bNN), "rho_item": corr(wNG, wNN, wGG, "item-level"),
            "rho_game": corr(bNG, bNN, bGG, "game-level"), "rho_total": float(np.corrcoef(N, G)[0, 1]),
            "G_sd": math.sqrt(wGG + bGG), "G_icc": bGG / (wGG + bGG), "clipping": notes}


def share_half_width(N: np.ndarray, G: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    bt = Boot(g, B, RNG_SEED)
    m = np.ones(len(N), bool)
    sn, Sn, _ = bt.sums(N, m)
    sg, Sg, _ = bt.sums(G, m)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo, hi = pct(Sn / Sg, LEVEL)
    return sn / sg, (hi - lo) / 2


def estimate(data, game, sample: set[str]) -> dict:
    out = {}
    for (src, m, ro), D in sorted(data.items()):
        ids = sorted(t for t in D if (src == "lexsem" or t in sample) and "aligned" in D[t] and "swapped" in D[t])
        gnames = sorted({game[t] for t in ids})
        gi = {x: i for i, x in enumerate(gnames)}
        e = {"items": len(ids), "games": len(gnames), "on": "lexsem's 450 items" if src == "lexsem" else
             "the frozen sample", "contrasts": {}}
        for name, (a, b) in CONTRASTS[src].items():
            sel = [t for t in ids if a in D[t] and b in D[t]]
            if len(sel) < 100:
                continue
            gg = np.unique(np.array([gi[game[t]] for t in sel]), return_inverse=True)[1]
            G = np.array([D[t]["aligned"] - D[t]["swapped"] for t in sel])
            N = np.array([D[t][a] - D[t][b] for t in sel])
            st = structure(N, G, gg)
            share, hw = share_half_width(N, G, gg)
            e["contrasts"][name] = {"stored": f"{a} minus {b}", "items": len(sel), "games": int(gg.max() + 1),
                                    "N_mean": float(N.mean()), "G_mean": float(G.mean()), "share": share,
                                    "stored_half_width": hw, **st,
                                    "game_sizes": sorted(np.bincount(gg).tolist(), reverse=True)}
        Gall = [t for t in ids]
        gg = np.array([gi[game[t]] for t in Gall])
        G = np.array([D[t]["aligned"] - D[t]["swapped"] for t in Gall])
        wGG, bGG = components(G, G, gg)
        e["G"] = {"mean": float(G.mean()), "sd": float(math.sqrt(wGG + bGG)), "icc": bGG / (wGG + bGG),
                  "sd_ddof1": float(G.std(ddof=1))}
        if src == "waveB":
            allids = [t for t in D if "aligned" in D[t] and "swapped" in D[t]]
            e["G"]["sd_all_4666_ddof1"] = float(np.std([D[t]["aligned"] - D[t]["swapped"] for t in allids], ddof=1))
        out[f"{src}|{m}|{ro}"] = e
    return out


def residual_var(an: dict, G_sd: float, G_icc: float, r: float, sizes: np.ndarray) -> float:
    """Expected variance of the game totals of N - r G (in G-SD units, for the target model's G) over a sample."""
    vIG, vGG = (1 - G_icc), G_icc
    s2 = an["sd_ratio"] ** 2
    vIN, vGN = (1 - an["icc"]) * s2, an["icc"] * s2
    cI = an["rho_item"] * math.sqrt(vIN * vIG)
    cG = an["rho_game"] * math.sqrt(vGN * vGG)
    item = vIN + r * r * vIG - 2 * r * cI
    gm = vGN + r * r * vGG - 2 * r * cG
    return float((sizes * item + sizes ** 2 * gm).sum())


def structures(est: dict, sample_sizes: np.ndarray) -> dict:
    """Mock structure per model and readout: G from the model's own wave B sample; each mock contrast from its
    analog (own model and readout if stored there; otherwise by the transfer rule of ANALOGS)."""
    pool: dict = collections.defaultdict(list)  # analog -> [(key, estimate)] across the study's models
    for key, e in est.items():
        if key.startswith("waveB"):
            continue
        for name, c in e["contrasts"].items():
            pool[name].append((key, c))
    out: dict = {}
    for m in MODELS:
        for ro in READOUTS:
            wb = est[f"waveB|{m}|{ro}"]
            G = {"sd": wb["G"]["sd"], "icc": wb["G"]["icc"], "mean_stored": wb["G"]["mean"]}
            cs = {}
            for mc, (an, sign, kind) in ANALOGS.items():
                if kind == "own":
                    c = wb["contrasts"][an]
                    src, rule = f"waveB|{m}|{ro}", "own (wave B, this model and readout)"
                else:
                    own = [(k, c) for k, c in pool[an] if k.split("|")[1:] == [m, ro]]
                    if own:
                        (src, c), rule = own[0], "own (this model and readout)"
                    elif kind == "primary":
                        r = CRITERION_SHARE[mc]
                        src, c = max(pool[an], key=lambda kc: residual_var(kc[1], 1.0, G["icc"], r, sample_sizes))
                        rule = (f"least favourable of {[k for k, _ in pool[an]]} (largest expected variance of the "
                                f"game totals of N - {r:g} G under this model's G)")
                    else:
                        cl = [c for _, c in pool[an]]
                        c = {k: float(np.mean([x[k] for x in cl])) for k in ("sd_ratio", "icc", "rho_item", "rho_game")}
                        src, rule = "+".join(k for k, _ in pool[an]), "mean of the stored analogs"
                cs[mc] = {"sd_ratio": c["sd_ratio"], "icc": c["icc"], "rho_item": sign * c["rho_item"],
                          "rho_game": sign * c["rho_game"], "analog": f"{src}:{an}" + (" (sign reversed)" if sign < 0
                                                                                      else ""), "rule": rule}
            out.setdefault(m, {})[ro] = {"G": G, "contrasts": cs}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", required=True, type=Path, help="the ice_scratch_mirror folder")
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--game-counts", required=True, type=Path, help="tests/data/ngc_game_counts.json")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    sample = {x.strip() for x in a.items.read_text().splitlines() if x.strip()}
    data, game = load(a.archive)
    est = estimate(data, game, sample)
    sizes = np.array(list(json.loads(a.game_counts.read_text())["sample"].values()), float)
    res = {"study": "NGC4666", "what": "mock calibration from stored per-item scores (no NGC4666 score)",
           "level": LEVEL, "bootstrap_B": B, "seed": RNG_SEED, "clip": CLIP,
           "analogs": {k: {"stored_analog": v[0], "sign": v[1], "transfer": v[2]} for k, v in ANALOGS.items()},
           "criterion_share": CRITERION_SHARE, "estimates": est, "structures": structures(est, sizes)}
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    for k, e in est.items():
        print(f"{k:28s} n={e['items']:4d} K={e['games']:3d} G={e['G']['mean']:.3f} sd={e['G']['sd']:.3f} "
              f"icc={e['G']['icc']:.3f}")
        for n, c in e["contrasts"].items():
            print(f"   {n:18s} share={c['share']:+.3f} hw={c['stored_half_width']:.3f} sdr={c['sd_ratio']:.3f} "
                  f"icc={c['icc']:.3f} rho_i={c['rho_item']:+.3f} rho_g={c['rho_game']:+.3f} {c['clipping']}")
    for m, d in res["structures"].items():
        for ro, s in d.items():
            print(m, ro, {k: (v["analog"], v["rule"][:20]) for k, v in s["contrasts"].items()
                          if ANALOGS[k][2] == "primary"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
