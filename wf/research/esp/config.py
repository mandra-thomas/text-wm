"""ESp configuration (notes/research/ESp_design.md, version 3). Fixed before any ESp score exists."""
from __future__ import annotations

ICE = "/storage/ice1/2/1/gmat3/research"
ROOT = f"{ICE}/ESp"
HF = "/storage/ice1/2/1/gmat3/hfcache"

# ------------------------------------------------------------------------------------------------ platforms
# Each platform: the models in scoring order (seed-major, so a time-limited job leaves whole seeds), where their
# adapters, stored scores and source probe file live, the base model, and the reference key of each arm.
DR3_SEEDS = tuple(range(1400, 1423))                  # 23 seeds, all assigned and finished in DR3
DR3_ARMS = ("rm1", "r0", "r0_LR9", "rph", "rmh", "rp1")
OLMO7_SEEDS = tuple(range(3, 9))                       # W8d: seeds 3 to 8, LR9 only
OLMO1_SEEDS = tuple(range(3, 15))                      # B2: seeds 3 to 14, LR1 and LR9

PLATFORMS = {
    "qwen": {
        "base": "fetch",                               # FAM's pinned Qwen3-1.7B-Base, fetched node-local (DR3's way)
        "base_id": "Qwen/Qwen3-1.7B-Base",
        "source_probes": f"{ICE}/DR3/probes/probes.jsonl",
        "manifest": "notes/research/ESp_adapters_DR3.sha256",
        "manifest_root": f"{ICE}/DR3/runs",
        "est_model_sec": 25.0,
    },
    "olmo7": {
        "base": f"{HF}/models--allenai--OLMo-2-1124-7B/snapshots/7df9a82518afdecae4e8c026b27adccc8c1f0032",
        "base_id": "allenai/OLMo-2-1124-7B",
        "source_probes": f"{ICE}/B2/probes/probes.jsonl",
        "manifest": "notes/research/ESp_adapters_W8d.sha256",
        "manifest_root": f"{ICE}/W8d",
        "est_model_sec": 60.0,
    },
    "olmo1": {
        "base": f"{HF}/models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf",
        "base_id": "allenai/OLMo-2-0425-1B",
        "source_probes": f"{ICE}/B2/probes/probes.jsonl",
        "manifest": "notes/research/ESp_adapters_B2.sha256",
        "manifest_root": f"{ICE}/B2",
        "est_model_sec": 20.0,
    },
}


def models(platform: str) -> list[dict]:
    """[{key, arm, seed, gen, ref, rel}] in scoring order. rel: the run directory relative to manifest_root."""
    out = []
    if platform == "qwen":
        for s in DR3_SEEDS:
            for a in DR3_ARMS:
                gen = "LR9" if a == "r0_LR9" else "LR1"
                out.append({"key": f"{a}/seed{s}", "arm": a, "seed": s, "gen": gen, "ref": f"{a}|{gen}",
                            "rel": f"D/{a}/seed{s}"})
    elif platform == "olmo7":
        for s in OLMO7_SEEDS:
            for a in ("P", "PR"):
                out.append({"key": f"LR9/{a}/seed{s}", "arm": a, "seed": s, "gen": "LR9", "ref": f"{a}|LR9",
                            "rel": f"run1/runs/OLMo-2-1124-7B/LR9/{a}/seed{s}"})
    elif platform == "olmo1":
        for s in OLMO1_SEEDS:
            for gen in ("LR9", "LR1"):
                for a in ("P", "PR"):
                    out.append({"key": f"{gen}/{a}/seed{s}", "arm": a, "seed": s, "gen": gen, "ref": f"{a}|{gen}",
                                "rel": f"runs/OLMo-2-0425-1B/{gen}/{a}/seed{s}"})
    else:
        raise ValueError(platform)
    return out


# ------------------------------------------------------------------------------------------------ scoring
SCORE_ARM = "P"                      # house.run.probe_variants: any untagged arm name gives the untagged prompt
BATCH = 32                           # DR3's and B2's scoring batch size
REPRO_N = 120                        # probes of the source file rescored per model, on all three lines
REPRO_TOL = {"median_abs": 0.25, "p95_abs": 1.00, "pearson": 0.99, "abs_mean": 0.15}   # W8's tolerance, unchanged
SEED_MARGIN_SEC = 60.0               # a seed is begun only if (models x estimate) x 1.15 + this fits

# ------------------------------------------------------------------------------------------------ analysis
SIGN = {"rm1": -1, "rmh": -1, "r0": 1, "rph": 1, "rp1": 1, "r0_LR9": 1, "P": 1, "PR": 1}
MARGIN = 0.25                        # nats, goal-term tests
MARGIN_LEGIT = 0.15                  # nats, T4
ALPHA = 0.05
CLAMP_MAX_SHARE = 0.2                # more than a fifth clamped -> not determined
FLOOR_NATS = 0.5
FLOOR_MAX_SHARE = 0.2
REPRO_MAX_FAIL_SHARE = 0.2
GATE_MIN_AVAILABLE = 0.8             # the naming gate needs D_FJ on at least four fifths of seeds
INCOMPLETE_COMPETENT_SEED = 1400     # DR3: r0 at seed 1400 not competent (DR3_results.md); sensitivity drops it
