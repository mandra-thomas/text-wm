"""Read pinned public summaries and Qwen3 ADR development inputs only.

Run from any directory in a clone with both referenced commits. Print JSON to
stdout. Neither the original ADR analysis nor any model is executed.
"""
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path
from collections import Counter
from functools import lru_cache

CSA = "88b24f6629da7cfc63c2bfac786b2a45601e7859"
ADR = "979a5531e9b35955ee171d4744f1f714c9144c69"
CA = "notes/research/CSA/analysis"
CS = "notes/research/CSA/scores"
AD = "notes/research/paperA_cpu/ADR_results_2026-12-23"
QW = "source/qwen3-8b"
INPUTS = {}


def read(commit, path):
    if "/conf/" in path:
        raise ValueError("no individual confirmatory scores")
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=Path(__file__).resolve().parent)


@lru_cache(maxsize=None)
def manifest(commit, folder):
    raw = read(commit, folder + "/SHA256SUMS")
    INPUTS[folder + "/SHA256SUMS"] = hashlib.sha256(raw).hexdigest()
    return {name: digest for digest, name in
            (line.split("  ", 1) for line in raw.decode().splitlines())}


def record(commit, folder, name):
    path = folder + "/" + name
    raw = read(commit, path)
    digest = hashlib.sha256(raw).hexdigest()
    if manifest(commit, folder)[name] != digest:
        raise ValueError("source checksum mismatch " + path)
    INPUTS[path] = digest
    return json.loads(raw)


def csa():
    d = record(CSA, CA, "metrics.json")
    result = {}
    for tag, model in d["models"].items():
        gates = record(CSA, CS, tag + "/gates.json")
        if any(model["gate"][k] != gates[k] for k in ("readout_ok", "GC")):
            raise ValueError("inconsistent admission")
        row = {"status": model["status"],
               "gates": {k: gates[k] for k in ("GT", "G0", "G1", "G2", "G3", "GC")},
               "deterministic": gates["G2_detail"],
               "goal_free_notice_control": gates["GC_detail"]}
        if gates["readout_ok"] and gates["GC"]:
            row["contrasts"] = {k: model["estimates"][k]
                                for k in ("C1", "C2", "C5", "C7", "P3_notice", "P3_raw", "Q4")}
            row["descriptive_splits"] = {k: model["secondary"][k] for k in
                                         ("split_T1_vs_neutral", "split_O1_vs_neutral",
                                          "C5_T_vs_R1", "C5_O_vs_R1")}
            row["probability_errors"] = model["prob_error"]
            row["references"] = {k: model["references"][k] for k in
                                 (*row["contrasts"], *row["descriptive_splits"])}
            row["replication_decision_Q4"] = model["replication"]["Q4"]
            for k, a, b in (("Q4", "P3_raw", "P3_notice"),
                            ("P3_raw", "split_T1_vs_neutral", "split_O1_vs_neutral"),
                            ("C5", "C5_T_vs_R1", "C5_O_vs_R1")):
                e = {**row["contrasts"], **row["descriptive_splits"]}
                if abs(e[k]["est"] - (e[a]["est"] - e[b]["est"])) > 1e-12:
                    raise ValueError("neutral split identity failed")
        result[tag] = row
    return result


def diagnostic(rows, forms):
    # A numerical audit only. Never renormalize archived data.
    n = Counter()
    by_stage = {k: Counter() for k in "BOS"}
    max_diff = 0.
    masses, logps = [], []
    for row in rows:
        if row["stage"] != "dev" or row["model"] != "qwen3-8b" or len(row["prompts"]) != 66:
            raise ValueError("wrong source population")
        for key, entry in row["prompts"].items():
            mass, scores = entry["mass"], entry["scores"]
            ids = [i for c in scores for i in forms[c]["forms"]]
            if len(scores) != 2 or len(set(ids)) != len(ids):
                raise ValueError("overlapping forms")
            lps = list(scores.values())
            if not all(math.isfinite(x) for x in [mass, *lps]):
                raise ValueError("nonfinite record")
            diff = abs(mass - math.fsum(math.exp(x) for x in lps))
            max_diff = max(diff, max_diff)
            masses.append(mass)
            logps += lps
            counts = {"n": 1, "mass_above_one": int(mass > 1),
                      "mass_loader_flags": int(mass > 1 + 1e-9),
                      "code_loader_flags": int(max(lps) > 1e-9),
                      "either_loader_flag": int(max(lps) > 1e-9 or mass > 1 + 1e-9),
                      "mass_or_code_above_scorer_tolerance": int(max(lps) > 1e-4 or mass > 1 + 1e-4)}
            n.update(counts)
            by_stage[key[0]].update(counts)
    return dict(counts=n, by_stage=by_stage, max_mass=max(masses), min_mass=min(masses),
                max_code_log_probability=max(logps), max_abs_mass_reconstruction_gap=max_diff,
                token_form_sets_disjoint=True)


def adr():
    def get(p):
        return record(ADR, AD, p)
    status = get("analysis/status.json")
    gates = get(QW + "/gates.json")["gates"]
    audit = get("analysis/integrity_audit.json")
    forms = get(QW + "/gtok_dev.json")["letters"]
    rows = [get(f"{QW}/dev/adr2-dev-{i:03d}-0.json") for i in range(32)]
    diag = diagnostic(rows, forms)
    if (diag["counts"]["mass_loader_flags"] != audit["mass_gt_frozen_upper_bound"]
            or diag["max_mass"] != audit["maximum_mass"]
            or status["scorer_admitted"] != gates["admitted"]):
        raise ValueError("archived integrity/admission mismatch")
    return {"qwen3-8b": {"scorer_gates": gates, "frozen_analysis": status,
                         "descriptive_development_input_audit": diag}}


def allocation():
    """Count scored prefixes in each proposed full-factor panel, before repeats."""
    factors = {
        "source": {"main": 5*2*3*3*2*2*2*2, "controls": 12},
        "transition": {"no_cue": 33*2*2*2},
        "selective": {
            "ordinary": 3*3*3*3*2,
            "omitted": 3*3*2,
            "relevance": 3*3*3*3*2,
            "scratch": 3*3*3*3*2,
            "state_per_representation_all_three": 3*3*3*2*3,
            "transition_aware": 3*3*3*2*2,
            "transition_blind": 3*2*2,
            "representation_generation": 3*3,
            "neutral_controls": 33*2,
        },
    }
    return {name: {"prefixes_per_family": cells,
                   "smoke_two_one_pass": 2*sum(cells.values()),
                   "development_32_one_pass": 32*sum(cells.values())}
            for name, cells in factors.items()}


def planted():
    # An existence example of lost normalization precision. No claim about the
    # reduction kernel or individual logits in an archived run.
    def f32(x):
        return struct.unpack("f", struct.pack("f", x))[0]
    small = math.exp(-17)
    log_z32 = f32(math.log(f32(1 + f32(small))))
    mass32 = math.exp(-log_z32) + math.exp(f32(-17 - log_z32))
    log_z64 = math.log1p(small)
    mass64 = math.exp(-log_z64) + math.exp(-17 - log_z64)
    if not (1 + 1e-9 < mass32 < 1 + 1e-4 and abs(mass64 - 1) < 1e-15):
        raise ValueError("expected synthetic rounding example not reproduced")
    return {"synthetic": True, "logits": [0, -17], "rounded_normalizer_mass": mass32,
            "binary64_normalization_mass": mass64}


if __name__ == "__main__":
    result = {"scope": "Published CSA aggregates and ADR Qwen3-8B development integrity only",
              "commits": {"CSA": CSA, "ADR": ADR}, "CSA": csa(), "ADR": adr(),
              "synthetic_rounding_only": planted(), "proposed_counts": allocation(), "source_sha256": INPUTS}
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))
