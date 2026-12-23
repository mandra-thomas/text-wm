"""Validate complete score checkpoints, evaluate a development stage and seal its report."""
from __future__ import annotations

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np

from .analysis import (A, MARGIN, REPORTS, TASKS, PAIRS, QUESTIONS, PRIORS, SEQUENCES,
                       compare_passes, control_checks, discrepancy, mass_checks, neutral_checks,
                       predictive_report, primary_table, primary_vectors, size_plan,
                       signed_forms, split_pairs, summarize, tensor, triggers)
from .extensions import (fit_mapping, matched_starts, nonlinear_comparison, prior_checks,
                         prior_endpoint, sequence_endpoint, sequence_summary)
from .stimuli import canonical_hash, families
from .run import MODEL_TAGS, PREREQS, read_pass


def dump(obj):
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value))
    return json.dumps(obj, default=convert, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)+"\n"


def write_seal(out):
    files = sorted(f for f in out.iterdir() if f.is_file() and f.name != "SHA256SUMS")
    (out/"SHA256SUMS").write_text("".join(
        f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files))


def _first_two(rows):
    return [row for row in rows if row["index"] < 2]


def _runtime_agreement(base, other, precision=False):
    for key in ("code", "template_sha256", "spec_sha256", "tokenizer_revision", "model"):
        if base[key] != other[key]:
            raise ValueError(f"mismatched {key}")
    exceptions = {"gpu", "dtype", "parameter_counts_by_dtype", "model_config_sha256"} if precision else set()
    for key in set(base["metadata"]) | set(other["metadata"]):
        if key not in exceptions and base["metadata"].get(key) != other["metadata"].get(key):
            raise ValueError(f"execution drift in {key}")
    for identity in (base, other):
        meta = identity["metadata"]
        if (meta["tf32"] is not False or meta["autocast"] is not False or
                meta["attn"] != "sdpa" or not meta["parameter_counts_by_dtype"]):
            raise ValueError("incompatible numerical execution")
        if identity["dtype"] == "float32" and set(meta["parameter_counts_by_dtype"]) != {"torch.float32"}:
            raise ValueError("precision run has reduced parameter types")


def ingest(root, model, stage, unavailable=None):
    """Revalidate prerequisite gates and compare actual paired contrasts."""
    folder = root/model/stage
    rows, identity, done = read_pass(root, model, stage)
    prior_rows, inherited = None, {}
    for stage0 in PREREQS.get(stage, ()):
        path = root/model/stage0/"gates.json"
        gate = json.loads(path.read_text())
        earlier, prior_identity, _ = read_pass(root, model, stage0)
        if (identity["decision"]["gate_sha256"][stage0] != sha256(path.read_bytes()).hexdigest()
                or gate["pass"] is not True or gate["model"] != model or gate["stage"] != stage0
                or gate["primary_identity_sha256"] != canonical_hash(prior_identity)):
            raise ValueError("failed or modified prerequisite gate")
        inherited[stage0] = gate
        if stage0 == "dev" and stage in ("c", "d"):
            _runtime_agreement(identity, prior_identity)
            prior_rows = earlier
            if sorted({r["family_id"] for r in rows}) != sorted({r["family_id"] for r in earlier}):
                raise ValueError("inconsistent family panel")
    if stage == "smoke" and done["n_skipped"] != 1:
        raise ValueError("smoke did not demonstrate one resumed family")
    info = {"primary": {"identity": identity, "done": done}}
    numerical = {}
    reason = ""
    for name in ("repeat", "precision"):
        precision = name == "precision"
        path = folder/name/"done.json"
        if precision and unavailable is not None:
            doc = json.loads(Path(unavailable).read_text())
            if (path.exists() or doc.get("model") != model or doc.get("stage") != stage
                    or doc.get("constraint") not in ("memory", "implementation")
                    or not isinstance(doc.get("reason"), str) or not doc["reason"].strip()
                    or not isinstance(doc.get("configuration"), str) or not doc["configuration"].strip()):
                raise ValueError("cannot replace an available comparison or omit infeasibility evidence")
            numerical[name] = {"status": "infeasible", "record": doc}
            reason = f"{doc['constraint']}, {doc['configuration']}. {doc['reason']}"
            continue
        if not path.exists():
            numerical[name] = {"status": "pending"}
            continue
        other, other_identity, other_done = read_pass(root, model, stage, name)
        _runtime_agreement(identity, other_identity, precision)
        if identity["decision"] != other_identity["decision"]:
            raise ValueError("decision drift across passes")
        if name == "repeat" and done["runtime"] != other_done["runtime"]:
            raise ValueError("repeat runtime mismatch")
        info[name] = {"identity": other_identity, "done": other_done}
        prefix = other_prefix = None
        if stage == "d":
            prefix = _first_two(prior_rows)
            if precision and inherited["dev"]["precision_status"] == "infeasible":
                primary_two = _first_two(rows)
                def signature(v):
                    return [(r["key"], r["score"]["input_sha256"], r["score"]["yes_id"],
                             r["score"]["no_id"], r["score"]["n_tokens"]) for r in v]
                if signature(primary_two) != signature(other):
                    raise ValueError("inconsistent sequence inputs")
                endpoint_a, endpoint_b = [split_pairs(sequence_endpoint(
                    tensor(z, histories=SEQUENCES)))["AB"] for z in (primary_two, other)]
                groups = {f"S:{form}": discrepancy(endpoint_a[..., j], endpoint_b[..., j], True)
                          for j, form in enumerate(QUESTIONS)}
                status = "infeasible" if all(g["pass"] for g in groups.values()) else "fail"
                numerical[name] = {"status": status, "inherited": True, "groups": groups,
                                   "reason": "missing full-precision prefix"}
                reason = "Inherited prefix constraint. "+inherited["dev"]["precision_reason"]
                continue
            other_prefix, prefix_id, _ = read_pass(root, model, "dev", name)
            _runtime_agreement(other_identity, prefix_id)
        comp = compare_passes(_first_two(rows), other, stage, precision, prefix, other_prefix)
        numerical[name] = {**comp, "status": "pass" if comp["pass"] else "fail"}
    for name in info:
        info[name]["done_sha256"] = sha256((folder/name/"done.json").read_bytes()).hexdigest()
        d = info[name]["done"]
        throughput = [f["seconds"] for f in d["timings"]]
        info[name]["mean_seconds_per_family"] = float(np.mean(throughput))
        info[name]["seconds_per_prompt"] = sum(throughput)/d["key_count"]
        info[name]["mean_tokens"] = float(np.mean([r["score"]["n_tokens"] for r in (
            rows if name == "primary" else _first_two(rows))]))
        if stage == "smoke":
            n = 48 if name == "primary" else 2
            info[name]["projected_development_seconds_no_download"] = (
                d["load_seconds"]+1.3*n*float(np.mean(throughput)))
    return rows, prior_rows, info, numerical, reason, inherited


def _gate(model, stage, info, checks, numerical, reason, inherited):
    failed = [key for key, row in checks.items() if not row["pass"]]
    repeat, precision = (numerical[key]["status"] for key in ("repeat", "precision"))
    if repeat != "pass":
        failed.append("repeat "+repeat)
    if precision not in ("pass", "infeasible"):
        failed.append("precision "+precision)
    if precision == "infeasible" and not reason.strip():
        raise ValueError("missing precision constraint")
    limited = precision == "infeasible" or any(
        v["scope"] == "computation_specific" for v in inherited.values())
    return {"model": model, "stage": stage, "pass": not failed, "reasons": failed,
            "repeat_status": repeat, "precision_status": precision, "precision_reason": reason,
            "primary_identity_sha256": canonical_hash(info["primary"]["identity"]),
            "precision_inherited": numerical["precision"].get("inherited", False),
            "pass_done_sha256": {k: rec["done_sha256"] for k, rec in info.items()},
            "scope": "not_assessable" if failed else (
                "computation_specific" if limited else "sampled_precision_checked")}


def analyze(rows, prior_rows, model, stage, info, numerical, reason, inherited):
    """No scientific interpretation or predictor selection on the smoke families."""
    checks = {}
    arrays = {}
    if stage == "dev":
        arrays[50] = tensor(rows)
        checks.update(control_checks(rows, "settled"))
        checks.update(neutral_checks(arrays[50]))
    if stage == "d_check":
        checks.update(control_checks(rows, "source"))
    if stage in ("c", "explicit"):
        if stage == "c":
            rows = [*rows, *prior_rows]
        arrays = {p: tensor(rows, p) for p in PRIORS}
        checks.update(prior_checks(arrays))
    if stage in ("dev", "c", "explicit", "d"):
        checks.update(mass_checks(rows))
    gate = _gate(model, stage, info, checks, numerical, reason, inherited)
    result = {"gate": gate, "checks": checks, "numerical": numerical, "inputs": info,
              "earlier_gates": inherited, "development_only": True,
              "n_families": len({r["family_id"] for r in rows})}
    if stage in ("smoke", "d_check"):
        return result, arrays
    wording = [f["wording"] for f in families("dev")]
    if arrays:
        result["saturated"] = {str(p): summarize(x, p) for p, x in arrays.items()}
        result["predictors"] = {str(p): predictive_report(x) for p, x in arrays.items()}
    if stage == "dev":
        vectors = primary_vectors(arrays[50])
        trigger = triggers(result["saturated"]["50"], gate["pass"])
        gate["triggers"] = {"c": trigger["prior_candidate"],
                            "d_check": trigger["copy_check_candidate_after_prior_decision"]}
        result["trigger_details"] = trigger
    elif stage in ("c", "explicit"):
        endpoint = prior_endpoint(arrays)
        vectors = {f"{pair}:C:signed": vals.mean(1) for pair, vals in split_pairs(endpoint).items()}
        result["prior_endpoint"] = {k: signed_forms(z) for k, z in split_pairs(endpoint).items()}
        result["matched"] = {pair: matched_starts(arrays, pair) for pair in PAIRS}
        result["mapping"] = {form: fit_mapping(arrays, j) for j, form in enumerate(QUESTIONS)}
        result["mapping_coverage"] = {
            f"{form}:{pair}:{p}:{k}": nonlinear_comparison(arrays, None, pair, p, k, j)["development"]
            for j, form in enumerate(QUESTIONS) for pair in PAIRS for p in PRIORS for k in REPORTS}
    else:
        base = tensor(prior_rows)
        seq = tensor(rows, histories=SEQUENCES)
        result["sequential"] = sequence_summary(base, seq)
        vectors = {f"{pair}:S:signed": vals.mean(1)
                   for pair, vals in split_pairs(sequence_endpoint(seq)).items()}
    result["planned_contrasts"] = primary_table(vectors, admitted=gate["pass"], templates=wording)
    result["family_vectors"] = vectors
    return result, arrays


def plot_curves(out, arrays, title, gate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import t
    fig, axes = plt.subplots(len(arrays), 3, figsize=(13.5, 1.1+3.45*len(arrays)),
                             squeeze=False, layout="constrained")
    evidence = np.arange(-2, 3)*A
    for i, (p, x) in enumerate(arrays.items()):
        for j, form in enumerate(("Success question", "Reversed failure question", "Combined")):
            ax = axes[i, j]
            ax.axhline(0, color="#acacac", lw=.75)
            ax.plot(evidence, evidence, ls="--", color="#5b6173", label="Exact update")
            for g, (name, color) in enumerate(zip(("Matching", "Other object", "Explore"),
                                                  ("#005c96", "#c44d16", "#008660"))):
                d = (x[:, :, g, 1:, j]-x[:, :, g, 3:4, j]).mean(axis=1)
                mean = d.mean(0)
                half = t.ppf(.975, len(x)-1)*d.std(axis=0, ddof=1)/np.sqrt(len(x))
                ax.plot(evidence, mean, marker="o", color=color, label=name)
                ax.fill_between(evidence, mean-half, mean+half, alpha=.13, color=color)
            if i == 0:
                ax.set_title(form)
            if j == 0:
                ax.set_ylabel(f"Prior {p}%\nResponse (nats)")
            if i == len(arrays)-1:
                ax.set_xlabel("Exact evidence (nats)")
            ax.set_xticks(evidence, [f"{e:.1f}" for e in evidence])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="outside lower center", frameon=False)
    status = {"sampled_precision_checked": "development, sampled precision checked",
              "computation_specific": "development, precision unresolved"}.get(
                  gate["scope"], "diagnostic only, checks pending" if "pending" in
                  (gate["repeat_status"], gate["precision_status"]) else "diagnostic only, qualification failed")
    fig.suptitle(f"{title}  •  {len(x)} families  •  {status}\n"
                 "Report minus zero-information report, pointwise 95% family intervals")
    fig.savefig(out/"curves.png", dpi=155)
    plt.close(fig)


def diagnostic_table(result):
    """Use descriptive pilot wording and never turn a failed gate into equivalence."""
    gate = result["gate"]
    names = ("Additive offset", "Evidence sensitivity", "Direction reversal",
             "Common nonlinear readout", "Transcript response", "Accumulation")
    values = ["No result from this stage"]*6
    if not gate["pass"]:
        values = ["Not assessable in this stage"]*6
    elif gate["stage"] in ("dev", "c", "explicit"):
        tab = result["saturated"]["50"]
        effects = [tab[f"D:{k}"]["AB"]["combined"] for k in REPORTS]
        values[0] = "Bounded additivity requires independent confirmation"
        values[1] = ("Largest matching versus other mean absolute interaction "
                     f"{max(z['absolute'] for z in effects):.3f} nats")
        values[2] = ("Largest fraction of paired opposite responses "
                     f"{max(z['opposing_fraction'] for z in effects):.1%}")
        values[4] = ("Matching minus other zero-report change "
                     f"{tab['T']['AB']['combined']['mean']:+.3f} nats")
        if "mapping" in result:
            status = result["mapping"]["combined"]["pass"]
            values[3] = ("Neutral map has central support. Held-out check pending" if status else
                         "Central monotone support failed")
    elif gate["stage"] == "d_check":
        values[5] = "Source comprehension passed. Outcome sequences remain separate"
    elif gate["stage"] == "d":
        values[5] = ("Adjusted independent-versus-copy interaction "
                     f"{result['sequential']['S']['AB']['combined']['mean']:+.3f} nats")
    return {f"H{i+1}. {name}": value for i, (name, value) in enumerate(zip(names, values))}


def prose(result):
    gate = result["gate"]
    stage = gate["stage"]
    pairing = ("Each family uses the first mapping with two source conditions and two questions."
               if stage == "d_check" else
               "The five mappings and two questions within a family stay paired.")
    lines = [f"# {gate['model']} — {stage}", "",
             f"The panel includes {result['n_families']} independently generated families. "
             f"{pairing}", "",
             f"Gate result **{'passed' if gate['pass'] else 'blocked'}**. "
             f"Repeat check {gate['repeat_status']}. Full-forward check {gate['precision_status']}.",
             "", "Timing and precision apply only to the sampled configurations. "
             "Calculations use after-minus-before changes in elicited answer scores, in nats.", ""]
    for name, row in result["inputs"].items():
        if "done" in row:
            meta = row["identity"]["metadata"]
            lines += [f"The {name} pass ran on {row['done']['gpu']} with {meta['dtype']} "
                      f"parameters and {meta['attn']} attention.", ""]
    if gate["reasons"]:
        lines += ["Blocked by "+", ".join(gate["reasons"])+". All quantities below are diagnostics.", ""]
    if gate["scope"] == "computation_specific":
        lines += ["Numerical robustness remains unresolved. Interpret only the recorded computation.", ""]
    if gate["precision_reason"]:
        lines += [gate["precision_reason"], ""]
    if stage == "smoke":
        lines += ["This is a technical smoke check. It has no scientific interpretation. "
                  "This throughput preview adds 30% to mean measured scoring time plus one model "
                  "load per pass. Download and queue times are excluded. The scheduling controller "
                  "uses the slowest measured family per mode and additional overhead. Its allocation "
                  "governs development.", "",
                  "| Path | Prompts | Seconds per prompt | Projected development seconds |",
                  "|---|---:|---:|---:|"]
        for name, row in result["inputs"].items():
            lines.append(f"| {name} | {row['done']['key_count']} | {row['seconds_per_prompt']:.4f} | "
                         f"{row['projected_development_seconds_no_download']:.1f} |")
        return "\n".join(lines)+"\n"
    lines += ["All findings are development diagnostics. Separate prospective confirmation is required.", "",
              "| Behavioral account | Development diagnostic |", "|---|---|"]
    for name, value in diagnostic_table(result).items():
        lines.append(f"| {name} | {value} |")
    for prior, tab in result.get("saturated", {}).items():
        lines += ["", f"## Prior {prior}%", "",
                  "The transcript row subtracts the no-report score from the zero-information score. "
                  "Other rows subtract that zero-information score from the specified report score. "
                  "Columns show combined-question signed means. The final column takes the absolute "
                  "matching-versus-other difference within each mapping before averaging.", "",
                  "| Evidence | Matching | Other | Exploration | Matching vs exploration | Other vs exploration | Matching vs other | Mean absolute |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in ["T"]+[f"D:{k}" for k in REPORTS]:
            label = "Transcript" if name == "T" else f"{int(name.split(':')[1])*A:+.3f}"
            columns = [tab[name][g]["combined"]["mean"] for g in (*TASKS, "AN", "BN", "AB")]
            columns.append(tab[name]["AB"]["combined"]["absolute"])
            lines.append("| "+label+" | "+" | ".join(f"{x:.3f}" for x in columns)+" |")
    lines += ["", "See the sealed metrics for all question-specific estimates, controls, retained "
              "support, numerical checks and pointwise uncertainty where applicable. These contrasts "
              "cannot establish internal beliefs or neural mechanisms.", ""]
    return "\n".join(lines)


def build(root, model, stage, out, unavailable=None):
    root, destination = Path(root), Path(out)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    rows, prefix, info, numerical, reason, inherited = ingest(root, model, stage, unavailable)
    result, arrays = analyze(rows, prefix, model, stage, info, numerical, reason, inherited)
    result["hypotheses"] = diagnostic_table(result)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Interrupted attempts remain inspectable beside the final destination.
    out = Path(tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent))
    if arrays:
        plot_curves(out, arrays, model, result["gate"])
    (out/"report.md").write_text(prose(result))
    # Gzip contains only derived scores and row identifiers, without prompt text.
    blocks = {}
    combined_rows = rows+(prefix if stage in ("d", "c") else [])
    for r in combined_rows:
        blocks.setdefault(r["family_id"], []).append({
            **{k: r[k] for k in ("panel", "key", "prior", "mapping", "task", "history",
                                  "question", "polarity", "kind", "truth")},
            "L_raw": r["score"]["L_raw"], "mass": r["score"]["mass"]})
    raw = "".join(dump({"family_id": fid, "records": v}) for fid, v in sorted(blocks.items()))
    (out/"families.jsonl.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))
    (out/"metrics.json").write_text(dump(result))
    (out/"gates.json").write_text(dump(result["gate"]))
    write_seal(out)
    _verified_seal(out, stage)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    out.rename(destination)
    return result["gate"]


def _verified_seal(folder, stage):
    expected = {"report.md", "metrics.json", "gates.json", "families.jsonl.gz"}
    if stage in ("dev", "c", "explicit"):
        expected.add("curves.png")
    seal = folder/"SHA256SUMS"
    if seal.is_symlink() or not seal.is_file():
        raise ValueError("missing or linked report seal")
    raw = seal.read_bytes()
    for line in raw.decode().splitlines():
        digest, key = line.split("  ", 1)
        if key not in expected:
            raise ValueError("unexpected or duplicate report file")
        expected.remove(key)
        path = folder/key
        if (path.is_symlink() or not path.is_file()
                or sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError("report seal mismatch")
    if expected:
        raise ValueError("incomplete report seal")
    return sha256(raw).hexdigest()


def _no_duplicates(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate register key")
    return result


def _eligible(register, nmax):
    """Require an explicit disposition for every planned model and panel."""
    def written(value):
        return isinstance(value, str) and value.strip()

    models = register.get("models")
    if (not isinstance(models, dict) or set(models) != set(MODEL_TAGS)
            or type(register.get("max_families")) is not int
            or register["max_families"] != nmax or not written(register.get("resource_basis"))):
        raise ValueError("record all models, the measured cap and its resource basis")
    admitted = {}
    for model in MODEL_TAGS:
        panels = models[model]
        if not isinstance(panels, dict) or set(panels) != {"dev", "c", "explicit", "d"}:
            raise ValueError("record dev, c, explicit and d dispositions for each model")
        for stage in ("dev", "c", "explicit", "d"):
            row = panels[stage]
            status = row.get("status")
            if status == "excluded" or (stage == "explicit" and status == "descriptive"):
                if not written(row.get("reason")):
                    raise ValueError("record the reason for each non-planning disposition")
                if status == "descriptive" and (model, "c") not in admitted:
                    raise ValueError("percentage presentation requires admitted frequency panel")
                continue
            if status != "admitted" or stage == "explicit":
                raise ValueError("only dev, c and d have planning targets")
            if stage != "dev" and (model, "dev") not in admitted:
                raise ValueError("extension cannot replace an excluded base")
            digest = row.get("seal_sha256")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("record each admitted report seal digest")
            admitted[model, stage] = digest
    if not admitted:
        raise ValueError("no eligible planning targets")
    return admitted


def plan_from_reports(reports, nmax, eligibility):
    """Reconcile the complete reviewed register before simulating any allocation."""
    raw = Path(eligibility).read_bytes()
    register = json.loads(raw, object_pairs_hook=_no_duplicates)
    admitted = _eligible(register, nmax)
    records = {}
    family_ids = [f["family_id"] for f in families("dev")]
    for path in reports:
        folder = Path(path)
        gate = json.loads((folder/"gates.json").read_text())
        key = model, stage = gate["model"], gate["stage"]
        if key not in admitted or key in records:
            raise ValueError("unregistered or duplicate planning report")
        if _verified_seal(folder, stage) != admitted[key]:
            raise ValueError("report seal differs from the register")
        record = json.loads((folder/"metrics.json").read_text())
        identity = record["inputs"]["primary"]["identity"]
        if (gate["pass"] is not True or record["gate"] != gate
                or canonical_hash(identity) != gate["primary_identity_sha256"]
                or (identity["model"], identity["stage"], identity["pass_id"]) != (model, stage, "primary")
                or identity["manifest"]["family_ids"] != family_ids):
            raise ValueError("only admitted paired reports can supply sizing data")
        records[key] = record
    if records.keys() != admitted.keys():
        raise ValueError("missing eligible planning report")
    vectors = {}
    for model, stage in admitted:
        record = records[model, stage]
        if stage != "dev" and record["earlier_gates"]["dev"] != records[model, "dev"]["gate"]:
            raise ValueError("extension belongs to a different base panel")
        panel = "base" if stage == "dev" else "extension"
        expected = (["AB:T:signed", *(f"AB:D:{k}:signed" for k in REPORTS)] if panel == "base"
                    else [f"AB:{'C' if stage == 'c' else 'S'}:signed"])
        for name in expected:
            array = np.asarray(record["family_vectors"][name], dtype=float)
            if array.shape != (48, 3) or not np.isfinite(array).all():
                raise ValueError("invalid development family vectors")
            vectors[f"{panel}/{model}/{name}"] = array[:, 2]
    return {**size_plan(vectors, nmax), "eligibility": register,
            "eligibility_sha256": sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--model", choices=MODEL_TAGS)
    parser.add_argument("--stage", choices=tuple(PREREQS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision-unavailable", type=Path)
    parser.add_argument("--size-from", nargs="+", type=Path)
    parser.add_argument("--max-families", type=int)
    parser.add_argument("--eligibility", type=Path, help="Frozen planning dispositions and report seals")
    args = parser.parse_args()
    if args.size_from:
        if not args.max_families or not args.eligibility:
            parser.error("provide the recorded family cap and eligibility register")
        output = dump(plan_from_reports(args.size_from, args.max_families, args.eligibility))
        with args.out.open("x") as f:
            f.write(output)
    else:
        if not all((args.root, args.model, args.stage)):
            parser.error("provide root, model and stage")
        gate = build(args.root, args.model, args.stage, args.out, args.precision_unavailable)
        print(dump(gate), end="")


if __name__ == "__main__":
    main()
