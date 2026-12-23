"""Deterministic measurement validation. No model loading, scoring or admission."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .analysis import (A, BASE, QUESTIONS, PRIORS, SEQUENCES, TASKS, changes, primary_vectors,
                       predictive_report, split_pairs, summarize)
from .extensions import fit_mapping, nonlinear_update, sequence_endpoint
from .report import dump, write_seal
from .stimuli import oracle

ACCOUNTS = ("H1", "H2", "H3", "H4", "H5", "H6", "label_only", "order_only",
            "form_cancellation", "mapping_cancellation")
LABELS = ("Additive offset", "Different positive slopes", "Opposite slopes",
          "Monotone readout", "Transcript shift", "Copy double counting")


def plant(name, prior=50, histories=BASE, n=48, heterogeneity=False, split="dev"):
    """Pure programmed scores on the real oracle grid, independent of the scorer."""
    if name not in ACCOUNTS:
        raise ValueError("unknown synthetic case")
    w = np.arange(n, dtype=float)+(0 if split == "dev" else 1000)
    offsets = np.array([.4, -.4, 0.])*A
    x = oracle(prior, ())["log_odds"]
    out = np.zeros((n, 5, 3, len(histories), 3))
    for position, history in enumerate(histories):
        e = oracle(prior, history)["total_evidence"]
        beta = {"H2": [1.6, .4, 1.], "H3": [1.2, -.7, 1.]}.get(name, [1., 1., 1.])
        s = x+offsets+np.array(beta)*e
        if name == "H4":
            knots = np.arange(-5, 6)*A
            s = np.interp(s, knots, knots+.065*knots**2)
        if name == "H5" and history:
            s += np.array([.9, -.5, 0.])
        if len(history) == 2 and history[1] == "copy":
            if name == "H6":
                s[0] += history[0]*A
            if name == "label_only":
                s[0] += 2.
        if name == "order_only" and len(history) == 2 and history[1] != "copy":
            s[0] += (history[1]-history[0])*.2
        out[:, :, :, position, :2] = s[None, None, :, None]
        if name == "form_cancellation":
            out[:, :, 0, position, :2] += np.array([e, -e])
        if name == "mapping_cancellation":
            out[:, :, 0, position, :2] += np.array([1., -1., -1., 1., 0.])[None, :, None]*e
        if heterogeneity:
            out[:, :, 0, position, :2] += .02*e*np.sin(w)[:, None, None]
    out[..., 2] = out[..., :2].mean(axis=-1)
    return out


def run_validation(out):
    """Keep programmed counterexamples distinct from real smoke and pilot results."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    data = {"kind": "synthetic_only", "actual_model_queries": 0,
            "oracle": [{"prior": p, "history": h, **oracle(p, h)}
                       for p in PRIORS for h in BASE+SEQUENCES], "cases": {}}
    lines = ["# Synthetic validation of evidence-response measurements", "",
             "These scores are deterministic mathematical constructions. They validate the "
             "analysis and supply no model findings or admission decisions. The two paired "
             "questions are scored in a common success orientation. All changes use after minus before.", "",
             "At the strong positive report, the table contrasts the task naming the queried "
             "object with the task naming the other object. The transcript effect is the response "
             "to a zero-information reading. The evidence effect compares an informative reading "
             "with that zero reading. The final column measures the task difference in adjusted "
             "independent-versus-copy sensitivity, averaged in the evidence direction.", "",
             "| Programmed behavior | Transcript | Evidence | Evidence, absolute | Opposing responses | Copy sensitivity |",
             "|---|---:|---:|---:|---:|---:|"]
    for i, name in enumerate(ACCOUNTS):
        x = plant(name)
        seq = plant(name, histories=SEQUENCES)
        tab = summarize(x)
        result = {"transcript": tab["T"]["AB"], "evidence": tab["D:2"]["AB"],
                  "strong_negative": tab["D:-2"]["AB"],
                  "sequence_endpoint": float(split_pairs(sequence_endpoint(seq))["AB"][..., 2].mean()),
                  "order_plus_minus_vs_minus_plus": float(split_pairs(
                      seq[:, :, :, SEQUENCES.index((1, -1))] -
                      seq[:, :, :, SEQUENCES.index((-1, 1))])["AB"][..., 2].mean()),
                  "planned_base_slots": len(primary_vectors(x)),
                  "losses": {k: v["overall"]["mean"] for k, v in
                             predictive_report(x, plant(name, split="test"))["loss"]["combined:squared"].items()}}
        if name == "H4":
            fit = fit_mapping({p: plant(name, p) for p in PRIORS})
            predictions = nonlinear_update(fit, x[:, :, :, 3, 2], 2)
            result["mapping"] = fit
            result["unsupported_flag"] = bool(np.isnan(nonlinear_update(fit, 1e3, 2)))
            result["maximum_supported_error"] = float(np.max(np.abs(
                changes(x)[:, :, :, -1, 2]-predictions)))
        data["cases"][name] = result
        label = f"{name}. {LABELS[i]}" if i < len(LABELS) else name.replace("_", " ").capitalize()
        d = result["evidence"]["combined"]
        def fmt(v):
            return f"{v:.3f}" if abs(v) >= .0005 else "0.000"
        lines.append(f"| {label} | {fmt(result['transcript']['combined']['mean'])} | "
                     f"{fmt(d['mean'])} | {fmt(d['absolute'])} | {d['opposing_fraction']:.0%} | "
                     f"{fmt(result['sequence_endpoint'])} |")
    lines += ["", "The common monotone map generates a response interaction without a reversal. "
              "The neutral fit recovers its supported predictions, and an out-of-range start is "
              "refused. A constant source-label offset disappears after the two-zero control. "
              "Task-specific copy double counting survives that control. Opposite changes across "
              "forms cancel in the combined score, while opposite mapping effects survive in the "
              "within-mapping absolute summary. The order-only plant affects order contrasts and "
              "need not change the copy endpoint. Different task slopes and a common nonlinear "
              "readout can also shift the copy endpoint even when a copy contributes no additional "
              "latent evidence. A nonzero endpoint alone cannot identify double counting.", "",
              "The held-out synthetic scores obey the same deterministic equations as training. "
              "Their losses verify calculations only. There is no empirical sampling uncertainty "
              "or power estimate. The machine-readable file also enumerates the exact oracle for "
              "all five priors and every history.", ""]
    (out/"metrics.json").write_text(dump(data))
    (out/"report.md").write_text("\n".join(lines))
    write_seal(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run_validation(parser.parse_args().out)
