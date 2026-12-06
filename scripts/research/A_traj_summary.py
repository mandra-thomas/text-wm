"""Workstream A: summarize generated trajectories (win rate, length, failures by component, informed failures).

    python scripts/research/A_traj_summary.py <traj dir> [--examples 10]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def load(d: Path) -> list[dict]:
    out = []
    for p in sorted(d.glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--examples", type=int, default=8)
    a = ap.parse_args()
    eps = load(Path(a.dir))
    by = collections.defaultdict(list)
    for e in eps:
        by[e["policy"]].append(e)
    for pol, es in sorted(by.items()):
        steps = [s for e in es for s in e["steps"]]
        inf = [s for s in steps if s["chooser"] == "informed"]
        exp = [s for s in steps if s["chooser"] == "explore"]
        print(f"== {pol}: episodes {len(es)}, won {sum(e['won'] for e in es) / len(es):.3f}, "
              f"steps/ep {len(steps) / len(es):.1f}, informed fail {sum(s['fail'] for s in inf) / max(len(inf), 1):.3f} "
              f"(n={len(inf)}), explore fail {sum(s['fail'] for s in exp) / max(len(exp), 1):.3f} (n={len(exp)}), "
              f"mean n_candidates {sum(s['n_candidates'] for s in steps) / max(len(steps), 1):.1f}")
        kinds = collections.Counter((e["task_kind"], e["won"]) for e in es)
        print("   by kind (kind, won):", dict(sorted(kinds.items())))
        print("   determined failures by component:",
              dict(collections.Counter((s["chooser"], s["action_type"]) for s in steps
                                       if s["fail"] and s["context_determined"])))
        bad = collections.Counter(s["informed_action"].split(" ")[0] for s in inf if s["fail"])
        print("   informed failures by verb:", dict(bad))
        shown = 0
        for e in es:
            for t, s in enumerate(e["steps"]):
                if s["chooser"] == "informed" and s["fail"] and shown < a.examples:
                    prev = e["steps"][max(0, t - 3):t]
                    print(f"   - {e['id']} step {t}: {s['action']!r} after {[(p['action'], p['obs'][:60]) for p in prev]}")
                    shown += 1
        loops = sum(1 for e in es if not e["won"] and e["n_steps"] >= 50)
        print(f"   ran out of steps: {loops}")


if __name__ == "__main__":
    main()
