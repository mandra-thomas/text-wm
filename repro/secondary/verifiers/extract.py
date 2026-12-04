"""Build repro/secondary/verifiers/data/ from the archived run folders (run by the authors, not by the grader).

    python extract.py --archive <text-wm-runs-archive> --snapshot <dir with optionc-01cad81/ extracted>

Every action string is replaced by an opaque per-game token "<k><G|N>": k is the order in which the action was first
met in that game (across all files read, in the order read), and the suffix says whether the action names the game's
real goal object (G) or not (N), computed with the study's own `names_object` at commit 01cad81. Identity of actions
within a game (which the divergence and drift measures compare) is preserved; no text is kept. Step-0 candidates keep
only derived flags (worked, is a "go to" action, targets the goal object, is the agent's proposal).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
NOTHING = "Nothing happens."

OPTIONC_RUNS = {  # analysis name -> archive folder (relative to the archive root), as in optionc_analysis/config.json
    "optionc_qwen3-8b_obs": "text-wm-fix40/runs/optionc_qwen3-8b_obs",
    "optionc_qwen3-8b_yn": "text-wm-fix40/runs/optionc_qwen3-8b_yn",
    "optionc_qwen3-8b_yn_argmax": "text-wm-fix40/runs/optionc_qwen3-8b_yn_argmax",
}
RQ3 = "text-wm-fix11/runs/rq3"  # runs/rq3 at fix40 is a link to the cluster's text-wm-fix11/runs/rq3
STEP0_RUNS = {"llama3.1-8b": "text-wm-fix40/runs/optionc_step0_llama3.1-8b",
              "qwen3-8b": "text-wm-fix40/runs/optionc_step0_qwen3-8b"}
STAGE1A = {"llama3.1-8b": "text-wm-fix30/runs/decisionsim_score_llama3.1-8b",
           "qwen3-8b": "text-wm-fix30/runs/decisionsim_score_qwen3-8b"}
TRANSITIONS = {f"rq12_transitions_s{i}": f"text-wm-fix17/runs/rq12_transitions_s{i}" for i in range(3)}

STEP_KEYS = ("t", "failed", "proposal_failed", "override", "reason", "repeat", "proposal_format_error",
             "proposal_targets_goal", "chosen_targets_goal", "won", "proposal_accepted", "proposal_L")
EP_KEYS = ("game_id", "split", "arm", "rule", "seed", "model", "readout", "steps", "success")
SUMMARY_KEYS = ("score_S", "n_invalid", "n_override", "n_override_harm", "n_override_help", "override_net_harm",
                "n_invalid_first10", "n_rejected", "n_abstained", "step0_override", "step0_rejected", "n_repeats",
                "longest_rejection_run", "n_format_errors")
SCORE_KEYS = ("transition_id", "game_id", "state_idx", "arm", "readout", "L", "L_raw")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_gz(name: str, rows: list[dict]) -> None:
    raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    with open(DATA / name, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g:
        g.write(raw)


class Tokens:
    def __init__(self, names_object, goals: dict[str, str]):
        self.names_object, self.goals, self.maps = names_object, goals, {}

    def __call__(self, game: str, action: str) -> str:
        m = self.maps.setdefault(game, {})
        if action not in m:
            m[action] = f"{len(m)}{'G' if self.names_object(action, self.goals[game]) else 'N'}"
        return m[action]


SOURCES: dict[str, dict] = {}
ROOT = Path()


def src(file: str, run: str, path: Path, sha_file: Path) -> None:
    s = SOURCES.setdefault(file, {"runs": {}})
    r = s["runs"].setdefault(run, {"git_sha": sha_file.read_text().strip(), "files": {}})
    r["files"][str(path.relative_to(ROOT))] = sha256(path)


def finish() -> None:
    old = json.loads((DATA / "SOURCES.json").read_text()) if (DATA / "SOURCES.json").exists() else {}
    old.update(SOURCES)
    (DATA / "SOURCES.json").write_text(json.dumps(old, indent=2, sort_keys=True) + "\n")
    print({k: (DATA / k).stat().st_size for k in SOURCES})


def part_optionc(root: Path) -> None:
    """Option C, with the study's code at 01cad81 (first on sys.path)."""
    from wf.data.goals import names_object, parse_task_line
    from wf.optionc import episode_summary

    # ---- Option C episodes (closed loop) ----
    raw_eps: list[tuple[str, dict]] = []
    for name, rel in OPTIONC_RUNS.items():
        for sh in sorted(p for p in (root / rel).glob("shard_*_of_*") if p.is_dir()):  # complete_shards' order
            f = sh / "episodes.jsonl"
            src("optionc_episodes.jsonl.gz", rel + "/" + sh.name, f, sh / "git_sha")
            raw_eps += [(name, e) for e in read_jsonl(f)]
    goals = {}
    for _, e in raw_eps:
        g = parse_task_line(e["task_line"]).goal_object
        assert goals.setdefault(e["game_id"], g) == g
    rq3_eps = []
    for sh in sorted(p for p in (root / RQ3).glob("shard_*") if p.is_dir()):
        f = sh / "episodes.jsonl"
        src("optionc_rq3_none_episodes.jsonl.gz", RQ3 + "/" + sh.name, f, sh / "git_sha")
        rq3_eps += [e for e in read_jsonl(f) if e.get("condition") == "none"]
    tok = Tokens(names_object, goals)
    out = []
    for name, e in raw_eps:
        g = e["game_id"]
        tr = []
        for s in e["trace"]:
            r = {k: s[k] for k in STEP_KEYS if k in s}
            r["chosen"] = tok(g, s["chosen"])
            r["proposal"] = tok(g, s["proposal"])
            if "alt_L" in s:
                r["alt_L"] = {tok(g, x): v for x, v in s["alt_L"].items()}
            if "shadow" in s:
                r["shadow"] = {arm: {"proposal_L": v["proposal_L"], "alt_L": {tok(g, x): y for x, y in v["alt_L"].items()}}
                               for arm, v in s["shadow"].items()}
            tr.append(r)
        rec = {"run": name, **{k: e[k] for k in EP_KEYS}, "trace": tr}
        # the episode summaries are recomputed from these fields by recompute.py; check that here
        summ = episode_summary({**rec, "trace": [dict(s, proposal_obs=None) for s in tr]}, 30)
        assert all(summ[k] == e[k] for k in SUMMARY_KEYS), (name, g)
        out.append(rec)
    write_gz("optionc_episodes.jsonl.gz", out)
    rq3_out = [{"game_id": e["game_id"], "condition": e["condition"], "success": e["success"],
                "trace": [{"executed": tok(e["game_id"], s["executed"])} for s in e["trace"]]} for e in rq3_eps]
    write_gz("optionc_rq3_none_episodes.jsonl.gz", rq3_out)

    # ---- Option C step-0 check ----
    with tempfile.TemporaryDirectory() as td:
        for k, rel in TRANSITIONS.items():
            os.symlink(root / rel, Path(td) / k)
        os.environ["RUNS_DIR"] = td
        from wf.optionc import step0_states

        states = step0_states(list(TRANSITIONS))
    for k, rel in TRANSITIONS.items():
        src("optionc_step0_states.jsonl.gz", rel, root / rel / "transitions.jsonl", root / rel / "git_sha")
    st_out = []
    for s in states:
        cands = []
        for t in s["candidates"]:
            cands.append({"id": t["id"], "ok": (t.get("true_obs") or "").strip() != NOTHING,
                          "goto": t["action"].startswith("go to "), "targets_goal_object": bool(t.get("targets_goal_object")),
                          "is_proposal": t["action"] == s["proposal"]})
        assert sum(c["is_proposal"] for c in cands) == 1
        st_out.append({"game_id": s["game_id"], "state_idx": s["state_idx"], "candidates": cands})
    write_gz("optionc_step0_states.jsonl.gz", st_out)
    ids = {c["id"] for s in st_out for c in s["candidates"]}
    rec_out, s1a_out = [], []
    for m, rel in STEP0_RUNS.items():
        f = root / rel / "scoring.jsonl"
        src("optionc_step0_scores.jsonl.gz", rel, f, root / rel / "git_sha")
        rec_out += [{"model": m, **{k: r[k] for k in SCORE_KEYS if k in r}} for r in read_jsonl(f)]
    for m, rel in STAGE1A.items():
        for sh in sorted((root / rel).glob("shard_*")):
            f = sh / "scoring.jsonl"
            src("optionc_step0_stage1a.jsonl.gz", rel + "/" + sh.name, f, sh / "git_sha")
            s1a_out += [{"model": m, "transition_id": r["transition_id"], "condition": r["condition"], "L": r["L"]}
                        for r in read_jsonl(f)
                        if r["transition_id"] in ids and r["condition"] in ("yn_aligned", "yn_swapped", "yn_absent")]
    write_gz("optionc_step0_scores.jsonl.gz", rec_out)
    write_gz("optionc_step0_stage1a.jsonl.gz", s1a_out)



STAGE1A_ALL = {m: f"text-wm-fix30/runs/decisionsim_score_{m}" for m in ("qwen3-8b", "llama3.1-8b")}
STAGE1A_DIGEST = "5b6fa14d3ff20383"  # decisionsim_score_*/config.json sample_digest; notes/decisionsim_metrics.json


def part_decisionsim(root: Path) -> None:
    """Stage 1a (fixed menus), with main's code (wf/decisionsim.py is unchanged from eeeb7dd to main). The committed
    analysis read only Qwen3-8B and Llama-3.1-8B (the three family models were still 'waiting'), so only theirs."""
    import wf.decisionsim as d

    with tempfile.TemporaryDirectory() as td:
        for k, rel in TRANSITIONS.items():
            os.symlink(root / rel, Path(td) / k)
        os.environ["RUNS_DIR"] = td
        states = d.select_states(d.build_states(d.load_items(list(TRANSITIONS)), 20260924), "all", 20260924)
    assert d.sample_digest(states) == STAGE1A_DIGEST
    for k, rel in TRANSITIONS.items():
        src("decisionsim_states.jsonl.gz", rel, root / rel / "transitions.jsonl", root / rel / "git_sha")
    out = []
    for s in states:
        ranks = {t["id"]: r for r, t in enumerate(sorted(s["candidates"], key=d.tie_key))}
        cands = [{"id": t["id"], "ok": d.succeeded(t), "context_determined": t.get("context_determined"),
                  "targets_goal_object": t.get("targets_goal_object"), "is_proposal": t["action"] == s["proposal"],
                  "tie_rank": ranks[t["id"]]} for t in s["candidates"]]
        assert sum(c["is_proposal"] for c in cands) == 1
        out.append({"game_id": s["game_id"], "state_idx": s["state_idx"], "has_swap": bool(s["swap"]),
                    "candidates": cands})
    write_gz("decisionsim_states.jsonl.gz", out)
    rows = []
    for m, rel in STAGE1A_ALL.items():
        for sh in sorted((root / rel).glob("shard_*")):
            f = sh / "scoring.jsonl"
            src("decisionsim_scores.jsonl.gz", rel + "/" + sh.name, f, sh / "git_sha")
            rows += [{"model": m, "transition_id": r["transition_id"], "condition": r["condition"], "L": r["L"]}
                     for r in read_jsonl(f)]
    write_gz("decisionsim_scores.jsonl.gz", rows)


AGENT_LABELS = "text-wm-fix29/runs/decisionsim_agent_label"  # runs/decisionsim_agent_label at fix37 links here
AGENT_SCORES = {m: f"text-wm-fix37/runs/decisionsim_agent_score_{m}" for m in ("llama3.1-8b", "mistral-7b-v0.3", "qwen3-8b")}
CAND_FLAGS = ("action_type", "admissible", "context_determined", "failed", "progress", "shared_location",
              "targets_goal_object", "won")
LAB_KEYS = ("game_id", "state_idx", "history_goal_agnostic", "rank1_replay_ok", "history_replay_ok",
            "greedy_fresh_agrees", "list_meta")


def part_agent(root: Path) -> None:
    """Stage 1b (the agent's own ranked candidates), with main's code (wf/decisionsim_agent.py is unchanged from
    2a05707 to main). Each action key (the hash of the normalised action) becomes a per-game token "a<n>", n in order
    of first appearance over the game's states (candidates first, then list entries), so an action's identity across
    a game's states is kept (the loop sensitivity, first_occurrence, needs it); score transition ids (game#step#key)
    are rewritten with the same tokens. action_type is the verb class."""
    import wf.decisionsim_agent as D

    labs = []
    for sh in sorted(p for p in (root / AGENT_LABELS).glob("shard_*_of_*") if p.is_dir()):
        f = sh / "labels.jsonl"
        src("agent_labels.jsonl.gz", AGENT_LABELS + "/" + sh.name, f, sh / "git_sha")
        labs += read_jsonl(f)
    labs.sort(key=lambda r: (r["game_id"], r["state_idx"]))  # as load_labels
    out, remap, games = [], {}, {}
    for lab in labs:
        tok = games.setdefault(lab["game_id"], {})
        get = lambda k: tok.setdefault(k, f"a{len(tok)}")
        cands = []
        assert len({c["key"] for c in lab["candidates"]}) == len(lab["candidates"])
        for c in lab["candidates"]:
            assert D.akey(c["action"]) == c["key"]
            cands.append({"action": get(c["key"]), "key": get(c["key"]), **{k: c.get(k) for k in CAND_FLAGS},
                          "server_error": None if c.get("server_error") is None else "server_error"})
        lists = {}
        for name, entries in lab["lists"].items():
            lists[name] = [{"action": get(D.akey(e["action"])), "rank": e["rank"], "count": e["count"],
                            "greedy": e["greedy"]} for e in entries]
        pre = f"{lab['game_id']}#{int(lab['state_idx']):02d}#"
        for k, v in tok.items():
            remap[pre + k] = pre + v
        out.append({**{k: lab.get(k) for k in LAB_KEYS}, "swap": "swap" if lab.get("swap") else None,
                    "lists": lists, "candidates": cands})
    write_gz("agent_labels.jsonl.gz", out)
    rows = []
    for m, rel in AGENT_SCORES.items():
        for sh in sorted(p for p in (root / rel).glob("shard_*_of_*") if p.is_dir()):
            f = sh / "scoring.jsonl"
            src("agent_scores.jsonl.gz", rel + "/" + sh.name, f, sh / "git_sha")
            for r in read_jsonl(f):
                rows.append({"model": m, "condition": r["condition"], "transition_id": remap[r["transition_id"]],
                             "L": r["L"]})
    write_gz("agent_scores.jsonl.gz", rows)


PARTS = {"optionc": ("snapshot", part_optionc), "decisionsim": ("main", part_decisionsim),
         "agent": ("main", part_agent)}


def main() -> None:
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, type=Path)
    ap.add_argument("--snapshot", required=True, type=Path, help="folder holding the extracted optionc-01cad81/")
    ap.add_argument("--main", type=Path, default=HERE.parents[2], help="checkout of main (default: this one)")
    ap.add_argument("--part", choices=sorted(PARTS))
    a = ap.parse_args()
    if a.part is None:  # each part in its own process: main and snapshot modules share names
        for p in PARTS:
            subprocess.run([sys.executable, "-I", __file__, "--archive", str(a.archive), "--snapshot", str(a.snapshot),
                            "--main", str(a.main), "--part", p], check=True)
        return
    ROOT = a.archive.expanduser()
    kind, fn = PARTS[a.part]
    sys.path.insert(0, str(a.snapshot / "optionc-01cad81" if kind == "snapshot" else a.main))
    DATA.mkdir(exist_ok=True)
    fn(ROOT)
    finish()


if __name__ == "__main__":
    main()
