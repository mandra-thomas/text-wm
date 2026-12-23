"""QFL run script: development job (G0, development smoke, 60 development episodes, gates, load smoke, shard plan)
and confirmatory shard jobs (episodes, DONE.json, self-replay, re-score).

    python -m wf.research.qfl.run dev  --base B --model M [--conf-walltime-s T] [--b1-qual-dir D] [--stop-epoch E] [--mock]
    python -m wf.research.qfl.run conf --base B --model M --shard K [--stop-epoch E] [--mock]

Layout and binding names: `INTERFACE.md`. Order of work, shard plan, smoke and exit codes:
`notes/research/paperA_cpu/designs/QFL_implementation_clarifications.md` items 8-15. Exit codes: 0 done (or nothing to
do), 3 clean stop between episodes, 4 incomplete calibration / non-finite threshold, 5 G0 failure, 6 observed GPU differs
from card_choice.json, 7 a prefix cache is not off, 2 any other refusal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from wf.research.ds.models import DSRModel, round_grid
from wf.research.ds_pa.closed_loop_depdag import topdown_chain_candidates
from wf.research.ds_pa.dep_env import EnvState
from wf.research.qfl import calib
from wf.research.qfl.loop import (
    ARMS_BY_NAME,
    QFL_ARMS,
    READOUT_INTERNAL,
    CacheMiss,
    PrefixCacheEnabled,
    ReplayModel,
    ScoreCache,
    assert_prefix_cache_off,
    build_messages,
    outcome_view,
    replay_key,
    run_episode_qfl,
)
from wf.research.qfl.specs import CONF_N, PHASE_SEED, SEED_ANALYSIS, phase_specs

ROOT = Path(__file__).resolve().parents[3]
EXIT_DONE, EXIT_REFUSED, EXIT_STOP, EXIT_CALIB, EXIT_G0, EXIT_DEVICE, EXIT_PCACHE = 0, 2, 3, 4, 5, 6, 7
ARM_IDS = [a.name for a in QFL_ARMS]
# Development runs only the arms its gates read (G2: blind A1 minus none per readout; G3: the two blind A1 arms), with
# cross-scoring off: no task-line score is computed on development episodes (design §3, §7: about 62 queries per
# episode). The confirmatory phase runs all 22 arms with cross-scoring.
DEV_ARM_IDS = ("none", "oracle", "out_blind", "yn_blind")
DEV_ARMS = tuple(ARMS_BY_NAME[n] for n in DEV_ARM_IDS)
PHASE_ARMS = {"dev": DEV_ARMS, "conf": QFL_ARMS}
PHASE_CROSS_SCORE = {"dev": False, "conf": True}
# SHA-256 of the committed Qwen3.5-9B outcome threshold file (data/qfl/qwen3.5-9b/; §3 values from B1)
QWEN35_OUTCOME_SHA256 = "15ec5584cc7106ab29d3b840db7b8d541018bcc611a33285b9e52315e8697c88"
QWEN35_COMMITTED = Path("data/qfl/qwen3.5-9b/qfl_thresholds_outcome.json")
LOCK_STALE_S = 3600.0
N_SMOKE = 5
Q90_FLOOR = 1421
N_RESCORE = 200
TOL_RESCORE = 1.0 / 64.0
QWEN_THRESHOLD_SOURCE = "qwen3.5-9b"   # thresholds from B1 (committed file), no qualification phase


class Refused(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


# ------------------------------------------------------------------------------------------- small file helpers
def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _jsonable(o: Any) -> Any:
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_jsonable) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file; a torn (unparseable or unterminated) last line is dropped."""
    if not path.exists():
        return []
    txt = path.read_text(encoding="utf-8")
    lines = txt.split("\n")
    out = []
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        last = i == len(lines) - 1          # no trailing newline: written partially
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            if i >= len(lines) - 2:
                break
            raise Refused(EXIT_REFUSED, f"{path}: corrupt line {i + 1} that is not the last")
        if last:
            break
        out.append(r)
    return out


def rewrite_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # pragma: no cover
        return None


# ------------------------------------------------------------------------------------------- identity and records
def job_id() -> str:
    return os.environ.get("SLURM_JOB_ID") or "local"


def host() -> str:
    return socket.gethostname()


def observed_device(mock: bool) -> str | None:
    """The GPU this process scores on: torch.cuda.get_device_name(); in mock runs the env QFL_MOCK_DEVICE."""
    if mock:
        return os.environ.get("QFL_MOCK_DEVICE")
    try:
        import torch  # noqa: PLC0415

        return torch.cuda.get_device_name() if torch.cuda.is_available() else None
    except Exception:  # pragma: no cover
        return None


def card_device(base: Path, model: str) -> str:
    p = base / "card" / model / "card_choice.json"
    if not p.exists():
        raise Refused(EXIT_REFUSED, f"{p} missing (written by the operator before the model's first job)")
    c = json.loads(p.read_text(encoding="utf-8"))
    if c.get("model") != model or not isinstance(c.get("device"), str):
        raise Refused(EXIT_REFUSED, f"{p} does not name {model} and a device string")
    return c["device"]


def check_device(base: Path, model: str, mock: bool) -> str:
    want = card_device(base, model)
    got = observed_device(mock)
    if got != want:
        raise Refused(EXIT_DEVICE, f"observed GPU {got!r} differs from card_choice.json {want!r}")
    return want


def status_path(base: Path, model: str) -> Path:
    return base / "status" / f"{model}.json"


def write_status(base: Path, model: str, status: str, detail: Any = None) -> None:
    p = status_path(base, model)
    if p.exists():
        return
    write_json_atomic(p, {"model": model, "status": status, "detail": detail, "slurm_job_id": job_id(),
                          "host": host(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


def threshold_file(base: Path, model: str) -> Path:
    return base / "calib" / model / "qfl_thresholds_outcome.json"


def phase_arm_ids(phase: str) -> list[str]:
    return [a.name for a in PHASE_ARMS[phase]]


def check_qwen35_thresholds(p: Path) -> None:
    """Qwen3.5-9B: the run-folder file must be the committed B1 threshold file (SHA pinned here)."""
    got = sha256_file(p)
    if got != QWEN35_OUTCOME_SHA256:
        raise Refused(EXIT_REFUSED, f"{p}: SHA-256 {got} is not the committed Qwen3.5-9B threshold file "
                                    f"({QWEN35_OUTCOME_SHA256}); install it with QFL_submit.sh")


def load_thresholds(base: Path, model: str) -> tuple[dict, dict]:
    p = threshold_file(base, model)
    if not p.exists():
        raise Refused(EXIT_REFUSED, f"{p} missing: qualification and calibration not finished")
    if model == QWEN_THRESHOLD_SOURCE:
        check_qwen35_thresholds(p)
    taus = calib.load_taus(model, p, ROOT / calib.CALIB_V1_DEFAULT)
    bad = [(ro, ln, k) for ro, t in taus.items() for ln, v in t.items() for k, x in v.items() if not math.isfinite(x)]
    if bad:
        raise Refused(EXIT_CALIB, f"non-finite thresholds (G4): {bad[:4]}")
    sh = {"outcome": {"sha256": sha256_file(p)}, "yesno": {"sha256": sha256_file(ROOT / calib.CALIB_V1_DEFAULT)}}
    return taus, sh


class StopFlag:
    """Clean stop between episodes: SIGUSR1 (time limit), SIGTERM (cancel) or the stop time."""

    def __init__(self, stop_epoch: float = 0.0):
        self.stop_epoch = float(stop_epoch or 0.0)
        self.signal: str | None = None
        for s in (signal.SIGUSR1, signal.SIGTERM):
            try:
                signal.signal(s, self._handler)
            except ValueError:  # pragma: no cover - not the main thread
                pass

    def _handler(self, signum, _frame):
        self.signal = signal.Signals(signum).name

    def __call__(self) -> bool:
        return self.signal is not None or (self.stop_epoch > 0 and time.time() >= self.stop_epoch)


# ------------------------------------------------------------------------------------------- scorers and G0
def reset_prefix_cache(wm: Any) -> None:
    wm.use_prefix_cache = False


def load_scorers(model: str, mock: bool) -> dict[str, Any]:
    wm = DSRModel(model, mock=mock)
    reset_prefix_cache(wm)
    wm.load()
    reset_prefix_cache(wm)
    wo = outcome_view(wm)
    return {"out": wo, "yn": wm}


def g0_groups(specs, readout: str) -> list[list[list[dict]]]:
    groups = []
    for sp in specs[:3]:
        st = EnvState(spec=sp, inv=list(sp.initial_inv))
        cs = topdown_chain_candidates(sp, st.history)[:3]
        if cs:
            groups.append([build_messages(st, a, readout, "blind") for a in cs])
    return groups


def run_g0(scorers: dict[str, Any], specs) -> tuple[dict[str, bool], dict[str, Any]]:
    """Frozen G0 per readout (yes/no: `DSRModel.g0_check`; outcome: `score_outcome._g0`), prefix cache reset after."""
    ok, detail = {}, {}
    for ro, name in (("yn", "yesno"), ("out", "outcome")):
        wm = scorers[ro]
        try:
            r = wm.g0_check(g0_groups(specs, ro))
            ok[name] = bool(r.get("ok"))
            detail[name] = {k: v for k, v in r.items() if k in ("ok", "mock", "format", "candidate_text", "head_check")}
        except BaseException as exc:  # noqa: BLE001 - the frozen outcome G0 refuses with SystemExit
            if isinstance(exc, KeyboardInterrupt):
                raise
            ok[name] = False
            detail[name] = {"ok": False, "error": str(exc)[:500]}
        reset_prefix_cache(wm)
    for wm in scorers.values():
        assert_prefix_cache_off(wm)
    return ok, detail


def write_job_record(d: Path, run_id: str, device: str, g0: dict[str, bool], extra: dict | None = None) -> None:
    rec = {"run_id": run_id, "slurm_job_id": job_id(), "host": host(), "device": device,
           "prefix_cache_enabled": False, "g0": g0, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **(extra or {})}
    write_json_atomic(d / "jobs" / f"{job_id()}.json", rec)


# ------------------------------------------------------------------------------------------- shard files
def shard_paths(d: Path, k: int) -> dict[str, Path]:
    return {"episodes": d / f"episodes_shard{k}.jsonl", "scores": d / f"scores_shard{k}.jsonl",
            "done": d / f"done_shard{k}.jsonl"}


def repair_shard(d: Path, k: int) -> set[str]:
    """Remove torn last lines and rows of games without a done marker; return the done games."""
    p = shard_paths(d, k)
    done_rows = read_jsonl(p["done"])
    if p["done"].exists():
        rewrite_jsonl(p["done"], done_rows)
    done = {r["game_id"] for r in done_rows}
    for key in ("episodes", "scores"):
        if not p[key].exists():
            continue
        raw = p[key].read_text(encoding="utf-8")
        rows = read_jsonl(p[key])
        keep = [r for r in rows if r.get("game_id") in done]
        if len(keep) != len(rows) or not raw.endswith("\n") and raw:
            print(f"[qfl.run] repair {p[key].name}: kept {len(keep)} of {len(rows)} rows", flush=True)
            rewrite_jsonl(p[key], keep)
    return done


def run_shard(d: Path, k: int, specs, scorers, taus, ctx: dict, device: str, stop: StopFlag) -> bool:
    """Run the shard's remaining episodes; True if the shard is complete, False at a clean stop."""
    p = shard_paths(d, k)
    done = repair_shard(d, k)
    for sp in specs:
        if sp.game_id in done:
            continue
        if stop():
            return False
        cache = ScoreCache(ctx["model"], ctx["phase"], ctx["seed"], gpu=device, host=ctx["host"],
                           slurm_job_id=ctx["slurm_job_id"])
        rows = run_episode_qfl(sp, scorers, taus, PHASE_ARMS[ctx["phase"]], cache,
                               cross_score=PHASE_CROSS_SCORE[ctx["phase"]], context=ctx)
        append_jsonl(p["episodes"], rows)
        cache.flush_to(p["scores"])
        append_jsonl(p["done"], [{"game_id": sp.game_id, "slurm_job_id": ctx["slurm_job_id"],
                                  "time": int(time.time())}])
        done.add(sp.game_id)
    return True


def shard_files(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.name.startswith(("episodes_shard", "scores_shard")))


def write_done(d: Path, meta: dict, n_games_expected: int) -> dict:
    files = shard_files(d)
    n_rows, games = 0, set()
    for f in files:
        if f.name.startswith("episodes_shard"):
            for r in read_jsonl(f):
                n_rows += 1
                games.add(r["game_id"])
    if len(games) != n_games_expected or n_rows != n_games_expected * len(PHASE_ARMS[meta["phase"]]):
        raise Refused(EXIT_REFUSED, f"{d}: {len(games)} games / {n_rows} rows, expected {n_games_expected}")
    done = {k: meta[k] for k in ("model", "phase", "seed", "run_id", "device")}
    done.update({"n_episodes": len(games), "n_rows": n_rows,
                 "files_sha256": {f.name: sha256_file(f) for f in files},
                 "slurm_job_id": job_id(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    write_json_atomic(d / "DONE.json", done)
    return done


def new_run_meta(model: str, phase: str, device: str, thr_sha: dict, extra: dict | None = None) -> dict:
    return {"model": model, "phase": phase, "seed": PHASE_SEED[phase],
            "run_id": f"qfl-{phase}-{model}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}",
            "device": device, "commit": git_commit(), "prefix_cache_enabled": False,
            "n_per_cell": len(phase_specs(phase, model)) // 6, "arms": phase_arm_ids(phase), "thresholds": thr_sha,
            **(extra or {})}


def check_run_meta(meta: dict, model: str, phase: str, device: str, thr_sha: dict) -> None:
    for k, v in (("model", model), ("phase", phase), ("seed", PHASE_SEED[phase]), ("device", device),
                 ("prefix_cache_enabled", False), ("thresholds", thr_sha), ("arms", phase_arm_ids(phase))):
        if meta.get(k) != v:
            raise Refused(EXIT_REFUSED, f"run_meta {k} {meta.get(k)!r} differs from this job ({v!r})")


# ------------------------------------------------------------------------------------------- totals-only runs
def totals_run(specs, scorers, taus, stop: StopFlag, peak_memory: bool, phase: str) -> list[dict] | None:
    """Production loop of `phase` (its arms and cross-scoring rule) without score cache, trace or per-arm rows:
    per-episode totals only (§7). The development smoke runs as development; the load smoke as confirmatory."""
    out = []
    for sp in specs:
        if stop():
            return None
        t0 = time.monotonic()
        rows = run_episode_qfl(sp, scorers, taus, PHASE_ARMS[phase], None, cross_score=PHASE_CROSS_SCORE[phase],
                               log_trace=False)
        wall = time.monotonic() - t0
        q = {ro: sum(int(r["n_q_new"]) for r in rows if r["readout"] == ro) for ro in ("outcome", "yesno")}
        out.append({"game_id": sp.game_id, "n_q_new": q, "n_q_total": q["outcome"] + q["yesno"],
                    "n_nonfinite": sum(int(r["n_nonfinite"]) for r in rows), "wall_s": round(wall, 3)})
        del rows
    if peak_memory:
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                out.append({"peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated())})
        except Exception:  # pragma: no cover
            pass
    return out


def summarize_totals(eps: list[dict]) -> dict:
    ep = [e for e in eps if "game_id" in e]
    nq = sum(e["n_q_total"] for e in ep)
    wall = sum(e["wall_s"] for e in ep)
    peak = [e["peak_gpu_memory_bytes"] for e in eps if "peak_gpu_memory_bytes" in e]
    return {"n_episodes": len(ep), "n_queries": nq, "wall_s": round(wall, 3),
            "s_per_query": (wall / nq) if nq else None, "max_episode_queries": max((e["n_q_total"] for e in ep),
                                                                                   default=0),
            "n_nonfinite": sum(e["n_nonfinite"] for e in ep), "peak_gpu_memory_bytes": peak[0] if peak else None}


def shard_plan(load: dict, n_conf: int, walltime_s: float) -> dict:
    q90 = max(Q90_FLOOR, int(load["max_episode_queries"]))
    s = float(load["s_per_query"])
    cap = math.floor(0.8 * walltime_s / (1.3 * q90 * s))
    if cap < 1:
        raise Refused(EXIT_REFUSED, f"shard cap {cap} < 1 (T={walltime_s}, q90={q90}, s={s})")
    return {"T_s": walltime_s, "q90": q90, "s_per_query": s, "cap": cap, "n_shards": math.ceil(n_conf / cap)}


# ------------------------------------------------------------------------------------------- re-score and replay
def _sel_key(r: dict) -> str:
    return hashlib.sha256(f"{SEED_ANALYSIS}|{r['game_id']}|{r['history_sha256']}|{r['action']}|{r['readout']}|"
                          f"{r['line']}".encode()).hexdigest()


class _Capture(ReplayModel):
    """Replay scorer that also keeps the messages and meta of selected queries."""

    def __init__(self, base: ReplayModel, want: set, mock: bool):
        super().__init__(base.table, tag=base.tag)
        self.want, self.got, self.mock = want, {}, mock

    def score_group(self, messages_list, meta_list=None):
        out = super().score_group(messages_list, meta_list)
        for msgs, m in zip(messages_list, meta_list):
            k = replay_key(m["game_id"], m["history_sha"], m["action"], m["readout"], m["line"])
            if k in self.want and k not in self.got:
                self.got[k] = (msgs, dict(m))
        return out


def load_phase_rows(d: Path) -> tuple[list[dict], list[dict]]:
    eps = [r for f in shard_files(d) if f.name.startswith("episodes_shard") for r in read_jsonl(f)]
    scs = [r for f in shard_files(d) if f.name.startswith("scores_shard") for r in read_jsonl(f)]
    return eps, scs


def self_replay(specs, eps: list[dict], scs: list[dict], taus, meta: dict) -> dict:
    by_game: dict[str, dict[str, dict]] = {}
    for r in eps:
        by_game.setdefault(r["game_id"], {})[r["arm"]] = r
    rep = ReplayModel.from_cache_rows(scs, meta["model"], meta["phase"], meta["seed"])
    n_mis = n_miss = 0
    for sp in specs:
        orig = by_game[sp.game_id]
        r0 = next(iter(orig.values()))
        ctx = {k: r0[k] for k in ("model", "phase", "seed", "run_id", "device", "host", "slurm_job_id")}
        try:
            new = run_episode_qfl(sp, rep, taus, QFL_ARMS, None, context=ctx)
        except CacheMiss:
            n_miss += 1
            continue
        same = all(json.dumps(json.loads(json.dumps(r, ensure_ascii=False)), sort_keys=True)
                   == json.dumps(orig[r["arm"]], sort_keys=True) for r in new) and len(new) == len(orig)
        n_mis += 0 if same else 1
    return {"n_episodes": len(specs), "n_mismatch": n_mis, "n_cache_miss": n_miss}


def rescore_conf(specs, scs: list[dict], taus, scorers, meta: dict) -> dict:
    """§8 item 3: 200 cached queries per readout (smallest selection hash), prompts rebuilt by replay, scored alone."""
    want_rows: dict[tuple, dict] = {}
    for ro in ("outcome", "yesno"):
        rows = sorted((r for r in scs if r["readout"] == ro), key=_sel_key)[:N_RESCORE]
        for r in rows:
            want_rows[replay_key(r["game_id"], r["history_sha256"], r["action"], READOUT_INTERNAL[ro],
                                 r["line"])] = r
    want = set(want_rows)
    base = ReplayModel.from_cache_rows(scs, meta["model"], meta["phase"], meta["seed"])
    mock = bool(getattr(scorers["yn"], "mock", False))
    cap = {ro: _Capture(m, want, mock) for ro, m in base.items()}
    games = {k[0] for k in want}
    for sp in specs:
        if sp.game_id in games:
            run_episode_qfl(sp, cap, taus, QFL_ARMS, None, log_trace=False)
    got = {**cap["out"].got, **cap["yn"].got}
    res: dict[str, dict] = {}
    for ro in ("outcome", "yesno"):
        n = n_ok = 0
        for k, r in want_rows.items():
            if r["readout"] != ro or k not in got:
                continue
            msgs, m = got[k]
            wm = scorers[READOUT_INTERNAL[ro]]
            assert_prefix_cache_off(wm)
            lv = float(wm.score_group([msgs], [m])[0].get("L_raw"))
            n += 1
            if math.isfinite(lv) and abs(round_grid(lv) - float(r["L"])) <= TOL_RESCORE:
                n_ok += 1
        n_sel = sum(1 for r in want_rows.values() if r["readout"] == ro)
        res[ro] = {"n": n, "n_selected": n_sel, "n_within_1_64": n_ok, "share": (n_ok / n) if n else None}
    return res


def rescore_b1(qual_dir: Path, items_path: Path, wo: Any, model: str) -> dict:
    """§8 item 4: 200 archived B1 qualification outcome rows, prompts rebuilt by the frozen expansion, scored alone."""
    from wf.research.ds_pa import score as yn  # noqa: PLC0415
    from wf.research.ds_pa.outcome_prompt import outcome_messages  # noqa: PLC0415

    rows = [r for f in sorted(qual_dir.glob(f"scores_{model}_shard*.jsonl")) for r in read_jsonl(f)]
    uniq = {r["key"]: r for r in rows}
    sel = sorted(uniq.values(), key=lambda r: hashlib.sha256(f"{SEED_ANALYSIS}|{r['key']}".encode()).hexdigest())
    sel = sel[:N_RESCORE]
    states = {str(s.get("state_id") or s["sid"]): s for s in calib.load_items(items_path)}
    n = n_ok = n_sha_bad = 0
    for r in sel:
        qs = yn.expand_state_queries(states[r["state_id"]], allowed_conds={r["cond"]})
        q = next((x for x in qs if x["key"] == r["key"]), None)
        if q is None:
            n_sha_bad += 1
            continue
        msgs = outcome_messages(q["messages"])
        if yn._prompt_sha(msgs) != r["prompt_sha"]:
            n_sha_bad += 1
            continue
        assert_prefix_cache_off(wo)
        lv = float(wo.score_group([msgs], [q.get("meta") or {}])[0].get("L_raw"))
        n += 1
        if math.isfinite(lv) and abs(round_grid(lv) - float(r["L"])) <= TOL_RESCORE:
            n_ok += 1
    return {"n_selected": len(sel), "n": n, "n_prompt_mismatch": n_sha_bad, "n_within_1_64": n_ok,
            "share": (n_ok / n) if n else None, "source_files_sha256": {
                f.name: sha256_file(f) for f in sorted(qual_dir.glob(f"scores_{model}_shard*.jsonl"))}}


# ------------------------------------------------------------------------------------------- stages
def _ctx(meta: dict, device: str) -> dict:
    return {"model": meta["model"], "phase": meta["phase"], "seed": meta["seed"], "run_id": meta["run_id"],
            "device": device, "host": host(), "slurm_job_id": job_id()}


def _start_job(base: Path, model: str, d: Path, meta: dict, device: str, mock: bool, specs) -> dict:
    scorers = load_scorers(model, mock)
    for wm in scorers.values():     # before G0 and before any record (§8)
        assert_prefix_cache_off(wm)
    g0, detail = run_g0(scorers, specs)
    write_job_record(d, meta["run_id"], device, g0, {"g0_detail": detail})
    if not all(g0.values()):
        write_status(base, model, "not assessable (G0 failed)", {"phase": meta["phase"], "g0": g0})
        raise Refused(EXIT_G0, f"G0 failed: {g0}")
    return scorers


def stage_dev(a) -> int:
    from wf.research.qfl import gates  # noqa: PLC0415

    base, model = Path(a.base), a.model
    if status_path(base, model).exists():
        print(f"[qfl.run] {model}: status marker present; nothing to do", flush=True)
        return EXIT_DONE
    device = check_device(base, model, a.mock)
    try:
        taus, thr_sha = load_thresholds(base, model)
    except Refused as exc:
        if exc.code == EXIT_CALIB:
            write_status(base, model, "not assessable (G4: non-finite threshold)", str(exc))
        raise
    d = base / "qfl_dev" / model
    d.mkdir(parents=True, exist_ok=True)
    mp = d / "run_meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
        check_run_meta(meta, model, "dev", device, thr_sha)
        if meta.get("commit") != git_commit():
            raise Refused(EXIT_REFUSED, f"HEAD {git_commit()} differs from the development run's commit "
                                        f"{meta.get('commit')}")
    else:
        meta = new_run_meta(model, "dev", device, thr_sha)
        write_json_atomic(mp, meta)
    specs = phase_specs("dev")
    stop = StopFlag(a.stop_epoch)
    gp = base / "gates" / model / "gates.json"
    lp = base / "qfl_load" / model / "load.json"
    cp = base / "qfl_conf" / model / "run_meta.json"
    if gp.exists():
        gr = json.loads(gp.read_text(encoding="utf-8"))
        if not gr["admitted"] or (lp.exists() and cp.exists()):
            print(f"[qfl.run] {model}: development stage finished (admitted={gr['admitted']})", flush=True)
            return EXIT_DONE
    scorers = _start_job(base, model, d, meta, device, a.mock, specs)

    # development smoke: a separate pre-check, totals only (clarification 10)
    sd = base / "qfl_devsmoke" / model
    if not (sd / "smoke.json").exists():
        eps = totals_run(specs[:N_SMOKE], scorers, taus, stop, peak_memory=not a.mock, phase="dev")
        if eps is None:
            return EXIT_STOP
        write_json_atomic(sd / "smoke.json", {"model": model, "device": device, "slurm_job_id": job_id(),
                                              "episodes": eps, "summary": summarize_totals(eps)})
    if model == QWEN_THRESHOLD_SOURCE and a.b1_qual_dir and not (sd / "b1_rescore.json").exists():
        rec = rescore_b1(Path(a.b1_qual_dir), Path(a.items), scorers["out"], model)
        write_json_atomic(sd / "b1_rescore.json", {"model": model, "device": device, **rec})

    if not (d / "DONE.json").exists():
        if not run_shard(d, 0, specs, scorers, taus, _ctx(meta, device), device, stop):
            return EXIT_STOP
        write_done(d, meta, len(specs))
    if not gp.exists():
        rc = gates.main(["--base", str(base), "--model", model] +
                        (["--g1-outcome", a.g1_outcome] if a.g1_outcome else []))
        if rc != 0 or not gp.exists():
            raise Refused(EXIT_REFUSED, f"gates.py exited {rc} without a gate record")
    gr = json.loads(gp.read_text(encoding="utf-8"))
    if not gr["admitted"]:
        write_status(base, model, "not admitted to the confirmatory run", {"gates": gr["gates"]})
        print(f"[qfl.run] {model}: not admitted", flush=True)
        return EXIT_DONE

    if not lp.exists():
        eps = totals_run(phase_specs("load"), scorers, taus, stop, peak_memory=not a.mock, phase="conf")
        if eps is None:
            return EXIT_STOP
        write_json_atomic(lp, {"model": model, "device": device, "slurm_job_id": job_id(), "episodes": eps,
                               "summary": summarize_totals(eps)})
    if not cp.exists():
        load = json.loads(lp.read_text(encoding="utf-8"))["summary"]
        if not a.conf_walltime_s:
            raise Refused(EXIT_REFUSED, "--conf-walltime-s is needed for the confirmatory shard plan")
        plan = shard_plan(load, CONF_N[model], float(a.conf_walltime_s))
        write_json_atomic(cp, new_run_meta(model, "conf", device, thr_sha, {"shard_plan": plan}))
    print(f"[qfl.run] {model}: admitted; confirmatory plan {json.loads(cp.read_text())['shard_plan']}", flush=True)
    return EXIT_DONE


def take_done_lock(lock: Path, model: str) -> bool:
    """Take DONE.lock; a lock older than LOCK_STALE_S (its holder died before writing DONE.json) is taken over."""
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except FileNotFoundError:
                continue
            if age < LOCK_STALE_S:
                print(f"[qfl.run] {model}: another job holds DONE.lock; it writes DONE.json", flush=True)
                return False
            holder = lock.read_text(encoding="utf-8", errors="replace").strip()
            print(f"[qfl.run] {model}: DONE.lock of job {holder or '?'} is {age:.0f} s old with no DONE.json: "
                  f"stale, taken over by job {job_id()}", flush=True)
            lock.unlink(missing_ok=True)
            continue
        os.write(fd, job_id().encode())
        os.close(fd)
        return True
    return False


def stage_conf(a) -> int:
    base, model = Path(a.base), a.model
    if status_path(base, model).exists():
        print(f"[qfl.run] {model}: status marker present; nothing to do", flush=True)
        return EXIT_DONE
    d = base / "qfl_conf" / model
    mp = d / "run_meta.json"
    if not mp.exists():
        raise Refused(EXIT_REFUSED, f"{mp} missing: the development job writes it after admission")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    S = int(meta["shard_plan"]["n_shards"])
    if a.n_shards is not None and a.n_shards != S:
        raise Refused(EXIT_REFUSED, f"--n-shards {a.n_shards} differs from the plan ({S})")
    if not 0 <= a.shard < S:
        raise Refused(EXIT_REFUSED, f"shard {a.shard} outside 0..{S - 1}")
    if meta.get("commit") != git_commit():
        raise Refused(EXIT_REFUSED, f"HEAD {git_commit()} differs from the confirmatory run's commit {meta.get('commit')}")
    if (d / "DONE.json").exists() and (d / "selfreplay.json").exists() and (d / "rescore.json").exists():
        print(f"[qfl.run] {model}: confirmatory run finished; nothing to do", flush=True)
        return EXIT_DONE
    device = check_device(base, model, a.mock)
    taus, thr_sha = load_thresholds(base, model)
    check_run_meta(meta, model, "conf", device, thr_sha)
    all_specs = phase_specs("conf", model)
    mine = [sp for k, sp in enumerate(all_specs) if k % S == a.shard]
    stop = StopFlag(a.stop_epoch)
    scorers = _start_job(base, model, d, meta, device, a.mock, mine or all_specs)
    if not (d / "DONE.json").exists():
        cm = d / f"complete_shard{a.shard}.json"
        if not cm.exists():
            if not run_shard(d, a.shard, mine, scorers, taus, _ctx(meta, device), device, stop):
                return EXIT_STOP
            write_json_atomic(cm, {"shard": a.shard, "n_games": len(mine), "slurm_job_id": job_id()})
        if not all((d / f"complete_shard{k}.json").exists() for k in range(S)):
            print(f"[qfl.run] {model}: shard {a.shard} complete; other shards still running", flush=True)
            return EXIT_DONE
        lock = d / "DONE.lock"
        if not take_done_lock(lock, model):
            return EXIT_DONE
        try:
            unexpected = [p.name for p in shard_files(d) if int(p.stem.rsplit("shard", 1)[1]) >= S]
            if unexpected:
                raise Refused(EXIT_REFUSED, f"shard files outside the plan: {unexpected}")
            write_done(d, meta, len(all_specs))
        except BaseException:
            lock.unlink(missing_ok=True)   # a refusal or kill before DONE.json leaves no lock behind
            raise
    eps, scs = load_phase_rows(d)
    if not (d / "selfreplay.json").exists():
        write_json_atomic(d / "selfreplay.json", self_replay(all_specs, eps, scs, taus, meta))
    if not (d / "rescore.json").exists():
        write_json_atomic(d / "rescore.json", rescore_conf(all_specs, scs, taus, scorers, meta))
    return EXIT_DONE


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QFL development and confirmatory jobs")
    ap.add_argument("stage", choices=("dev", "conf"))
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True, choices=sorted(CONF_N))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--conf-walltime-s", type=float, default=0.0)
    ap.add_argument("--g1-outcome", default=None, help="gate.json of the outcome G1 (default qfl_qual/<model>/)")
    ap.add_argument("--b1-qual-dir", default=None, help="Qwen3.5-9B only: archived B1 outcome_qual score folder")
    ap.add_argument("--items", default=str(ROOT / calib.ITEMS_DEFAULT))
    ap.add_argument("--stop-epoch", type=float, default=0.0)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    try:
        return stage_dev(a) if a.stage == "dev" else stage_conf(a)
    except Refused as exc:
        print(f"[qfl.run] REFUSED ({exc.code}): {exc}", file=sys.stderr, flush=True)
        return exc.code
    except PrefixCacheEnabled as exc:
        print(f"[qfl.run] REFUSED (prefix cache): {exc}", file=sys.stderr, flush=True)
        return EXIT_PCACHE


if __name__ == "__main__":
    raise SystemExit(main())
