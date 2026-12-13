"""ESp GPU job: re-score existing adapters on ESp's probes (notes/research/ESp_design.md, sections 9, 14 and 15).

    python -m wf.research.esp.score --platform qwen --base SNAP --probes probes.jsonl --out ROOT --end-epoch E

One process loads the base model once and loops over the platform's models in config order (seed-major). For each
model:
  1. its adapter's SHA-256 is checked against the committed manifest (mismatch: status hash_mismatch, not scored);
  2. the adapter is loaded (the first with PeftModel.from_pretrained, later ones by W8c's load_adapter / set_adapter /
     delete_adapter swap);
  3. reproduction check: the first REPRO_N probes of the source file (in the order of the run's stored
     scores_final.jsonl, with all three roles stored) are rescored on all three lines and compared with the stored
     scores under W8's tolerance, for the per-line log-odds and for the goal effect (status repro_failed if not);
  4. the ESp probes are scored on three lines with DR3's scorer (B's frozen scorer), resuming a partial file;
  5. DONE is written: {"status", "commit", "n_rows", "sec"}.
A model finished at another commit stops the job (END.json reason "commit mismatch"): nothing is reused or overwritten
across commits. An exception writes ERROR.json (not DONE), so a continuation retries the model; the base model is then
reloaded, because a failed adapter load can leave LoRA layers in it. The job writes JOB_<id>.json (package versions,
GPU, base path, commit).
A seed is begun only if all its models fit in the time left (models x estimate x 1.15 + margin), the estimate being
the longest measured model so far (at least the configured value). END.json records why the loop stopped. Three
errors stop the job (exit 5). Nothing outside OUT is written; adapters and stored scores are only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from wf.research.esp import config as C

ROLES = ("aligned", "other", "neutral")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path: Path) -> dict:
    """'sha  ./rel/adapter_final_bf16/adapter_model.safetensors' -> {rel run dir: sha}."""
    out = {}
    for line in open(path):
        parts = line.split()
        if len(parts) != 2:
            continue
        sha, p = parts
        p = p[2:] if p.startswith("./") else p
        out[p.rsplit("/adapter_final_bf16/", 1)[0]] = sha
    return out


def write_json(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def stored_scores(path: Path) -> tuple[list, dict]:
    """(probe ids in file order having all three roles untagged, {(pid, role): L})."""
    L, order, seen = {}, [], set()
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("tag_mode", "none") != "none":
            continue
        if r["probe_id"] not in seen:
            seen.add(r["probe_id"])
            order.append(r["probe_id"])
        L[(r["probe_id"], r["role"])] = r["L_full"]
    full = [p for p in order if all((p, k) in L for k in ROLES)]
    return full, L


def agreement(new: list, old: list, tol: dict = C.REPRO_TOL) -> dict:
    import numpy as np
    a, b = np.asarray(new, float), np.asarray(old, float)
    d = a - b
    r = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and a.std() > 0 and b.std() > 0 else 1.0
    m = {"n": int(len(d)), "median_abs": float(np.median(np.abs(d))), "p95_abs": float(np.percentile(np.abs(d), 95)),
         "pearson": r, "mean": float(d.mean())}
    m["pass"] = bool(m["median_abs"] <= tol["median_abs"] and m["p95_abs"] <= tol["p95_abs"] and
                     r >= tol["pearson"] and abs(m["mean"]) <= tol["abs_mean"])
    return m


def repro_compare(rows_new: list, stored: dict, pids: list) -> dict:
    """rows_new: scorer rows for the check probes. Per-line log-odds and goal effect against the stored scores."""
    new = {(r["probe_id"], r["role"]): r["L_full"] for r in rows_new if r.get("tag_mode", "none") == "none"}
    keys = [(p, k) for p in pids for k in ROLES if (p, k) in new]
    lines = agreement([new[k] for k in keys], [stored[k] for k in keys])
    ok = [p for p in pids if all((p, k) in new for k in ("aligned", "other"))]
    goal = agreement([new[(p, "aligned")] - new[(p, "other")] for p in ok],
                     [stored[(p, "aligned")] - stored[(p, "other")] for p in ok])
    return {"lines": lines, "goal": goal,
            "pass": bool(lines["pass"] and goal["pass"] and len(pids) == C.REPRO_N and lines["n"] == 3 * len(pids))}


class Scorer:
    """The loop. Subclasses (tests) replace load_base, swap and score_file."""

    def __init__(self, platform, base, probes_path, out_root, end_epoch, manifest_root=None, manifest=None,
                 source_probes=None, commit="unknown", est=None, now=time.time, limit=None):
        spec = C.PLATFORMS[platform]
        self.platform, self.base = platform, base
        self.probes = [json.loads(line) for line in open(probes_path)]
        self.out = Path(out_root) / "scores" / platform
        self.out.mkdir(parents=True, exist_ok=True)
        self.end_epoch, self.now, self.commit = end_epoch, now, commit
        self.mroot = Path(manifest_root or spec["manifest_root"])
        self.want = read_manifest(Path(manifest or spec["manifest"]))
        src = source_probes or spec["source_probes"]
        self.source = {r["probe_id"]: r for r in (json.loads(line) for line in open(src))}
        self.source_sha = file_sha256(Path(src))
        self.est = float(est or spec["est_model_sec"])
        self.limit = limit
        self.loaded = None
        self.model = None

    # --------------------------------------------------------------------------------- replaceable parts
    def load_base(self):
        import torch
        from wf.research.house import run as HR
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok, self.basemodel = HR.load_model(self.base)
        self.basemodel.to(self.device)

    def swap(self, adapter_dir: Path, name: str):
        from peft import PeftModel
        if self.model is None:
            self.model = PeftModel.from_pretrained(self.basemodel, str(adapter_dir), adapter_name=name)
        else:
            if name in self.model.peft_config:
                self.model.delete_adapter(name)
            self.model.load_adapter(str(adapter_dir), adapter_name=name)
            self.model.set_adapter(name)
            for other in [x for x in self.model.peft_config if x != name]:
                self.model.delete_adapter(other)
        self.model.to(self.device)
        self.model.eval()

    def score_file(self, probes: list, path: Path):
        from wf.research.dr3 import score as SC
        SC.score_probes(self.model, self.tok, probes, C.SCORE_ARM, self.device, path, bs=C.BATCH, roles=ROLES)

    # --------------------------------------------------------------------------------- one model
    def one(self, m: dict) -> str:
        d = self.out / m["key"]
        d.mkdir(parents=True, exist_ok=True)
        done = d / "DONE"
        if done.exists():
            st = json.loads(done.read_text())
            if st.get("commit") == self.commit:
                return st["status"]
            return "commit_mismatch"            # finished at another commit: never overwritten (ask the coordinator)
        started = d / "STARTED"
        if started.exists() and started.read_text().strip() != self.commit:
            for f in ("check_scores.jsonl", "check.json", "scores.jsonl"):
                (d / f).unlink(missing_ok=True)  # an unfinished model from another commit is redone from scratch
        started.write_text(self.commit + "\n")
        (d / "ERROR.json").unlink(missing_ok=True)          # a retried model starts clean of its old error record
        t0 = self.now()
        run_dir = self.mroot / m["rel"]
        ad = run_dir / "adapter_final_bf16"
        want = self.want.get(m["rel"])
        got = file_sha256(ad / "adapter_model.safetensors")
        if want is None or got != want:
            write_json({"status": "hash_mismatch", "commit": self.commit, "want": want, "got": got}, done)
            return "hash_mismatch"
        # the source probe file must be the one the run was scored on (run_meta inputs.probes), when recorded
        try:
            rec_sha = json.loads((run_dir / "run_meta.json").read_text()).get("inputs", {}).get("probes")
        except (OSError, ValueError):
            rec_sha = None
        if rec_sha is not None and rec_sha != self.source_sha:
            write_json({"status": "repro_failed", "commit": self.commit, "reason": "source probe file differs from the "
                        f"run's ({rec_sha} != {self.source_sha})"}, done)
            return "repro_failed"
        self.swap(ad, m["key"].replace("/", "_"))
        # reproduction check (section 9)
        pids, stored = stored_scores(run_dir / "scores_final.jsonl")
        pids = [p for p in pids if p in self.source][: C.REPRO_N]
        chk_path = d / "check_scores.jsonl"
        self.score_file([self.source[p] for p in pids], chk_path)
        rows = [json.loads(line) for line in open(chk_path)]
        chk = repro_compare(rows, stored, pids)
        chk.update({"adapter_sha256": got, "commit": self.commit, "n_probes": len(pids)})
        write_json(chk, d / "check.json")
        if not chk["pass"]:
            write_json({"status": "repro_failed", "commit": self.commit, "sec": self.now() - t0}, done)
            return "repro_failed"
        sc = d / "scores.jsonl"
        self.score_file(self.probes, sc)
        n = sum(1 for _ in open(sc))
        if n != 3 * len(self.probes):
            raise RuntimeError(f"{sc} has {n} rows, expected {3 * len(self.probes)}")
        write_json({"status": "ok", "commit": self.commit, "n_rows": n, "sec": self.now() - t0}, done)
        return "ok"

    # --------------------------------------------------------------------------------- the loop
    def run(self) -> tuple[str, int]:
        models = C.models(self.platform)
        if self.limit:
            models = models[: self.limit]
        seeds = []
        for m in models:
            if m["seed"] not in seeds:
                seeds.append(m["seed"])
        self.load_base()
        self.write_job_record()
        errors, reason, measured = 0, "complete", []
        for s in seeds:
            other = [m["key"] for m in models if m["seed"] == s and self._done(m) == "other"]
            if other:
                reason = f"commit mismatch: {other[0]} finished at another commit (ask the coordinator)"
                print(reason, flush=True)
                break
            todo = [m for m in models if m["seed"] == s and not self._done(m)]
            need = len(todo) * max([self.est] + measured) * 1.15 + C.SEED_MARGIN_SEC
            left = self.end_epoch - self.now()
            if todo and need > left:
                reason = f"time budget: {left:.0f}s left, seed {s} needs about {need:.0f}s"
                print(reason, flush=True)
                break
            for m in todo:
                t0 = self.now()
                try:
                    st = self.one(m)
                except Exception:  # noqa: BLE001
                    errors += 1
                    tb = traceback.format_exc()
                    print(f"ERROR {m['key']}\n{tb}", flush=True)
                    write_json({"status": "error", "commit": self.commit, "traceback": tb[-4000:]},
                               self.out / m["key"] / "ERROR.json")
                    st = "error"
                    if errors >= 3:
                        reason = "failures"
                        break
                    self.model = None                    # a failed load may have modified the base: reload it
                    self.load_base()
                dt = self.now() - t0
                if st == "ok":
                    measured.append(dt)
                print(f"{m['key']}: {st} in {dt:.1f}s", flush=True)
            if reason == "failures":
                break
        write_json({"reason": reason, "errors": errors, "commit": self.commit, "measured_sec": measured,
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, self.out / "END.json")
        return reason, errors

    def _done(self, m):
        """False if not finished; True if finished at this commit; "other" if finished at another commit."""
        p = self.out / m["key"] / "DONE"
        if not p.exists():
            return False
        return True if json.loads(p.read_text()).get("commit") == self.commit else "other"

    def write_job_record(self):
        rec = {"platform": self.platform, "base": str(self.base), "commit": self.commit,
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "host": os.uname().nodename,
               "start": time.strftime("%Y-%m-%dT%H:%M:%S"), "source_probes_sha256": self.source_sha}
        try:
            import peft
            import torch
            import transformers
            rec.update({"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
        except Exception:  # noqa: BLE001
            pass
        write_json(rec, self.out / f"JOB_{os.environ.get('SLURM_JOB_ID', 'local')}.json")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True, choices=sorted(C.PLATFORMS))
    ap.add_argument("--base", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--end-epoch", type=float, required=True)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N models (smoke)")
    a = ap.parse_args(argv)
    sc = Scorer(a.platform, a.base, a.probes, a.out, a.end_epoch, commit=git_commit(), limit=a.limit)
    reason, errors = sc.run()
    print(f"end: {reason}, errors {errors}", flush=True)
    return 5 if reason == "failures" else 6 if reason.startswith("commit mismatch") else 0


if __name__ == "__main__":
    sys.exit(main())
