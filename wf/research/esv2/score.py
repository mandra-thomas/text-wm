"""ES-v2 scoring (notes/research/ESv2_pipeline.md section 4).

score_rows: B's frozen scorer computation (wf.research.dr3.score.score_probes, which is
wf.research.house.run.score_probes with the task lines as a parameter), applied to the ES-v2 probe file's
pre-rendered prompts instead of house.data.probe_prompt: for each probe and line, the log-probability of the success
reply minus that of the failure reply, each the sum of its tokens' log-probabilities after the prompt (L_full), plus the
first-token difference, the two replies' total mass and a straddle flag. Rows are appended and a partial file resumes.

Goal-line job (python -m wf.research.esv2.score goal ...): refuses unless Gate E's file exists, its SHA-256 equals the
recorded one, and Gate E part 1 passed (design section 5: if part 1 fails, every Block I and II test is not testable and
no goal line is scored). It loads the base model once and, for every run of the seeds Gate E used, in order: checks the
kept adapter's SHA-256 against the run's adapter.sha256 (written when the adapter was saved); loads it (PeftModel, then
load_adapter / set_adapter / delete_adapter, ESp's swap); re-scores all of the seed's probes on the neutral line and
compares them with scores_neutral.jsonl, which the same bfloat16 adapter produced at the end of training (W8's
tolerance without Pearson, config.REPRO_TOL; a failure marks the run repro_failed: that run, and only that arm's record
for that seed, is left out of the analysis); scores every probe of the seed on the aligned and other lines; writes
DONE with the commit. Three errors stop the job.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

from wf.research.esv2 import config as C


def score_rows(model, tok, rows, lines, device, out_path: Path, bs: int = C.SCORE_BATCH):
    """B's scorer computation on pre-rendered prompts. rows: probe-file rows; lines: task lines to score."""
    import torch
    model.eval()
    done = set()
    if out_path.exists():
        raw = out_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            out_path.write_bytes(raw[: raw.rfind(b"\n") + 1])
        for line in open(out_path):
            try:
                r = json.loads(line); done.add((r["probe_id"], r["role"]))
            except Exception:  # noqa: BLE001  (a torn last line from a killed job)
                pass
    jobs = [(rec, role) for rec in rows for role in lines if (rec["probe_id"], role) not in done]
    f = open(out_path, "a")
    with torch.no_grad():
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            seqs, cuts = [], []
            for rec, role in chunk:
                L = rec["lines"][role]
                prefix = L["prefix"]
                for cand in (L["succ"], L["fail"]):
                    enc = tok(prefix + cand, return_offsets_mapping=True, add_special_tokens=True)
                    ids = enc["input_ids"]
                    first = next(j for j, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s >= len(prefix))
                    strad = any(s < len(prefix) < e for (s, e) in enc["offset_mapping"])
                    seqs.append(ids); cuts.append((first, strad))
            Lmax = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), Lmax), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros_like(ids)
            for k, s in enumerate(seqs):
                ids[k, : len(s)] = torch.tensor(s); att[k, : len(s)] = 1
            ids, att = ids.to(device), att.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids, attention_mask=att).logits
            lp = torch.log_softmax(logits.float(), dim=-1)
            for c, (rec, role) in enumerate(chunk):
                vals = []
                for k in (2 * c, 2 * c + 1):
                    first, strad = cuts[k]
                    n = len(seqs[k])
                    tgt = ids[k, first:n]
                    tok_lp = lp[k, first - 1:n - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    vals.append((float(tok_lp.sum()), float(tok_lp[0]), strad, int(tgt[0])))
                (ls, l1s, st_s, t_s), (lf, l1f, st_f, t_f) = vals
                row = {"probe_id": rec["probe_id"], "seed": rec["seed"], "cell": rec["cell"], "role": role,
                       "logp_succ": ls, "logp_fail": lf, "L_full": ls - lf, "first_succ": l1s, "first_fail": l1f,
                       "L_first": l1s - l1f if t_s != t_f else None, "mass_full": math.exp(ls) + math.exp(lf),
                       "straddle": bool(st_s or st_f)}
                f.write(json.dumps(row) + "\n")
            f.flush()
    f.close()


# ------------------------------------------------------------------------------------------------ goal-line job

def write_json(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def agreement(new: list, old: list, tol: dict = C.REPRO_TOL) -> dict:
    import numpy as np
    a, b = np.asarray(new, float), np.asarray(old, float)
    d = a - b
    r = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and a.std() > 0 and b.std() > 0 else 1.0
    m = {"n": int(len(d)), "median_abs": float(np.median(np.abs(d))), "p95_abs": float(np.percentile(np.abs(d), 95)),
         "pearson_descriptive": r, "mean": float(d.mean()), "max_abs": float(np.abs(d).max())}
    m["pass"] = bool(m["median_abs"] <= tol["median_abs"] and m["p95_abs"] <= tol["p95_abs"] and
                     abs(m["mean"]) <= tol["abs_mean"])
    return m


def gate_allows_goal_lines(gate_path: Path, sha_path: Path) -> tuple[bool, str]:
    """The goal lines may be scored only if Gate E exists, is unchanged since it was hashed, and part 1 passed."""
    from wf.research.esv2.gendata import file_sha256
    if not gate_path.exists() or not sha_path.exists():
        return False, "Gate E absent"
    if file_sha256(gate_path) != sha_path.read_text().split()[0]:
        return False, "Gate E file differs from its recorded SHA-256"
    g = json.loads(gate_path.read_text())
    if g.get("state") != "computed":
        return False, f"Gate E not computed ({g.get('state')})"
    if not g.get("part1"):
        return False, "Gate E part 1 failed: Blocks I and II not testable; goal lines not scored"
    return True, "ok"


class GoalScorer:
    """The loop. Tests replace load_base, swap and score."""

    def __init__(self, root, runs: list, probes_path, end_epoch, commit, now=time.time):
        self.root = Path(root)
        self.runs = runs                                     # [(seed, arm, run_dir)], in order
        rows = [json.loads(line) for line in open(probes_path)]
        self.by_seed = {}
        for r in rows:
            self.by_seed.setdefault(r["seed"], []).append(r)
        self.out = self.root / "goal"
        self.out.mkdir(parents=True, exist_ok=True)
        self.end_epoch, self.commit, self.now = end_epoch, commit, now
        self.model = None
        self.est = 60.0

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

    def score(self, rows, lines, path: Path):
        score_rows(self.model, self.tok, rows, lines, self.device, path)

    def one(self, seed: int, arm: str, run_dir: Path) -> str:
        from wf.research.esv2.gendata import file_sha256
        d = self.out / arm / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        if (d / "DONE").exists():
            st = json.loads((d / "DONE").read_text())
            return st["status"] if st.get("commit") == self.commit else "commit_mismatch"
        started = d / "STARTED"
        if started.exists() and started.read_text().strip() != self.commit:
            for f in ("check_scores.jsonl", "check.json", "scores_goal.jsonl"):
                (d / f).unlink(missing_ok=True)
        started.write_text(self.commit + "\n")
        (d / "ERROR.json").unlink(missing_ok=True)
        t0 = self.now()
        ad = run_dir / "adapter_final_bf16"
        want = (run_dir / "adapter.sha256").read_text().split()[0]
        got = file_sha256(ad / "adapter_model.safetensors")
        if got != want:
            write_json({"status": "hash_mismatch", "commit": self.commit, "want": want, "got": got}, d / "DONE")
            return "hash_mismatch"
        rows = self.by_seed[seed]
        self.swap(ad, f"{arm}_{seed}")
        stored = {}
        for line in open(run_dir / "scores_neutral.jsonl"):
            r = json.loads(line)
            stored[r["probe_id"]] = r["L_full"]
        chk_rows = rows if C.REPRO_N is None else rows[: C.REPRO_N]
        self.score(chk_rows, ("neutral",), d / "check_scores.jsonl")
        new = {json.loads(line)["probe_id"]: json.loads(line)["L_full"] for line in open(d / "check_scores.jsonl")}
        pids = [r["probe_id"] for r in chk_rows]
        chk = agreement([new[p] for p in pids], [stored[p] for p in pids])
        chk.update({"adapter_sha256": got, "commit": self.commit})
        write_json(chk, d / "check.json")
        if not chk["pass"]:
            write_json({"status": "repro_failed", "commit": self.commit, "sec": self.now() - t0}, d / "DONE")
            return "repro_failed"
        sc = d / "scores_goal.jsonl"
        self.score(rows, ("aligned", "other"), sc)
        n = sum(1 for _ in open(sc))
        if n != 2 * len(rows):
            raise RuntimeError(f"{sc} has {n} rows, expected {2 * len(rows)}")
        write_json({"status": "ok", "commit": self.commit, "n_rows": n, "sec": self.now() - t0}, d / "DONE")
        return "ok"

    def _state(self, seed, arm):
        p = self.out / arm / f"seed{seed}" / "DONE"
        if not p.exists():
            return False
        return True if json.loads(p.read_text()).get("commit") == self.commit else "other"

    def run(self) -> tuple[str, int]:
        self.load_base()
        errors, reason, measured = 0, "complete", []
        seeds = []
        for s, _, _ in self.runs:
            if s not in seeds:
                seeds.append(s)
        for s in seeds:
            mine = [(a, rd) for s2, a, rd in self.runs if s2 == s]
            if any(self._state(s, a) == "other" for a, _ in mine):
                reason = f"commit mismatch at seed {s}: finished at another commit (ask the coordinator)"
                break
            todo = [(a, rd) for a, rd in mine if not self._state(s, a)]
            need = len(todo) * max([self.est] + measured) * C.TIME_FACTOR + C.SEED_MARGIN_SEC
            if todo and need > self.end_epoch - self.now():
                reason = f"time budget at seed {s}"
                break
            for a, rd in todo:
                t0 = self.now()
                try:
                    st = self.one(s, a, rd)
                except Exception:  # noqa: BLE001
                    errors += 1
                    tb = traceback.format_exc()
                    print(f"ERROR {a} {s}\n{tb}", flush=True)
                    write_json({"status": "error", "commit": self.commit, "traceback": tb[-4000:]},
                               self.out / a / f"seed{s}" / "ERROR.json")
                    st = "error"
                    if errors >= C.MAX_ERRORS:
                        reason = "failures"
                        break
                    self.model = None
                    self.load_base()
                if st == "ok":
                    measured.append(self.now() - t0)
                print(f"goal {a} seed{s}: {st} in {self.now() - t0:.1f}s", flush=True)
            if reason == "failures":
                break
        write_json({"reason": reason, "errors": errors, "commit": self.commit, "measured_sec": measured,
                    "job": os.environ.get("SLURM_JOB_ID"), "time": time.strftime("%Y-%m-%dT%H:%M:%S")},
                   self.out / "END.json")
        return reason, errors


def main(argv=None) -> int:
    from wf.research.esv2 import study as ST
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("goal",))
    ap.add_argument("--root", default=C.ROOT)
    ap.add_argument("--base", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--end-epoch", type=float, required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    ok, why = gate_allows_goal_lines(root / "gates" / "gate_E.json", root / "gates" / "gate_E.json.sha256")
    if not ok:
        print(f"goal-line scoring refused: {why}", flush=True)
        write_json({"reason": f"refused: {why}", "time": time.strftime("%Y-%m-%dT%H:%M:%S")},
                   root / "goal_REFUSED.json")
        return 3
    plan = json.loads((root / "gates" / "gate_E.json").read_text())["seeds_used"]
    runs = [(s, arm, ST.run_dir(root, plan["size"], arm, s)) for s in plan["seeds"] for arm in plan["arms"]]
    sc = GoalScorer(root, runs, a.probes, a.end_epoch, ST.git_commit())
    sc.base = a.base
    reason, errors = sc.run()
    print(f"goal-line scoring end: {reason}, errors {errors}", flush=True)
    return 5 if reason == "failures" else 6 if reason.startswith("commit mismatch") else 0


if __name__ == "__main__":
    sys.exit(main())
