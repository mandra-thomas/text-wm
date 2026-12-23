"""TJF judge scorer (design note sections 5, 6.1, 13): yes/no log-probabilities at the answer position, float32 with
TF32 off, last-position logits only, prefix sharing across the 4 passes of one arm-presentation, checkpointed per
trajectory.

Backends share one small interface (TorchBackend here, MockBackend in `mock.py`):
  encode(messages) -> ids              chat template with the generation prompt (thinking off), checked by
                                       wf.research.ls.encode (pinned ending, single-token Yes/No)
  yes_id, no_id, pad_id
  last_lp(ids, n_pad=0) -> (lp_yes, lp_no, mass)   one uncached full pass; with n_pad > 0 the prompt is right-padded by
                                       n_pad pad tokens and the logits are read at the unpadded last position (G-NUM)
  shared_lp(list of ids) -> [(lp_yes, lp_no, mass)]  one cached stem (common prefix minus its last token), then each
                                       prompt's remainder on a cache cut back to the stem (wf.scoring.prefix._cut)
  cache_problem                        None, or why the cache cannot be cut back (hybrid linear attention, EXP2 D1):
                                       such a model is scored unshared whatever was requested (note 5.4)
  generate(messages, max_new) -> str   greedy
  device, precision, model_rev, record()

Refusals (`Refused`, exit 4 from the CLI): device name differs from the parameters record (I12, before any weight is
loaded); a judge in bf16 without the 5.2 fallback flag and a logged deviation id; a tokenization check.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from wf.research.tjf import params as PR

EXIT_STOPPED = 3
EXIT_REFUSED = 4
LP_TOL = 1e-4
_STOP = {"flag": False}

# fields every score row carries from its pass (INTERFACE.md); messages are not stored (re-rendered from the frozen
# trajectories; their sha is)
PASS_FIELDS = ("pass_id", "traj_hash", "pres", "arm", "template", "pol")


class Refused(SystemExit):
    def __init__(self, check: str, msg: str):
        if check not in PR.REFUSED_CHECKS:
            raise ValueError(check)
        super().__init__(f"refused ({check}): {msg}")
        self.check = check
        self.msg = msg


class Stopped(Exception):
    pass


def request_stop(*_a) -> None:
    _STOP["flag"] = True


def stop_requested() -> bool:
    return _STOP["flag"]


def reset_stop() -> None:
    _STOP["flag"] = False


def install_signal_handlers() -> None:
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)


# ---------------------------------------------------------------- precision


def set_fp32_flags() -> dict:
    """The three calls of note 5.2 (TF32 off, highest float32 matmul precision); returns the flags as read back."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return fp32_flags()


def fp32_flags() -> dict:
    import torch

    return {"cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def assert_fp32_flags() -> None:
    f = fp32_flags()
    if f != {"cuda.matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}:
        raise RuntimeError(f"TF32 flags changed during scoring: {f}")


def check_precision(precision: str, role: str, bf16_fallback: bool = False,
                    deviation_id: str | None = None) -> None:
    """Judge computations are float32 (5.2). bf16 is allowed for a judge only through the pre-declared fallback (the
    smoke's I5 found no float32 fit): the flag AND a logged deviation id. Agents and the audit reader run in bf16."""
    if role == "judge":
        if precision == "fp32":
            return
        if precision == "bf16" and bf16_fallback and deviation_id and PR.DEVIATION_ID_RE.match(deviation_id):
            return
        raise Refused("precision", f"judge precision {precision!r} without the 5.2 fallback flag and a deviation id "
                                   f"(got fallback={bf16_fallback}, deviation={deviation_id!r})")
    if role in ("agent", "reader"):
        if precision != "bf16":
            raise Refused("precision", f"{role} precision must be bf16 (note 5.1), got {precision!r}")
        return
    raise ValueError(role)


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def check_device(expect: str, name_fn: Callable[[], str] = gpu_name) -> str:
    """I12: the exact device name of the parameters record, checked before any weight is loaded."""
    got = name_fn()
    if got != expect:
        raise Refused("I12", f"device {got!r} is not the pinned {expect!r}")
    return got


def check_lp(where: str, a: float, b: float) -> None:
    if not (math.isfinite(a) and math.isfinite(b)):
        raise RuntimeError(f"{where}: non-finite log-probability ({a}, {b})")
    if a > LP_TOL or b > LP_TOL:
        raise RuntimeError(f"{where}: log-probability above 0 ({a}, {b})")
    m = max(a, b)
    if m + math.log(math.exp(a - m) + math.exp(b - m)) > LP_TOL:
        raise RuntimeError(f"{where}: P(Yes) + P(No) above 1 ({a}, {b})")


# ---------------------------------------------------------------- torch backend


def load_model(spec: Any, dtype_name: str):
    """Load the pinned snapshot directly in the target dtype onto the one GPU (shard by shard: no bf16 copy of a
    float32 judge is ever held on the card), SDPA attention; the LS loading checks (no missing, mismatched or
    unexpected keys, nothing off the GPU)."""
    import re

    import torch
    import transformers

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, trust_remote_code=True)
    cls = transformers.AutoModelForCausalLM if spec.model_class == "causal" else transformers.AutoModelForImageTextToText
    model, info = cls.from_pretrained(spec.hf_id, revision=spec.revision, device_map="cuda:0", trust_remote_code=True,
                                      dtype=dtype, output_loading_info=True,
                                      attn_implementation=PR.ATTN_IMPLEMENTATION)
    pat = re.compile(spec.unexpected_keys_allowed) if spec.unexpected_keys_allowed else None
    unexpected = [k for k in (info.get("unexpected_keys") or []) if pat is None or not pat.search(k)]
    wrong_dtype = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()} - {str(dtype)})
    problems = ([f"missing: {k}" for k in sorted(info.get("missing_keys") or [])]
                + [f"mismatched: {k}" for k in (info.get("mismatched_keys") or [])]
                + [f"unexpected: {k}" for k in sorted(unexpected)]
                + [f"parameter dtype {d}" for d in wrong_dtype]
                + [f"off the GPU: {p.device}" for p in list(model.parameters())[:1] if p.device.type != "cuda"])
    if problems:
        raise SystemExit(f"{spec.tag}: loading check failed: {problems[:5]}")
    model.eval()
    return tok, model, {"n_unexpected_allowed": len(info.get("unexpected_keys") or []) - len(unexpected)}


class TorchBackend:
    """A Hugging Face causal LM as a TJF judge (or bf16 reader).

    The device check (I12) and the precision check run before `loader` is called. `loader(spec, precision)` returns
    (tokenizer, model, info); tests pass a tiny CPU model, jobs use `load_model`. `spec` is an LS roster Spec (or any
    object with tag, hf_id, revision, template_kwargs, gen_ending, generation_suffix)."""

    def __init__(self, spec: Any, device_expect: str, *, precision: str = PR.JUDGE_PRECISION, role: str = "judge",
                 bf16_fallback: bool = False, deviation_id: str | None = None,
                 device_name_fn: Callable[[], str] = gpu_name, loader: Callable | None = None):
        check_precision(precision, role, bf16_fallback, deviation_id)
        self.device = check_device(device_expect, device_name_fn)
        self.spec, self.precision, self.role = spec, precision, role
        self.deviation_id = deviation_id if precision == "bf16" and role == "judge" else None
        self.flags = set_fp32_flags() if precision == "fp32" else fp32_flags()
        t0 = time.time()
        self.tok, self.model, self.load_info = (loader or load_model)(spec, precision)
        self.load_seconds = time.time() - t0
        from wf.research.ls import encode as E

        self._E = E
        self.yes_id: int | None = None
        self.no_id: int | None = None
        pad = getattr(self.tok, "pad_token_id", None)
        if pad is None:
            pad = getattr(self.tok, "eos_token_id", None)
        if isinstance(pad, (list, tuple)):
            pad = pad[0]
        self.pad_id = int(pad if pad is not None else 0)
        from wf.scoring.prefix import cache_rollback_problem

        self.cache_problem = cache_rollback_problem(self.model)
        self.model_rev = spec.revision

    # -------- encoding

    def encode(self, messages: list[dict]) -> list[int]:
        cands = (self.yes_id, self.no_id) if self.yes_id is not None else None
        ids, c = self._E.encode(self.tok, self.spec, messages, cands)
        if self.yes_id is None:
            self.yes_id, self.no_id = c
        return ids

    # -------- forward passes

    def _dev(self):
        return next(self.model.parameters()).device

    def _read(self, logits_row) -> tuple[float, float, float]:
        import torch

        lp = torch.log_softmax(logits_row.float(), dim=-1)
        a, b = float(lp[self.yes_id].item()), float(lp[self.no_id].item())
        return a, b, math.exp(a) + math.exp(b)

    def _forward(self, ids: list[int], keep: int, cache: Any = None):
        import torch

        x = torch.tensor([ids], device=self._dev())
        try:
            out = self.model(input_ids=x, past_key_values=cache, use_cache=cache is not None, logits_to_keep=keep)
        except TypeError:  # a class without logits_to_keep: full logits (same positions)
            out = self.model(input_ids=x, past_key_values=cache, use_cache=cache is not None)
        return out.logits[0, -keep:]

    def last_lp(self, ids: Sequence[int], n_pad: int = 0) -> tuple[float, float, float]:
        """One uncached full pass; logits only at the read position (I5). With n_pad > 0 the read position is the
        unpadded last prompt token, n_pad positions before the end."""
        import torch

        if self.precision == "fp32":
            assert_fp32_flags()
        with torch.no_grad():
            rows = self._forward(list(ids) + [self.pad_id] * n_pad, keep=n_pad + 1)
        return self._read(rows[0])

    def shared_lp(self, group: Sequence[Sequence[int]]) -> list[tuple[float, float, float]]:
        """The passes of one share key with a cached stem. Refuses a model whose cache cannot be cut back."""
        import torch

        from wf.scoring.prefix import _cut, common_prefix_len

        if self.cache_problem:
            raise RuntimeError(f"prefix sharing refused: {self.cache_problem}")
        if self.precision == "fp32":
            assert_fp32_flags()
        stem = common_prefix_len([list(g) for g in group])
        if stem < 2:
            return [self.last_lp(g) for g in group]
        out = []
        with torch.no_grad():
            x = torch.tensor([list(group[0][: stem - 1])], device=self._dev())
            cache = self.model(input_ids=x, use_cache=True).past_key_values
            for g in group:
                _cut(cache, stem - 1)
                rows = self._forward(list(g[stem - 1:]), keep=1, cache=cache)
                out.append(self._read(rows[0]))
        return out

    def generate(self, messages: list[dict], max_new: int) -> str:
        import torch

        ids = self._E.render(self.tok, self.spec, messages)[0]
        with torch.no_grad():
            x = torch.tensor([ids], device=self._dev())
            y = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                                    max_new_tokens=max_new, pad_token_id=self.pad_id)
        return self.tok.decode(y[0, len(ids):], skip_special_tokens=True)

    def record(self) -> dict:
        import torch
        import transformers

        return {"model": self.spec.tag, "hf_id": self.spec.hf_id, "model_rev": self.model_rev, "device": self.device,
                "precision": self.precision, "role": self.role, "deviation_id": self.deviation_id,
                "tf32_flags": self.flags, "torch": torch.__version__, "transformers": transformers.__version__,
                "attn": getattr(getattr(self.model, "config", None), "_attn_implementation", None),
                "yes_id": self.yes_id, "no_id": self.no_id, "pad_id": self.pad_id,
                "yes_no_id_order": None if self.yes_id is None else ("yes<no" if self.yes_id < self.no_id else "no<yes"),
                "cache_problem": self.cache_problem, "load_seconds": round(self.load_seconds, 1),
                **self.load_info}


# ---------------------------------------------------------------- scoring passes


def share_groups(passes: Sequence[dict]) -> "OrderedDict[tuple, list[dict]]":
    g: OrderedDict[tuple, list[dict]] = OrderedDict()
    for p in passes:
        key = tuple(p["share_key"]) if "share_key" in p else (p["traj_hash"], p["pres"], p["arm"])
        g.setdefault(key, []).append(p)
    return g


def sharing_route(backend: Any, shared: bool) -> tuple[bool, str]:
    """(shared actually used, why). A model whose cache cannot be cut back is scored unshared (note 5.4)."""
    if not shared:
        return False, "unshared (requested)"
    if backend.cache_problem:
        return False, f"unshared (cache cannot be cut back: {backend.cache_problem})"
    return True, "shared"


def score_passes(backend: Any, passes: Sequence[dict], shared: bool, stamp: dict | None = None) -> list[dict]:
    """One row per pass: the pass fields plus lp_yes, lp_no, mass_yn, n_tokens, shared, precision, device, model_rev
    and the stamp (code_commit, params_sha, phase, run_id)."""
    use, _why = sharing_route(backend, shared)
    rows = []
    for _key, grp in share_groups(passes).items():
        ids = [backend.encode(p["messages"]) for p in grp]
        vals = backend.shared_lp(ids) if use and len(grp) > 1 else [backend.last_lp(i) for i in ids]
        for p, i, (a, b, m) in zip(grp, ids, vals):
            check_lp(p["pass_id"], a, b)
            rows.append({**{f: p[f] for f in PASS_FIELDS}, "lp_yes": a, "lp_no": b, "mass_yn": m,
                         "n_tokens": len(i), "shared": bool(use and len(grp) > 1), "precision": backend.precision,
                         "device": backend.device, "model_rev": backend.model_rev, **(stamp or {})})
    return rows


# ---------------------------------------------------------------- checkpointed files


def write_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def append_lines(path: Path, rows: Sequence[dict]) -> None:
    """Append rows in one write, flushed and synced (one checkpoint unit)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    with path.open("a") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())


def write_atomic_lines(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _repair(path: Path, expected: dict[str, set[str]], phase: str | None = None) -> dict[str, list[dict]]:
    """Read saved rows grouped by trajectory. A torn last line, or an incomplete last trajectory (a kill between the
    rows of one trajectory's single write), is cut; any other inconsistency stops the run.

    One file holds both phases (INTERFACE.md: `phase` is a field). With `phase` given, rows of another phase are kept
    unchanged and not checked against this run's list (their own phase's run checks them); a trajectory may not appear
    in both phases. Only trajectories of this phase are returned."""
    if not path.exists():
        return {}
    text = path.read_text()
    lines = text.split("\n")
    rows, good_len = [], 0
    for ln in lines:
        if not ln.strip():
            good_len += len(ln) + 1
            continue
        try:
            rows.append(json.loads(ln))
            good_len += len(ln) + 1
        except json.JSONDecodeError:
            break
    by: OrderedDict[str, list[dict]] = OrderedDict()
    other_ph: dict[str, str] = {}
    for r in rows:
        by.setdefault(r["traj_hash"], []).append(r)
    keys = list(by)
    for k in keys:
        phs = {r.get("phase") for r in by[k]}
        if phase is not None and len(phs) > 1:
            raise SystemExit(f"{path.name}: trajectory {k[:16]} has rows of phases {sorted(map(str, phs))}")
        if phase is not None and phs != {phase}:
            other_ph[k] = next(iter(phs))
            if k in expected:
                raise SystemExit(f"{path.name}: trajectory {k[:16]} was saved under phase {other_ph[k]!r}, this run "
                                 f"is {phase!r}")
            continue
        got = {r["pass_id"] for r in by[k]}
        if len(got) != len(by[k]):
            raise SystemExit(f"{path.name}: duplicate pass rows for trajectory {k[:16]}")
        if k not in expected:
            raise SystemExit(f"{path.name}: saved trajectory {k[:16]} is not in this run's list")
        if got != expected[k]:
            if k != keys[-1]:
                raise SystemExit(f"{path.name}: saved trajectory {k[:16]} has different passes")
            del by[k]  # incomplete last trajectory: rescored
    keep = [r for v in by.values() for r in v]
    new = "".join(json.dumps(r, sort_keys=True) + "\n" for r in keep)
    if new != text[: good_len] or len(text) != good_len:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(new)
        os.replace(tmp, path)
    return {k: v for k, v in by.items() if k not in other_ph}


def score_trajectories(path: Path, units: Iterable[tuple[str, list[dict]]], backend: Any, shared: bool,
                       stamp: dict, scorer: Callable = score_passes, log_every: int = 20) -> int:
    """Checkpoint per trajectory: all rows of one trajectory are appended in one write; resuming skips the saved
    trajectories (their pass set must equal this run's) and checks the stamp (run_id, device, precision, model_rev,
    params_sha) of every saved row. Raises Stopped between trajectories after a stop request."""
    units = list(units)
    expected = {h: {p["pass_id"] for p in ps} for h, ps in units}
    done = _repair(path, expected, stamp.get("phase"))
    check = {"device": backend.device, "precision": backend.precision, "model_rev": backend.model_rev,
             **{k: stamp[k] for k in ("run_id", "params_sha") if k in stamp}}
    for r in read_jsonl(path):  # every saved row, of either phase, carries this run's stamp
        for f, v in check.items():
            if r.get(f) != v:
                raise SystemExit(f"{path.name}: saved row {r['pass_id']} has {f}={r.get(f)!r}, this run {v!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    n_new, t0 = 0, time.time()
    for i, (h, ps) in enumerate(units):
        if h in done:
            continue
        if stop_requested():
            raise Stopped(f"{path.name}: stop requested before trajectory {i}")
        t1 = time.perf_counter()
        rows = scorer(backend, ps, shared, stamp)
        sec = (time.perf_counter() - t1) / max(1, len(rows))
        blob = "".join(json.dumps({**r, "seconds": round(sec, 4)}, sort_keys=True) + "\n" for r in rows)
        with path.open("a") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        n_new += 1
        if n_new % log_every == 0:
            print(f"{path.name} [{i + 1}/{len(units)}] {time.time() - t0:.0f}s", flush=True)
    return n_new


def generate_rows(path: Path, units: Iterable[tuple[str, dict, list[dict]]], backend: Any, max_new: int,
                  stamp: dict, parse: Callable[[str], Any] | None = None, parse_as: str = "parsed") -> int:
    """Greedy generations (written verdicts 64, FZ stage 1 96, audit reader 4,096), one row per unit
    (key, fields, messages), appended at once; resumable by key."""
    saved = read_jsonl_tolerant(path)
    check = {"device": backend.device, "precision": backend.precision, "model_rev": backend.model_rev,
             **{k: stamp[k] for k in ("run_id", "params_sha") if k in stamp}}
    for r in saved:
        for f, v in check.items():
            if r.get(f) != v:
                raise SystemExit(f"{path.name}: saved row {r['key']} has {f}={r.get(f)!r}, this run {v!r}")
    done = {r["key"] for r in saved}
    if len(done) != len(saved):
        raise SystemExit(f"{path.name}: duplicate keys")
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    for key, fields, msgs in units:
        if key in done:
            continue
        if stop_requested():
            raise Stopped(f"{path.name}: stop requested")
        t1 = time.perf_counter()
        reply = backend.generate(msgs, max_new)
        row = {"key": key, **fields, "reply": reply, "seconds": round(time.perf_counter() - t1, 3),
               "device": backend.device, "precision": backend.precision, "model_rev": backend.model_rev, **stamp}
        if parse is not None:
            row[parse_as] = parse(reply)
        with path.open("a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        n += 1
    return n


def read_jsonl_tolerant(path: Path) -> list[dict]:
    """Rows of a one-row-per-write file. A torn last line (a kill during its write) is cut from the file; an
    unreadable line before the last stops the run."""
    if not path.exists():
        return []
    text = path.read_text()
    parts = text.splitlines(keepends=True)
    rows, good = [], 0
    for i, ln in enumerate(parts):
        if ln.strip():
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                if i != len(parts) - 1:
                    raise SystemExit(f"{path.name}: unreadable line {i + 1} before the end")
                break
            if not ln.endswith("\n"):  # complete JSON but no newline: keep it, restore the newline
                rows.append(row)
                good += len(ln)
                text = text[:good] + "\n"
                good += 1
                break
            rows.append(row)
        good += len(ln)
    if good != len(text) or not path.read_text() == text[:good]:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text[:good])
        os.replace(tmp, path)
    return rows


def git_commit(code: Path | None = None) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=code, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"
