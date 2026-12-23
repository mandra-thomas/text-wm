"""NGC4666 scorer (design EXP2 section 4): teacher-forced log-probabilities, one sequence at a time, unpadded.

Loading and prompt encoding are ported from wave B's scorer at its rescoring commit de8312f
(wf/scoring/logodds.py there: MODEL_CLASSES with image_text_to_text for Qwen3.5-9B and Ministral-3-8B,
tokenizer_kwargs such as mistral_format=False, strict_load with check_loading, `dtype` in transformers 5 against
`torch_dtype` in 4, and template_input_ids, which unwraps transformers 5's BatchEncoding). This branch's shared
logodds.py lacks that support, and the serve2 stack (transformers 5) is required, so the logic lives here rather than
in the shared module. The scoring arithmetic is wave B's: prompt ids from the chat template with the generation prompt
and enable_thinking=False plus the model's template arguments; each candidate tokenized alone without special
tokens and appended; float32 log_softmax over the logits; the yes/no score read at the answer position of one pass.

Two routines give the same quantities: "plain" (one full forward pass per sequence, wf.scoring.prefix.full_pass_score)
and "cached" (wf.scoring.prefix.PrefixScorer: the item's shared prefix run once, its key-value cache cut back before
each sequence). The cached routine is used only where the parameters offer it and the model passed G5.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import socket
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .params import ModelSpec

MODEL_CLASSES = {None: "AutoModelForCausalLM", "image_text_to_text": "AutoModelForImageTextToText"}
TOKENIZER_FILE_PATTERNS = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
                           "vocab.json", "merges.txt", "chat_template.jinja", "chat_template.json",
                           "added_tokens.json", "tekken.json", "preprocessor_config.json", "processor_config.json")
ROUTINES = ("plain", "cached")


def transformers_major(transformers: Any) -> int:
    try:
        return int(str(getattr(transformers, "__version__", "4")).split(".")[0])
    except ValueError:
        return 4


def template_input_ids(out: Any) -> Any:
    """apply_chat_template's ids whatever the version returns (transformers 5 returns a BatchEncoding)."""
    if isinstance(out, Mapping):
        return out["input_ids"]
    return out


def check_loading(info: dict[str, Any], device_map: dict[str, Any] | None, unexpected_allowed: str = "") -> dict:
    """Wave B's loading check: no missing or mismatched parameter, no loading error, no unexpected checkpoint tensor
    outside `unexpected_allowed`, no module on the CPU or disk."""
    missing = sorted(info.get("missing_keys") or [])
    mismatched = [str(x) for x in (info.get("mismatched_keys") or [])]
    errors = [str(x) for x in (info.get("error_msgs") or [])]
    unexpected = sorted(info.get("unexpected_keys") or [])
    pattern = re.compile(unexpected_allowed) if unexpected_allowed else None
    not_allowed = [k for k in unexpected if pattern is None or not pattern.search(k)]
    off_gpu = sorted(k for k, v in (device_map or {}).items() if str(v) in ("cpu", "disk"))
    problems = ([f"missing: {k}" for k in missing] + [f"mismatched: {k}" for k in mismatched]
                + [f"error: {e[:200]}" for e in errors] + [f"unexpected: {k}" for k in not_allowed]
                + [f"off the GPU: {k}" for k in off_gpu])
    return {"ok": not problems, "problems": problems[:50], "n_missing": len(missing),
            "n_unexpected": len(unexpected), "n_unexpected_allowed": len(unexpected) - len(not_allowed)}


def git_commit(repo: Path | None = None) -> str:
    repo = repo or Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def cuda_driver() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else "none"
    except Exception:
        return "none"


def tokenizer_template_sha256(tok: Any, hf_id: str | None = None, revision: str | None = None,
                              require_snapshot: bool = False) -> tuple[str, str]:
    """SHA-256 over the tokenizer and template files of the pinned snapshot (name and bytes, sorted), plus the chat
    template string the tokenizer holds. Without a snapshot (tests only), over the tokenizer's own serialization.
    `require_snapshot` (every real job, review m8): no fallback; a missing snapshot stops the job, so the hash of a
    model's jobs cannot change source with the cache layout (node-local copy or not)."""
    h = hashlib.sha256()
    source = "tokenizer_object"
    snap = None
    if hf_id and revision:
        try:
            from huggingface_hub import snapshot_download

            snap = Path(snapshot_download(hf_id, revision=revision, local_files_only=True,
                                          allow_patterns=list(TOKENIZER_FILE_PATTERNS)))
        except Exception:
            snap = None
    if snap is None and require_snapshot:
        raise RuntimeError(f"tokenizer hash: the pinned snapshot {hf_id}@{revision} is not in the local hub cache; "
                           "the fingerprint needs it (review m8)")
    if snap is not None:
        files = sorted(p for p in snap.iterdir() if p.name in TOKENIZER_FILE_PATTERNS)
        for p in files:
            h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
        source = "snapshot:" + ",".join(p.name for p in files)
    else:
        backend = getattr(tok, "backend_tokenizer", None)
        h.update((backend.to_str() if backend is not None else json.dumps(sorted(tok.get_vocab().items()))).encode())
    h.update(b"\0template\0" + str(getattr(tok, "chat_template", "") or "").encode())
    return h.hexdigest(), source


class NGCScorer:
    """One model, its tokenizer and both routines. `load=False` with `model`/`tokenizer` given wraps objects that are
    already loaded (tests with small random models)."""

    def __init__(self, spec: ModelSpec, dtype: str = "bfloat16", load: bool = True, model: Any = None,
                 tokenizer: Any = None, commit: str | None = None):
        self.spec = spec
        self.dtype = dtype
        self.template_kwargs = dict(spec.template_kwargs)
        if spec.model_class not in MODEL_CLASSES:
            raise ValueError(f"unknown model_class {spec.model_class!r}")
        self.load_info: dict | None = None
        self._model, self._tok = model, tokenizer
        self._loaded = load  # a loaded model hashes its tokenizer from the snapshot only (review m8)
        if load:
            self._load()
        self.commit = commit or git_commit()
        self._fp: dict | None = None

    def _load(self) -> None:
        import torch
        import transformers

        self._tok = transformers.AutoTokenizer.from_pretrained(self.spec.hf_id, revision=self.spec.revision,
                                                               trust_remote_code=True, **self.spec.tokenizer_kwargs)
        dtype_arg = "dtype" if transformers_major(transformers) >= 5 else "torch_dtype"
        extra = {"output_loading_info": True} if self.spec.strict_load else {}
        loaded = getattr(transformers, MODEL_CLASSES[self.spec.model_class]).from_pretrained(
            self.spec.hf_id, revision=self.spec.revision, device_map="auto", trust_remote_code=True,
            **{dtype_arg: getattr(torch, self.dtype)}, **extra)
        if self.spec.strict_load:
            self._model, info = loaded
            self.load_info = check_loading(info, getattr(self._model, "hf_device_map", None),
                                           self.spec.unexpected_keys_allowed)
            if not self.load_info["ok"]:
                raise RuntimeError(f"{self.spec.hf_id}: loading check failed: {self.load_info['problems'][:5]}")
        else:
            self._model = loaded
        self._model.eval()

    def cached_routine_problem(self) -> str | None:
        """None if the cached routine can run on this model; otherwise why not (deviation D1: a hybrid
        linear-attention model's cache cannot be cut back, so its G5 items are not scored with the cached routine and
        the model uses plain passes, as after a G5 failure). Checked once per loaded model."""
        if not hasattr(self, "_cache_problem"):
            from wf.scoring.prefix import cache_rollback_problem

            self._cache_problem = cache_rollback_problem(self._model)
        return self._cache_problem

    # ---------------- encoding (wave B's) ----------------

    def template_settings(self) -> dict[str, Any]:
        return {"enable_thinking": False, **self.template_kwargs}

    def encode(self, messages: list[dict[str, str]]) -> list[int]:
        ids = template_input_ids(self._tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                               return_tensors="pt", **self.template_settings()))
        return [int(x) for x in ids[0].tolist()]

    def render_text(self, messages: list[dict[str, str]]) -> str:
        return self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             **self.template_settings())

    def encode_candidate(self, text: str) -> list[int]:
        return [int(x) for x in self._tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()]

    def answer_ids(self) -> tuple[int, int]:
        """'Yes' and 'No' must each be one token, and distinct (G0)."""
        y, n = self.encode_candidate("Yes"), self.encode_candidate("No")
        if len(y) != 1 or len(n) != 1 or y == n:
            raise ValueError(f"Yes/No are not single distinct tokens: {y}, {n}")
        return y[0], n[0]

    def candidate_ids(self, o_plus: str, o_minus: str) -> tuple[list[int], list[int]]:
        """The two candidates' ids; their first tokens must differ (G0)."""
        a, b = self.encode_candidate(o_plus), self.encode_candidate(o_minus)
        if not a or not b or a[0] == b[0]:
            raise ValueError(f"candidates' first tokens do not differ: {o_plus!r} {o_minus!r}")
        return a, b

    # ---------------- environment ----------------

    def fingerprint(self, routine: str) -> dict[str, Any]:
        if self._fp is None:
            import torch
            import transformers

            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            tsha, tsrc = tokenizer_template_sha256(self._tok, self.spec.hf_id, self.spec.revision,
                                                   require_snapshot=self._loaded)
            self._fp = {"commit": self.commit, "gpu_name": gpu, "cuda_driver": cuda_driver(),
                        "torch_build": f"{torch.__version__}|cuda={torch.version.cuda}",
                        "transformers_version": transformers.__version__, "dtype": self.dtype,
                        "model_revision": self.spec.revision, "tokenizer_template_sha256": tsha,
                        "tokenizer_hash_source": tsrc, "host": socket.gethostname()}
        return {**self._fp, "cached_routine": routine == "cached"}

    # ---------------- scoring ----------------

    def item_sequences(self, prompts: dict, o_plus: str, o_minus: str) -> list[tuple[tuple, list[int], list[int],
                                                                                     list[int]]]:
        """[(key, prompt ids, continuation ids, probe ids)]: two sequences per two-candidate prompt, one per yes/no."""
        plus, minus = self.candidate_ids(o_plus, o_minus)
        yes, no = self.answer_ids()
        seqs = []
        for (cond, readout), msgs in prompts.items():
            ids = self.encode(msgs)
            if readout == "cand":
                seqs.append(((cond, readout, "plus"), ids, plus, []))
                seqs.append(((cond, readout, "minus"), ids, minus, []))
            else:
                seqs.append(((cond, readout, "yn"), ids, [], [yes, no]))
        return seqs

    def score_item(self, prompts: dict, o_plus: str, o_minus: str, routine: str) -> dict[tuple, dict]:
        """{(cond, readout): scores} for one item. Every sequence of the item goes through one routine."""
        from wf.scoring.prefix import PrefixScorer, full_pass_score

        if routine not in ROUTINES:
            raise ValueError(routine)
        seqs = self.item_sequences(prompts, o_plus, o_minus)
        t0 = time.time()
        if routine == "cached":
            res = PrefixScorer(self._model).score_group([(p, c, pr) for _, p, c, pr in seqs])
        else:
            res = [full_pass_score(self._model, p, c, pr) for _, p, c, pr in seqs]
        elapsed = time.time() - t0
        got = {k: (r, len(p)) for (k, p, _, _), r in zip(seqs, res)}
        out = {}
        for (cond, readout) in prompts:
            if readout == "cand":
                (rp, n_prompt), (rm, _) = got[(cond, readout, "plus")], got[(cond, readout, "minus")]
                lp, lm = sum(rp.cont_logprobs), sum(rm.cont_logprobs)
                fp, fm = rp.cont_logprobs[0], rm.cont_logprobs[0]
                rec = {"logp_plus": lp, "logp_minus": lm, "L": lp - lm, "logp_first_plus": fp,
                       "logp_first_minus": fm, "L_first": fp - fm, "first_mass": math.exp(fp) + math.exp(fm),
                       "n_tokens_plus": len(rp.cont_logprobs), "n_tokens_minus": len(rm.cont_logprobs),
                       "n_prompt_tokens": n_prompt, "n_sequences": 2}
            else:
                r, n_prompt = got[(cond, readout, "yn")]
                y, n = r.probe_logprobs
                rec = {"logp_yes": y, "logp_no": n, "L": y - n, "mass": math.exp(y) + math.exp(n),
                       "n_prompt_tokens": n_prompt, "n_sequences": 1}
            if not math.isfinite(rec["L"]):
                raise ValueError(f"non-finite score for {cond}/{readout}")
            out[(cond, readout)] = rec
        n_seq = len(seqs)
        for rec in out.values():
            rec["item_seconds"] = elapsed
            rec["item_sequences"] = n_seq
            rec["routine"] = routine
        return out

    def close(self) -> None:
        self._model = None
        self._tok = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


@contextlib.contextmanager
def _template_date(date: tuple[int, int, int]):
    """Fix the date the chat template's strftime_now sees, by patching `datetime` in transformers' chat-template module
    (which defines strftime_now in transformers 4 and 5)."""
    import datetime as _dt
    import importlib

    mod = importlib.import_module("transformers.utils.chat_template_utils")
    real = mod.datetime

    class _Fixed(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(*date, 12, 0, 0)

    mod.datetime = _Fixed
    try:
        yield
    finally:
        mod.datetime = real


def fixed_date_render(scorer: NGCScorer, messages: list[dict[str, str]], date: tuple[int, int, int]) -> list[int]:
    """Render with the chat template's date function fixed to `date` (Ministral-3-8B's two-date check, section 4)."""
    with _template_date(date):
        return scorer.encode(messages)


DATE_PROBE_TEMPLATE = "{{ strftime_now('%Y-%m-%d') }}"


def date_patch_effective(scorer: NGCScorer, dates: tuple[tuple[int, int, int], ...]) -> dict[str, Any]:
    """Positive control for the two-date check: a template that prints strftime_now must show each fixed date. If the
    patch had no effect (transformers moved strftime_now), identical two-date renders would pass vacuously."""
    msgs = [{"role": "user", "content": "x"}]
    shown = []
    for d in dates:
        with _template_date(d):
            shown.append(scorer._tok.apply_chat_template(msgs, chat_template=DATE_PROBE_TEMPLATE, tokenize=False))
    want = ["%04d-%02d-%02d" % d for d in dates]
    return {"rendered": shown, "expected": want, "effective": [w in r for w, r in zip(want, shown)] == [True] * len(dates)}


def env_report() -> dict[str, str]:
    """Versions for job logs (not a gate)."""
    out = {"python_pid": str(os.getpid())}
    try:
        import torch
        import transformers

        out.update(torch=torch.__version__, transformers=transformers.__version__)
    except ImportError:
        pass
    return out
