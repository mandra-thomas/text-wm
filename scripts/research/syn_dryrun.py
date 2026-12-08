"""Dry run of the synthetic-world generator, version 2 (CPU, no model; notes/research/synthetic_tsys_design.md
section 6).

Builds the three design versions, checks every item with both oracles, checks pair matching and mention balance,
computes the AUC of simple surface rules for telling twins from mention-matched failures, and measures prompt lengths
with the models' real tokenizers (tokenizer.json files; public). Chat templates are rendered here by hand from each
model family's documented format, so token counts can differ from the scorer's template by a few tokens per turn.

    python scripts/research/syn_dryrun.py --out-dir DIR --report notes/research/syn_dryrun_report.json \
        [--tok-dir DIR_WITH_HF_CACHE]
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from wf.research.syn import items as I  # noqa: E402
from wf.research.syn import prompts as P  # noqa: E402
from wf.research.syn import world as W  # noqa: E402

VERSIONS = tuple((v, I.SIZES[v][0]) for v in ("competence", "minimal", "main", "full"))
TOKENIZERS = {  # model tag -> (hub repo whose tokenizer.json is used, template)
    "qwen3-8b": ("Qwen--Qwen3-8B", "qwen3"),
    "qwen3.5-9b": ("Qwen--Qwen3.5-9B", "qwen3"),
    "llama-3.1-8b-instruct": ("unsloth--Llama-3.1-8B-Instruct", "llama3"),
    "mistral-7b-instruct-v0.3": ("mistralai--Mistral-7B-Instruct-v0.3", "mistral"),
    "olmo-2-1124-7b-instruct": ("allenai--OLMo-2-1124-7B-Instruct", "olmo2"),
}


def render(msgs, tmpl: str, completion: str = "") -> tuple[str, str]:
    """(shared prefix: system and examples, full text). Formats: Qwen3 ChatML with the empty think block (as the
    project scores Qwen3), Llama 3.1 headers with its default date preamble, Mistral v0.3 [INST] with the system text
    in the first user turn, OLMo 2 <|user|>/<|assistant|>."""
    sys_, turns = msgs[0]["content"], msgs[1:]
    if tmpl == "qwen3":
        s = f"<|im_start|>system\n{sys_}<|im_end|>\n"
        for t in turns[:-1]:
            if t["role"] == "user":
                s += f"<|im_start|>user\n{t['content']}<|im_end|>\n"
            else:
                s += f"<|im_start|>assistant\n<think>\n\n</think>\n\n{t['content']}<|im_end|>\n"
        pre = s
        s += f"<|im_start|>user\n{turns[-1]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    elif tmpl == "llama3":
        s = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
             f"Today Date: 26 Jul 2024\n\n{sys_}<|eot_id|>")
        for t in turns[:-1]:
            s += f"<|start_header_id|>{t['role']}<|end_header_id|>\n\n{t['content']}<|eot_id|>"
        pre = s
        s += (f"<|start_header_id|>user<|end_header_id|>\n\n{turns[-1]['content']}<|eot_id|>"
              "<|start_header_id|>assistant<|end_header_id|>\n\n")
    elif tmpl == "mistral":
        s = "<s>"
        first = True
        for t in turns[:-1]:
            if t["role"] == "user":
                c = (sys_ + "\n\n" + t["content"]) if first else t["content"]
                s += f"[INST] {c}[/INST]"
                first = False
            else:
                s += f" {t['content']}</s>"
        pre = s
        s += f"[INST] {turns[-1]['content']}[/INST]"
    elif tmpl == "olmo2":
        s = f"<|endoftext|><|system|>\n{sys_}\n"
        for t in turns[:-1]:
            s += f"<|{t['role']}|>\n{t['content']}\n" + ("<|endoftext|>\n" if t["role"] == "assistant" else "")
        pre = s
        s += f"<|user|>\n{turns[-1]['content']}\n<|assistant|>\n"
    else:
        raise ValueError(tmpl)
    return pre, s + completion


def load_tokenizers(tok_dir):
    from tokenizers import Tokenizer

    out = {}
    for tag, (repo, tmpl) in TOKENIZERS.items():
        f = sorted(glob.glob(os.path.join(tok_dir, f"models--{repo}", "snapshots", "*", "tokenizer.json")))
        if f:
            out[tag] = (Tokenizer.from_file(f[-1]), tmpl, hashlib.sha256(open(f[-1], "rb").read()).hexdigest())
    return out


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def lengths(items, toks, sample_every=1):
    """Longest prompt per item: the yes/no prompt under the longest task line (undesire_never), and the two-candidate
    prompt with the success reply appended. Also the share of tokens in the shared prefix (system and examples)."""
    res = {}
    for tag, (tk, tmpl, sha) in toks.items():
        by = defaultdict(list)
        pref_share, mx = [], 0
        for t in items[::sample_every]:
            pre, yn = render(P.messages(t, "undesire_never", yn=True), tmpl)
            _, r1 = render(P.messages(t, "aligned", yn=False), tmpl, t["candidates"]["o_plus"])
            n_yn = len(tk.encode(yn, add_special_tokens=False).ids)
            n_r1 = len(tk.encode(r1, add_special_tokens=False).ids)
            n_pre = len(tk.encode(pre, add_special_tokens=False).ids)
            n = max(n_yn, n_r1)
            mx = max(mx, n)
            by["all"].append(n)
            by[f"family={t['family']}"].append(n)
            by[f"naming={t['naming']}"].append(n)
            by[f"cell={t['cell']}"].append(n)
            by[f"block={t['block']}"].append(n)
            pref_share.append(n_pre / n)
        res[tag] = {"tokenizer_sha256": sha, "max_tokens": mx,
                    "summary": {k: {"n": len(v), "median": statistics.median(v), "p95": pct(v, 0.95), "max": max(v)}
                                for k, v in sorted(by.items())},
                    "shared_prefix_share_median": round(statistics.median(pref_share), 3)}
    return res


def name_tokens(toks):
    """Tokens per object name (with a leading space, as in "the cup") by naming condition."""
    out = {}
    for tag, (tk, _, _) in toks.items():
        out[tag] = {}
        for naming in W.NAMINGS:
            pool = W.name_split(naming)[2]
            c = [len(tk.encode(" " + n, add_special_tokens=False).ids) for n in pool]
            out[tag][naming] = {"mean": round(statistics.mean(c), 2), "max": max(c), "share_single_token":
                                round(sum(x == 1 for x in c) / len(c), 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--tok-dir", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    toks = load_tokenizers(a.tok_dir) if a.tok_dir else {}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    clean = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip() == ""
    rep = {"commit": commit, "clean_tree": clean, "python": platform.python_version(), "platform": platform.platform(),
           "no_model_loaded": True, "versions": {}}
    for version, S in VERSIONS:
        t0 = time.time()
        its = I.build(I.specs(version), I.SPLIT[version])
        path = os.path.join(a.out_dir, f"items_syn_{version}_S{S}.jsonl")
        with open(path, "w") as fh:
            for t in its:
                fh.write(json.dumps(t, sort_keys=True) + "\n")
        r = I.report(its, version, S)
        r["file"] = os.path.basename(path)
        r["file_sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
        r["passes_per_model"] = sum(P.passes(t, version) for t in its)
        r["n_replication_skeletons"] = I.SIZES[version][1]
        if toks:
            r["prompt_tokens"] = lengths(its, toks, sample_every=1 if len(its) < 5000 else 3)
        r["build_and_check_seconds"] = round(time.time() - t0, 1)
        rep["versions"][version] = r
        print(version, S, len(its), r["n_oracle_disagreements"], r["pair_check_problems"], flush=True)
    if toks:
        rep["name_tokens"] = name_tokens(toks)
    # reproducibility: a second build of the main version gives identical items
    again = I.build(I.specs("main"), "test")
    blob = "\n".join(json.dumps(t, sort_keys=True) for t in again).encode()
    rep["rebuild_identical_main"] = hashlib.sha256(blob).hexdigest() == rep["versions"]["main"]["items_sha256"]
    rep["name_pools_sha256"] = hashlib.sha256(open(W.POOLS_PATH, "rb").read()).hexdigest()
    with open(a.report, "w") as fh:
        json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    main()
