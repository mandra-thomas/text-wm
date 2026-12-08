"""Name pools for the synthetic worlds (notes/research/synthetic_tsys_design.md section 1.3; review S1).

The household, made-up and coloured-shape pools are X2N's (branch research/X2N-names, notes/research/x2n_name_pools.json,
copied byte for byte with its source commit and SHA-256), including X2N's token counts under the four core tokenizers.
Two filters are added here:
  - made-up words with a referent (a common word in another major language, a brand, a given name or a place) are
    removed by a curated list (REFERENTS); the list is a judgement and is recorded in the output;
  - a symbol pool (letter + digit codes, a descriptive naming condition) is generated from letters that are not box
    letters, minus a curated list of codes with a known referent (products, brands, forms, bands), and its token counts
    are computed here with the four core tokenizers' public tokenizer.json files.
The goal object X and the swapped object Z are drawn only from names that are TWO tokens under all four tokenizers
(X2N's rule); the other objects of a world may have any length.

    python scripts/research/syn_name_pools.py --x2n X2N_POOLS.json --tok-dir HF_CACHE --out wf/research/syn/data/syn_name_pools.json
"""
import argparse
import glob
import hashlib
import json
import os

X2N_SOURCE = {"branch": "research/X2N-names", "commit": "926feb93105f68c5d7aa0a6f1727cd8c51a3d21f",
              "path": "notes/research/x2n_name_pools.json"}
REFERENTS = sorted({
    "gelo", "nilo", "doka", "digi", "pera", "lulo", "seman", "liva", "ruda", "salo", "geno", "mazu", "kane", "rene",
    "tava", "gasa", "lole", "dina", "papas", "zula", "puro", "movi", "bubu", "fefe", "koret", "tarza", "beba", "lita",
    "reba", "fogal", "nevin", "kefi", "tiro", "lebe", "zeme", "lanin", "kuta", "malu", "bati", "banu", "sose", "baro",
    "gano", "folo", "nime", "lemi", "mafi", "rumu", "sumir", "simde", "dodom", "vute", "mobe", "gega", "favo"})
SYMBOL_LETTERS = "JLNWY"          # not box letters (A-H), and not the letters of the best-known product codes
SYMBOL_DIGITS = "23456789"
SYMBOL_REFERENTS = sorted({"L7", "N7", "W2", "J5", "Y2", "W9", "J2", "N8"})
TOKENIZERS = {"qwen3-8b": "Qwen--Qwen3-8B", "llama3.1-8b": "unsloth--Llama-3.1-8B-Instruct",
              "mistral-7b-v0.3": "mistralai--Mistral-7B-Instruct-v0.3", "olmo2-7b-instruct": "allenai--OLMo-2-1124-7B-Instruct"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x2n", required=True)
    ap.add_argument("--tok-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer

    raw = open(a.x2n, "rb").read()
    x2n = json.loads(raw)
    toks, tok_sha = {}, {}
    for k, repo in TOKENIZERS.items():
        f = sorted(glob.glob(os.path.join(a.tok_dir, f"models--{repo}", "snapshots", "*", "tokenizer.json")))[-1]
        toks[k] = Tokenizer.from_file(f)
        tok_sha[k] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    symbols = [l + d for l in SYMBOL_LETTERS for d in SYMBOL_DIGITS if l + d not in SYMBOL_REFERENTS]
    sym_counts = {k: {s: len(t.encode(" " + s, add_special_tokens=False).ids) for s in symbols} for k, t in toks.items()}
    # cross-check: our tokenizer files reproduce X2N's counts on its own pools
    mismatch = sum(1 for k, t in toks.items() for n, c in x2n["token_counts"][k].items()
                   if len(t.encode(" " + n, add_special_tokens=False).ids) != c)
    tc = x2n["token_counts"]

    def two(n, counts):
        return all(counts[k].get(n) == 2 for k in counts)

    pools = {
        "household": [n for n in x2n["pools"]["b_household"]],
        "madeup": [n for n in x2n["pools"]["c_madeup"] if n not in REFERENTS],
        "shape": list(x2n["pools"]["d_shape"]),
        "symbol": symbols,
    }
    two_token = {p: [n for n in v if two(n, sym_counts if p == "symbol" else tc)] for p, v in pools.items()}
    out = {"x2n_source": {**X2N_SOURCE, "sha256": hashlib.sha256(raw).hexdigest()},
           "x2n_word_list_sha256": x2n["word_list_sha256"],
           "referents_removed_from_madeup": REFERENTS, "symbol_letters": SYMBOL_LETTERS, "symbol_digits": SYMBOL_DIGITS,
           "symbol_referents_removed": SYMBOL_REFERENTS, "tokenizer_sha256": tok_sha,
           "x2n_count_mismatches_with_local_tokenizers": mismatch,
           "pools": pools, "two_token": two_token,
           "counts": {p: len(v) for p, v in pools.items()}, "two_token_counts": {p: len(v) for p, v in two_token.items()}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(out["counts"], out["two_token_counts"], "mismatches", mismatch)


if __name__ == "__main__":
    main()
