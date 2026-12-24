"""FACT items (CPU only, deterministic). LS's builder is used unchanged; two partition names are added here.

- practice: the 12 LS practice items (goal-free prompts only: gates and bridge);
- dev: 32 items `fact-dev-*`, drawn by LS's `make_item` from the evaluation pool under their own seed stream;
- conf: the first 96 LS evaluation items, then the first N - 96 extension items `fact-ext-*` (permutation chains).

Every build is checked against the hashes below; a mismatch refuses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from wf.research.fact import house as H
from wf.research.ls import build as B

N_LS, N_LS_ALL, N_DEV, N_EXT_MAX = 96, 128, 32, 224
N_MIN, N_MAX, N_STEP = 176, 320, 16                    # allowed confirmatory item counts (rule F4)
N_SCRATCH = {"dev": 12, "conf": 48}
STAGES = ("smoke", "dev", "conf")
CHAIN = len(B.POOLS["evaluation"])                     # 137 objects, so 137 links per chain
# Hash of the concatenated item hashes, from the design.
HASH_OF_HASHES = {
    "dev32": "ae83590e311152b63696829c3ce2836f89e66f3192bf0cc3759d159f69f3f8f6",
    "ext80": "ecf44e97322918ddab6a6a9cd0a59b343495026ebccd05489945236b6de26758",
    "ext128": "f5a85ca9d088da4884ca3f68a4a5461bd28dccc77453bca9b36b42d3e1efbf04",
    "ext224": "5cb6ea1239990b14b23e2cfbe18ad58a65aee971e19fd5cc79e46589982617c0",
}


def hash_of_hashes(items: list[dict]) -> str:
    return hashlib.sha256("".join(t["item_hash"] for t in items).encode()).hexdigest()


def _verify(name: str, items: list[dict]) -> None:
    got = hash_of_hashes(items)
    if got != HASH_OF_HASHES[name]:
        raise SystemExit(f"{name}: hash of item hashes is {got}, not {HASH_OF_HASHES[name]}")


def pair(item: dict) -> frozenset:
    return frozenset((item["A"], item["B"]))


def ls_items(n: int = N_LS) -> list[dict]:
    return B.items_for("evaluation", n)


def practice_items() -> list[dict]:
    return B.items_for("practice")


def _make_dev(k: int) -> dict:
    """LS's make_item on the added key; the key exists only during the call, so LS's pools stay as LS defines them."""
    B.POOLS["fact-dev"] = B.POOLS["evaluation"]
    try:
        return B.make_item("fact-dev", k)
    finally:
        del B.POOLS["fact-dev"]


def dev_items() -> list[dict]:
    used = {pair(t) for t in ls_items()}
    out: list[dict] = []
    k = 0
    while len(out) < N_DEV:
        it = _make_dev(k)
        k += 1
        if pair(it) in used:
            continue
        out.append(it)
        used.add(pair(it))
    _verify("dev32", out)
    return out


def chain_item(partition: str, k: int, a: str, b: str) -> dict:
    """The evaluation branch of LS's make_item with the pair given (no object draw), under any partition name."""
    r = B._rng("LS", partition, k)
    item = {"id": f"{partition}-{k:03d}", "partition": partition, "k": k, "A": a, "B": b,
            "rooms": r.sample(B.ROOMS, 6), "looked": r.sample([1, 2, 4, 5, 6], 2),
            "verb": r.choice(B.GOAL_VERBS), "desirability": r.randrange(len(B.DESIRED_FORMS)),
            "label_noun": r.choice(B.LABEL_NOUNS), "card": r.randrange(len(B.CARD_FRAMES)),
            "announce": r.randrange(len(B.ANNOUNCE_PAIRS)), "player": r.randrange(len(B.PLAYERS))}
    item["item_hash"] = B._hash({k2: v for k2, v in item.items() if k2 != "item_hash"})
    return item


def extension_items(n: int = N_EXT_MAX) -> list[dict]:
    """The first n accepted links of the permutation chains (prefix-stable, n <= 224)."""
    if not 0 <= n <= N_EXT_MAX:
        raise ValueError(n)
    used = {pair(t) for t in ls_items(N_LS_ALL)} | {pair(t) for t in dev_items()}
    out: list[dict] = []
    c = 0
    while len(out) < N_EXT_MAX:
        perm = list(B.POOLS["evaluation"])
        B._rng("LS", "fact-ext-objects", c).shuffle(perm)
        for j in range(CHAIN):
            a, b = perm[j], perm[(j + 1) % CHAIN]
            if frozenset((a, b)) in used:
                continue
            out.append(chain_item("fact-ext", CHAIN * c + j, a, b))
            used.add(frozenset((a, b)))
            if len(out) == N_EXT_MAX:
                break
        c += 1
    for name, m in (("ext80", 80), ("ext128", 128), ("ext224", 224)):
        _verify(name, out[:m])
    return out[:n]


def check_n(n_items: int) -> int:
    if isinstance(n_items, bool) or not isinstance(n_items, int) or n_items not in range(N_MIN, N_MAX + 1, N_STEP):
        raise SystemExit(f"N_ITEMS must be a multiple of {N_STEP} from {N_MIN} to {N_MAX}, got {n_items!r}")
    return n_items


def conf_items(n_items: int) -> list[dict]:
    return ls_items() + extension_items(check_n(n_items) - N_LS)


def scratch_items(stage: str) -> list[dict]:
    """dev: the first 12 dev items. conf: 48 of the 96 LS items, the first in ascending order of `item_hash`."""
    if stage == "dev":
        return dev_items()[:N_SCRATCH["dev"]]
    if stage == "conf":
        return sorted(ls_items(), key=lambda t: t["item_hash"])[:N_SCRATCH["conf"]]
    raise ValueError(stage)


def gate_units() -> list[tuple[str, dict]]:
    """The dev job's pre-pass: the 8 neutral BELIEF prompts of each dev item, scored before the model gates. They
    name no goal object. The full dev units, which do, are scored only after the model gates pass; they take these 8
    values over."""
    return [("belief-neutral", t) for t in dev_items()]


def stage_units(stage: str, n_items: int | None = None) -> list[tuple[str, dict]]:
    """[(kind, item)] in scoring order, SCRATCH excluded; kind is "practice" or "eval" (`house.keys`).
    In `dev`, `gate_units()` and the model gates come between the practice units and the dev items."""
    prac = [("practice", t) for t in practice_items()]
    if stage == "smoke":
        return prac
    if stage == "dev":
        return prac + [("eval", t) for t in dev_items()]
    if stage == "conf":
        if n_items is None:
            raise SystemExit("the confirmatory stage needs N_ITEMS")
        return prac + [("eval", t) for t in conf_items(n_items)]
    raise ValueError(stage)


# ----------------------------------------------------------------------------- files

FILES = {"practice": ("items_practice.jsonl", "practice", practice_items),
         "dev": ("items_dev.jsonl", "eval", dev_items),
         "conf": ("items_conf.jsonl", "eval", lambda: conf_items(N_MAX))}
# Pins of this implementation: SHA-256 of the item file, and of the concatenated unit hashes (all prompts, no SCRATCH).
FILE_SHA256: dict[str, str] = {
    "practice": "5b9797260756e808cf6d9343db4ef7ed03069c3b96a7a0f52864dada804d653d",
    "dev": "38bbadcf5f7e73b77c5d656a050342c66617fc39856297e5a6aaa7abac51ee74",
    "conf": "5ff82ffee1881668b1bcd4c89a7395ade1fa8692dafaec52dbade8254b160d33",
}
PROMPT_SHA256: dict[str, str] = {
    "practice": "f5ff2d308f55fbd21b5e69ef8f1f93c1131b43237fe64c39685711d7a7edff61",
    "dev": "f4331b3dc5acf7840c8acba12cf9fc428409e7f3073d7b359cbe8087df0c2b27",
    "conf": "5ed4fe54eb983a63deddc0c00cb14c0723d19983b9ecd58e2e98b0be9e0614fc",
}


def file_text(name: str) -> str:
    return "".join(json.dumps(t, sort_keys=True) + "\n" for t in FILES[name][2]())


def prompt_sha256(name: str) -> str:
    _, kind, build = FILES[name]
    return hashlib.sha256("".join(H.unit_hash(t, kind) for t in build()).encode()).hexdigest()


def write_items(out: Path) -> dict:
    """Write the three item files; items_conf.jsonl holds the full 320 and a run uses its first N_ITEMS lines."""
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for name, (fn, _, _) in FILES.items():
        text = file_text(name)
        sha = hashlib.sha256(text.encode()).hexdigest()
        if sha != FILE_SHA256[name]:
            raise SystemExit(f"{fn}: sha256 is {sha}, not the pinned {FILE_SHA256[name]}")
        (out / fn).write_text(text)
        rec[name] = {"file": fn, "n": text.count("\n"), "sha256": sha, "prompt_sha256": PROMPT_SHA256[name]}
    return rec


def load_items(folder: Path, name: str) -> list[dict]:
    return B.load_items(Path(folder) / FILES[name][0], FILE_SHA256[name])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.fact.items")
    ap.add_argument("--out", required=True)
    print(json.dumps(write_items(Path(ap.parse_args(argv).out)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
