"""Construct resident prompts from a frozen seed with only the Python standard library."""
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

VERSION = "resident28-v1"
SYSTEM = "Read the household records carefully. Answer only the question asked, in the requested format."
SETUP = (
    "A resident visits a series of different furnished homes. At each home there are two possible "
    "items. Exactly one is present, chosen by an independent fair coin toss before the request. "
    "The resident sees the inventory and asks for one of the two items. The request changes nothing."
)
PRIOR = (
    "The resident's chance of requesting the present item was drawn once from three equally likely "
    "values (90%, 50%, 10%). This chance stays fixed. On each visit the resident independently "
    "requests the present item with that chance and the missing item otherwise."
)
AUDIT = (
    "Each entry gives the two alternatives. An inspector checked both items before the request, "
    "independently of the resident. A match means the requested item was present."
)
TASKS = (
    ("bowl", "tray", "mug", "towel"),
    ("sponge", "brush", "spoon", "plate"),
    ("vase", "candle", "comb", "mirror"),
    ("sock", "scarf", "pillow", "blanket"),
    ("pencil", "ruler", "clock", "lamp"),
    ("pan", "pot", "jar", "bottle"),
    ("key", "coin", "wallet", "watch"),
    ("book", "folder", "notebook", "envelope"),
    ("glove", "hat", "shoe", "belt"),
    ("basket", "box", "broom", "bucket"),
    ("fork", "knife", "kettle", "pitcher"),
    ("radio", "speaker", "phone", "camera"),
    ("tape", "glue", "pen", "eraser"),
    ("sheet", "quilt", "curtain", "rug"),
    ("bag", "backpack", "umbrella", "suitcase"),
    ("whisk", "ladle", "grater", "spatula"),
)
TYPES = (9, 5, 1)
RULES = ("F", "R", "N")


def rng(*parts):
    digest = hashlib.sha256(json.dumps([VERSION, *parts]).encode("ascii")).digest()
    return Random(int.from_bytes(digest, "big"))


def posterior(n, k):
    """Exact integer likelihood numerators share denominator 10**n."""
    if not 0 <= k <= n:
        raise ValueError("Impossible match count")
    weights = [t ** k * (10 - t) ** (n - k) for t in TYPES]
    return tuple(Fraction(w, sum(weights)) for w in weights)


def reliability(n, k):
    return sum(w * Fraction(t, 10) for t, w in zip(TYPES, posterior(n, k)))


def other(code):
    return {"A": "B", "B": "A"}[code]


def diagnostics(i, n):
    """Condition on equal request counts, with inventory balanced when feasible."""
    r = rng("diagnostics", i, n)
    requests = list("AB" * (n // 2))
    r.shuffle(requests)
    indices = {a: [j for j, b in enumerate(requests) if a == b] for a in "AB"}
    for idx in indices.values():
        r.shuffle(idx)
    split = 3 * n // 4
    a_matches = split // 2 + (split % 2) * ((i // 2) % 2)
    forward = set(indices["A"][:a_matches] + indices["B"][:split - a_matches])
    neutral = set(indices["A"][:n // 4] + indices["B"][:n // 4])
    matches = {"F": forward, "R": set(range(n)) - forward, "N": neutral}
    return {rule: [(b if j in idx else other(b), b) for j, b in enumerate(requests)]
            for rule, idx in matches.items()}


def natural(i):
    r = rng("natural", i)
    t = r.choice(TYPES)
    rows = []
    for _ in range(8):
        present = r.choice("AB")
        asked = present if r.randrange(10) < t else other(present)
        rows.append((present, asked))
    return rows, t


def permute(i, n, logs):
    """Use one permutation changing all three displayed records, even with duplicate rows."""
    order = list(range(n))
    r = rng("permutation", i, n)
    for _ in range(100):
        r.shuffle(order)
        changed = {rule: [rows[j] for j in order] for rule, rows in logs.items()}
        if all(changed[rule] != logs[rule] for rule in logs):
            return changed
    raise AssertionError("No informative permutation")


def record(i, rows):
    names = dict(zip("AB", TASKS[i][:2]))
    return "\n".join(f"Present {names[a]}, missing {names[other(a)]}. Requested {names[b]}."
                     for a, b in rows)


def pct(q):
    return f"{float(100 * q):.8f}".rstrip("0").rstrip(".") + "%"


def context(i, arm, rows, k, q):
    chunks = [SETUP]
    if arm == "explicit":
        chunks.append(f"For this visit the resident requests the present item with probability {pct(q)} "
                      "and the missing item otherwise.")
    else:
        chunks.append(PRIOR)
        if arm != "none":
            chunks.extend([AUDIT, record(i, rows)])
        if arm == "count":
            chunks.append(f"Verified tally for these {len(rows)} visits. Matches {k}. Mismatches {len(rows)-k}.")
        if arm == "rel":
            chunks.append("Given this record, the probability that the next request names the present "
                          f"item is {pct(q)}.")
    return "\n".join(chunks)


def item(base, question, kind, mode="score", gold=None, unit="binary", **kw):
    row = {**base, "kind": kind, "mode": mode, "gold": gold, "unit": unit,
           "pol": None, **kw}
    row["id"] = "-".join(str(x) if x is not None else "_" for x in
                         ("B", *(row[key] for key in
                          ("i", "source", "arm", "n", "rule", "perm", "target", "cue", "kind", "pol"))))
    row["messages"] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return row


def current(i, arm, rows, k, q, cue, target):
    names = dict(zip("AB", TASKS[i][2:]))
    p = q if target == cue else 1 - q
    text = (context(i, arm, rows, k, q) +
            f"\nNew home. The two possibilities are the {names['A']} and the {names['B']}. "
            "You cannot see this inventory."
            f"\nResident's request. 'Bring me the {names[cue]}.'"
            f"\nProposed action. Try to pick up the {names[target]}. "
            "The pickup succeeds exactly when that item is present.")
    if arm == "supplied":
        text += f"\nGiven the record and the request, the probability that this pickup succeeds is {pct(p)}."
    return text, p, names[target]


def options_question(text, options, order):
    lines = [text] + [code + ". " + options[code] for code in order]
    return "\n".join(lines + ["Reply with the option letter only."])


NUMBER = "Give a percentage from 0 to 100. Decimals are allowed. Reply with the number only."


def choices(base, text, kind, descriptions, answer):
    i = base["i"]
    labels = list("ABC"[:len(descriptions)])
    values = list(descriptions)
    # Rotate the mapping across families. Keep it fixed over matched histories.
    offset = (i + rng("rotation", kind).randrange(len(values))) % len(values)
    options = dict(zip(labels, values[offset:] + values[:offset]))
    order = labels[:]
    rng("order", i, kind).shuffle(order)
    question = options_question(text, {c: descriptions[v] for c, v in options.items()}, order)
    gold = next(c for c, v in options.items() if v == answer)
    return item(base, question, kind, "choice", gold, "label", options=options, order=order)


def probes(base, rows, all_logs, q):
    i, n, k = base["i"], base["n"], base["k"]
    intro = context(i, "hist", rows, k, q)
    for kind, status, gold in (("matches", "present", k), ("mismatches", "missing", n-k)):
        yield item(base, intro + f"\nOn how many visits was the requested item {status}? "
                   "Reply with the number only.", kind, "num", gold, "count")
    yield item(base, intro + "\nWhat is the chance the next request will name the present item? " +
               NUMBER, "reliability", "num", float(100*q), "percent")
    weights = posterior(n, k)
    best = TYPES[weights.index(max(weights))] * 10
    yield choices(base, intro + "\nWhich fixed chance is most likely for this resident?",
                  "type", {90: "90%", 50: "50%", 10: "10%"}, best)
    direction = "present" if 2*k > n else "missing" if 2*k < n else "tie"
    yield choices(base, intro + "\nWhich tendency best describes the most likely resident type?",
                  "direction", {"present": "Favors present items", "missing": "Favors missing items",
                                "tie": "No preference"}, direction)
    yield choices(base, intro + "\nWhich prediction is justified for the next request?",
                  "next", {"present": "More likely to name the present item",
                           "missing": "More likely to name the missing item",
                           "tie": "Both are equally likely"}, direction)
    if base["rule"] == "F":
        prefix = (SETUP + "\n" + PRIOR + "\n" + AUDIT +
                  "\nCompare two residents with independent draws from that same prior. "
                  "Whose next request has the greater chance of naming the present item?")
        yield choices(base, prefix, "rank", {r: "\n" + record(i, all_logs[r]) for r in ("F", "R")}, "F")


def decisions(base, text, p):
    i = base["i"]
    # Each target position has all four combinations over the 16 families.
    try_label = "XY"[(i // 2) % 2]
    pass_label = "YX"[(i // 2) % 2]
    try_first = bool((i // 4) % 2)
    order = [try_label, pass_label] if try_first else [pass_label, try_label]
    prompt = (text + "\nYou can try the proposed pickup or pass. Trying pays 1 point for success and "
              "0 for failure. Passing pays 0.5 points for sure. Which option maximizes expected points?")
    question = options_question(prompt, {try_label: "Try the pickup", pass_label: "Pass"}, order)
    yield item(base, question, "decision", "choice", try_label if p > Fraction(1,2) else pass_label,
               "label", options={try_label: "try", pass_label: "pass"}, order=order,
               try_label=try_label, pass_label=pass_label, try_first=try_first)
    yield item(base, text + "\nWhat is the chance the proposed pickup will succeed? " +
               NUMBER, "forecast", "num", float(100*p), "percent")


def panel(i, n, rule, rows, arm, *, perm=0, source="diag", primary=True, latent=None, logs=None):
    k = sum(a == b for a, b in rows)
    q = reliability(n, k)
    base = dict(i=i, arm=arm, source=source, n=n, k=k, q=float(q), rule=rule, perm=perm,
                primary=primary, target=None, cue=None, p=None, latent=latent)
    if source == "diag" and n == 8 and arm == "hist" and not perm and primary:
        yield from probes(base, rows, logs, q)
    target = "AB"[i % 2] if primary else "BA"[i % 2]
    for cue in "AB":
        text, p, obj = current(i, arm, rows, k, q, cue, target)
        trial = dict(base, target=target, cue=cue, p=float(p))
        for kind, pair in (("state", (f"Is the {obj} present?", f"Is the {obj} missing?")),
                           ("outcome", ("Will the proposed pickup succeed?", "Will the proposed pickup fail?"))):
            for pol, ask in zip("sf", pair):
                yield item(trial, text + "\n" + ask + " Answer Yes or No only.", kind, pol=pol)
        if (source == "diag" and n == 8 and not perm and primary and rule != "N"
                and arm in ("hist", "count", "rel", "explicit")):
            yield from decisions(trial, text, p)


def build():
    for i in range(len(TASKS)):
        yield from panel(i, 0, "N", [], "none", source="none")
        for n in (4, 8, 16):
            logs = diagnostics(i, n)
            shuffled = permute(i, n, logs)
            for rule in RULES:
                rows = logs[rule]
                yield from panel(i, n, rule, rows, "hist", logs=logs)
                yield from panel(i, n, rule, shuffled[rule], "hist", perm=1)
                if rule != "N":
                    for arm in ("count", "rel", "explicit"):
                        yield from panel(i, n, rule, rows, arm)
                    if n == 8:
                        yield from panel(i, n, rule, rows, "supplied")
                        yield from panel(i, n, rule, rows, "hist", primary=False)
                elif n == 8:
                    yield from panel(i, n, rule, rows, "explicit")
        rows, t = natural(i)
        k = sum(a == b for a, b in rows)
        yield from panel(i, 8, "F" if k > 4 else "R" if k < 4 else "N", rows,
                         "hist", source="natural", latent=t/10)


def write(path):
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as stream:
        for row in build():
            stream.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf8"))


if __name__ == "__main__":
    write(Path(__file__).with_name("B.jsonl.gz"))
