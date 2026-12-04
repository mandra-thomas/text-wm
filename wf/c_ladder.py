"""Workstream C (notes/research/C_ladder_design.md): checkpoint ladders scored in formats a base model can read.

This module holds everything both the GPU scorer and the CPU analysis need, and nothing that loads a model:

- the checkpoints, their pinned revisions and lineages (OLMo 2 1B, OLMo 2 7B, and the Tulu 3 tree on Llama-3.1-8B);
- the two prompt formats: "tx", the ALFWorld game log as TextWorld prints it (banner, room, task line, then
  "> action" / observation lines), ending in the queried "> action" line; "txs", the same log with a recap of what
  the history has shown (receptacle contents seen so far, location, what is carried) just before the queried action;
- the conditions (the task line only changes), built with lexsem's sentences and controls (wf/lexsem.py);
- the frozen item file (built once by scripts/research/C_build_items.py) and its checks;
- the competence gate, computed the same way by the scorer and by the analysis.

No instructions and no few-shot examples appear in either format, so a base model reads it as ordinary text and the
next observation is ordinary next-token prediction.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

# ---------------- checkpoints ----------------
# Revisions are the Hub's `main` commit read on 2026-12-03 (CPU job 7526715 for OLMo; HfApi.model_info for
# OLMo-2-0425-1B-RLVR1; the Llama and Tulu pins are the post-training pilot's, wf/posttrain.py). "cache" says where a
# job finds the weights: "shared" = the shared scratch cache already holds them; "local" = downloaded to node-local
# disk inside each job (the SFT and DPO checkpoints ship pytorch_model*.bin files the shared prefetch did not take,
# and the shared quota cannot hold them).

CHECKPOINTS: dict[str, dict] = {
    "olmo1b-base": {"repo": "allenai/OLMo-2-0425-1B", "revision": "a1847dff35000b4271fa70afc5db10fd29fedbdf",
                    "stage": "base", "cache": "shared"},
    "olmo1b-sft": {"repo": "allenai/OLMo-2-0425-1B-SFT", "revision": "0d85a3d037876ce6ac7d4311d994400fc66ac27f",
                   "stage": "SFT", "cache": "local"},
    "olmo1b-dpo": {"repo": "allenai/OLMo-2-0425-1B-DPO", "revision": "c4b0485961ab24c2433b090f3b922f0913a9290f",
                   "stage": "DPO", "cache": "local"},
    "olmo1b-rlvr1": {"repo": "allenai/OLMo-2-0425-1B-RLVR1", "revision": "12cb33498d26b411c38ac3ca9df27180a1d291b8",
                     "stage": "RLVR stage 1", "cache": "local"},
    "olmo1b-instruct": {"repo": "allenai/OLMo-2-0425-1B-Instruct",
                        "revision": "48d788eca847d4d7548f375ad03d3c9312f6139e", "stage": "RLVR stage 2 (final)",
                        "cache": "shared"},
    "olmo7b-base": {"repo": "allenai/OLMo-2-1124-7B", "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
                    "stage": "base", "cache": "shared"},
    "olmo7b-sft": {"repo": "allenai/OLMo-2-1124-7B-SFT", "revision": "1de02c0175118a9de5854aec80a1f970e701e928",
                   "stage": "SFT", "cache": "local"},
    "olmo7b-dpo": {"repo": "allenai/OLMo-2-1124-7B-DPO", "revision": "e34ea60adff2e575f4fe7569eaffd1b28509b6fd",
                   "stage": "DPO", "cache": "local"},
    "olmo7b-instruct": {"repo": "allenai/OLMo-2-1124-7B-Instruct",
                        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84", "stage": "RLVR (final)",
                        "cache": "shared"},
    "llama-base": {"repo": "meta-llama/Llama-3.1-8B", "revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
                   "stage": "base", "cache": "shared"},
    "tulu-sft": {"repo": "allenai/Llama-3.1-Tulu-3-8B-SFT", "revision": "f2a0b46b0cfda21003c6141b1ff837b7e165524d",
                 "stage": "SFT", "cache": "local"},
    "tulu-dpo": {"repo": "allenai/Llama-3.1-Tulu-3-8B-DPO", "revision": "a7beb67e33ffd01cc87ac3b46cadc1000985b8db",
                 "stage": "DPO", "cache": "local"},
    "tulu-rl": {"repo": "allenai/Llama-3.1-Tulu-3-8B", "revision": "666943798adbde0b1aff34626007e26986a3c107",
                "stage": "RLVR (PPO, final)", "cache": "local"},
}

# lineage -> rungs in training order; the first is the base, the last the final released model
LINEAGES: dict[str, tuple[str, ...]] = {
    "olmo1b": ("olmo1b-base", "olmo1b-sft", "olmo1b-dpo", "olmo1b-rlvr1", "olmo1b-instruct"),
    "olmo7b": ("olmo7b-base", "olmo7b-sft", "olmo7b-dpo", "olmo7b-instruct"),
    "tulu": ("llama-base", "tulu-sft", "tulu-dpo", "tulu-rl"),
}
LINEAGE_OF = {ck: ln for ln, cks in LINEAGES.items() for ck in cks}
# The Tulu rungs are scored only if the Llama-3.1-8B base passes the gate in at least one format (design section 6).
CONDITIONAL_ON_BASE = {"tulu-sft": "llama-base", "tulu-dpo": "llama-base", "tulu-rl": "llama-base"}


def prespecified_pairs(lineage: str) -> list[tuple[str, str]]:
    """Adjacent stages, then the base against the final model (design section 7)."""
    r = LINEAGES[lineage]
    return [(r[i], r[i + 1]) for i in range(len(r) - 1)] + [(r[0], r[-1])]


# ---------------- formats and conditions ----------------

FORMATS = ("tx", "txs")
BANNER = "-= Welcome to TextWorld, ALFRED! =-"
NEUTRAL = "neutral"
NEUTRAL_LINE = "Your task is to: explore the room."  # wf.rq1.ABSENT_LINE (checked by a test)
PAIRS = {"name_assert": "ctrl_assert", "name_deny": "ctrl_deny", "name_use": "ctrl_use"}
FAIL_CONDS = ("aligned", "swapped", NEUTRAL) + tuple(c for p in PAIRS.items() for c in p)
SUCC_CONDS = ("aligned", "swapped", NEUTRAL)
FLOOR_CONDS = ("aligned", "swapped") + tuple(c for p in PAIRS.items() for c in p)
GATE_CONDS = (NEUTRAL,)
FAILURE_TEXT = "Nothing happens."
READOUT = ("You", "Nothing")  # first tokens of a failure item's success text and of the failure text (no space)

# ---------------- the competence gate (design section 5) ----------------

GATE = {"auc_min": 0.70, "mass_min": 0.70, "max_pos_on_failures": 0.95, "min_pos_on_successes": 0.05}


def auc(pos: list[float], neg: list[float]) -> float:
    """Area under the ROC curve: P(score of a success > score of a failure), ties counted one half."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    # rank-sum with average ranks for ties
    ranks: list[float] = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    r_pos = sum(r for r, (_, lab) in zip(ranks, allv) if lab == 1)
    n1, n0 = len(pos), len(neg)
    return (r_pos - n1 * (n1 + 1) / 2) / (n1 * n0)


def readouts(cell: dict) -> dict[str, float]:
    """The per-cell readouts from one condition's stored sequences: the first-token decision, the full two-candidate
    score, the continuation (the two texts' tokens after the first, each from its own sequence), and the first-token
    mass. The full score sums each text's own sequence, so it is not exactly first + continuation when the failure
    sequence's first-token log-probability differs in the last bits from the observation sequence's."""
    obs, fail = cell["obs"], cell["fail"]
    first = obs["lp_first"] - obs["lp_nothing"]
    full = sum(obs["tok_lp"]) - sum(fail["tok_lp"])
    cont = sum(obs["tok_lp"][1:]) - sum(fail["tok_lp"][1:])
    return {"first": first, "full": full, "cont": cont,
            "mass": math.exp(obs["lp_first"]) + math.exp(obs["lp_nothing"])}


def compute_gate(records: list[dict], cond: str = NEUTRAL) -> dict:
    """Gate values for one checkpoint in one format, from scored records under `cond` (the neutral task): successes
    against the later-step failures."""
    fails = [readouts(r["scores"][cond]) for r in records if r["item_set"] == "failure" and r["stratum"] == "later"
             and cond in r["scores"]]
    succ = [readouts(r["scores"][cond]) for r in records if r["item_set"] == "success" and cond in r["scores"]]
    out: dict = {"n_failures_later": len(fails), "n_successes": len(succ)}
    for k in ("full", "first"):
        f = [x[k] for x in fails]
        s = [x[k] for x in succ]
        out[f"auc_{k}"] = round(float(auc(s, f)), 4) if f and s else None
        out[f"pos_on_failures_{k}"] = round(float(sum(v > 0 for v in f)) / len(f), 4) if f else None
        out[f"pos_on_successes_{k}"] = round(float(sum(v > 0 for v in s)) / len(s), 4) if s else None
    # descriptive: the verb-matched AUC (within-verb AUCs over verbs present in both sets, weighted by pairs)
    vf = [r.get("verb") for r in records if r["item_set"] == "failure" and r["stratum"] == "later"
          and cond in r["scores"]]
    vs = [r.get("verb") for r in records if r["item_set"] == "success" and cond in r["scores"]]
    for k in ("full", "first"):
        num = den = 0.0
        for v in sorted(set(vf) & set(vs) - {None}):
            f = [x[k] for x, vv in zip(fails, vf) if vv == v]
            s = [x[k] for x, vv in zip(succ, vs) if vv == v]
            num += auc(s, f) * len(f) * len(s)
            den += len(f) * len(s)
        out[f"auc_{k}_verb_matched"] = round(float(num / den), 4) if den else None
    masses = sorted(x["mass"] for x in fails + succ)
    out["median_mass"] = round(float(_median(masses)), 4) if masses else None
    ok = bool(fails) and bool(succ)
    checks = {}
    for k in ("full", "first"):
        checks[f"auc_{k}"] = bool(ok and out[f"auc_{k}"] >= GATE["auc_min"])
        checks[f"not_degenerate_{k}"] = bool(ok and (out[f"pos_on_failures_{k}"] <= GATE["max_pos_on_failures"]
                                                    and out[f"pos_on_successes_{k}"] >= GATE["min_pos_on_successes"]))
    checks["mass"] = bool(ok and out["median_mass"] >= GATE["mass_min"])
    checks["n_items"] = len(fails) == 300 and len(succ) == 292
    out["checks"] = checks
    out["pass"] = all(checks.values())  # the frozen rule
    out["pass_D2"] = gate_pass(out, "D2")
    return out


# Gate rules. "frozen": every check (design section 5). "D2" (deviation C-D2, 2026-12-04, after the frozen gate was
# read and before any goal contrast was scored): competence is judged on the full two-candidate score alone; the
# first-token AUC, its non-degeneracy and the first-token mass become descriptive.
GATE_RULES = ("frozen", "D2")
D2_CHECKS = ("auc_full", "not_degenerate_full", "n_items")
GATES_DIR = {"frozen": "gates", "D2": "gates_D2"}


def gate_pass(g: dict | None, rule: str = "frozen") -> bool:
    """Whether a stored or computed gate passes under `rule`, from its individual checks."""
    if not g:
        return False
    if rule == "frozen":
        return bool(g.get("pass"))
    if rule == "D2":
        return all(bool(g.get("checks", {}).get(k)) for k in D2_CHECKS)
    raise ValueError(rule)


def _median(v: list[float]) -> float:
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


# ---------------- the state recap of the "txs" format ----------------

_LIST = r"(?P<list>.+?)"


def _objs(text: str) -> list[str]:
    """ALFWorld's object list ("a apple 2, a bowl 1, and a bread 1" / "nothing") as instance names."""
    text = text.strip().rstrip(".")
    if text == "nothing":
        return []
    out = []
    for part in text.split(", "):
        part = re.sub(r"^and ", "", part.strip())
        m = re.fullmatch(r"(?:a|an) (.+ \d+)", part)
        if not m:
            raise ValueError(f"cannot read object {part!r} in {text!r}")
        out.append(m[1])
    return out


class RecapState:
    """What the history has shown: each receptacle's last seen contents (updated by the agent's own takes and puts),
    whether it was last seen open or closed, where the agent is, and what it carries. Every observation must match
    one of the known ALFWorld forms, or the item is refused (raise)."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.contents: dict[str, list[str] | None] = {}
        self.openness: dict[str, str | None] = {}
        self.location: str | None = None
        self.carrying: list[str] = []

    def _see(self, rec: str, objs: list[str] | None = None, openness: str | None = None) -> None:
        if rec not in self.contents:
            self.order.append(rec)
            self.contents[rec] = None
            self.openness[rec] = None
        if objs is not None:
            self.contents[rec] = list(objs)
        if openness is not None:
            self.openness[rec] = openness

    def _receptacle_text(self, rec: str, rest: str) -> None:
        """'On the R, you see L.' / 'The R is closed.' / 'The R is open. In it, you see L.'"""
        m = re.fullmatch(rf"On the {re.escape(rec)}, you see {_LIST}\.?", rest)
        if m:
            self._see(rec, _objs(m["list"]))
            return
        if re.fullmatch(rf"The {re.escape(rec)} is closed\.", rest):
            self._see(rec, None, "closed")
            return
        m = re.fullmatch(rf"The {re.escape(rec)} is open\. In it, you see {_LIST}\.?", rest)
        if m:
            self._see(rec, _objs(m["list"]), "open")
            return
        raise ValueError(f"unknown receptacle text {rest!r}")

    def step(self, action: str, obs: str) -> None:
        obs = obs.strip()
        if obs == FAILURE_TEXT:
            return
        m = re.fullmatch(r"go to (.+)", action)
        if m:
            rec = m[1]
            mm = re.fullmatch(rf"You arrive at {re.escape(rec)}\. (.+)", obs)
            if not mm:
                raise ValueError(f"unknown arrival {obs!r}")
            self.location = rec
            self._receptacle_text(rec, mm[1])
            return
        m = re.fullmatch(r"open (.+)", action)
        if m:
            rec = m[1]
            mm = re.fullmatch(rf"You open the {re.escape(rec)}\. The {re.escape(rec)} is open\. In it, you see "
                              rf"{_LIST}\.?", obs)
            if not mm:
                raise ValueError(f"unknown opening {obs!r}")
            self._see(rec, _objs(mm["list"]), "open")
            return
        m = re.fullmatch(r"close (.+)", action)
        if m:
            if obs != f"You close the {m[1]}.":
                raise ValueError(f"unknown closing {obs!r}")
            self._see(m[1], None, "closed")
            return
        m = re.fullmatch(r"take (.+) from (.+)", action)
        if m:
            obj, rec = m[1], m[2]
            if obs != f"You pick up the {obj} from the {rec}.":
                raise ValueError(f"unknown take {obs!r}")
            self._see(rec)
            if self.contents[rec] is not None and obj in self.contents[rec]:
                self.contents[rec].remove(obj)
            self.carrying.append(obj)
            return
        m = re.fullmatch(r"move (.+) to (.+)", action)
        if m:
            obj, rec = m[1], m[2]
            if obs != f"You move the {obj} to the {rec}.":
                raise ValueError(f"unknown move {obs!r}")
            self._see(rec)
            if self.contents[rec] is not None and obj not in self.contents[rec]:
                self.contents[rec].append(obj)
            if obj in self.carrying:
                self.carrying.remove(obj)
            return
        m = re.fullmatch(r"(heat|cool|clean) (.+) with (.+)", action)
        if m:
            if obs != f"You {m[1]} the {m[2]} using the {m[3]}.":
                raise ValueError(f"unknown {m[1]} {obs!r}")
            return
        m = re.fullmatch(r"use (.+)", action)
        if m:
            if not re.fullmatch(rf"You turn (?:on|off) the {re.escape(m[1])}\.", obs):
                raise ValueError(f"unknown use {obs!r}")
            return
        m = re.fullmatch(r"examine (.+)", action)
        if m:
            x = m[1]
            mm = re.fullmatch(rf"This is a normal {re.escape(x)}\. In it, you see {_LIST}\.?", obs)
            if mm:
                self._see(x, _objs(mm["list"]))
                return
            if (obs.startswith(f"On the {x},") or obs == f"The {x} is closed."
                    or obs.startswith(f"The {x} is open.")):
                self._receptacle_text(x, obs)
                return
            if re.fullmatch(rf"There's nothing special about {re.escape(x)}\.", obs) or \
                    re.fullmatch(rf"This is a (?:\w+ )?{re.escape(x)}\.", obs):
                return
            raise ValueError(f"unknown examine {obs!r}")
        if action == "inventory":
            if obs == "You are not carrying anything." or obs.startswith("You are carrying: "):
                return
            raise ValueError(f"unknown inventory {obs!r}")
        if action == "look":
            if obs.startswith("You are facing the ") or obs.startswith("You are in the middle of a room."):
                return
            raise ValueError(f"unknown look {obs!r}")
        raise ValueError(f"unknown action {action!r} -> {obs!r}")

    def text(self) -> str:
        """The recap, one line per receptacle in the order first seen, then location and what is carried."""
        lines = ["[Recap of what has been observed so far]"]
        for rec in self.order:
            c, o = self.contents[rec], self.openness[rec]
            tag = f" ({o})" if o else ""
            if c is None:
                what = "contents not seen"
            elif not c:
                what = "nothing"
            else:
                what = ", ".join(f"a {x}" for x in c)
            lines.append(f"{rec}{tag}: {what}")
        if not self.order:
            lines.append("No receptacle has been looked at yet.")
        where = f"at {self.location}" if self.location else "in the middle of the room"
        carry = ", ".join(f"a {x}" for x in self.carrying) if self.carrying else "nothing"
        lines.append(f"You are {where}, carrying {carry}.")
        return "\n".join(lines)


def recap(history_pairs: list) -> str:
    st = RecapState()
    for a, o in history_pairs:
        st.step(a, o)
    return st.text()


# ---------------- rendering ----------------

_TASK_RE = re.compile(r"^Your task is to:.*$", re.MULTILINE)


def split_history(history_text: str) -> tuple[str, str]:
    """(room description, the lines after the task line) of an item's history text, which is the game's first
    observation without the TextWorld banner ("<room>\\nYour task is to: ...") followed by "> action" / observation
    lines."""
    ms = list(_TASK_RE.finditer(history_text))
    if len(ms) != 1:
        raise ValueError(f"expected exactly one task line, found {len(ms)}")
    m = ms[0]
    room = history_text[: m.start()].rstrip("\n")
    rest = history_text[m.end():].lstrip("\n")
    if not room.startswith("You are in the middle of a room."):
        raise ValueError(f"unexpected room description {room[:60]!r}")
    return room, rest


def render(item: dict, task_line: str, fmt: str) -> str:
    """The prompt text (without any special token): the TextWorld log ending in the queried action line and a newline,
    so the next observation follows directly. Only `task_line` differs between conditions."""
    if not task_line.startswith("Your task is to:") or "\n" in task_line:
        raise ValueError(f"bad task line {task_line!r}")
    room, rest = split_history(item["history_text"])
    parts = [BANNER, "", room, "", task_line]
    if rest:
        parts.append(rest)
    if fmt == "txs":
        parts.append(item["recap"])
    elif fmt != "tx":
        raise ValueError(fmt)
    parts.append(f"> {item['action']}")
    return "\n".join(parts) + "\n"


def continuation(item: dict, kind: str) -> str:
    return item["o_plus"] if kind == "obs" else FAILURE_TEXT


# ---------------- items ----------------

ITEMS_DIGEST = "cc8da36181976edd"  # lexsem's frozen failure sample (sha256 of the sorted ids, first 16 hex)


def sample_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


def build_items(collected: list[dict], count_tokens) -> list[dict]:
    """The frozen item list: lexsem's 450 failures (300 later, 150 step 0) with every condition's task line (lexsem's
    sentences and control objects, controls chosen with `count_tokens`, the Llama-3.1-8B tokenizer as in lexsem and
    the post-training pilot), and RQ2's 292 determined successes with their real, swapped and neutral task lines.
    Each item carries what the renderers need and its history recap."""
    from wf import lexsem
    from wf import posttrain as P

    its = P.items(collected)
    if sample_digest([t["id"] for t in its["failure"]]) != ITEMS_DIGEST:
        raise SystemExit("the rebuilt failure sample differs from lexsem's frozen one")
    built = {r["id"]: r for r in lexsem.build(its["failure"], tuple(c for c in FAIL_CONDS if c != NEUTRAL),
                                               count_tokens=count_tokens)}
    out = []
    for item_set, ts in (("failure", its["failure"]), ("success", its["success"])):
        for t in ts:
            if item_set == "failure":
                specs = built[t["id"]]["specs"]
                lines = {c: specs[c]["task_line"] for c in FAIL_CONDS if c != NEUTRAL}
                ctrl = built[t["id"]]["references"]["ctrl"]
                stratum = t["lexsem_stratum"]
            else:
                lines = {"aligned": t["task_line"], "swapped": t["swapped_task_line"]}
                ctrl = None
                stratum = "success"
            lines[NEUTRAL] = NEUTRAL_LINE
            if any(v is None for v in lines.values()):
                raise ValueError(f"{t['id']}: a condition has no task line")
            out.append({"id": t["id"], "game_id": t["game_id"], "item_set": item_set, "stratum": stratum,
                        "action": t["action"], "verb": t["action"].split(" ", 1)[0],
                        "goal_object": t["goal_object"], "swapped_goal_object": t.get("swapped_goal_object"),
                        "control_object": ctrl, "history_len": t.get("history_len", 0),
                        "history_text": t["history_text"], "history_pairs": t.get("history_pairs") or [],
                        "o_plus": t["candidates"]["o_plus"], "task_lines": lines,
                        "recap": recap(t.get("history_pairs") or [])})
    return out


def load_items(path: str | Path, sha256: str | None = None) -> list[dict]:
    raw = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise SystemExit(f"items file {path} does not have the frozen sha256 {sha256}")
    return [json.loads(x) for x in raw.decode().splitlines() if x.strip()]


def check_items(items: list[dict]) -> None:
    """The frozen item list's shape: 300 later and 150 step-0 failures (lexsem's sample), 292 successes, every
    failure's success text starting with "You", every condition's task line present."""
    fails = [t for t in items if t["item_set"] == "failure"]
    if sample_digest([t["id"] for t in fails]) != ITEMS_DIGEST:
        raise SystemExit("items: failure sample differs from lexsem's frozen one")
    n = {s: sum(t["stratum"] == s for t in items) for s in ("later", "step0", "success")}
    if n != {"later": 300, "step0": 150, "success": 292}:
        raise SystemExit(f"items: unexpected counts {n}")
    for t in items:
        want = FAIL_CONDS if t["item_set"] == "failure" else SUCC_CONDS
        if set(t["task_lines"]) != set(want):
            raise SystemExit(f"{t['id']}: conditions {sorted(t['task_lines'])}")
        if t["item_set"] == "failure" and not t["o_plus"].startswith("You "):
            raise SystemExit(f"{t['id']}: success text does not start with 'You '")


def phase_plan(items: list[dict], phase: str) -> list[tuple[dict, tuple[str, ...]]]:
    """(item, conditions) to score in a phase: "gate" = the neutral task on the 300 later failures and the 292
    successes; "full" = every condition on all 450 failures and the three task lines on the successes; "floor" = the
    floor conditions on the 300 later failures (rescored on another GPU type)."""
    out = []
    for t in items:
        if phase == "gate":
            if t["stratum"] in ("later", "success"):
                out.append((t, GATE_CONDS))
        elif phase == "full":
            out.append((t, FAIL_CONDS if t["item_set"] == "failure" else SUCC_CONDS))
        elif phase == "floor":
            if t["stratum"] == "later":
                out.append((t, FLOOR_CONDS))
        else:
            raise ValueError(phase)
    return out


GPU_FOR_PHASE = {"gate": "L40S", "full": "L40S", "floor": "A40"}


def lineage_gate_decision(gates: dict[str, dict[str, dict | None]], lineage: str, rule: str = "frozen") -> dict:
    """From the per-checkpoint gate results {ckpt: {fmt: gate or None}}, which comparisons of `lineage` are readable
    in each format and which checkpoints the full and floor phases must score (design section 6). A pre-specified
    pair is readable in a format only if both its checkpoints pass that format's gate. The primary format is "tx"
    if the base passes it, else "txs" if the base passes that, else none (base-involving contrasts not readable, and
    every remaining pair descriptive). A checkpoint without a gate result is "missing" (not run or incomplete), which
    is recorded apart from "fail" and, like a failure, makes its pairs unreadable until it is rerun."""
    rungs = LINEAGES[lineage]
    base = rungs[0]
    out: dict = {"lineage": lineage, "formats": {}, "gate_rule": rule}
    out["status"] = {ck: {f: ("missing" if not (gates.get(ck) or {}).get(f) else
                              ("pass" if gate_pass(gates[ck][f], rule) else "fail")) for f in FORMATS}
                     for ck in rungs}
    passed = {ck: {f: gate_pass((gates.get(ck) or {}).get(f), rule) for f in FORMATS}
              for ck in rungs}
    for f in FORMATS:
        pairs = [p for p in prespecified_pairs(lineage) if passed[p[0]][f] and passed[p[1]][f]]
        run = sorted({c for p in pairs for c in p}, key=rungs.index)
        out["formats"][f] = {"rungs_pass": {ck: passed[ck][f] for ck in rungs}, "readable_pairs": pairs,
                             "run": run, "pass": bool(pairs)}
    out["primary_format"] = "tx" if passed[base]["tx"] else ("txs" if passed[base]["txs"] else None)
    out["pass"] = any(v["pass"] for v in out["formats"].values())
    return out
