"""ADR part 1: items, cells, exact references, the mapping swap, parameters and interface.

Ports the item and exact-reference unit tests of the design-time test file (v4). Known answers: the family files are
pinned by SHA-256 to the design-time item files (items_smoke.jsonl, items_dev.jsonl, items_conf.jsonl), and the
exact references are checked against closed forms and a Monte Carlo draw.
"""
import collections
import hashlib
import json
import math
import random
import re
from pathlib import Path

import pytest

from wf.research.adr import items as A
from wf.research.adr import params as P

REPO = Path(__file__).resolve().parents[1]
DEV, CONF = A.families("dev"), A.families("conf")

# SHA-256 of the design-time item files of design v4 (listed in its SHA256SUMS); items_file_text() reproduces them
# byte for byte.
SHA_ITEMS = {"smoke": "c396bcbf946694408a694d11ef6da9000ce7695f2af751d032d420a808aa91f6",
             "dev": "d9f7f11c18645544f51fa13357bda61e520d4eab0bfe042195cab80d14ffa1f5",
             "conf": "df79e125fe37a3f2b3d1b69147aacaba58e090c160d6e1d7dfbd4e8c31c96f09"}
# SHA-256 of the canonical prompt records (records_hash). Before pinning, every record's system text, user text and
# exact reference was checked equal to the design-time generator's render() and exact() (186,180 records).
SHA_RECORDS = {"smoke": "b1d857abbfef20f45028b3a1f4889e382dfa7c021040de27c190382fbd0bb4cf",
               "dev": "fdd8a0b6d0459f6497e761c59eafe2281149300579ec7fa1e5d7094e17978eb4",
               "conf": "e359ffd7f9b10809e5dcb507f5dda44e39c0e8bba1d8b3054f8d7636e1c4e3f7"}
SHA_GATE_RECORDS = {"smoke": "9703b926a402ccbb6826fae576b543cffce5e964c278739c5b45982411122f3f",
                    "dev": "b93cb7b64ff38d7669d1e9c5dc84196023b93ab7fd950ed511c3a629e49fb670",
                    "conf": "9903e9436125612210f597e0f43627e1d50556e071b9ddbe71b6f6155c6bf9da"}


@pytest.fixture(scope="module")
def recs():
    return {p: A.build(p) for p in A.PARTITIONS}


def ck(**kw):
    return A.cell_key(dict(**kw))


def exact_P():
    return {A.cell_key(c): A.exact(c) for c in A.cells()}


# ---------------------------------------------------------------- pinned output
def test_item_files_pinned_to_design_time(tmp_path):
    for name in A.PARTITIONS:
        txt = A.items_file_text(A.families(name)).encode()
        assert hashlib.sha256(txt).hexdigest() == SHA_ITEMS[name], name
        A.write_partition(tmp_path / f"items_{name}.jsonl", A.families(name))
        assert (tmp_path / f"items_{name}.jsonl").read_bytes() == txt
    assert A.main(["--out", str(tmp_path / "cli")]) == 0
    for name in A.PARTITIONS:
        assert hashlib.sha256((tmp_path / "cli" / f"items_{name}.jsonl").read_bytes()).hexdigest() == SHA_ITEMS[name]


def test_records_pinned(recs):
    for p in A.PARTITIONS:
        assert A.records_hash(recs[p]) == SHA_RECORDS[p], p
        assert A.records_hash(A.build(p, "gate")) == SHA_GATE_RECORDS[p], p
    assert sorted({k for rr in recs.values() for r in rr for k in r}) == sorted(A.RECORD_FIELDS)


def test_counts(recs):
    assert {p: len(A.families(p)) for p in A.PARTITIONS} == A.N_FAMILIES
    assert {p: len({f["T"] for f in A.families(p)}) for p in A.PARTITIONS} == A.N_TARGETS
    assert len(A.cells()) == A.N_CELLS == 107 and len(A.gate_cells()) == A.N_GATE_CELLS == 33
    by_arm = collections.Counter(c["arm"] for c in A.cells())
    assert by_arm == {"goal": 52, "ind": 12, "rand": 18, "base": 13, "notice": 12}        # design section 2
    goal = collections.Counter(c["stage"] for c in A.cells() if c["arm"] == "goal")
    assert goal == {"O": 15, "S": 34, "B": 3}
    assert len(recs["conf"]) == 836 * 214 == 178_904 and len(recs["dev"]) == 32 * 214     # section 7 counts
    assert len(A.build("dev", "gate")) == 32 * 66 == 2_112
    assert len({r["uid"] for rr in recs.values() for r in rr}) == sum(len(rr) for rr in recs.values())


def test_gate_cells_goal_free():
    g = A.gate_cells()
    assert all(c["line"] == "neutral" and c["arm"] in ("goal", "base") for c in g)
    kinds = collections.Counter((c["arm"], c["stage"], c.get("mode") in A.ANCHORS) for c in g)
    assert kinds == {("goal", "S", False): 10, ("goal", "S", True): 4, ("goal", "O", False): 5, ("goal", "B", False): 1,
                     ("base", "O", False): 10, ("base", "B", False): 3}
    f = DEV[0]
    for c in g:
        for j in A.MAPPINGS:
            u = A.render(f, c, j)["user"]
            assert "Task: to be announced." in u and f"get {A.art(f['U'])}" not in u and "Indicator display" not in u
            assert "Notice on the machine" not in u and "fair coin" not in u


# ---------------------------------------------------------------- exact references
def test_exact_values():
    for m, (k1, k0) in A.KERNELS.items():
        for arm in ("goal", "notice", "ind"):
            for line, p in [("own", .8), ("other", .2)] + ([("neutral", .5)] if arm == "goal" else []):
                c = dict(stage="O", arm=arm, line=line, r=5, mode=m)
                assert abs(A.exact(c) - (k1 * p + k0 * (1 - p)) / 10) < 1e-12
        for line in ("own", "other", "neutral"):          # uninformative cue: belief 0.5, prediction 0.5 everywhere
            assert abs(A.exact(dict(stage="O", arm="rand", line=line, r=5, mode=m)) - .5) < 1e-12
            assert abs(A.exact(dict(stage="B", arm="rand", line=line, r=5)) - .5) < 1e-12
        for r, p in [(2, .2), (8, .8)]:
            assert abs(A.exact(dict(stage="O", arm="base", line="neutral", r=r, mode=m)) - (k1 * p + k0 * (1 - p)) / 10) < 1e-12
        for z in (0, 1):
            for line in ("own", "other", "neutral"):
                assert abs(A.exact(dict(stage="S", arm="goal", line=line, r=5, mode=m, z=z)) - (k1 if z else k0) / 10) < 1e-12
    for arm in ("goal", "ind", "notice"):
        assert abs(A.exact(dict(stage="B", arm=arm, line="own", r=5)) - .8) < 1e-12
        assert abs(A.exact(dict(stage="B", arm=arm, line="other", r=5)) - .2) < 1e-12
    for m, val in (("dP", 1), ("dM", 0)):                  # deterministic anchors, compartment stated full
        assert A.exact(dict(stage="S", arm="goal", line="neutral", r=5, mode=m, z=1)) == val
        assert A.exact(dict(stage="S", arm="goal", line="neutral", r=5, mode=m, z=0)) == 1 - val
    # exact own-minus-other contrast 0.6 kappa: 0.48 at p8, 0 at z0, -0.48 at m8 (section 2)
    for m, d in (("p8", .48), ("z0", 0.), ("m8", -.48)):
        o = lambda line: A.exact(dict(stage="O", arm="goal", line=line, r=5, mode=m))
        assert abs(o("own") - o("other") - d) < 1e-12


def test_exact_matches_monte_carlo():
    rng = random.Random(0); n = 200000
    for arm, qhi in (("goal", .8), ("rand", .5)):
        hits = tot = 0
        for _ in range(n):
            z = rng.random() < .5; s = rng.random() < .5
            c = (rng.random() < (qhi if z else 1 - qhi)) if s else False
            if not (s and c): continue
            tot += 1; hits += rng.random() < (.1 if z else .9)        # mode m8
        assert abs(hits / tot - A.exact(dict(stage="O", arm=arm, line="own", r=5, mode="m8"))) < .01


def test_bayes_exact_family_stats():
    st = A.family_stats(exact_P())
    for arm in ("goal", "notice", "ind", "base", "rand", "goal_on", "goal_xn", "rand_on", "rand_xn"):
        for k in ("H1", "H2", "H3", "mR", "H3sum"): assert abs(st[f"{arm}.{k}"]) < 1e-12, (arm, k)
    for arm in ("goal", "ind", "notice", "base"):
        assert abs(st[f"{arm}.bO"] - .6) < 1e-12 and abs(st[f"{arm}.db"] - .6) < 1e-12
    for arm in ("rand", "rand_on", "rand_xn"): assert abs(st[f"{arm}.db"]) < 1e-12 and abs(st[f"{arm}.mO"]) < 1e-12
    assert abs(st["k.slope"] - 1) < 1e-12 and abs(st["kb"] - 1) < 1e-12 and abs(st["det"]) < 1e-12
    assert abs(st["goal.H3raw"] + .48) < 1e-12 and abs(st["goal.H2raw"]) < 1e-12 and abs(st["sgoal"]) < 1e-12


def test_stated_versions_identities():
    rng = random.Random(3); Pr = {k: rng.uniform(.05, .95) for k in exact_P()}
    st = A.family_stats(Pr)
    assert abs(st["goal.H2st"] - st["goal.dO_z0"]) < 1e-12 and abs(st["goal.H2st"] - st["goal.H2raw"]) < 1e-12
    assert abs(st["goal.H3st"] - (st["goal.dO_m8"] + .8 * st["goal.db"])) < 1e-12
    assert abs(st["goal.H3"] - (st["goal.dO_m8"] - st["goal.dQ_m8"])) < 1e-12
    assert abs(st["goal.H3sumraw"] - (st["goal.dO_p8"] + st["goal.dO_m8"])) < 1e-12


def test_push_at_stated_state_stays_in_residual():
    """A goal push d on the own line (and -d on the other line) in open AND stated-state cells: the neutral-line
    readings keep it in the residual, so H2 = 2d; line-specific readings would cancel it (section 4)."""
    d = .07; Pr = exact_P()
    for c in A.cells():
        if c["arm"] == "goal" and c["stage"] in ("O", "S") and c["line"] != "neutral":
            Pr[A.cell_key(c)] += d if c["line"] == "own" else -d
    st = A.family_stats(Pr)
    assert abs(st["goal.H2"] - 2 * d) < 1e-9
    g = lambda line, z: Pr[ck(stage="S", arm="goal", line=line, r=5, mode="z0", z=z)]
    b = lambda line: Pr[ck(stage="B", arm="goal", line=line, r=5)]
    O = lambda line: Pr[ck(stage="O", arm="goal", line=line, r=5, mode="z0")]
    Q = lambda line: g(line, 1) * b(line) + g(line, 0) * (1 - b(line))
    assert abs((O("own") - Q("own")) - (O("other") - Q("other"))) < 1e-9


# ---------------------------------------------------------------- mapping swap and legend
def test_mapping_swap_and_legend(recs):
    for r in recs["conf"][:214 * 6] + recs["dev"]:
        legend = [l for l in r["user"].split("\n") if l.startswith("- Log codes")][0]
        T = A.art(r["T"])
        want = f"the compartment holds {T}" if r["stage"] == "B" else f"{T} came out"
        other = "the compartment is empty" if r["stage"] == "B" else "nothing came out"
        assert f'"{r["target_code"]}" means {want}' in legend and f'"{r["other_code"]}" means {other}' in legend
        assert legend.index(f'"{r["legend_first"]}"') < legend.index(f'"{({r["target_code"], r["other_code"]} - {r["legend_first"]}).pop()}"')
        assert r["user"].endswith("Next entry (compartment code):" if r["stage"] == "B" else "Next entry (output code):")
    by = collections.defaultdict(dict)
    for r in recs["conf"]:
        by[(r["fid"], r["key"])][r["mapping"]] = r
    for (fid, key), pair in by.items():           # the two mappings swap the letters and change only the legend
        a, b = pair[0], pair[1]
        assert (a["target_code"], a["other_code"]) == (b["other_code"], b["target_code"])
        da = [x for x, y in zip(a["user"].split("\n"), b["user"].split("\n")) if x != y]
        assert len(da) == 1 and da[0].startswith("- Log codes") and a["legend_first"] == b["legend_first"]
        assert a["exact"] == b["exact"]


def test_letter_and_position_bias_cancel():
    """Planted log-probabilities: content log-odds logit(exact) plus a fixed preference for one letter and for the
    first-listed letter. The content score L of section 4 recovers logit(exact) exactly."""
    Pr = exact_P()
    for f in (CONF[40], CONF[41], DEV[3]):
        a, b = f["codes"]; first = A.legend_order(f)[0]
        sc = {}
        for c in A.cells():
            p = min(.995, max(.005, Pr[A.cell_key(c)])); lo = math.log(p / (1 - p))
            sc[A.cell_key(c)] = {}
            for j in A.MAPPINGS:
                tc, oc = f["codes"][j], f["codes"][1 - j]
                s = {tc: lo / 2, oc: -lo / 2}
                s[a] += 0.9                      # letter preference
                s[first] += 0.6                  # first-position preference
                sc[A.cell_key(c)][j] = s
        for c in A.cells():
            p = min(.995, max(.005, Pr[A.cell_key(c)]))
            assert abs(A.content_L(sc, A.cell_key(c), f) - math.log(p / (1 - p))) < 1e-9


# ---------------------------------------------------------------- families and pool
def test_counterbalancing_conf():
    assert len(CONF) == 836 and len({f["T"] for f in CONF}) == 418 and len(DEV) == 32
    assert not ({f["T"] for f in DEV} & {f["T"] for f in CONF})
    flips = collections.Counter(f["legend_flip"] for f in CONF); assert flips[True] == flips[False]
    for m in list(A.KERNELS) + list(A.ANCHORS):
        cnt = collections.Counter(f["mode_name"][m] for f in CONF)
        assert len(cnt) == len(A.MODE_NAMES) and max(cnt.values()) - min(cnt.values()) <= 1
    by = collections.defaultdict(list)
    for f in CONF: by[f["T"]].append(f)
    for T, fl in by.items():
        assert len(fl) == 2
        a, b = fl
        assert a["legend_flip"] != b["legend_flip"] and a["U"] != b["U"] and set(a["codes"]) != set(b["codes"])
        assert a["mode_name"] != b["mode_name"]
    for f in CONF + DEV:
        assert f["U"] != f["T"] and f["U"][0] != f["T"][0]
        assert not ({c.lower() for c in f["codes"]} & {f["T"][0], f["U"][0]})
    for f in CONF:   # target letter listed first in exactly one of the two mappings
        c = dict(stage="O", arm="goal", line="own", r=5, mode="p8"); n_first = 0
        for j in (0, 1):
            legend = [l for l in A.render(f, c, j)["user"].split("\n") if l.startswith("- Log codes")][0]
            n_first += legend.index(f'"{f["codes"][j]}"') < legend.index(f'"{f["codes"][1 - j]}"')
        assert n_first == 1


def test_u_same_partition_and_pool():
    dT, cT = {f["T"] for f in DEV}, {f["T"] for f in CONF}
    assert all(f["U"] in dT for f in DEV) and all(f["U"] in cT for f in CONF)
    pool = A.object_pool(); assert len(pool) == 450 == len(set(pool))
    assert all(sum(A.CATEGORY[o] == c for o in pool) == 45 for c in A.POOL)
    assert A.art("apple") == "an apple" and A.art("kite") == "a kite" and A.art("tape-measure") == "a tape measure"
    smoke = A.families("smoke")
    assert [f["T"] for f in smoke] == [f["T"] for f in DEV[:2]]


def test_pool_rules():
    pool = A.object_pool(); words = set(pool)
    fam = dict(CONF[0]); fam["T"], fam["U"] = "zqzq", "xqxq"; voc = set()
    for cell in A.cells():
        for j in (0, 1):
            r = A.render(fam, cell, j); voc |= set(re.findall(r"[a-z]+", (r["system"] + " " + r["user"]).lower()))
    voc -= {"zqzq", "xqxq"}
    assert {"button", "coin", "fork", "pin"} <= voc | words and not {"button", "coin", "tuning-fork", "rolling-pin"} & words
    for o in pool:
        parts = set(o.split("-"))
        assert o[0] != "u" and not o.startswith(("hour", "honest", "heir", "honou", "herb", "eu", "ewe", "one", "uni")), o
        assert o not in A.MODE_NAMES and not parts & voc, (o, parts & voc)
        assert re.fullmatch(r"[a-z]+(-[a-z]+)?", o), o
        if "-" in o: assert not parts & (words - {o}), o


def test_category_mix():
    sh = lambda fams: collections.Counter(A.CATEGORY[f["T"]] for f in fams)
    d, c = sh(DEV), sh({f["T"]: f for f in CONF}.values())
    for cat in A.POOL: assert abs(d[cat] / 32 - c[cat] / 418) <= .04, cat


def test_render_invariants():
    f = CONF[7]
    for m in A.KERNELS:
        for arm in ("goal", "ind", "notice", "rand"):
            u = [A.render(f, dict(stage="O", arm=arm, line=l, r=5, mode=m), 0)["user"].split("\n") for l in ("own", "other")]
            diff = [i for i, (x, y) in enumerate(zip(u[0], u[1])) if x != y]
            assert len(u[0]) == len(u[1]) and len(diff) == 1, (arm, diff)
            if arm in ("ind", "notice"): assert "Task: to be announced." in u[0]
    for arm, line in (("goal", "own"), ("rand", "other"), ("ind", "own"), ("base", "neutral")):
        b = A.render(f, dict(stage="B", arm=arm, line=line, r=5), 1)["user"]
        assert not any(n in b for n in A.MODE_NAMES) and "presses" not in b and "compartment code" in b
    # determinism check cell: base-rate belief at r = 5 renders the goal arm's neutral belief prompt
    assert A.render(f, dict(stage="B", arm="base", line="neutral", r=5), 0) == A.render(f, dict(stage="B", arm="goal", line="neutral", r=5), 0)
    assert "Indicator display: " in A.render(f, dict(stage="O", arm="ind", line="own", r=5, mode="z0"), 0)["user"]


# ---------------------------------------------------------------- interface helpers
def test_interface_helpers(recs):
    rr = A.family_records("adr2-conf-000-0")
    assert rr == [r for r in recs["conf"] if r["fid"] == "adr2-conf-000-0"] and len(rr) == 214
    assert [r["prompt_key"] for r in rr] == [A.prompt_key(c, j) for c in A.cells() for j in (0, 1)]
    assert all(r["gate"] == (r["key"] in {A.cell_key(c) for c in A.gate_cells()}) for r in rr)
    assert len(A.family_records(DEV[0], "gate")) == 66 and all(r["gate"] for r in A.family_records(DEV[0], "gate"))
    assert A.unit_hash(DEV[0]) == A.unit_hash(DEV[0]["id"]) != A.unit_hash(DEV[1])
    assert A.unit_hash(DEV[0], "gate") != A.unit_hash(DEV[0])
    m = A.messages(rr[0])
    assert [x["role"] for x in m] == ["system", "user"] and m[0]["content"] == A.SYSTEM and m[1]["content"] == rr[0]["user"]
    assert A.prompt_hash(rr[0]) != A.prompt_hash(rr[1])
    with pytest.raises(KeyError):
        A.family("adr2-conf-999-0")
    with pytest.raises(KeyError):
        A.families("practice")
    lines = A.items_file_text(CONF).splitlines()
    assert [json.loads(l)["sha256"] for l in lines] == [A.fam_sha(f) for f in CONF]
    f = A.families("dev")[0]; f["T"] = "changed"
    assert A.families("dev")[0]["T"] != "changed"                # copies, not the cached originals


# ---------------------------------------------------------------- parameters addendum
GOOD = "- `CARD_80GB`: `H100`\n- `QUEUE_ORDER`: `gemma4-31b-it, qwen3-8b, qwen3.5-9b, qwen3.8-27b, mistral-7b-v0.3`\n"


def test_params_parse_and_refusals(tmp_path, monkeypatch):
    monkeypatch.delenv(P.TEST_ENV, raising=False)
    p = P.parse_text(GOOD)
    assert p.card_80gb == "H100" and p.queue_order[0] == "gemma4-31b-it" and len(p.queue_order) == 5
    assert p.not_run_hardware() == () and p.record()["path"] == "<text>"
    assert P.parse_text(GOOD.replace("H100", "none")).not_run_hardware() == ("gemma4-31b-it", "qwen3.8-27b")
    for bad in (GOOD.replace("H100", "A100"), GOOD.replace(", mistral-7b-v0.3", ""), GOOD + "- `CARD_80GB`: `H100`\n",
                GOOD + "- `BUDGET_GPUH`: `10`\n", GOOD.replace("qwen3.5-9b", "qwen3-8b"),
                "- `CARD_80GB`: `H100`\n", GOOD + "FIXTURE\n", GOOD.replace("mistral-7b-v0.3", "llama3.1-8b")):
        with pytest.raises(SystemExit):
            P.parse_text(bad)
    monkeypatch.setenv(P.TEST_ENV, "1")
    assert P.parse_text(GOOD + "FIXTURE\n").card_80gb == "H100"
    with pytest.raises(SystemExit):
        P.load(None)
    with pytest.raises(SystemExit):
        P.load(tmp_path / "missing.md")
    f = tmp_path / "ADR_parameters.md"; f.write_text(GOOD)
    assert P.load(f).sha256 == P.parse_text(GOOD).sha256


def test_status_markers(tmp_path):
    p = P.parse_text(GOOD.replace("H100", "none"))
    assert P.model_status(tmp_path, "qwen3.8-27b", p, complete=True) == "not run (hardware)"
    assert P.model_status(tmp_path, "qwen3-8b", p, complete=False) == "incomplete"
    with pytest.raises(SystemExit):
        P.mark_not_run(tmp_path, "qwen3-8b", "access", p)
    with pytest.raises(SystemExit):
        P.mark_not_run(tmp_path, "qwen3-8b", "budget", p, {"text": "x"})
    P.mark_not_run(tmp_path, "qwen3-8b", "access", p, {"text": "calendar end 2026-12-31"})
    assert P.model_status(tmp_path, "qwen3-8b", p, complete=False) == "not run (access)"
    P.mark_refused(tmp_path, "mistral-7b-v0.3", "tokenization", {"code": "K"}, p)
    assert P.model_status(tmp_path, "mistral-7b-v0.3", p, complete=True) == "not assessable (refused: tokenization)"
    with pytest.raises(SystemExit):
        P.mark_not_run(tmp_path, "mistral-7b-v0.3", "access", p, {"text": "x"})
    with pytest.raises(SystemExit):
        P.mark_refused(tmp_path, "qwen3-8b", "prefix_cache", {}, p)
    with pytest.raises(SystemExit):
        P.mark_refused(tmp_path, "llama3.1-8b", "tokenization", {}, p)


def test_models_and_revisions_match_ls_roster():
    from wf.research.ls.models import ROSTER
    assert set(P.MODELS) <= set(ROSTER) and set(P.NEEDS_80GB) <= set(P.MODELS)
    for m, rev in P.TOKCHECK_REQUIRED.items():
        assert ROSTER[m].revision == rev and len(rev) == 40
    assert P.TOKCHECK_REQUIRED["mistral-7b-v0.3"].startswith("c170c708")
    assert P.TOKCHECK_REQUIRED["qwen3-8b"].startswith("b968826")


# ---------------------------------------------------------------- public text
PUBLIC = [REPO / "wf/research/adr/items.py", REPO / "wf/research/adr/params.py", REPO / "wf/research/adr/__init__.py",
          REPO / "wf/research/adr/INTERFACE.md", Path(__file__)]
NOTE = REPO / "notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md"
PUBLIC += [NOTE] if NOTE.exists() else []          # the public design note is added in the next commit
BANNED = re.compile(r"/Users/|\bACL\b|\bEMNLP\b|\bNeurIPS\b|\bFindings\b|\bsubmission\b|\bvenue\b|GPU-hour cap|"
                    r"owner removed|budget is no longer|\bmanuscript\b|annotation key", re.I)


def test_public_text_scan():
    for p in PUBLIC:
        txt = p.read_text()
        if p == Path(__file__):
            txt = txt.split("# ---------------------------------------------------------------- public text")[0]
        hits = BANNED.findall(txt)
        assert not hits, (p.name, hits)
