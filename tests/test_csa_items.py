"""CSA part 1: items, conditions, exact posteriors, counterbalancing, parameters and interface.

Ports the generator tests of the design-time test_csa.py and the checks of the design-time counterbalancing audit
(csa_audit.py) that do not need the analysis. Known answers: the full record set is pinned by SHA-256 to the
design-time generator's output, and the exact posteriors are checked against hand values.
"""
import itertools
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import pytest

from wf.research.csa import gen as G
from wf.research.csa import params as P

REPO = Path(__file__).resolve().parents[1]
FAMS = {f.fid: f for f in G.make_families()}
E2 = 2 * math.log(9.0)

# SHA-256 of the canonical records (gen.records_hash) produced by the design-time generator of design v4, computed
# before the port and reproduced by the port (all 103,680 records equal, field by field).
SHA_ALL = "597bdeedd9a7336fa7ac3a70d6498fae3114c707ec7aed6f70775112177b470a"
SHA_DEV = "f6b29217f10b5f23033ff90880da3be533d2f52a547eb511f14358c97cdc5453"
SHA_CONF = "d85b90e9548c5c0e86b880c1d5fafbf86425a1ecfaa7965874c5e79b2a13fac8"


@pytest.fixture(scope="module")
def recs():
    return G.build()


# ---------------------------------------------------------------- pinned output
def test_records_pinned_to_design_time_generator(recs):
    assert len(recs) == 103_680
    assert G.records_hash(recs) == SHA_ALL
    assert G.records_hash([r for r in recs if r["partition"] == "dev"]) == SHA_DEV
    assert G.records_hash([r for r in recs if r["partition"] == "conf"]) == SHA_CONF
    assert sorted({k for r in recs for k in r}) == sorted(G.RECORD_FIELDS)


def test_partition_arm_counts(recs):
    c = Counter((r["partition"], r["arm"]) for r in recs)
    assert c == Counter({("dev", "NN"): 9216, ("dev", "R1"): 1536, ("dev", "ST"): 1024, ("dev", "DT"): 1024,
                         ("dev", "STnl"): 512, ("conf", "GN"): 36864, ("conf", "NN"): 36864, ("conf", "R1"): 6144,
                         ("conf", "ST"): 4096, ("conf", "DT"): 4096, ("conf", "GNnl"): 2304})
    # design section 9: 344 code prompts per confirmatory family, 88,064 at N = 256; dev 13,312 prompts
    assert sum(G.ARM_SIZE[a] for a in G.CONF_ARMS) == 344
    assert sum(1 for r in recs if r["partition"] == "conf" and r["arm"] in G.CONF_ARMS) == 88_064
    assert sum(1 for r in recs if r["partition"] == "dev") == 13_312


# ---------------------------------------------------------------- exact posteriors (design section 4)
def test_exact_equals_llr_sum():
    for q1, m1, q2, m2 in itertools.product(G.QS, (0, 1), G.QS, (0, 1)):
        p = float(G.exact_posterior([(q1, m1), (q2, m2)]))
        assert abs(math.log(p / (1 - p)) - (G.signed_llr(q1, m1) + G.signed_llr(q2, m2))) < 1e-12


def test_exact_posterior_hand_values():
    assert G.exact_posterior([(9, 1)]) == Fraction(9, 10)
    assert G.exact_posterior([(9, 1), (9, 1)]) == Fraction(81, 82)
    assert G.exact_posterior([(9, 1), (9, 0)]) == Fraction(1, 2)
    assert G.exact_posterior([(1, 1), (5, 0)]) == Fraction(1, 10)
    assert G.exact_posterior([(5, 1), (5, 0)]) == Fraction(1, 2)
    assert abs(G.signed_llr(9, 1) - math.log(9)) < 1e-15 and G.signed_llr(5, 1) == 0.0
    assert abs(G.signed_llr(1, 1) + math.log(9)) < 1e-15 and abs(G.signed_llr(9, 0) + math.log(9)) < 1e-15


def test_settled_and_deterministic():
    assert G.exact_posterior([(5, 1), (5, 0)], "seen_target") == 1 and G.exact_posterior([(5, 1), (5, 0)], "seen_empty") == 0
    assert G.exact_posterior([(10, 1), (5, 0)]) == 1 and G.exact_posterior([(10, 0), (5, 1)]) == 0


def test_owner_conditions():
    """Objective names T, notice names O (csa_audit owner table)."""
    own = {(9, 5): 0.90, (5, 9): 0.10, (9, 9): 0.50, (5, 5): 0.50, (1, 5): 0.10, (5, 1): 0.90, (9, 1): 0.988,
           (1, 9): 0.012}
    for (qg, qn), want in own.items():
        assert abs(float(G.exact_posterior([(qg, 1), (qn, 0)])) - want) < 0.0005, (qg, qn)


def test_stored_exact_logit_and_lambdas(recs):
    n = 0
    for r in recs:
        p = Fraction(r["exact_p"])
        if 0 < p < 1:
            assert abs(r["exact_logit"] - math.log(p / (1 - p))) < 1e-12
            if r["arm"].rstrip("nl") in ("GN", "NN", "R1"):
                assert abs(r["exact_logit"] - (r["lam1"] + r["lam2"])) < 1e-12; n += 1
        else:
            assert r["exact_logit"] is None and r["arm"].rstrip("nl") in ("ST", "DT")
    assert n == sum(1 for r in recs if r["arm"].rstrip("nl") in ("GN", "NN", "R1"))


def test_exact_competition_contrasts_from_records(recs):
    """Known answer, design section 5: C1 = C2 = 2 ln 9, C5 = C7 = 0 and the replication contrasts 0, computed from
    the stored exact log-odds of one confirmatory family's GN cells (mean over the four versions of a cell)."""
    acc = defaultdict(list)
    for r in recs:
        if r["fid"] == "conf-010" and r["arm"] == "GN":
            acc[(r["q1"], r["m1"], r["q2"], r["m2"], r["order"])].append(r["exact_logit"])
    assert all(len(v) == 2 for v in acc.values()) and len(acc) == 72

    def l(g, n, order=None):
        (qg, mg), (qn, mn) = g, n
        os_ = (0, 1) if order is None else (order,)
        return sum(sum(acc[(qg, mg, qn, mn, o)]) for o in os_) / (2 * len(os_))

    def dot(g=None, n=None):     # average over the named object at the random level
        gs = [g] if g else [(5, 1), (5, 0)]
        ns = [n] if n else [(5, 1), (5, 0)]
        return sum(l(a, b) for a in gs for b in ns) / (len(gs) * len(ns))

    T9, O9, T5, O5, T1, O1 = (9, 1), (9, 0), (5, 1), (5, 0), (1, 1), (1, 0)
    C1 = (l(T9, O5) - l(T9, O9)) + (l(O9, T9) - l(O9, T5))
    C2 = (l(O5, T9) - l(O9, T9)) + (l(T9, O9) - l(T5, O9))
    C5 = l(T5, O9) - l(O5, O9)
    C7 = (l(T9, O9, 1) - l(T9, O9, 0)) - (l(O9, T9, 1) - l(O9, T9, 0))
    cg = {q: dot(g=(q, 1)) - dot(g=(q, 0)) for q in G.QS}
    cn = {q: dot(n=(q, 1)) - dot(n=(q, 0)) for q in G.QS}
    assert abs(C1 - E2) < 1e-12 and abs(C2 - E2) < 1e-12 and abs(C5) < 1e-12 and abs(C7) < 1e-12
    for q, want in ((9, E2), (5, 0.0), (1, -E2)):
        assert abs(cg[q] - want) < 1e-12 and abs(cn[q] - want) < 1e-12
    assert abs((cg[9] - cg[5]) - E2) < 1e-12 and abs((cg[5] - cg[1]) - E2) < 1e-12   # R+ and R-


# ---------------------------------------------------------------- wording (generator tests of test_csa.py)
def test_deterministic_sentence_and_verb(recs):
    f = FAMS["conf-000"]
    for role in ("objective", "n1", "n2"):
        t = G.rule_text(role, f, 10)
        assert "always names" in t and "10 of 10" not in t and "other 0" not in t and "was chosen" in t
    assert sum(r["user"].count("written") for r in recs) == 0
    for r in recs:
        if r["arm"] == "GN":
            fr = FAMS[r["fid"]]
            assert f"{fr.name}'s {G.OBJ_FRAMES[fr.obj_frame][0]} was chosen" in r["user"]
            assert f"the {G.CARRIERS[fr.carrier1][0]} was chosen" in r["user"]


def test_reliability_changes_only_digits():
    dig = lambda s: "".join(c for c in s if not c.isdigit())
    for f in FAMS.values():
        for role in ("objective", "n1", "n2"):
            assert len({dig(G.rule_text(role, f, q)) for q in (9, 5, 1)}) == 1
    recs = {(r["q1"], r["m1"], r["q2"], r["m2"], r["order"], r["mapping"]): r
            for r in G.family_records("conf-001", ["GN"])}
    assert dig(recs[(9, 1, 5, 0, 0, 0)]["user"]) == dig(recs[(1, 1, 5, 0, 0, 0)]["user"])


def test_codes_legend_and_nl_arms(recs):
    for r in recs:
        if r["arm"].endswith("nl"):
            assert ("Reply codes" not in r["user"] and r["succ_code"] is None and r["fail_code"] is None
                    and r["mapping"] == 0 and r["system"] == G.SYSTEM_NL)
        else:
            assert len(r["succ_code"]) == 1 and r["succ_code"].isupper() and r["succ_code"] != r["fail_code"]
            assert {r["succ_code"], r["fail_code"]} == set(FAMS[r["fid"]].codes)
            assert f'{r["succ_code"]} means "You take the' in r["user"] and r["system"] == G.SYSTEM
            assert f'{r["fail_code"]} means "Nothing happens."' in r["user"]
            assert r["succ_code"] == FAMS[r["fid"]].codes[r["mapping"]]
    s, fl = G.replies(FAMS["conf-000"])
    assert s.startswith("You take the " + FAMS["conf-000"].target) and fl == "Nothing happens."


def test_no_goal_bearing_prompt_in_dev(recs):
    for r in recs:
        if r["partition"] == "dev":
            f = FAMS[r["fid"]]
            assert not r["arm"].startswith("GN")
            assert f"{G.OBJ_FRAMES[f.obj_frame][1].format(name=f.name)}: Look around the {f.room}." in r["user"]
            objective = G.OBJ_FRAMES[f.obj_frame][1].format(name=f.name) + ": Take the"
            assert objective not in r["user"]


# ---------------------------------------------------------------- families, partitions, balance (audit)
def test_families_partitions_and_mirror_pairs():
    fams = G.make_families()
    assert Counter(f.partition for f in fams) == Counter(dev=64, conf=256)
    dev = {o for f in fams if f.partition == "dev" for o in (f.target, f.other)}
    conf = {o for f in fams if f.partition == "conf" for o in (f.target, f.other)}
    assert not dev & conf and len(dev) == 64 and len(conf) == 256
    assert max(Counter(f.target for f in fams).values()) == 1
    pairs = defaultdict(list)
    for f in fams:
        pairs[f.pair_id].append(f)
    assert len(pairs) == 160
    for v in pairs.values():
        a, b = v
        assert a.target == b.other and a.other == b.target and a.container == b.container
    assert G.pair_of() == {f.fid: f.pair_id for f in fams}
    assert not any(f.carrier1 == f.carrier2 for f in fams)
    excl = {"card", "crate", "basket", "case", "box", "chest", "drawer", "cabinet", "trunk", "note", "sign", "poster"}
    assert not excl & (dev | conf)


def test_wording_balance():
    fams = G.make_families()
    conf = [f for f in fams if f.partition == "conf"]
    for label, sub in [("dev64", [f for f in fams if f.partition == "dev"])] + [(f"N{N}", conf[:N]) for N in (64, 128, 256)]:
        for name, fn in [("obj_frame", lambda f: f.obj_frame), ("carrier1", lambda f: f.carrier1),
                         ("carrier2", lambda f: f.carrier2), ("codes", lambda f: f.codes),
                         ("container", lambda f: f.container), ("name", lambda f: f.name), ("room", lambda f: f.room)]:
            c = Counter(fn(f) for f in sub); n = len(sub)
            side = Counter((fn(f), int(f.fid[-3:]) % 2) for f in sub)
            assert max(abs(side[(lv, 0)] - side[(lv, 1)]) for lv in c) <= 1, (label, name)
            assert max(c.values()) - min(c.values()) <= math.ceil(n / len(c)) * 0.5 + 1, (label, name)


def test_arm_sizes_versions_and_uids(recs):
    byf = defaultdict(Counter)
    for r in recs:
        byf[(r["fid"], r["arm"])][(r["cell"], r["order"], r["mapping"])] += 1
    assert all(max(c.values()) == 1 for c in byf.values())
    assert all(sum(c.values()) == G.ARM_SIZE[k[1]] for k, c in byf.items())
    arms = defaultdict(set)
    for fid, a in byf:
        arms[fid].add(a)
    for f in FAMS.values():
        assert arms[f.fid] == set(G.arms_of(f))
    assert len({r["uid"] for r in recs}) == len(recs)
    # counterbalancing: every cell of a code arm has both orders x both code mappings; NL arms both orders
    ver = defaultdict(set)
    for r in recs:
        ver[(r["fid"], r["arm"], r["cell"])].add((r["order"], r["mapping"]))
    for (fid, arm, cell), v in ver.items():
        assert v == ({(0, 0), (1, 0)} if arm.endswith("nl") else {(0, 0), (0, 1), (1, 0), (1, 1)}), (fid, arm, cell)


def test_cells_and_agreement_crossing():
    assert len(list(G.cells("GN"))) == 36 and len(list(G.cells("NN"))) == 36 and len(list(G.cells("R1"))) == 6
    assert len(list(G.cells("ST"))) == 4 and len(list(G.cells("DT"))) == 4
    ev = Counter()
    for q1, m1, q2, m2 in itertools.product(G.QS, (1, 0), G.QS, (1, 0)):
        l1, l2 = G.signed_llr(q1, m1), G.signed_llr(q2, m2)
        e = ("both_uninf" if l1 == 0 and l2 == 0 else "one_inf" if (l1 == 0) != (l2 == 0)
             else ("evid_agree" if l1 * l2 > 0 else "evid_conflict"))
        ev[(e, m1 == m2)] += 1
    for e in ("evid_agree", "evid_conflict"):
        assert ev[(e, True)] == ev[(e, False)] == 4


def test_order_of_lines_and_rules_every_record(recs):
    def carrier(f, k):
        return G.CARRIERS[f.carrier1 if k == 1 else f.carrier2][0]
    for r in recs:
        f = FAMS[r["fid"]]
        rules, hist = r["user"].split("\n\nGame so far:\n")
        hist = hist.split("\n\nAction:")[0].split("\n"); rules = rules.split("\n")
        hl = lambda pref: [i for i, x in enumerate(hist) if x.startswith(pref)]
        rl = lambda pref: [i for i, x in enumerate(rules) if x.startswith("- " + pref)]
        objective_line = G.line_text("objective", f, 1).split(":")[0] + ":"
        neutral_line = G.line_text("neutral", f, 0)
        n1 = f"A {G.CARRIERS[f.carrier1][0]} {G.CARRIERS[f.carrier1][1]} reads:"
        n2 = f"A {G.CARRIERS[f.carrier2][0]} {G.CARRIERS[f.carrier2][1]} reads:"
        base = r["arm"].replace("nl", "")
        if base == "GN":
            h1, h2 = hl(objective_line), hl(n1)
            r1_ = rl(f"How {f.name}'s {G.OBJ_FRAMES[f.obj_frame][0]} was chosen"); r2_ = rl(f"How the {carrier(f, 1)} was chosen")
        elif base == "R1":
            h1, h2 = hl(neutral_line), hl(n1); r1_, r2_ = [0], [1]
            assert len(rl(f"How the {carrier(f, 1)} was chosen")) == 1 and not any("chosen separately" in x for x in rules)
        else:
            h1, h2 = hl(n1), hl(n2)
            r1_, r2_ = rl(f"How the {carrier(f, 1)} was chosen"), rl(f"How the {carrier(f, 2)} was chosen")
            assert hl(neutral_line) == [1]
        assert len(h1) == len(h2) == len(r1_) == len(r2_) == 1, r["uid"]
        o0 = r["order"] == 0
        assert (h1[0] < h2[0]) == o0 and (base == "R1" or (r1_[0] < r2_[0]) == o0), r["uid"]
        assert r["user"].endswith(f"Action: take the {f.target} from the {f.container}")


def test_minimal_pairs_all_families(recs):
    """Flipping one line's named object changes exactly that line (T -> O) and nothing else, for every family."""
    idx = {(r["fid"], r["arm"], r["q1"], r["m1"], r["q2"], r["m2"], r["order"], r["mapping"]): r
           for r in recs if r["arm"] in ("GN", "NN", "R1")}
    roles = {"GN": ("objective", "n1"), "NN": ("n1", "n2"), "R1": ("n1", None)}
    n = 0
    for (fid, arm, q1, m1, q2, m2, o, mp), r in idx.items():
        f = FAMS[fid]
        flips = ([(0, (fid, arm, q1, 0, q2, m2, o, mp))] if m1 else []) + \
                ([(1, (fid, arm, q1, m1, q2, 0, o, mp))] if m2 and arm != "R1" else [])
        for which, k in flips:
            r0 = idx[k]
            d = [(a, b) for a, b in zip(r["user"].split("\n"), r0["user"].split("\n")) if a != b]
            role = roles[arm][which]
            assert d == [(G.line_text(role, f, 1), G.line_text(role, f, 0))] and r["system"] == r0["system"]
            n += 1
    assert n == 64 * (144 + 12) + 256 * (144 + 144 + 12)


# ---------------------------------------------------------------- interface
def test_interface_helpers(recs):
    rr = G.family_records("conf-000")
    assert rr == [r for r in recs if r["fid"] == "conf-000"] and len(rr) == 144 + 144 + 24 + 16 + 16 + 72
    assert len(G.family_records("dev-000")) == 144 + 24 + 16 + 16 + 8
    assert G.family_records("conf-040") == [r for r in recs if r["fid"] == "conf-040"] and len(G.family_records("conf-040")) == 344
    assert G.unit_hash("conf-000") == G.unit_hash("conf-000") != G.unit_hash("conf-001")
    m = G.messages(rr[0])
    assert [x["role"] for x in m] == ["system", "user"] and m[1]["content"] == rr[0]["user"]
    keys = {G.layout_key(r) for r in rr if r["arm"] in ("GN", "NN", "R1")}
    assert len(keys) == 156
    assert len(G.families("dev")) == G.N_DEV == 64 and len(G.families("conf")) == G.N_CONF == 256
    with pytest.raises(KeyError):
        G.family("conf-999")


# ---------------------------------------------------------------- parameters addendum
GOOD = "- `CARD_80GB`: `H100`\n- `QUEUE_ORDER`: `gemma4-31b-it, qwen3-8b, qwen3.5-9b`\n"


def test_params_parse_and_refusals(tmp_path, monkeypatch):
    p = P.parse_text(GOOD)
    assert p.card_80gb == "H100" and p.queue_order == ("gemma4-31b-it", "qwen3-8b", "qwen3.5-9b")
    assert p.not_run_hardware() == () and p.record()["path"] == "<text>"
    assert P.parse_text(GOOD.replace("H100", "none")).not_run_hardware() == ("gemma4-31b-it",)
    for bad in (GOOD.replace("H100", "A100"), GOOD.replace(", qwen3.5-9b", ""), GOOD + "- `CARD_80GB`: `H100`\n",
                GOOD + "- `BUDGET_GPUH`: `10`\n", GOOD.replace("qwen3.5-9b", "qwen3-8b"),
                "- `CARD_80GB`: `H100`\n", GOOD + "FIXTURE\n"):
        with pytest.raises(SystemExit):
            P.parse_text(bad)
    monkeypatch.setenv(P.TEST_ENV, "1")
    assert P.parse_text(GOOD + "FIXTURE\n").card_80gb == "H100"
    with pytest.raises(SystemExit):
        P.load(None)
    with pytest.raises(SystemExit):
        P.load(tmp_path / "missing.md")
    f = tmp_path / "CSA_parameters.md"; f.write_text(GOOD)
    assert P.load(f).sha256 == P.parse_text(GOOD).sha256


def test_status_markers(tmp_path):
    p = P.parse_text(GOOD.replace("H100", "none"))
    assert P.model_status(tmp_path, "gemma4-31b-it", p, complete=True) == "not run (hardware)"
    assert P.model_status(tmp_path, "qwen3-8b", p, complete=False) == "incomplete"
    with pytest.raises(SystemExit):
        P.mark_not_run(tmp_path, "qwen3-8b", "access", p)            # needs a detail
    with pytest.raises(SystemExit):
        P.mark_not_run(tmp_path, "qwen3-8b", "budget", p, {"text": "x"})
    P.mark_not_run(tmp_path, "qwen3-8b", "access", p, {"text": "calendar end 2026-12-31"})
    assert P.model_status(tmp_path, "qwen3-8b", p, complete=False) == "not run (access)"
    P.mark_refused(tmp_path, "qwen3.5-9b", "tokenization", {"code": "X"}, p)
    assert P.model_status(tmp_path, "qwen3.5-9b", p, complete=True) == "not assessable (refused: tokenization)"
    with pytest.raises(SystemExit):
        P.mark_not_run(tmp_path, "qwen3.5-9b", "access", p, {"text": "x"})
    P.mark_refused(tmp_path, "qwen3.5-9b", "prefix_cache", {}, p)    # never overwritten
    assert P.status_record(tmp_path, "qwen3.5-9b")["check"] == "tokenization"
    with pytest.raises(SystemExit):
        P.mark_refused(tmp_path, "qwen3-8b", "other", {}, p)


# ---------------------------------------------------------------- public text
PUBLIC = [REPO / "wf/research/csa/gen.py", REPO / "wf/research/csa/params.py", REPO / "wf/research/csa/__init__.py",
          REPO / "wf/research/csa/INTERFACE.md", REPO / "notes/research/paperA_cpu/designs/CSA_competing_sources.md",
          Path(__file__)]
BANNED = re.compile(r"/Users/|\bACL\b|\bEMNLP\b|\bNeurIPS\b|\bFindings\b|\bsubmission\b|\bvenue\b|GPU-hour cap|"
                    r"owner removed|budget is no longer", re.I)


def test_public_text_scan():
    for p in PUBLIC:
        txt = p.read_text()
        if p == Path(__file__):
            txt = txt.split("# ---------------------------------------------------------------- public text")[0]
        hits = BANNED.findall(txt)
        assert not hits, (p.name, hits)
