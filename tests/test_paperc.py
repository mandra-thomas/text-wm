"""Known answers and planted failures. No model calls or baseline census."""
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import sys

import pytest

from wf.research.paperc import prototype as p
from wf.research.paperc import __main__ as cli


W = p.World(F(1, 4), F(4, 5), F(1, 10), 0, 0, 0, "observation", "hidden", 0)
GOLD = {
    "hidden": {"physical": ("3/10", "7/10"), "metadata": ("3/10", "3/10"),
               "observation": ("21/130", "39/70")},
    "revealed_0": {"physical": ("1/10", "9/10"), "metadata": ("1/10", "1/10"),
                   "observation": ("1/10", "1/10")},
    "revealed_1": {"physical": ("9/10", "1/10"), "metadata": ("9/10", "9/10"),
                   "observation": ("9/10", "9/10")},
}


@pytest.mark.parametrize("oracle", [p.enumerate_target, p.analytic_target])
def test_known_answers(oracle):
    for role, view, cue in product(p.ROLES, p.VIEWS, p.BITS):
        w = replace(W, role=role, view=view, cue=cue)
        q = F(GOLD[view][role][cue])
        assert oracle(w) == q
        for key in ("a1", "a2", "rule"):
            assert oracle(replace(w, **{key: 1})) == 1-q
        assert oracle(replace(w, a1=1, a2=1)) == q
        if view != "hidden":
            for theta, rho in product(p.PRIORS["test"], p.CHANNELS):
                assert oracle(replace(w, theta=theta, rho=rho)) == q
        if role == "observation" and view == "hidden":
            assert oracle(replace(w, rho=F(1, 5))) == F(GOLD[view][role][1-cue])
            assert oracle(replace(w, rho=F(1, 2))) == F(3, 10)


@pytest.mark.parametrize("renderer", ["procedure", "card", "reverse"])
def test_language(renderer):
    for role in p.ROLES:
        w = replace(W, view="revealed_1", role=role)
        prompt = p.render(w, renderer)
        assert "initial bit Z is 1" in prompt and "P(initial Z=1) is 1/4" in prompt
        assert "probability 1/10 to obtain Y" in prompt and "Y is 1?" in prompt
        assert sum(x != y for x, y in zip(prompt, p.render(replace(w, cue=1), renderer))) == 1
        if role == "observation":
            assert "P(C=0 given Z=0) is 4/5 and P(C=1 given Z=1) is 4/5" in prompt
            assert "independent flip probability 1/5" in prompt and "never changes" in prompt
        else:
            assert "accuracy 4/5 is unused" in prompt
            assert ("fixed externally" if role == "physical" else "fair random") in prompt


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    cli.generate(root / "a")
    cli.generate(root / "b")
    return root / "a"


def test_census(data):
    for name in ("prompts.jsonl", "references.jsonl"):
        assert (data / name).read_bytes() == (data.parent / "b" / name).read_bytes()
    items, refs, scope = cli.load_data(data)
    assert len(scope) == 7776
    assert all(set(item) == {"id", "prompt"} for item in items.values())
    assert Counter(r["split"] for r in refs.values()) == {"dev": 2592, "test": 5184}
    parameters = defaultdict(set)
    ties, null, nonnull = Counter(), Counter(), Counter()
    pairs = defaultdict(dict)
    for r in refs.values():
        parameters[r["split"]].add(tuple(r[k] for k in ("theta", "rho", "eta", "a1", "a2", "rule")))
        ties[r["rendering"]] += F(r["target"]) == F(1, 2)
        pairs[r["pair_id"]][r["cue"]] = r
        if r["split"] == "test":
            other = r["id"].replace("-card-", "-reverse-")
            assert refs[other]["target"] == r["target"]
    assert len(parameters["dev"]) == len(parameters["test"]) == 144
    assert parameters["dev"].isdisjoint(parameters["test"])
    for pair in pairs.values():
        a, b = pair[0], pair[1]
        for k in a:
            if k not in ("id", "cue", "target", "across_templates", "across_views"):
                assert a[k] == b[k]
        delta = F(b["target"]) - F(a["target"])
        (nonnull if delta else null)[a["rendering"]] += 1
        if a["role"] == "metadata" or (a["role"] == "observation" and a["rho"] == "1/2"):
            assert not delta
        if a["role"] == "physical" and a["view"] == "hidden":
            assert abs(delta) == abs((1-2*F(a["theta"])) * (1-2*F(a["eta"])))
    assert ties == {"procedure": 224, "card": 0, "reverse": 0}
    assert null == {"procedure": 816, "card": 768, "reverse": 768}
    assert nonnull == {"procedure": 480, "card": 528, "reverse": 528}
    smoke = [refs[k] for k in cli.ordered_test(refs)[:24]]
    assert len({(r["role"], r["cue"], r["rendering"], r["view"] == "hidden") for r in smoke}) == 24
    with pytest.raises(FileExistsError):
        cli.generate(data)


def test_metrics():
    q0, q1 = F(3, 10), F(7, 10)
    r = p.pair_error(.4, .5, q0, q1)
    assert r["brier_regret"] == pytest.approx(.025)
    assert r["offset"]**2 == pytest.approx(.0025)
    assert r["response_error"]**2/4 == pytest.approx(.0225)
    assert p.decision_regret(.5, q1, F(1, 2)) == .2
    assert [p.bin_index(i/10) for i in range(11)] == [*range(10), 9]
    flat = p.pair_error(.5, .5, q0, q1)
    metrics = p.summarize([(dict(flat, nullity="non_null"), [(.5, q0), (.5, q1)])])
    assert metrics["direction"] == {"zero": 1, "correct": 0, "reversed": 0}
    assert metrics["magnitude"]["under"] == 1 and metrics["ece"] == 0
    assert metrics["majority_agreement"] == metrics["expected_accuracy"] == .5
    assert metrics["null_mean_abs_change"] is None
    assert p.summarize([])["brier_regret"] is None
    tie = p.pair_error(0, 1, F(1, 2), F(1, 2))
    out = p.summarize([(dict(tie, nullity="null"), [(0, F(1, 2)), (1, F(1, 2))])])
    assert out["target_ties"] == 2 and out["majority_agreement"] is None
    assert out["expected_accuracy"] == out["ece"] == .5 and out["null_mean_abs_change"] == 1


def test_planted_predictors(data):
    refs = [r for r in cli.read_rows(data / "references.jsonl") if r["split"] == "dev"
            and r["role"] == "observation" and r["rho"] == "4/5" and r["theta"] == "1/4"
            and r["eta"] == "1/10" and not (r["a1"] or r["a2"] or r["rule"])]
    for view in p.VIEWS:
        pair = [r for r in refs if r["view"] == view]
        qs = [F(r["target"]) for r in pair]
        def error(name):
            return p.pair_error(*(p.forecast(name, r) for r in pair), *qs)
        assert error("oracle")["brier_regret"] == 0
        assert error("offset")["brier_regret"] == pytest.approx(.0025)
        assert abs(error("offset")["response_error"]) < p.TOL
        wrong = error("wrong_channel")
        assert wrong["response_error"] == pytest.approx(-2*float(qs[1]-qs[0]))
        assert abs(wrong["offset"]) < p.TOL
        if view == "hidden":
            assert wrong["direction"] == "reversed" and wrong["magnitude"] == "equal"
            assert error("stale")["brier_regret"] == 0
        else:
            assert wrong["brier_regret"] == 0 and error("stale")["brier_regret"] > 0


@pytest.mark.parametrize("value", [True, False, "0.3", float("nan"), float("inf"), -0.1, 1.1, None])
def test_scalars(value):
    with pytest.raises(ValueError):
        cli.validate_probability(value)


def test_submission():
    rows = [dict(id=k, model_id="fixed", probability=.25, prompt_sha256=k) for k in "ab"]
    scope = {k: {"prompt_sha256": k} for k in "ab"}
    assert cli.predictions(rows[::-1], scope) == cli.predictions(rows, scope)
    for bad in (rows[:1], rows*2, rows+[dict(rows[0], id="z")],
                [rows[0], dict(rows[1], model_id="other")], [rows[0], dict(rows[1], prompt_sha256="a")]):
        with pytest.raises(ValueError):
            cli.predictions(bad, scope)
    for raw in ('{"x":1,"x":2}', 'NaN', 'Infinity', '{} extra'):
        with pytest.raises(ValueError):
            cli.decode(raw)
    with pytest.raises(ValueError):
        cli.validate_probability(cli.decode("1e500"))


def test_planted_cli(data, tmp_path, monkeypatch):
    # Isolate two matched test pairs from the generated data for a tiny CLI round trip.
    original = list(cli.corpus())
    example = [row for row in original if row[1]["world_id"] == "test-000"
               and row[1]["view"] == "hidden" and row[1]["role"] == "physical"]
    monkeypatch.setattr(cli, "corpus", lambda: iter(example))
    path = tmp_path / "small"
    cli.generate(path)
    items, refs, scope = cli.load_data(path)
    rows = [dict(id=k, model_id="planted", probability=float(F(refs[k]["target"])),
                 prompt_sha256=v["prompt_sha256"]) for k, v in scope.items()]
    for i, order in enumerate((rows, rows[::-1])):
        submission = tmp_path / f"rows{i}"
        cli.write_rows(submission, order)
        cli.score(path, tmp_path / str(i), "test", submission)
    for name in ("metrics.json", "pairs.jsonl", "report.md", "predictions.jsonl"):
        assert (tmp_path / "0" / name).read_bytes() == (tmp_path / "1" / name).read_bytes()
    result = cli.decode((tmp_path / "0/metrics.json").read_text())["planted"]
    assert result["template_difference"]["hidden"] == dict(n=2, max_abs=0, mean_abs=0, above_tolerance=0)
    assert result["cells"][0]["brier_regret"] == 0 and result["cells"][0]["expected_brier"] > 0
    rows[-1]["probability"] += .1
    result, _ = p.evaluate(refs, cli.by_id(rows))
    assert result["template_difference"]["hidden"]["mean_abs"] == pytest.approx(.05)
    key = rows[-1]["id"]
    refs[key]["rule"] = 1
    with pytest.raises(ValueError, match="unmatched"):
        p.evaluate(refs, cli.by_id(rows))
    for name in ("prompts.jsonl", "references.jsonl"):
        file = path / name
        file.write_text("".join(file.read_text().splitlines(True)[:2]))
    manifest = cli.decode((path / "manifest.json").read_text())
    manifest["scope"] = {k: v for k, v in scope.items() if k in list(items)[:2]}
    cli.write_json(path / "manifest.json", manifest)
    with pytest.raises(ValueError):
        cli.load_data(path)


def test_provider():
    assert cli.provider([sys.executable, "-m", "wf.research.paperc.provider_fixture"], "test") == .5
    for bad in ('{"probability":true}', '{"probability":0.4,"x":1}', '{"probability":1} trailing'):
        with pytest.raises(ValueError):
            cli.provider([sys.executable, "-c", f"print({bad!r})"], "test")


@pytest.mark.parametrize("token", ["-1e-500", "1.00000000000000001"])
def test_decimal_bounds(token, tmp_path):
    raw = '{"probability":' + token + '}'
    with pytest.raises(ValueError, match="invalid probability"):
        cli.provider([sys.executable, "-c", f"print({raw!r})"], "test")
    submission = tmp_path / "submission"
    submission.write_text('{"id":"a","prompt_sha256":"x","model_id":"m","probability":' + token + '}')
    with pytest.raises(ValueError, match="invalid probability"):
        cli.predictions(cli.read_rows(submission), {"a": {"prompt_sha256": "x"}})
    for valid in ("0", "1", "0.0", "1.000", "1e-500", "0.99999999999999999"):
        assert cli.decode_row('{"probability":' + valid + '}')["probability"] == float(valid)


def test_alias_and_revisions():
    assert cli.validate_model("M-7b.v1_0") == "M-7b.v1_0"
    for invalid in ("", "/private/models/x", "a/b", "a\\b", "a|b", "a\nb", "a\n", "a"*65, "a\x00"):
        with pytest.raises(ValueError):
            cli.validate_model(invalid)
    for invalid in ("", "main", "latest", "a"*39, "g"*64):
        with pytest.raises(ValueError):
            cli.revision_hash(invalid)


def test_manifest_provenance(data, monkeypatch):
    manifest = cli.decode((data / "manifest.json").read_text())
    cli.check_manifest(manifest)
    assert manifest["source_sha256"]["wf/research/paperc/__main__.py"] == cli.digest(
        (cli.ROOT / "wf/research/paperc/__main__.py").read_bytes())
    for key in manifest:
        with pytest.raises(ValueError):
            cli.check_manifest({k: v for k, v in manifest.items() if k != key})
    for key, value in (("utc", "2026-12-23"), ("revision", "main"), ("duration_seconds", True),
                       ("duration_seconds", -1), ("duration_seconds", float("inf")), ("argv", []),
                       ("source_sha256", {}), ("spec_sha256", "bad")):
        with pytest.raises(ValueError):
            cli.check_manifest({**manifest, key: value})
    for stdout in (b"", b"?? wf/research/paperc/prototype.py", b"M  notes/research/paperC/prototype_spec.md"):
        monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: cli.subprocess.CompletedProcess([], 0, stdout))
        if stdout:
            with pytest.raises(ValueError, match="commit code"):
                cli.require_frozen_sources()
        else:
            cli.require_frozen_sources()


@pytest.fixture(scope="module")
def loaded_corpus(data):
    return cli.load_data(data)


@pytest.fixture
def run_collection(loaded_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_data", lambda _: loaded_corpus)
    out = tmp_path / "run"

    def run(limit=24, **changes):
        options = dict(model="example", command=["dummy"], model_revision="a"*40, provider_revision="b"*64)
        cli.collect(None, out, limit=limit, **{**options, **changes})

    return run, out


@pytest.mark.parametrize("failure_at", [2, 24, 25])
def test_terminal_attempt(run_collection, monkeypatch, failure_at):
    run, out = run_collection
    calls = []

    def fake(command, prompt):
        calls.append(prompt)
        if len(calls) == failure_at:
            raise ValueError("malformed")
        assert len(calls) < failure_at
        return .2

    monkeypatch.setattr(cli, "provider", fake)
    if failure_at > 24:
        run()
        run()
        assert len(calls) == 24
    limit = 24 if failure_at <= 24 else 5184
    with pytest.raises(ValueError, match="incomplete collection"):
        run(limit)
    assert len(calls) == failure_at
    records = list(cli.read_rows(out / "completions.jsonl"))
    assert len(records) == failure_at and records[-1]["failure"] == "ValueError"
    assert list(cli.read_rows(out / "predictions.jsonl")) == records[:-1]
    monkeypatch.setattr(cli, "provider", lambda *_: pytest.fail("unexpected provider call"))
    for interrupted in (False, True):
        if interrupted:
            (out / "completions.jsonl").write_text("".join(cli.encode(r)+"\n" for r in records[:-1]))
        logs = {name: (out / name).read_bytes() for name in ("attempts.jsonl", "completions.jsonl")}
        for requested in (limit, 5184):
            with pytest.raises(ValueError, match="incomplete collection"):
                run(requested)
            assert cli.decode((out / "status.json").read_text()) == dict(
                attempted=failure_at, successes=failure_at-1, failed_or_interrupted=1, complete=False)
            assert all((out / name).read_bytes() == content for name, content in logs.items())


def test_resume(run_collection, monkeypatch, loaded_corpus):
    run, out = run_collection
    monkeypatch.setattr(cli, "provider", lambda *_: pytest.fail("unexpected provider call"))
    with pytest.raises(ValueError, match="inspect smoke"):
        run(5184)
    with pytest.raises(ValueError, match="limit"):
        run(25)
    monkeypatch.setattr(cli, "provider", lambda *_: .2)
    run()
    monkeypatch.setattr(cli, "provider", lambda *_: pytest.fail("unexpected provider call"))
    run()
    config = cli.decode((out / "config.json").read_text())
    assert config["provider_revision_sha256"] == cli.digest(b"b"*64)
    assert config["model_revision_sha256"] == cli.digest(b"a"*40)
    for changes in (dict(model="changed"), dict(command=["changed"]), dict(model_revision="c"*40),
                    dict(provider_revision="d"*64)):
        with pytest.raises(ValueError, match="fingerprint"):
            run(**changes)
    completions = out / "completions.jsonl"
    original = completions.read_text()
    for token in ("-1e-500", "1.00000000000000001"):
        completions.write_text(original.replace('"probability":0.2', '"probability":'+token, 1))
        with pytest.raises(ValueError, match="invalid probability"):
            run(5184)
    completions.write_text(original)
    first = next(cli.read_rows(completions))
    monkeypatch.setitem(loaded_corpus[2][first["id"]], "prompt_sha256", "changed")
    with pytest.raises(ValueError, match="fingerprint"):
        run()
