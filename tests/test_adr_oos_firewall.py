"""Use the frozen scorer schema and synthetic records only, with both swapped code mappings."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from wf.research.adr import items
from wf.research.adr_oos import design as d, pipeline as pipe, views
from test_adr_analysis import DEV, CONF, simulate, exact_P, _write_run, _rewrite

MODEL = "qwen3-8b"


def generated(base):
    root = base/"synthetic"
    dev = simulate(DEV, items.gate_cells(), exact_P(), 13, noise=0.)
    conf = simulate(CONF, items.cells(), exact_P(), 17, noise=.04)
    folder = _write_run(root, dev, conf, model=MODEL)
    pins = d.bindings()
    # Give synthetic records internally consistent mock provenance. No real files are used.
    for stage in ("dev", "conf"):
        meta = folder / stage / "run_meta.json"
        pinned = dict(commit=d.ADR_COMMIT, params_sha256=pins["params"], items_sha256=pins["items"])
        _rewrite(meta, lambda row: row.update(pinned))
    _rewrite(folder/"gates.json", lambda row: row.update(commit=d.ADR_COMMIT))
    return root


def mock_bindings(monkeypatch):
    orig = views.bindings
    def pinned():
        obj = orig()
        obj["revisions"][MODEL] = "rev0"
        return obj
    monkeypatch.setattr(views, "bindings", pinned)


def signed(root, base, name):
    path = base/(name + "_inventory.json")
    d.save(path, views.inventory(root, MODEL))
    return path, d.digest(path)


def alter(root, fid, c):
    path = root / MODEL / "conf" / (fid+".json")
    def edit(r):
        pr = r["prompts"][items.prompt_key(c, 0)]
        codes = list(pr["scores"])
        pr["scores"] = {codes[0]: math.log(.017), codes[1]: math.log(.883)}
        pr["mass"] = .9
    _rewrite(path, edit, done=path.parent / "DONE.json")


def subset(path, *, primary=False, goal=False):
    for line in path.read_bytes().splitlines(keepends=True):
        if primary and (b'"p8"' in line or b'"p4"' in line):
            continue
        if goal and b'"rand"' in line:
            continue
        yield line


def test_signed_firewall(tmp_path, monkeypatch):
    prepared = tmp_path/"prepared"
    h, _ = d.prepare(prepared)
    root = generated(tmp_path)
    mock_bindings(monkeypatch)
    split = d.partition()["rows"]
    tr, te = [next(r["fid"] for r in split if r["restricted"] and r["side"] == s)
              for s in ("train", "test")]
    def c(st, arm, line, mode=None, **kw):
        return d.cell(st, arm=arm, line=line, **({"mode": mode} if mode else {}), **kw)
    digests = []
    def run(name, mutations):
        for fid, cell in mutations:
            alter(root, fid, cell)
        manifest, receipt = signed(root, tmp_path, name)
        assert receipt not in digests
        digests.append(receipt)
        destination = tmp_path / name
        lock = pipe.lock(root, MODEL, prepared, h, manifest, receipt, destination)
        status = json.loads((destination/"status.json").read_text())
        assert status["status"] == "both locked"
        assert status["receipts"]["strict"]["rows"] == (418+205)*10*18
        assert status["receipts"]["conditional"]["rows"] == (418+205)*10*20
        return destination, lock

    original = pipe.analysis.analyse
    def forbidden(*args, **kwargs):
        raise AssertionError("original analysis called before lock")
    monkeypatch.setattr(pipe.analysis, "analyse", forbidden)
    first, _ = run("initial", [])
    for name in ("strict", "conditional"):
        path = first / (name+".jsonl")
        table = [json.loads(l)[:8] for l in path.read_bytes().splitlines()]
        assert table == sorted(table)
        assert len(table) == len(set(map(tuple, table)))
    # Invalid binding must stop without revealing an outcome or forecasting.
    corrupt = root/MODEL/"conf"/(te+".json")
    data = corrupt.read_bytes()
    with corrupt.open("ab") as f:
        f.write(b" ")
    manifest, receipt = signed(root, tmp_path, "tampered")
    with pytest.raises(ValueError, match="validation refused"):
        pipe.lock(root, MODEL, prepared, h, manifest, receipt, tmp_path/"tamper")
    assert not (tmp_path/"tamper/strict.jsonl").exists()
    corrupt.write_bytes(data)
    hidden, _ = run("hidden", [(te, c("O", "goal", "own", "m8")),
                               (te, c("O", "rand", "neutral", "p8")),
                               (tr, c("O", "goal", "other", "z0")),
                               (tr, c("O", "rand", "own", "p4")),
                               (tr, c("S", "goal", "neutral", "m4", z=1))])
    for regime in ("strict", "conditional"):
        assert (first/(regime+".jsonl")).read_bytes() == (hidden/(regime+".jsonl")).read_bytes()
    eval_b, _ = run("belief", [(te, c("B", "goal", "own"))])
    eval_f, _ = run("negative", [(te, c("S", "goal", "neutral", "m8", z=1))])
    pos, _ = run("positive", [(te, c("S", "goal", "neutral", "p4", z=1))])
    coin, lock = run("random", [(te, c("B", "rand", "own"))])
    for prev, current in ((hidden, eval_b), (eval_b, eval_f), (eval_f, pos), (pos, coin)):
        assert (prev/"strict.jsonl").read_bytes() == (current/"strict.jsonl").read_bytes()
        assert (prev/"conditional.jsonl").read_bytes() != (current/"conditional.jsonl").read_bytes()
    assert list(subset(eval_f/"conditional.jsonl", primary=True)) == list(subset(pos/"conditional.jsonl", primary=True))
    assert list(subset(pos/"conditional.jsonl", goal=True)) == list(subset(coin/"conditional.jsonl", goal=True))
    monkeypatch.setattr(pipe.analysis, "analyse", original)
    d.save(tmp_path/"mutation_receipts.json", digests)
    checks = pipe.release(root, prepared, coin, lock, tmp_path/"released")
    assert checks == d.digest(tmp_path/"released/checksums.json")
    m = json.loads((tmp_path/"released/metrics.json").read_text())
    assert len(m["inference"]["fixed_family"]) == 7
    assert {k: len(v) for k, v in m["audit"].items()} == {"B": 6, "S": 10, "O": 30}
    with (coin/"conditional.jsonl").open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError, match="predictions or fits changed"):
        pipe.release(root, prepared, coin, lock, tmp_path/"refused")


def test_admission_failure_and_missing_status(tmp_path, monkeypatch):
    assert set(pipe.roster(tmp_path).values()) == {"missing"}
    prepared = tmp_path/"design"
    h, _ = d.prepare(prepared)
    root = tmp_path/"synthetic"
    dev = simulate(DEV, items.gate_cells(), exact_P(), 15, mass=.25)
    folder = _write_run(root, dev, model=MODEL)
    pins = d.bindings()
    _rewrite(folder/"dev/run_meta.json", lambda row: row.update(
        commit=d.ADR_COMMIT, params_sha256=pins["params"], items_sha256=pins["items"]))
    _rewrite(folder/"gates.json", lambda row: row.update(commit=d.ADR_COMMIT))
    mock_bindings(monkeypatch)
    manifest, receipt = signed(root, tmp_path, "gate")
    out = tmp_path/"failed"
    status = pipe.lock(root, MODEL, prepared, h, manifest, receipt, out)
    assert "G-MASS" in json.loads((out/"status.json").read_text())["failed_gates"]
    assert not (out/"strict.jsonl").exists()
    with pytest.raises(ValueError, match="no eligible forecast"):
        pipe.release(root, prepared, out, status, tmp_path/"release")
