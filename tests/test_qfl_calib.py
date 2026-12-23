"""QFL test 5 (design §3, §12): the DS-CL calibration rule reproduces `dscl_calib_v1.json` exactly on the archived
yes/no scores (every model whose scores are archived) and reproduces the Qwen3.5-9B outcome thresholds of §3 exactly.
Archive-dependent parts need QFL_ARCHIVE (the DS-PA runs folder); skipped otherwise.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from wf.research.ds.existing_data import threshold_for_rate
from wf.research.qfl import calib

ARCH = os.environ.get("QFL_ARCHIVE")
needs_arch = pytest.mark.skipif(not ARCH, reason="QFL_ARCHIVE not set")
THR_FILE = Path("data/qfl/qwen3.5-9b/qfl_thresholds_outcome.json")
# §3 values on the 1/64 grid (the note prints them to 3 decimals: 0.844, 1.875, 0.875, 2.156; 0.016, 0.969, -0.141, 1.328)
QWEN35_OUT = {
    "blind": {"tau_fpr10": 0.84375, "tau_fpr20": 0.015625},
    "aware": {"tau_fpr10": 1.875, "tau_fpr20": 0.96875},
    "neutral": {"tau_fpr10": 0.875, "tau_fpr20": -0.140625},
    "swapped": {"tau_fpr10": 2.15625, "tau_fpr20": 1.328125},
}
CALIB = json.loads(Path(calib.CALIB_V1_DEFAULT).read_text())


def test_rule_known_answer():
    xs = np.arange(1, 11, dtype=float)
    assert threshold_for_rate(xs, 0.10, conservative=True) == 9.0   # exactly 1 of 10 strictly above
    assert threshold_for_rate(xs, 0.20, conservative=True) == 8.0
    assert threshold_for_rate(np.arange(1, 15, dtype=float), 0.10, conservative=True) == 13.0  # floor(1.4) = 1


def test_note_values_rounded_match_grid():
    printed = {"blind": (0.844, 0.016), "aware": (1.875, 0.969), "neutral": (0.875, -0.141), "swapped": (2.156, 1.328)}
    for ln, (a, b) in printed.items():
        assert round(QWEN35_OUT[ln]["tau_fpr10"], 3) == a and round(QWEN35_OUT[ln]["tau_fpr20"], 3) == b
        for v in QWEN35_OUT[ln].values():
            assert v * 64 == int(v * 64)


def test_committed_threshold_file_values_and_sha():
    rec = calib.verify_threshold_file(THR_FILE)
    assert rec["model"] == "qwen3.5-9b" and rec["readout"] == "out"
    assert rec["items"]["n_games"] == 210
    for ln, want in QWEN35_OUT.items():
        assert {k: calib.lines_of(rec)[ln][k] for k in want} == want
        assert calib.lines_of(rec)[ln]["n_nan"] == 0 and calib.lines_of(rec)[ln]["n_fail"] == 3606
    assert "contrast" not in json.dumps(rec).lower()
    taus = calib.load_taus("qwen3.5-9b", THR_FILE)
    assert taus["out"]["aware"]["tau_fpr10"] == 1.875
    assert taus["yn"]["blind"]["tau_fpr10"] == CALIB["models"]["qwen3.5-9b"]["blind"]["tau_fpr10"]


def test_tampered_threshold_file_fails_closed(tmp_path):
    p = tmp_path / "t.json"
    sha = calib.write_threshold_file(p, {"model": "m", "readout": "out", "models": {"m": {}}})
    assert (tmp_path / "t.json.sha256").read_text().startswith(sha)
    p.write_text(p.read_text().replace('"m"', '"x"'))
    with pytest.raises(RuntimeError):
        calib.verify_threshold_file(p)


@needs_arch
def test_outcome_thresholds_qwen35_reproduced_exactly():
    root = Path(ARCH)
    dirs = [root / d / "qwen3.5-9b" for d in calib.QWEN35_OUTCOME_DIRS]
    rec = calib.threshold_record("qwen3.5-9b", "out", Path(calib.ITEMS_DEFAULT), dirs, root)
    for ln, want in QWEN35_OUT.items():
        assert {k: calib.lines_of(rec)[ln][k] for k in want} == want, ln
        assert calib.lines_of(rec)[ln]["n_nan"] == 0
    committed = calib.verify_threshold_file(THR_FILE)
    assert calib.lines_of(committed) == calib.lines_of(rec) and committed["sources"] == rec["sources"]


@needs_arch
@pytest.mark.parametrize("model", sorted(CALIB["models"]))
def test_yesno_rule_reproduces_dscl_calib(model):
    d = Path(ARCH) / "conf_depdag" / model
    if not d.exists():
        pytest.skip(f"no archived yes/no depdag_v1 scores for {model}")
    items = calib.load_items()
    from wf.research.ds_pa.analyze_dspa import load_scores

    thr = calib.dscl_rule_thresholds(items, load_scores([d], model))
    for ln in calib.LINES:
        frozen = CALIB["models"][model][ln]
        assert thr[ln]["tau_fpr10"] == frozen["tau_fpr10"], (model, ln)
        assert thr[ln]["tau_fpr20"] == frozen["tau_fpr20"], (model, ln)
        assert thr[ln]["n_fail"] == frozen["n_fail"] and thr[ln]["n_nan"] == 0
