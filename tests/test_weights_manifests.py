"""Every committed node-local weights manifest carries the keys that weights.fetch/check_disk/verify read,
and its totals agree with its file list (23 Dec: the Qwen3-32B manifest lacked total_bytes; CLXP jobs failed)."""
import json
from pathlib import Path

import pytest

from wf.research.natcons.weights import MANIFEST_DIR

REQUIRED = {"hf_id", "revision", "allow_patterns", "ignore_patterns", "n_files", "total_bytes", "files"}
MANIFESTS = sorted(MANIFEST_DIR.glob("*.json"))


def test_manifests_exist():
    assert MANIFESTS


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.name)
def test_manifest_schema(path: Path):
    m = json.loads(path.read_text(encoding="utf-8"))
    assert REQUIRED <= set(m), sorted(REQUIRED - set(m))
    assert path.name == m["hf_id"].replace("/", "__") + ".json"
    assert len(m["revision"]) == 40
    assert m["files"] and all({"name", "size"} <= set(f) and ("sha256" in f or "git_sha1" in f) for f in m["files"])
    assert m["n_files"] == len(m["files"])
    assert m["total_bytes"] == sum(f["size"] for f in m["files"])
