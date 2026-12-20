"""NGC4666 job guard (pace/_ngc4666_guard.sh; review M4), in a throw-away git repository."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parents[1] / "pace" / "_ngc4666_guard.sh"
NOTE = "notes/research/paperA_cpu/designs/EXP2_nongoal_controls_4666.md"
A1 = "notes/research/paperA_cpu/designs/EXP2_addenda/NGC4666_A1.json"
A2 = "notes/research/paperA_cpu/designs/EXP2_addenda/NGC4666_A2.json"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(repo: Path, *a: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True,
                   capture_output=True)


def guard(repo: Path, tag: str, job: str, params: str, a2: str = "") -> tuple[int, str]:
    cmd = f'set -euo pipefail; source "{GUARD}"; ngc_guard "{tag}" "{job}" "{params}" "{a2}"'
    r = subprocess.run(["bash", "-c", cmd], cwd=repo, capture_output=True, text=True)
    return r.returncode, r.stderr


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / A1).parent.mkdir(parents=True)
    git(r, "init", "-q")
    (r / NOTE).write_text("design\n")
    (r / A1).write_text('{"study": "NGC4666", "B_gpu_hours": 40, "M4": "excluded"}\n')
    git(r, "add", NOTE)
    git(r, "commit", "-qm", "research-paperA-EXP2-freeze")
    return r


def test_guard(repo, tmp_path):
    a1 = str(repo / A1)
    # A1 untracked at an annotated tag: refused
    git(repo, "tag", "-a", "research-paperA-EXP2-freeze", "-m", "freeze")
    rc, err = guard(repo, "research-paperA-EXP2-freeze", "smoke", a1)
    assert rc == 1 and "not tracked" in err
    # A1 committed, its SHA-256 in the note, under a LIGHTWEIGHT tag: refused
    with open(repo / NOTE, "a") as fh:
        fh.write(f"Addendum A1: SHA-256 {sha(repo / A1)}\n")
    git(repo, "add", NOTE, A1)
    git(repo, "commit", "-qm", "A1")
    git(repo, "tag", "research-paperA-EXP2-A1-light")
    rc, err = guard(repo, "research-paperA-EXP2-A1-light", "smoke", a1)
    assert rc == 1 and "not an annotated tag" in err
    # annotated tag, tracked A1 with its hash recorded: passes (also given as a relative path)
    git(repo, "tag", "-a", "research-paperA-EXP2-A1", "-m", "A1")
    assert guard(repo, "research-paperA-EXP2-A1", "smoke", a1) == (0, "")
    assert guard(repo, "research-paperA-EXP2-A1", "smoke", A1)[0] == 0
    # HEAD at another tag's commit, or a tracked change: refused
    assert "not the commit" in guard(repo, "research-paperA-EXP2-freeze", "smoke", a1)[1]
    (repo / NOTE).write_text((repo / NOTE).read_text() + "edit\n")
    assert "tracked files differ" in guard(repo, "research-paperA-EXP2-A1", "smoke", a1)[1]
    git(repo, "checkout", "-q", NOTE)
    # the same bytes outside the checkout: refused
    out = tmp_path / "A1.json"
    out.write_bytes((repo / A1).read_bytes())
    assert "outside this checkout" in guard(repo, "research-paperA-EXP2-A1", "smoke", str(out))[1]
    # core job: needs A2, tracked and recorded at its tag
    rc, err = guard(repo, "research-paperA-EXP2-A1", "core", a1, "")
    assert rc == 1 and "missing" in err
    (repo / A2).write_text('{"study": "NGC4666", "tier": 1}\n')
    git(repo, "add", A2)
    git(repo, "commit", "-qm", "A2 without its hash in the note")
    git(repo, "tag", "-a", "research-paperA-EXP2-A2-bad", "-m", "A2")
    rc, err = guard(repo, "research-paperA-EXP2-A2-bad", "core", a1, str(repo / A2))
    assert rc == 1 and "not recorded in the design note" in err
    with open(repo / NOTE, "a") as fh:
        fh.write(f"Addendum A2: SHA-256 {sha(repo / A2)}\n")
    git(repo, "add", NOTE)
    git(repo, "commit", "-qm", "A2")
    git(repo, "tag", "-a", "research-paperA-EXP2-A2", "-m", "A2")
    assert guard(repo, "research-paperA-EXP2-A2", "core", a1, str(repo / A2)) == (0, "")
    assert guard(repo, "research-paperA-EXP2-A2", "bracket", a1, str(repo / A2)) == (0, "")


def test_guard_tag_name_pattern(repo):
    """Review C5: an annotated tag at the right commit, with the addendum tracked and recorded, is still refused when
    its name does not follow the study's pattern research-paperA-EXP2-<label>."""
    a1 = str(repo / A1)
    with open(repo / NOTE, "a") as fh:
        fh.write(f"Addendum A1: SHA-256 {sha(repo / A1)}\n")
    git(repo, "add", NOTE, A1)
    git(repo, "commit", "-qm", "A1")
    good = "research-paperA-EXP2-A1-2026-12-21"
    bad = ["a1", "research-paperA-EXP1-A1-2026-12-21", "research-paperA-EXP2-", "x-research-paperA-EXP2-A1",
           "research-paperA-cpu-designs-reviewed-2026-12-19"]
    for t in [good] + bad:
        git(repo, "tag", "-a", t, "-m", t)
    assert guard(repo, good, "smoke", a1) == (0, "")
    for t in bad:
        rc, err = guard(repo, t, "smoke", a1)
        assert rc == 1 and "does not match the study's tag pattern" in err, (t, err)
    # a name that matches does not excuse a lightweight tag
    git(repo, "tag", "research-paperA-EXP2-A1-light")
    rc, err = guard(repo, "research-paperA-EXP2-A1-light", "smoke", a1)
    assert rc == 1 and "not an annotated tag" in err
