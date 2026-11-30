"""A source export (the submission ZIP) has no .git; SOURCE_EXPORT.json attributes results and detects edits."""
import json

from wf import util


def _export(tmp_path, files):
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    manifest = {"commit": "c0ffee", "files": {rel: util.file_sha(tmp_path / rel) for rel in files}}
    (tmp_path / util.SOURCE_EXPORT).write_text(json.dumps(manifest))
    return manifest


def test_export_attributes_commit_and_is_clean(tmp_path, monkeypatch):
    _export(tmp_path, {"wf/a.py": "x = 1\n", "runs/FILED.txt": "f\n"})
    monkeypatch.setattr(util, "REPO_ROOT", tmp_path)
    assert util.git_sha() == "c0ffee"
    assert util.git_dirty() is False


def test_export_detects_edit_and_missing_file(tmp_path, monkeypatch):
    _export(tmp_path, {"wf/a.py": "x = 1\n", "wf/b.py": "y = 2\n"})
    monkeypatch.setattr(util, "REPO_ROOT", tmp_path)
    (tmp_path / "wf/a.py").write_text("x = 2\n")
    assert util.git_dirty() is True
    (tmp_path / "wf/a.py").write_text("x = 1\n")
    (tmp_path / "wf/b.py").unlink()
    assert util.git_dirty() is True


def test_run_output_does_not_count_as_edit(tmp_path, monkeypatch):
    _export(tmp_path, {"wf/a.py": "x = 1\n", "runs/FILED.txt": "f\n"})
    monkeypatch.setattr(util, "REPO_ROOT", tmp_path)
    (tmp_path / "runs/FILED.txt").write_text("changed\n")
    assert util.git_dirty() is False


def test_git_checkout_ignores_manifest(tmp_path, monkeypatch):
    _export(tmp_path, {"wf/a.py": "x = 1\n"})
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(util, "REPO_ROOT", tmp_path)
    assert util._source_export() is None
