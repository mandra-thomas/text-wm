"""Build the course-submission ZIP of this repository from a commit, without git metadata.

The ZIP holds exactly the committed files of <ref> (via `git archive`) at its top level, so README.md is at the
top level of the extracted ZIP, plus
SOURCE_EXPORT.json: the commit and the SHA-256 of every exported file. wf/util.py reads that file when there is no
.git, so analyses run from the extracted ZIP record the commit and still refuse edited code.

Usage: python repro/build_submission_zip.py OUT.zip [REF]   (REF defaults to HEAD; uncommitted changes are not included)
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(out: str, ref: str = "HEAD") -> int:
    commit = subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()
    tar_bytes = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=ROOT)
    files: dict[str, bytes] = {}
    modes: dict[str, int] = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        for member in tar.getmembers():
            if member.isfile():
                files[member.name] = tar.extractfile(member).read()
                modes[member.name] = member.mode
    manifest = {
        "commit": commit,
        "built_from": "git archive " + commit,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
    }
    out_path = Path(out)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = (modes[name] & 0o777 | 0o100000) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
        z.writestr(zipfile.ZipInfo("SOURCE_EXPORT.json", date_time=(2026, 1, 1, 0, 0, 0)),
                   json.dumps(manifest, indent=1) + "\n")
    print(f"{out_path}: {len(files)} files from commit {commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
