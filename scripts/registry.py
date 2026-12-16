#!/usr/bin/env python3
"""Build the experiment registry from git: one row per results note under notes/, on any local or origin branch.

    python scripts/registry.py            rewrite notes/REGISTRY.tsv
    grep -i DR3 notes/REGISTRY.tsv        find a study, then:  git show <branch>:<note>

Columns: study, date of the note's last commit, branch, note, reviews saved beside it, title. If a note is on several branches the most recently
changed version is listed; on a tie, the integration branches come first. The registry never states a result: read the note."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREFER = ["main", "fix/audit-bugs", "research/post-course-2026-12"]
SKIP = re.compile(r"^(origin/)?(worktree-|review/|HEAD$)|^origin$")
NOTE = re.compile(r"_(smoke_)?results?(_.*)?\.md$|_diagnosis(_.*)?\.md$")
CUT = re.compile(r"_((smoke_)?results?|diagnosis)(_.*)?(\.md)?$")


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=True).stdout


def main():
    branches = [b for b in git("for-each-ref", "--format=%(refname:short)", "refs/heads", "refs/remotes/origin").split() if not SKIP.match(b)]
    branches.sort(key=lambda b: (PREFER.index(b) if b in PREFER else len(PREFER) + b.startswith("origin/"), b))
    found, reviews = {}, {}
    for b in branches:
        for line in git("ls-tree", "-r", b, "--", "notes").splitlines():
            meta, path = line.split("\t")
            name = Path(path).name
            if not NOTE.search(name):
                continue
            if name.startswith("review_"):
                reviews.setdefault(CUT.sub("", name[7:]).lower(), set()).add(name)
            else:
                found.setdefault(path, {}).setdefault(meta.split()[2], b)  # blob -> most preferred branch that holds it
    rows = []
    for path, blobs in found.items():
        best = max(((git("log", "-1", "--format=%ct %cs", b, "--", path).split(), b) for b in blobs.values()),
                   key=lambda x: (int(x[0][0]), -branches.index(x[1])))
        (_, day), b = best
        text = git("show", f"{b}:{path}")
        title = next((x.lstrip("# ").strip() for x in text.splitlines() if x.startswith("#")), "")
        study = CUT.sub("", Path(path).name)
        rows.append((study, day, b, path, str(len(reviews.get(study.lower(), ()))), title.replace("\t", " ")[:220]))
    rows.sort(key=lambda r: (r[1], r[0]), reverse=True)
    out = ROOT / "notes" / "REGISTRY.tsv"
    out.write_text("study\tlast_change\tbranch\tnote\treviews\ttitle\n" + "".join("\t".join(r) + "\n" for r in rows))
    print(f"{len(rows)} results notes -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
