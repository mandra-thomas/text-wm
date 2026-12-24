"""Command line for independently recorded design, acquisition, lock and release hashes."""
import argparse
from pathlib import Path
import re

from wf.research.adr import params
from . import design, pipeline, views


def source_manifest(snapshot, model, manifest_sha, out):
    """Verify the sealed archive manifest and original bytes, then extract the loader's input inventory."""
    snapshot = Path(snapshot)
    external = snapshot / "SHA256SUMS"
    if design.digest(external) != manifest_sha:
        raise ValueError("unrecognized archive manifest digest")
    entries = {}
    prefix = "scores/" + model + "/"
    for line in external.read_text().splitlines():
        h, name = line.split("  ", 1)
        if (not re.fullmatch("[a-f0-9]{64}", h) or not name.startswith(prefix)
                or ".." in Path(name).parts or name != str(Path(name))):
            raise ValueError("malformed sealed file record")
        key = name[len(prefix):]
        if key in entries:
            raise ValueError("duplicate archive path")
        entries[key] = h
    inventory = views.inventory(snapshot/"scores", model)
    timings = {k.replace("run_meta.json", "timing.jsonl") for k in inventory if k.endswith("/run_meta.json")}
    if set(entries) != set(inventory) | timings:
        raise ValueError("unrecognized sealed file set")
    for name, h in entries.items():
        p = snapshot / "scores" / model / name
        if p.is_symlink() or design.digest(p) != h:
            raise ValueError("source file differs from sealed receipt")
    if any(entries[name] != h for name, h in inventory.items()):
        raise ValueError("source changed during inventory")
    design.save(out, inventory)
    return design.digest(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    cmds = ap.add_subparsers(dest="action", required=True)
    p = cmds.add_parser("prepare")
    p.add_argument("design_dir", type=Path)
    p = cmds.add_parser("inventory")
    p.add_argument("snapshot", type=Path)
    p.add_argument("model", choices=params.MODELS)
    p.add_argument("manifest_sha")
    p.add_argument("out", type=Path)
    p = cmds.add_parser("lock")
    p.add_argument("root", type=Path)
    p.add_argument("model", choices=params.MODELS)
    p.add_argument("design_dir", type=Path)
    p.add_argument("design_sha")
    p.add_argument("inventory", type=Path)
    p.add_argument("inventory_sha")
    p.add_argument("lock_dir", type=Path)
    p = cmds.add_parser("release")
    p.add_argument("root", type=Path)
    p.add_argument("design_dir", type=Path)
    p.add_argument("lock_dir", type=Path)
    p.add_argument("status_sha")
    p.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    if args.action == "prepare":
        print(*design.prepare(args.design_dir))
    elif args.action == "inventory":
        print(source_manifest(args.snapshot, args.model, args.manifest_sha, args.out))
    elif args.action == "lock":
        print(pipeline.lock(args.root, args.model, args.design_dir, args.design_sha,
                            args.inventory, args.inventory_sha, args.lock_dir))
    elif args.action == "release":
        print(pipeline.release(args.root, args.design_dir, args.lock_dir, args.status_sha, args.out))


if __name__ == "__main__":
    main()
