"""Role-specific commands. External custodians record and supply each SHA-256."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    sub = p.add_subparsers(dest="command", required=True)
    project = sub.add_parser("project", allow_abbrev=False)
    project.add_argument("--dspa", type=Path, required=True)
    project.add_argument("--excluded", type=Path, required=True)
    predict = sub.add_parser("predict", allow_abbrev=False)
    predict.add_argument("phase", choices=("blind", "neutral", "current"))
    evaluate = sub.add_parser("evaluate", allow_abbrev=False)
    planted = sub.add_parser("planted", allow_abbrev=False)
    for cmd in (project, predict, evaluate, planted):
        cmd.add_argument("--out", type=Path, required=True)
    for cmd, keys in ((predict, ("fit", "view")), (evaluate, ("current", "outcomes"))):
        for name in keys:
            cmd.add_argument("--"+name, nargs=2, required=True, metavar=("PATH", "SHA256"))
        cmd.add_argument("--previous", nargs=2, metavar=("PATH", "SHA256"), action="append", default=[])
    evaluate.add_argument("--fit-sha", required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.is_symlink():
        p.error("output must be a fresh path")
    if args.command == "project":
        from .project import archive, write_panels
        print(json.dumps(write_panels(args.out, *archive(args.dspa, args.excluded)), sort_keys=True))
    elif args.command == "predict":
        from .predict import commit
        print(commit(args.phase, args.fit, args.view, args.previous, args.out))
    elif args.command == "evaluate":
        from .evaluate import analyze
        result = analyze(args.current, args.outcomes, args.fit_sha, args.previous, args.out)
        print(json.dumps({"synthetic": result["synthetic"], "verified": result["pins"]}))
    else:
        from .planted import run
        print(json.dumps(run(args.out)["pins"], sort_keys=True))


if __name__ == "__main__":
    main()
