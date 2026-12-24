"""Goal-free poster screening only. No automatic stage promotion."""
import argparse
import json
from pathlib import Path
import signal

from .design import write_manifest
from .run import PASSES, score, base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("manifest", "score", "admit-technical", "fit", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        if name in ("score", "fit", "analyze"):
            p.add_argument("--technical-sha256", required=name != "score")
        if name == "score":
            p.add_argument("--stage", choices=("technical", "development"), required=True)
            p.add_argument("--pass-id", choices=PASSES, required=True)
            p.add_argument("--expected-gpu", choices=("H100", "H200"), required=True)
            p.add_argument("--stop-after-one", action="store_true")
        if name == "analyze":
            p.add_argument("--maps-sha256", required=True)
    args = parser.parse_args()
    root = args.root
    if args.command == "manifest":
        print(json.dumps(write_manifest(root)))
        return 0
    if args.command == "score":
        stop = []
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.append(True))
        return score(root, args.stage, args.pass_id, args.expected_gpu, args.technical_sha256,
                     args.stop_after_one, interrupt=lambda: bool(stop))
    from . import release
    if args.command == "admit-technical":
        ok, name = release.admit(root), "technical/gate.json"
    elif args.command == "fit":
        ok, name = release.fit(root, args.technical_sha256), "calibration/maps.json"
    else:
        ok, name = release.analyze(root, args.technical_sha256, args.maps_sha256), "practice/gate.json"
    print(json.dumps({"pass": ok, "file": name, "sha256": base._digest(root / name)}))
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main())
