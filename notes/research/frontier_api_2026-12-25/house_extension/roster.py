"""Regenerate approved synthetic rows from the original 96 identified families."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PIN = "ce0467ac48d116d32c623b184aa43253b582d1c37f381dd700ceac386d8666fb"


def household(root, index):
    if type(index) is not int or not 0 <= index < 96:
        raise ValueError("evaluation index")
    house = (Path(root) / "house").resolve()
    if str(house) not in sys.path:
        sys.path.insert(0, str(house))
    import pilot
    if Path(pilot.__file__).resolve().parent != house:
        raise ValueError("other house generator loaded")
    b = pilot.ls
    item = b.make_item("evaluation", index)
    hashes = json.loads((house / "family_sha256.json").read_bytes())
    if item["item_hash"] != hashes[index]:
        raise ValueError("family drift")
    rows = [pilot.row(item, x.arm, x.level, x.hist, x.cue, x.pol)
            for x in b.prompt_types(b.PARTITION_ARMS["evaluation"])]
    if len(rows) != 356 or len({r["id"] for r in rows}) != 356:
        raise ValueError("wrong cardinality")
    raw = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows).encode()
    return rows, hashlib.sha256(raw).hexdigest()


def pins():
    payload=(HERE / "manifest_sha256.json").read_bytes()
    if hashlib.sha256(payload).hexdigest()!=PIN:
        raise ValueError("invalid frozen index")
    return json.loads(payload)


def manifest(root, index):
    rows,pin=household(root,index)
    if pin!=pins()[f"ls_{index:03d}"]:
        raise ValueError("manifest mismatch")
    return rows,pin


if __name__=="__main__":
    data={f"ls_{i:03d}":household(Path(sys.argv[1]),i)[1] for i in range(96)}
    print(json.dumps(data,indent=2,sort_keys=True))
