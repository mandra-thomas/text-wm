"""Replay the presentation results into a fresh directory and compare every regenerated table."""
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = ("analyze.py", "pair.py", "mass_check.py", "sensitivity.py")
INPUTS = ("inputs.csv.gz", "top_inputs.csv", "neutral_inputs.csv")
DERIVED = ("families", "geometry", "mass", "values", "unstated", "shared", "penalties", "rounded",
           "segments", "precision", "utilities", "neutral_comparison", "top_tokens", "coverage")


def compare(actual, expected):
    with actual.open() as a, expected.open() as b:
        for i,(left,right) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True)):
            for x,y in zip(left,right,strict=True):
                if x!=y:
                    assert i and math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-11), (actual,i,x,y)


def run(*args, cwd):
    subprocess.run([sys.executable, "-B", *map(str,args)], cwd=cwd, check=True)


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    for name in (*SCRIPTS,*INPUTS):
        shutil.copyfile(HERE/"archived"/name, out/name)
    for entry in ("analyze.py", "sensitivity.py", "mass_check.py"):
        run(entry,cwd=out)
    for name in DERIVED:
        compare(out/(name+".csv"), HERE/"archived"/(name+".csv"))
    run(HERE/"robustness.py",out/"families.csv",out/"heldout",cwd=out)
    for reference in sorted((HERE/"heldout").glob("*.csv")):
        compare(out/"heldout"/reference.name,reference)
    run(HERE/"figures.py",out/"values.csv",out/"heldout/absolute.csv",out/"figures",cwd=out)
    print("Presentation score, decision, transfer and uncertainty tables reproduced.",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
