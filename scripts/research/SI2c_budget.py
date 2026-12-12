"""GPU-hour guard for SI2c: SI2's guard (scripts/research/SI2_budget.py, frozen) counting jobs named "SI2c-" from
2026-12-12, against the 2.5 GPU-hours left of the SI2 ledger cap (3.3, of which SI2 used 0.80).

    python scripts/research/SI2c_budget.py --next-est-h 0.25
"""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("SI2_budget", Path(__file__).with_name("SI2_budget.py"))
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
B.PREFIX = "SI2c-"

if __name__ == "__main__":
    B.main(["--cap", "2.5", "--since", "2026-12-12"] + sys.argv[1:])
