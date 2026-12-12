"""GPU-hour guard for SIcal: SI2's guard (scripts/research/SI2_budget.py, frozen) counting jobs named "SIcal-" from
2026-12-12, against SIcal's ledger cap of 3.0 GPU-hours.

    python scripts/research/SIcal_budget.py --next-est-h 0.25
"""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("SI2_budget", Path(__file__).with_name("SI2_budget.py"))
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
B.PREFIX = "SIcal-"

if __name__ == "__main__":
    B.main(["--cap", "3.0", "--since", "2026-12-12"] + sys.argv[1:])
