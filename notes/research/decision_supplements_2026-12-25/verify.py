"""Verify all distributed files, then run the independent CPU replays."""
import hashlib
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Run with assertions enabled.")
for row in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = row.split("  ", 1)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Checksum mismatch in {name}")
for folder, script in (("order", "verify.py"), ("readouts", "check.py"), ("house", "verify.py")):
    subprocess.run([sys.executable, "-B", script], cwd=root / folder, check=True)
