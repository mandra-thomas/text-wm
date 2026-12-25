"""Run all checks from the standalone public inputs. No model is used."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    for script in ("order_only/simulate.py", "order_only/reproduce.py",
                   "order_only/chain_check.py", "ordering/check.py",
                   "ordering/bootstrap_limit.py"):
        print(script, flush=True)
        subprocess.run([sys.executable, "-B", str(Path(__file__).parent / script)], check=True)
