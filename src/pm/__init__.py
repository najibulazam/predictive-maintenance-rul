"""Industrial Predictive Maintenance & RUL prediction library."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

import os

# CPU cap: default 4 worker threads/processes so a laptop (e.g. Ryzen 5 5500U, 6C/12T)
# stays cool and responsive. Override with the PM_N_JOBS environment variable.
N_JOBS = int(os.environ.get("PM_N_JOBS", "4"))
