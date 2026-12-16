"""Absolute project paths, so code works no matter which folder it is run from.

    from synthetic_electorate.paths import INTERIM
    df = pd.read_parquet(INTERIM / "cis_3584.parquet")
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # synthetic-electorate-es/  (src/synthetic_electorate/paths.py)

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
OUTPUTS = DATA / "outputs"
