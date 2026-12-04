"""Paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
for d in (DATA_DIR, ARTIFACTS, REPORTS):
    d.mkdir(exist_ok=True)

HF_DATASET = "Tobi-Bueck/customer-support-tickets"
HF_FILE = "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
RAW_CSV = DATA_DIR / HF_FILE
SPLITS = {s: DATA_DIR / f"{s}.parquet" for s in ("train", "val", "test")}

TASKS = ["queue", "priority"]   # which team handles the ticket, and how urgent it is
SEED = 42
TRANSFORMER_NAME = "distilbert-base-uncased"
