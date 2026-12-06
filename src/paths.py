"""All file locations of the project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

QUESTION_BANK_PATH = DATA_DIR / "knowledge" / "question_bank.json"
ORIGINAL_CATALOGUE_PATH = DATA_DIR / "catalogue" / "automotive_faults_aktc_obike_et_al.json"
EXPANDED_CATALOGUE_PATH = DATA_DIR / "catalogue" / "automotive_faults_synthetic.json"

RANDOM_FOREST_DIR = ROOT / "artifacts" / "random_forest"
