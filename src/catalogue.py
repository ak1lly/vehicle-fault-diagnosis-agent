"""The narrative fault catalogue: a reference, not training data."""

import json
from pathlib import Path

from src.paths import ORIGINAL_CATALOGUE_PATH

# Catalogue wording that corresponds to a question id. Used to audit coverage.
DATASET_SYMPTOMS = {
    "Engine cranks slowly": "slow_cranking",
    "Clicking sound when starting": "clicking",
    "Clicking sound when key is turned": "clicking",
    "Battery warning light on": "charging_warning",
    "Dim headlights": "dim_headlights",
    "Engine does not crank": "no_crank",
    "Spongy brake pedal": "soft_pedal",
    "Soft brake pedal": "soft_pedal",
    "Brake fluid leaks": "visible_brake_leak",
    "Brake pedal pulsation": "pedal_pulsation",
    "Engine overheating": "engine_overheating",
    "Erratic shifting": "shifting_issues",
    "Transmission slipping": "transmission_slipping",
}

# Catalogue subcategories the hand-written rules were based on.
SOURCE_SUBCATEGORIES = {
    "electrical": ("Battery Replacement", "Charging System", "Starter Motor"),
    "brakes": ("Brake Master Cylinder", "Brake Pad", "Brake Rotor", "Brake Hose"),
    "cooling": ("Coolant/Antifreeze", "Engine Cooling System", "Radiator/Cooling Fan"),
    "transmission": ("Transmission Fluid", "Transmission Filter", "Transmission Solenoid"),
}


def read_catalogue(path: Path = ORIGINAL_CATALOGUE_PATH) -> list[dict]:
    """Load a catalogue file."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def validate_catalogue() -> list[str]:
    """
    Purpose: Check the wording and subcategories we rely on are still in the catalogue.
    Args:    None.
    Returns: Report lines to print.
    """
    records = read_catalogue()
    recorded = {symptom for entry in records for symptom in entry.get("symptoms", [])}
    names = {entry["subcategory"] for entry in records}

    found = sum(symptom in recorded for symptom in DATASET_SYMPTOMS)
    report = [
        f"Loaded {len(records)} catalogue entries",
        f"{found} / {len(DATASET_SYMPTOMS)} mapped source descriptions present",
    ]

    for system, sources in SOURCE_SUBCATEGORIES.items():
        missing = [name for name in sources if name not in names]
        status = f"missing {', '.join(missing)}" if missing else "source names found"
        report.append(f"{system}: {status}")

    return report
