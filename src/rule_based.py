"""Transparent four-system automotive rule-based diagnostic agent.

Rules/decision sequences are educational adaptations of the supplied flowcharts.
They are NOT validated automotive repair instructions. No probabilities are produced.
Run: python src/rule_based.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Mapping

# Canonical observations and fault labels match the four-system Bayesian model.
DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "automotive_faults_aktc_obike_et_al.json"

DOMAINS = {
    "electrical": {
        "battery": ("slow_cranking", "clicking", "dim_headlights", "low_battery_voltage"),
        "alternator": ("charging_warning", "dim_headlights", "low_battery_voltage", "low_alternator_output"),
        "starter": ("clicking", "no_crank", "faulty_solenoid"),
        "fuse": ("no_crank",),
    },
    "brakes": {
        "brake_fluid_leak": ("soft_pedal", "visible_brake_leak", "low_brake_fluid"),
        "worn_pads": ("brake_noise", "worn_pads_or_rotors"),
        "damaged_rotors": ("brake_noise", "pedal_pulsation", "worn_pads_or_rotors"),
        "master_cylinder": ("soft_pedal", "visible_brake_leak", "low_brake_fluid", "master_cylinder_test_faulty"),
        "abs_fault": ("abs_warning",),
    },
    "cooling": {
        "coolant_loss": ("engine_overheating", "low_coolant_level", "coolant_leak"),
        "fan_fault": ("engine_overheating", "fan_not_operating"),
        "thermostat_fault": ("engine_overheating", "thermostat_stuck"),
        "radiator_fault": ("engine_overheating", "radiator_blocked"),
        "head_gasket_fault": ("engine_overheating", "head_gasket_signs"),
    },
    "transmission": {
        "low_transmission_fluid": ("transmission_slipping", "low_transmission_fluid_test"),
        "contaminated_fluid": ("transmission_slipping", "contaminated_fluid_test"),
        "internal_wear": ("transmission_slipping", "noisy_transmission", "shifting_issues", "internal_wear_test"),
        "shift_solenoid": ("shifting_issues",),
        "transmission_leak": ("visible_transmission_leak", "low_transmission_fluid_test"),
    },
}

# Tests are weighted more heavily than general symptoms; these are heuristic scores.
TESTS = {
    "low_battery_voltage", "low_alternator_output", "faulty_solenoid",
    "low_brake_fluid", "worn_pads_or_rotors", "master_cylinder_test_faulty",
    "low_coolant_level", "fan_not_operating", "thermostat_stuck",
    "radiator_blocked", "head_gasket_signs", "low_transmission_fluid_test",
    "contaminated_fluid_test", "internal_wear_test",
}

# These flowchart steps have distinct inputs (not all are BN evidence nodes).
QUESTIONS = {
    "terminals_corroded": "Are the battery terminals corroded?",
    "low_battery_voltage": "Is the battery voltage low?",
    "low_alternator_output": "Is the alternator output low?",
    "low_brake_fluid": "Is the brake fluid level low?",
    "visible_brake_leak": "Did the brake fluid leak inspection find a leak?",
    "worn_pads_or_rotors": "Are the brake pads or rotors worn?",
    "master_cylinder_test_faulty": "Is the brake master cylinder faulty on inspection?",
    "low_coolant_level": "Is the coolant level low?",
    "fan_not_operating": "Is the radiator fan not operating?",
    "thermostat_stuck": "Is the thermostat stuck closed?",
    "radiator_blocked": "Is the radiator blocked or damaged?",
    "head_gasket_signs": "Are there indications of head gasket failure?",
    "low_transmission_fluid_test": "Is the transmission fluid level low?",
    "contaminated_fluid_test": "Is the transmission fluid contaminated?",
    "internal_wear_test": "Does inspection show internal transmission wear?",
}

# Each flowchart branch is represented as an explicit rule: symptom/test -> next test/action.
# Each tuple: (question_key, positive_target, negative_target)
# Targets are either another question key or an action key prefixed with '@'.
FLOWS = {
    "electrical": (
        "terminals_corroded", {
            "terminals_corroded": ("@Clean battery terminals", "low_battery_voltage"),
            "low_battery_voltage": ("@Charge or replace battery", "low_alternator_output"),
            "low_alternator_output": ("@Check / replace alternator", "@No further action indicated by this flowchart"),
        }
    ),
    "brakes": (
        "low_brake_fluid", {
            "low_brake_fluid": ("@Refill brake fluid and investigate cause", "visible_brake_leak"),
            "visible_brake_leak": ("@Repair identified brake fluid leak", "worn_pads_or_rotors"),
            "worn_pads_or_rotors": ("@Inspect / replace worn brake pads or rotors", "master_cylinder_test_faulty"),
            "master_cylinder_test_faulty": ("@Inspect / replace faulty master cylinder", "@No further action indicated by this flowchart"),
        }
    ),
    "cooling": (
        "low_coolant_level", {
            "low_coolant_level": ("@Refill coolant and check for leaks", "fan_not_operating"),
            "fan_not_operating": ("@Check fan motor, relay and fuse", "thermostat_stuck"),
            "thermostat_stuck": ("@Inspect / replace thermostat", "radiator_blocked"),
            "radiator_blocked": ("@Clean or replace radiator", "head_gasket_signs"),
            "head_gasket_signs": ("@Investigate / repair head gasket failure", "@No further action indicated by this flowchart"),
        }
    ),
    "transmission": (
        "low_transmission_fluid_test", {
            "low_transmission_fluid_test": ("@Refill transmission fluid and investigate cause", "contaminated_fluid_test"),
            "contaminated_fluid_test": ("@Replace transmission fluid and filter", "internal_wear_test"),
            "internal_wear_test": ("@Investigate internal wear / repair transmission", "@No further action indicated by this flowchart"),
        }
    ),
}

# Selected names genuinely present in the supplied source catalogue. They are
# used to audit coverage; the narrative flowchart rules are still hand curated.
SOURCE_SUBCATEGORIES = {
    "electrical": ("Battery Replacement", "Charging System", "Starter Motor"),
    "brakes": ("Brake Master Cylinder", "Brake Pad", "Brake Rotor", "Brake Hose"),
    "cooling": ("Coolant/Antifreeze", "Engine Cooling System", "Radiator/Cooling Fan"),
    "transmission": ("Transmission Fluid", "Transmission Filter", "Transmission Solenoid"),
}

def validate_catalogue(path: Path = DATASET_PATH) -> dict[str, list[str]]:
    """Report curated dataset subcategories missing from the supplied JSON."""
    with path.open(encoding="utf-8") as file:
        records = json.load(file)
    names = {entry["subcategory"] for entry in records}
    return {domain: [name for name in sources if name not in names]
            for domain, sources in SOURCE_SUBCATEGORIES.items()}


@dataclass(frozen=True)
class FaultResult:
    fault: str
    score: int
    reasons: tuple[str, ...]


def allowed_observations(domain: str) -> set[str]:
    if domain not in DOMAINS:
        raise ValueError(f"Unknown domain: {domain}")
    return {s for symptoms in DOMAINS[domain].values() for s in symptoms}


def score_faults(domain: str, evidence: Mapping[str, bool | None]) -> list[FaultResult]:
    """Independently rank faults using transparent weighted rules (NOT probabilities).

    Present observation -> +1 (symptom) or +3 (diagnostic test).
    Absent observation -> -1. Unknown -> no contribution.
    A matching pair of positive observations -> +1 supporting bonus.
    """
    allowed = allowed_observations(domain)
    if any(k not in allowed for k in evidence):
        raise ValueError("Unknown observation for domain")
    if any(v is not None and type(v) is not bool for v in evidence.values()):
        raise ValueError("Evidence values must be True, False, or None")
    results = []
    for fault, symptoms in DOMAINS[domain].items():
        score, reasons, positives = 0, [], []
        for symptom in symptoms:
            observed = evidence.get(symptom)
            if observed is True:
                points = 3 if symptom in TESTS else 1
                score += points
                reasons.append(f"+{points}: {symptom} present")
                positives.append(symptom)
            elif observed is False:
                score -= 1
                reasons.append(f"-1: {symptom} absent")
        if len(positives) >= 2:
            score += 1
            reasons.append("+1: multiple matching observations")
        results.append(FaultResult(fault, score, tuple(reasons)))
    return sorted(results, key=lambda r: (-r.score, r.fault))


def follow_flowchart(domain: str, evidence: Mapping[str, bool | None]) -> tuple[list[str], str | None, str | None]:
    """Traverse a decision flowchart using known facts.

    Returns (trace, recommended action, next unanswered test).
    Unknown tests never count as negative.
    """
    if domain not in FLOWS:
        raise ValueError(f"Unknown domain: {domain}")
    question, branches = FLOWS[domain]
    trace = []
    while True:
        value = evidence.get(question)
        if value is None:
            return trace, None, question
        if type(value) is not bool:
            raise ValueError(f"Expected boolean for {question}")
        trace.append(f"{question} = {'yes' if value else 'no'}")
        target = branches[question][0 if value else 1]
        if target.startswith("@"):
            return trace, target[1:], None
        question = target


def ask(question: str) -> bool | None:
    while True:
        answer = input(f"{question} [y/n/u]: ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        if answer in ("u", "unknown", ""):
            return None
        print("Please answer y, n, or u (unknown).")


def questionnaire(domain: str) -> None:
    """Collect common Bayesian-compatible symptom keys and follow rule flowchart."""
    evidence: dict[str, bool | None] = {}
    start, branches = FLOWS[domain]
    flow_questions = set(branches) | {"terminals_corroded"}
    symptoms = sorted(allowed_observations(domain) - flow_questions)
    print(f"\n{domain.upper()} — RULE-BASED DIAGNOSIS")
    print("Symptoms (unknown is not interpreted as no):")
    for symptom in symptoms:
        if symptom not in TESTS and symptom not in QUESTIONS:
            evidence[symptom] = ask(symptom.replace('_', ' ').capitalize() + "?")

    print("\nFlowchart-guided checks:")
    while True:
        trace, recommendation, next_question = follow_flowchart(domain, evidence)
        if next_question is None:
            break
        if next_question in evidence and evidence[next_question] is None:
            break  # user explicitly skipped this step: do not treat unknown as no
        evidence[next_question] = ask(QUESTIONS[next_question])
        if evidence[next_question] is None:
            break

    print("\nRANKED CANDIDATE FAULTS (heuristic scores, NOT percentages)")
    ranked = score_faults(domain, {k: v for k, v in evidence.items()
                                   if k in allowed_observations(domain)})
    if all(r.score <= 0 for r in ranked):
        print("Insufficient positive evidence for a confident ranking.")
    for result in ranked:
        print(f"  {result.fault:<28} {result.score:+d}")
        for why in result.reasons:
            print(f"    {why}")
    print("\nFLOWCHART TRACE")
    print("  " + (" -> ".join(trace) if trace else "No tests completed"))
    if recommendation is not None:
        print("Suggested next action from flowchart:", recommendation)
    elif next_question is not None:
        print("Cannot complete flowchart without:", QUESTIONS[next_question])
    print("Educational guidance only; verify findings before servicing a vehicle.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-system automotive rule-based agent")
    parser.add_argument("--domain", choices=sorted(DOMAINS))
    parser.add_argument("--validate-dataset", action="store_true", help="Audit source catalogue names")
    args = parser.parse_args()
    if args.validate_dataset:
        try:
            missing = validate_catalogue()
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot load JSON dataset: {exc}")
        for group, entries in missing.items():
            print(f"{group}: {('missing ' + ', '.join(entries)) if entries else 'source names found'}")
        return
    domain = args.domain
    if not domain:
        choices = list(DOMAINS)
        for i, name in enumerate(choices, 1):
            print(f"{i}. {name.title()}")
        while True:
            choice = input("Choose subsystem [1-4]: ").strip()
            if choice in {str(i) for i in range(1, 5)}:
                domain = choices[int(choice) - 1]
                break
            print("Enter a number 1-4.")
    questionnaire(domain)


if __name__ == "__main__":
    main()
