"""Command line interface of the Vehicle Fault Diagnosis Agent.

    python main.py [--domain electrical]
    python main.py --domain brakes --generate 100 --output simulated_cases.csv
    python main.py --validate-dataset
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from random import Random

from src import service
from src.catalogue import validate_catalogue
from src.models.bayesian_network import NETWORK
from src.models.rule_based import follow_flowchart
from src.question_bank import get_questions, observation_ids, questions_of_kind, system_names
from src.schema import DiagnosisRequest, DiagnosisResponse, build_request

MODEL_COLUMNS = (("bayesian", "BAYESIAN"), ("random_forest", "FOREST"), ("rule_based", "RULE SCORE"))


def ask(message: str) -> str:
    """
    Purpose: Prompt until the user gives a valid answer.
    Args:    message: Question to show.
    Returns: "yes", "no" or "unknown" (also for an empty reply).
    """
    replies = {"y": "yes", "yes": "yes", "n": "no", "no": "no",
               "u": "unknown", "unknown": "unknown", "": "unknown"}

    while True:
        reply = input(f"{message} [y/n/u]: ").strip().lower()
        if reply in replies:
            return replies[reply]
        print("Please type y, n, or u (unknown).")


def choose_system() -> str:
    """
    Purpose: Let the user pick a vehicle system from a numbered menu.
    Args:    None.
    Returns: The chosen system name.
    """
    names = system_names()
    print("\nChoose system:")
    for number, name in enumerate(names, 1):
        print(f" {number}. {name.title()}")

    while True:
        reply = input(f"Select system [1-{len(names)}]: ").strip()
        if reply.isdigit() and 1 <= int(reply) <= len(names):
            return names[int(reply) - 1]
        print("Invalid selection.")


def collect_request(system: str) -> DiagnosisRequest:
    """
    Purpose: Ask every symptom question, then only the inspection checks the flowchart needs. An
             unknown check ends the questioning.
    Args:    system: Vehicle system name.
    Returns: The collected DiagnosisRequest.
    """
    questions = get_questions(system)
    print(f"\n{system.upper()}: SYMPTOMS")
    answers = {q["id"]: ask(q["text"]) for q in questions_of_kind(system, "symptom")}

    print("\nINSPECTION FINDINGS (flowchart guided)")
    while True:
        request = build_request(system, answers)
        next_check = follow_flowchart(request).next_check

        if next_check is None or answers.get(next_check) == "unknown":
            return request
        answers[next_check] = ask(questions[next_check]["text"])


def print_report(response: DiagnosisResponse) -> None:
    """
    Purpose: Print the comparison table, rule explanations and flowchart outcome.
    Args:    response: Results of all models.
    Returns: None.
    """
    results, flow = response.results, response.flowchart
    scores = {name: result.scores() for name, result in results.items()}

    print(f"\n{'=' * 70}\n{response.system.upper()}: COMPARATIVE DIAGNOSIS\n{'=' * 70}")
    print(f"{'FAULT':<28}" + "".join(f"{title:>14}" for _, title in MODEL_COLUMNS))

    for fault in scores["bayesian"]:
        print(
            f"{fault.replace('_', ' '):<28}"
            f"{scores['bayesian'][fault]:>14.1%}"
            f"{scores['random_forest'][fault]:>14.1%}"
            f"{scores['rule_based'][fault]:>+14.0f}"
        )

    print("\nRULE EXPLANATIONS")
    for prediction in results["rule_based"].ranking:
        if prediction.explanation:
            reasons = "; ".join(prediction.explanation)
            print(f"  {prediction.fault} ({prediction.score:+.0f}): {reasons}")

    print("\nFLOWCHART TRACE")
    print("  " + (" -> ".join(flow.trace) if flow.trace else "No completed tests"))
    if flow.action is not None:
        print("  Suggested action:", flow.action)
    elif flow.next_check is not None:
        question = get_questions(response.system)[flow.next_check]
        print("  Next suggested check:", question["text"])

    print(f"\nRandom Forest: {results['random_forest'].note}.")
    print("Bayesian percentages are assumption-based, not measured failure rates.")
    print("Rule scores are heuristic points, not probabilities.")
    print("Educational prototype; confirm diagnoses before any repair.")


def generate_cases(system: str, count: int, output: Path) -> None:
    """
    Purpose: Write fully observed simulated cases to a CSV file.
    Args:    system: Vehicle system name. count: Number of cases. output: Destination file.
    Returns: None.
    """
    rng = Random(42)
    faults = list(NETWORK.graph[system])
    symptoms = sorted(observation_ids(system))
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["domain", *faults, *symptoms])
        writer.writeheader()

        for _ in range(count):
            present, observed = NETWORK.sample_case(system, rng)
            values = {key: int(value) for key, value in {**present, **observed}.items()}
            writer.writerow({"domain": system, **values})

    print(f"Wrote {count} synthetic cases to {output}")


def parse_arguments() -> argparse.Namespace:
    """
    Purpose: Define and read the command line options.
    Args:    None.
    Returns: Parsed options.
    """
    parser = argparse.ArgumentParser(description="Vehicle Fault Diagnosis Agent")
    parser.add_argument("--domain", choices=system_names(), help="vehicle system")
    parser.add_argument("--generate", type=int, metavar="N", help="generate N simulated cases")
    parser.add_argument("--output", type=Path, default=Path("simulated_cases.csv"))
    parser.add_argument("--validate-dataset", action="store_true", help="audit the catalogue")
    arguments = parser.parse_args()

    if arguments.generate is not None and arguments.generate < 1:
        parser.error("--generate must be positive")

    return arguments


def main() -> None:
    """
    Purpose: Run the requested command line action.
    Args:    None.
    Returns: None.
    """
    arguments = parse_arguments()

    if arguments.validate_dataset:
        print("\n".join(validate_catalogue()))
        return

    system = arguments.domain or choose_system()

    if arguments.generate is not None:
        generate_cases(system, arguments.generate, arguments.output)
        return

    print_report(service.diagnose(collect_request(system)))


if __name__ == "__main__":
    main()
