"""Dataset-grounded automotive fault Bayesian network with exact inference.

The JSON provides relationships, NOT fault prevalence or observation frequencies.
The prior and noisy-OR parameters are explicit illustrative assumptions.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "automotive_faults_aktc_obike_et_al.json"

# Explicit, reviewable selections from the dataset. The Charging System entry
# provides an alternator-related diagnostic route but is NOT a measured class.
FAULT_SOURCE_ENTRIES = {
    "battery": "Battery Replacement",
    "alternator": "Charging System",
    "starter": "Starter Motor",
}

# Only normalize variants confirmed in the selected records. This is an
# explicit mapping, not a fuzzy-string or undocumented semantic guess.
SYMPTOM_ALIASES = {
    "Engine cranks slowly": "slow_cranking",
    "Clicking sound when starting": "clicking_when_starting",
    "Battery warning light on": "battery_warning_light",
    "Dim headlights": "dim_headlights",
    "Engine does not crank": "engine_does_not_crank",
    "Clicking sound when key is turned": "clicking_when_starting",
}

# All numbers below are HYPOTHETICAL, not learned from the dataset.
DEFAULT_PRIORS = {"battery": 0.10, "alternator": 0.05, "starter": 0.07}
DEFAULT_EDGE_STRENGTH = 0.80
DEFAULT_LEAK = 0.02


@dataclass(frozen=True)
class DiagnosticResult:
    fault_probabilities: dict[str, float]
    joint_fault_probabilities: dict[tuple[bool, ...], float]


class AutomotiveBayesianNetwork:
    """Three independent fault roots and symptom children with noisy-OR CPTs."""

    def __init__(
        self,
        dataset_path: str | Path = DATASET_PATH,
        priors: Mapping[str, float] | None = None,
        edge_strength: float = DEFAULT_EDGE_STRENGTH,
        leak: float = DEFAULT_LEAK,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        with self.dataset_path.open(encoding="utf-8") as handle:
            records = json.load(handle)
        if not isinstance(records, list):
            raise ValueError("Expected dataset to be a JSON list")

        electrical = [r for r in records if r.get("category") == "Electrical System"]
        by_subcategory = {}
        for r in electrical:
            name = r.get("subcategory")
            if name in by_subcategory:
                raise ValueError(f"Duplicate electrical subcategory: {name}")
            by_subcategory[name] = r

        self.faults = tuple(FAULT_SOURCE_ENTRIES)
        self.parents: dict[str, set[str]] = {}
        self.sources: dict[str, str] = {}
        for fault, subcategory in FAULT_SOURCE_ENTRIES.items():
            if subcategory not in by_subcategory:
                raise ValueError(f"Missing required dataset entry: {subcategory}")
            entry = by_subcategory[subcategory]
            self.sources[fault] = subcategory
            for raw_symptom in entry.get("symptoms", []):
                if raw_symptom not in SYMPTOM_ALIASES:
                    raise ValueError(f"Unmapped symptom in {subcategory}: {raw_symptom}")
                normalized = SYMPTOM_ALIASES[raw_symptom]
                self.parents.setdefault(normalized, set()).add(fault)
        self.symptoms = tuple(sorted(self.parents))
        self.parents = {s: tuple(f for f in self.faults if f in parents)
                        for s, parents in self.parents.items()}

        self.priors = dict(DEFAULT_PRIORS if priors is None else priors)
        if set(self.priors) != set(self.faults):
            raise ValueError("Provide a prior for each and only each modelled fault")
        for name, p in self.priors.items():
            self._validate_probability(p, f"prior {name}")
        self._validate_probability(edge_strength, "edge_strength")
        self._validate_probability(leak, "leak")
        self.edge_strength = edge_strength
        self.leak = leak
        self.cpts = self._build_cpts()

    @staticmethod
    def _validate_probability(p: float, label: str) -> None:
        if not isinstance(p, (int, float)) or not 0 <= p <= 1:
            raise ValueError(f"{label} must be a probability in [0, 1]")

    def _build_cpts(self) -> dict[str, dict[tuple[bool, ...], float]]:
        tables = {}
        for symptom, parents in self.parents.items():
            table = {}
            for values in product((False, True), repeat=len(parents)):
                active_count = sum(values)
                # Noisy-OR, with uniform assumed influence per linked fault.
                table[values] = 1 - (1 - self.leak) * (1 - self.edge_strength) ** active_count
            tables[symptom] = table
        return tables

    def probability_symptom(self, symptom: str, fault_states: Mapping[str, bool]) -> float:
        """P(symptom=True | fault assignments)."""
        parents = self.parents[symptom]
        return self.cpts[symptom][tuple(fault_states[f] for f in parents)]

    def infer(self, evidence: Mapping[str, bool]) -> DiagnosticResult:
        """Exact posterior by enumerating all 2^3 fault configurations.

        Missing evidence is unobserved (marginalized), not False.
        Faults may co-occur; resulting marginals need not sum to 1.
        """
        for symptom, value in evidence.items():
            if symptom not in self.parents:
                raise ValueError(f"Unknown symptom: {symptom}")
            if type(value) is not bool:
                raise ValueError(f"Evidence for {symptom} must be True/False; omit unknowns")

        unnormalized = {}
        for states in product((False, True), repeat=len(self.faults)):
            faults = dict(zip(self.faults, states))
            probability = 1.0
            for name in self.faults:
                p = self.priors[name]
                probability *= p if faults[name] else (1 - p)
            for symptom, observed in evidence.items():
                p_true = self.probability_symptom(symptom, faults)
                probability *= p_true if observed else (1 - p_true)
            unnormalized[states] = probability

        total = sum(unnormalized.values())
        if total == 0:
            raise ValueError("Evidence has zero likelihood under this model")
        joint = {states: value / total for states, value in unnormalized.items()}
        marginal = {
            name: sum(p for states, p in joint.items() if states[i])
            for i, name in enumerate(self.faults)
        }
        return DiagnosticResult(marginal, joint)

    def sample_case(self, rng: random.Random) -> tuple[dict[str, bool], dict[str, bool]]:
        """Sample from ASSUMED model, not an empirical diagnostic observation."""
        faults = {f: rng.random() < self.priors[f] for f in self.faults}
        symptoms = {s: rng.random() < self.probability_symptom(s, faults)
                    for s in self.symptoms}
        return faults, symptoms

    def generate_cases(self, path: str | Path, n: int, seed: int = 42) -> None:
        """Write synthetic multi-label ground truth and complete symptoms as CSV."""
        if n < 1:
            raise ValueError("n must be positive")
        rng = random.Random(seed)
        with Path(path).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[f"fault_{f}" for f in self.faults]
                                    + list(self.symptoms))
            writer.writeheader()
            for _ in range(n):
                faults, symptoms = self.sample_case(rng)
                row = {f"fault_{f}": int(v) for f, v in faults.items()}
                row.update({s: int(v) for s, v in symptoms.items()})
                writer.writerow(row)

    def network_edges(self) -> list[tuple[str, str]]:
        return [(parent, symptom) for symptom, parents in self.parents.items()
                for parent in parents]



# User-facing labels are presentation text; model variables remain dataset-derived.
QUESTION_LABELS = {
    "slow_cranking": "Does the engine crank slowly?",
    "clicking_when_starting": "Do you hear clicking when trying to start the engine?",
    "battery_warning_light": "Is the battery warning light on?",
    "dim_headlights": "Are the headlights dim?",
    "engine_does_not_crank": "Does the engine fail to crank at all?",
}


def ask_question(question: str, input_fn=input, print_fn=print) -> bool | None:
    """Read yes/no/unknown, reprompting on invalid input."""
    while True:
        answer = input_fn(f"{question} [y/n/u]: ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        if answer in ("u", "unknown", "", "skip", "s"):
            return None
        print_fn("Please enter y (yes), n (no), or u (unknown/skip).")


def questionnaire(model: AutomotiveBayesianNetwork, input_fn=input, print_fn=print) -> dict[str, bool]:
    """Ask only about symptoms in the loaded network; omit unanswered symptoms."""
    print_fn("\nAUTOMOTIVE FAULT DIAGNOSIS — ELECTRICAL / STARTING SYSTEM")
    print_fn("Answer y=yes, n=no, u=unknown (or press Enter to skip).")
    evidence: dict[str, bool] = {}
    for index, symptom in enumerate(model.symptoms, start=1):
        question = QUESTION_LABELS.get(symptom, symptom.replace("_", " ").capitalize() + "?")
        response = ask_question(f"{index}/{len(model.symptoms)}. {question}", input_fn, print_fn)
        if response is not None:
            evidence[symptom] = response
    return evidence


def display_diagnosis(model: AutomotiveBayesianNetwork, evidence: Mapping[str, bool], print_fn=print) -> None:
    posterior = model.infer(evidence).fault_probabilities
    print_fn("\n--- DIAGNOSIS ---")
    print_fn(f"Observed symptoms: {len(evidence)} / {len(model.symptoms)}")
    for fault, probability in sorted(posterior.items(), key=lambda item: -item[1]):
        print_fn(f"  {fault.capitalize():12} {probability:7.2%}")
    print_fn("Note: These are model estimates based on assumed probabilities, not verified failure rates.")
    print_fn("Multiple faults may coexist; percentages need not sum to 100%.")
    if not evidence:
        print_fn("No symptoms provided: the results equal the assumed prior probabilities.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset-grounded Bayesian auto fault diagnosis")
    parser.add_argument("--dataset", default=str(DATASET_PATH))
    parser.add_argument("--interactive", action="store_true", help="Ask symptom questions interactively")
    parser.add_argument("--present", nargs="*", default=[], metavar="SYMPTOM")
    parser.add_argument("--absent", nargs="*", default=[], metavar="SYMPTOM")
    parser.add_argument("--generate", type=int, metavar="N", help="Generate N synthetic cases")
    parser.add_argument("--output", default="synthetic_cases.csv")
    args = parser.parse_args()

    model = AutomotiveBayesianNetwork(args.dataset)
    evidence = {s: True for s in args.present}
    if set(args.present) & set(args.absent):
        parser.error("A symptom cannot be both present and absent")
    evidence.update({s: False for s in args.absent})

    print("Dataset-based fault-to-symptom edges:")
    for symptom in model.symptoms:
        print(f"  {', '.join(model.parents[symptom])} -> {symptom}")
    print("\nIllustrative priors (NOT estimated from dataset):", model.priors)
    print(f"Illustrative parameters: edge_strength={model.edge_strength}, "
          f"leak={model.leak}")

    # No flags: default to an interactive questionnaire. Explicit flags keep
    # the original noninteractive workflow for scripts and automated tests.
    should_ask = args.interactive or (not args.present and not args.absent and args.generate is None)
    if should_ask:
        try:
            evidence = questionnaire(model)
        except (EOFError, KeyboardInterrupt):
            print("\nQuestionnaire cancelled.")
            return

    print("\nEvidence:", evidence or "(none)")
    display_diagnosis(model, evidence)

    if args.generate is not None:
        model.generate_cases(args.output, args.generate)
        print(f"\nWrote {args.generate} synthetic cases to {args.output}")


if __name__ == "__main__":
    main()
