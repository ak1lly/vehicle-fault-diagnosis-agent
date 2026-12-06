"""Bayesian network: independent faults, noisy-OR symptoms, exact enumeration.

The probabilities are assumptions, not measured failure rates.
"""

from itertools import product

from src.question_bank import SYSTEMS
from src.schema import DiagnosisRequest, FaultPrediction, ModelResult

DEFAULT_PRIOR = 0.08
DEFAULT_LINK_STRENGTH = 0.80
DEFAULT_LEAK = 0.02


class AutomotiveBayes:
    """The network for all vehicle systems."""

    def __init__(self, prior=DEFAULT_PRIOR, link_strength=DEFAULT_LINK_STRENGTH, leak=DEFAULT_LEAK):
        """
        Purpose: Build the fault-to-symptom edges and probability tables.
        Args:    prior: chance of a fault. link_strength: chance a fault shows a symptom.
                 leak: chance a symptom appears with no fault.
        Returns: None.
        """
        self.graph = {name: system["faults"] for name, system in SYSTEMS.items()}
        self.priors = {fault: prior for faults in self.graph.values() for fault in faults}
        self.leak = leak
        self.link_strength = link_strength
        self.parents = {}
        self.domain_of_symptom = {}

        for system, faults in self.graph.items():
            for fault, symptoms in faults.items():
                for symptom in symptoms:
                    self.parents.setdefault(symptom, []).append(fault)
                    self.domain_of_symptom[symptom] = system

        self.cpts = self.build_cpts()

    def build_cpts(self) -> dict:
        """
        Purpose: Compute each symptom's conditional probability table (noisy-OR).
        Args:    None.
        Returns: symptom -> {parent fault states -> probability the symptom is present}.
        """
        cpts = {}
        for symptom, parents in self.parents.items():
            table = {}
            for state in product((False, True), repeat=len(parents)):
                p_false = 1.0 - self.leak
                for active in state:
                    if active:
                        p_false *= 1 - self.link_strength
                table[state] = 1.0 - p_false
            cpts[symptom] = table

        return cpts

    def symptom_probability(self, symptom: str, assignment: dict) -> float:
        """P(symptom present) for a given set of present and absent faults."""
        return self.cpts[symptom][tuple(assignment[f] for f in self.parents[symptom])]

    def posterior(self, system: str, evidence: dict) -> dict[str, float]:
        """
        Purpose: Exact P(fault | evidence) by trying every combination of faults.
        Args:    system: system name. evidence: symptom id to True or False.
        Returns: Fault name to probability.
        """
        faults = tuple(self.graph[system])
        totals = {fault: 0.0 for fault in faults}
        normalizer = 0.0

        for states in product((False, True), repeat=len(faults)):
            assignment = dict(zip(faults, states))

            # Weight of this combination: priors times likelihood of the evidence.
            weight = 1.0
            for fault in faults:
                prior = self.priors[fault]
                weight *= prior if assignment[fault] else 1 - prior
            for symptom, observed in evidence.items():
                probability = self.symptom_probability(symptom, assignment)
                weight *= probability if observed else 1 - probability

            normalizer += weight
            for fault in faults:
                if assignment[fault]:
                    totals[fault] += weight

        return {fault: totals[fault] / normalizer for fault in faults}

    def sample_case(self, system: str, rng) -> tuple[dict, dict]:
        """
        Purpose: Simulate one vehicle from the network's assumptions.
        Args:    system: system name. rng: a seeded random.Random.
        Returns: (faults present, symptoms present).
        """
        faults = {fault: rng.random() < self.priors[fault] for fault in self.graph[system]}
        symptoms = {
            symptom: rng.random() < self.symptom_probability(symptom, faults)
            for symptom, owner in self.domain_of_symptom.items()
            if owner == system
        }

        return faults, symptoms


NETWORK = AutomotiveBayes()


def predict(request: DiagnosisRequest) -> ModelResult:
    """
    Purpose: Rank faults by posterior probability.
    Args:    request: the answers.
    Returns: ModelResult, most probable first.
    """
    # Flowchart-only questions have no node in the network.
    evidence = {
        key: value for key, value in request.observations().items() if key in NETWORK.parents
    }
    posterior = NETWORK.posterior(request.system, evidence)

    ranking = tuple(
        FaultPrediction(fault, probability, "posterior_probability")
        for fault, probability in sorted(posterior.items(), key=lambda item: -item[1])
    )

    return ModelResult("bayesian", ranking)
