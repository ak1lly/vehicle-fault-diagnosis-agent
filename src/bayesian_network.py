"""Four-subsystem automotive fault Bayesian Network (educational simulation).

Fault/symptom structure adapted from the provided diagnostic flowcharts and JSON
catalogue. Probabilities are ASSUMPTIONS, not estimates from vehicle cases.

Run: python src/bayesian_network.py
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / 'data' / 'automotive_faults_aktc_obike_et_al.json'

# Fault -> observable symptom/test edges (with domain-specific noise assumptions).
# Values are independent noisy-OR triggering probabilities, NOT observed rates.
DOMAINS = {
    'electrical': {
        'battery': ['slow_cranking', 'clicking', 'dim_headlights', 'low_battery_voltage'],
        'alternator': ['charging_warning', 'dim_headlights', 'low_battery_voltage', 'low_alternator_output'],
        'starter': ['clicking', 'no_crank', 'faulty_solenoid'],
        'fuse': ['no_crank'],
    },
    'brakes': {
        'brake_fluid_leak': ['soft_pedal', 'visible_brake_leak', 'low_brake_fluid'],
        'worn_pads': ['brake_noise', 'worn_pads_or_rotors'],
        'damaged_rotors': ['brake_noise', 'pedal_pulsation', 'worn_pads_or_rotors'],
        'master_cylinder': ['soft_pedal', 'visible_brake_leak', 'low_brake_fluid', 'master_cylinder_test_faulty'],
        'abs_fault': ['abs_warning'],
    },
    'cooling': {
        'coolant_loss': ['engine_overheating', 'low_coolant_level', 'coolant_leak'],
        'fan_fault': ['engine_overheating', 'fan_not_operating'],
        'thermostat_fault': ['engine_overheating', 'thermostat_stuck'],
        'radiator_fault': ['engine_overheating', 'radiator_blocked'],
        'head_gasket_fault': ['engine_overheating', 'head_gasket_signs'],
    },
    'transmission': {
        'low_transmission_fluid': ['transmission_slipping', 'low_transmission_fluid_test'],
        'contaminated_fluid': ['transmission_slipping', 'contaminated_fluid_test'],
        'internal_wear': ['transmission_slipping', 'noisy_transmission', 'shifting_issues', 'internal_wear_test'],
        'shift_solenoid': ['shifting_issues'],
        'transmission_leak': ['visible_transmission_leak', 'low_transmission_fluid_test'],
    },
}

# Selected aliases from the uploaded JSON: used for documentation/validation,
# not interpreted as measured frequency information.
DATASET_SYMPTOMS = {
    'Engine cranks slowly': 'slow_cranking',
    'Clicking sound when starting': 'clicking',
    'Clicking sound when key is turned': 'clicking',
    'Battery warning light on': 'charging_warning',
    'Dim headlights': 'dim_headlights',
    'Engine does not crank': 'no_crank',
    'Spongy brake pedal': 'soft_pedal',
    'Soft brake pedal': 'soft_pedal',
    'Brake fluid leaks': 'visible_brake_leak',
    'Brake pedal pulsation': 'pedal_pulsation',
    'Engine overheating': 'engine_overheating',
    'Erratic shifting': 'shifting_issues',
    'Transmission slipping': 'transmission_slipping',
}

DEFAULT_PRIOR = 0.08
DEFAULT_LINK_STRENGTH = 0.80
DEFAULT_LEAK = 0.02


def load_catalogue(path: Path = DATASET_PATH) -> list[dict]:
    """Load original fault catalogue. Do not treat entries as vehicle samples."""
    with path.open(encoding='utf-8') as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError('Expected a JSON list of fault entries')
    return records


class AutomotiveBayes:
    """Independent fault roots; symptom nodes use noisy-OR; exact enumeration per domain."""

    def __init__(self, graph=DOMAINS, *, prior=DEFAULT_PRIOR,
                 link_strength=DEFAULT_LINK_STRENGTH, leak=DEFAULT_LEAK):
        if not 0 < prior < 1 or not 0 < link_strength < 1 or not 0 < leak < 1:
            raise ValueError('Probability parameters must be between 0 and 1')
        self.graph = graph
        self.priors = {f: prior for fs in graph.values() for f in fs}
        self.leaks = {}
        self.edges = {}
        self.parents = {}
        self.domain_of_symptom = {}
        for domain, fault_map in graph.items():
            for fault, symptoms in fault_map.items():
                for symptom in symptoms:
                    if symptom in self.domain_of_symptom and self.domain_of_symptom[symptom] != domain:
                        raise ValueError(f'Shared symptom across domains: {symptom}')
                    self.domain_of_symptom[symptom] = domain
                    self.parents.setdefault(symptom, []).append(fault)
                    self.edges[(fault, symptom)] = link_strength
                    self.leaks[symptom] = leak
        self.cpts = self.build_cpts()

    def build_cpts(self) -> dict[str, dict[tuple[bool, ...], float]]:
        """Explicit CPT entries for every parent state combination."""
        cpts = {}
        for symptom, parents in self.parents.items():
            table = {}
            for state in product((False, True), repeat=len(parents)):
                p_false = 1.0 - self.leaks[symptom]
                for fault, active in zip(parents, state):
                    if active:
                        p_false *= 1 - self.edges[(fault, symptom)]
                table[state] = 1.0 - p_false
            cpts[symptom] = table
        return cpts

    def symptom_probability(self, symptom: str, assignment: dict[str, bool]) -> float:
        parents = self.parents[symptom]
        return self.cpts[symptom][tuple(assignment[f] for f in parents)]

    def posterior(self, domain: str, evidence: dict[str, bool]) -> dict[str, float]:
        """Calculate P(each fault=True | observed symptoms) exactly.

        Evidence may omit unknown observations. False is a negative observation.
        """
        if domain not in self.graph:
            raise ValueError(f'Unknown subsystem {domain!r}')
        allowed = {s for f in self.graph[domain] for s in self.graph[domain][f]}
        if any(s not in allowed or type(v) is not bool for s, v in evidence.items()):
            raise ValueError('Evidence contains an unknown symptom or non-boolean value')
        faults = tuple(self.graph[domain])
        totals = {f: 0.0 for f in faults}
        normalizer = 0.0
        for states in product((False, True), repeat=len(faults)):
            assignment = dict(zip(faults, states))
            weight = 1.0
            for f in faults:
                p = self.priors[f]
                weight *= p if assignment[f] else 1 - p
            for symptom, observed in evidence.items():
                p = self.symptom_probability(symptom, assignment)
                weight *= p if observed else 1 - p
            normalizer += weight
            for f in faults:
                if assignment[f]:
                    totals[f] += weight
        if normalizer == 0:
            raise ValueError('Evidence has probability zero')
        return {f: totals[f] / normalizer for f in faults}

    def sample_case(self, domain: str, rng) -> tuple[dict[str, bool], dict[str, bool]]:
        """Generate one simulated case from the same assumptions as the BN."""
        faults = {f: rng.random() < self.priors[f] for f in self.graph[domain]}
        symptoms = {s: rng.random() < self.symptom_probability(s, faults)
                    for s in self.domain_of_symptom if self.domain_of_symptom[s] == domain}
        return faults, symptoms


def questionnaire(model: AutomotiveBayes, domain: str) -> None:
    symptoms = sorted(s for s, d in model.domain_of_symptom.items() if d == domain)
    print(f'\n{domain.upper()} DIAGNOSTIC QUESTIONNAIRE')
    print('Answer y=yes, n=no, u=unknown (or press Enter to skip).\n')
    evidence = {}
    for symptom in symptoms:
        while True:
            answer = input(f'{symptom.replace("_", " ").capitalize()}? [y/n/u]: ').strip().lower()
            if answer in ('y', 'n', 'u', ''):
                break
            print('Please enter y, n, or u.')
        if answer in ('y', 'n'):
            evidence[symptom] = answer == 'y'
    print('\nEstimated fault probabilities (assumption-based):')
    scores = model.posterior(domain, evidence)
    for fault, p in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        print(f'  {fault.replace("_", " "):<28} {p:>7.2%}')

def main():
    import argparse
    import csv
    import random
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=DOMAINS)
    parser.add_argument('--generate', type=int, metavar='N', help='Generate N synthetic cases')
    parser.add_argument('--output', type=Path, default=Path('simulated_cases.csv'))
    parser.add_argument('--validate-dataset', action='store_true')
    args = parser.parse_args()

    model = AutomotiveBayes()
    if args.validate_dataset:
        entries = load_catalogue()
        print(f'Loaded {len(entries)} catalogue entries from {DATASET_PATH}')
        recorded = {s for e in entries for s in e.get('symptoms', [])}
        print(f'{sum(s in recorded for s in DATASET_SYMPTOMS)} / {len(DATASET_SYMPTOMS)} mapped source descriptions present')
        return

    domain = args.domain
    if domain is None:
        choices = list(DOMAINS)
        for i, d in enumerate(choices, 1):
            print(f'{i}. {d.title()}')
        while True:
            choice = input('Select system [1-4]: ').strip()
            if choice.isdigit() and 1 <= int(choice) <= len(choices):
                domain = choices[int(choice)-1]
                break
            print('Choose a number between 1 and 4.')

    if args.generate is not None:
        if args.generate < 1:
            parser.error('--generate must be positive')
        rng = random.Random(42)
        fs = list(model.graph[domain]); ss = sorted(s for s,d in model.domain_of_symptom.items() if d == domain)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['domain'] + fs + ss)
            writer.writeheader()
            for _ in range(args.generate):
                faults, symptoms = model.sample_case(domain, rng)
                writer.writerow({'domain': domain, **{k: int(v) for k,v in {**faults, **symptoms}.items()}})
        print(f'Wrote {args.generate} synthetic cases to {args.output}')
    else:
        questionnaire(model, domain)


if __name__ == '__main__':
    main()
