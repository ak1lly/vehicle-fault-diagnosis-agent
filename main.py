"""Shared questionnaire for Bayesian and rule-based automotive diagnosis."""
from __future__ import annotations

import argparse
from src.bayesian_network import AutomotiveBayes
from src import rule_based


def ask(message: str) -> bool | None:
    while True:
        value = input(f"{message} [y/n/u]: ").strip().lower()
        if value in ("y", "yes"):
            return True
        if value in ("n", "no"):
            return False
        if value in ("u", "unknown", ""):
            return None
        print("Please type y, n, or u (unknown).")


def choose_domain() -> str:
    domains = list(rule_based.DOMAINS)
    print("\nChoose system:")
    for i, domain in enumerate(domains, 1):
        print(f" {i}. {domain.title()}")
    while True:
        value = input("Select system [1-4]: ").strip()
        if value.isdigit() and 1 <= int(value) <= len(domains):
            return domains[int(value) - 1]
        print("Invalid selection.")


def collect_evidence(domain: str) -> dict[str, bool | None]:
    """Ask common symptom questions, then only flowchart tests needed for trace."""
    evidence: dict[str, bool | None] = {}
    start, branches = rule_based.FLOWS[domain]
    flow_questions = set(branches)
    observation_keys = rule_based.allowed_observations(domain)

    # Ask ordinary symptoms once. The flowchart supplies relevant test questions later.
    ordinary = sorted(k for k in observation_keys if k not in rule_based.TESTS and k not in flow_questions)
    print(f"\n{domain.upper()} — SYMPTOMS")
    for key in ordinary:
        evidence[key] = ask(key.replace('_', ' ').capitalize() + '?')

    print("\nFLOWCHART-GUIDED DIAGNOSTIC CHECKS")
    while True:
        trace, action, next_test = rule_based.follow_flowchart(domain, evidence)
        if next_test is None:
            break
        # Unknown is not a negative test. Stop rather than inventing an answer.
        if next_test in evidence and evidence[next_test] is None:
            break
        message = rule_based.QUESTIONS.get(next_test, next_test.replace('_', ' ').capitalize() + '?')
        evidence[next_test] = ask(message)
        if evidence[next_test] is None:
            break
    return evidence


def diagnose(domain: str, evidence: dict[str, bool | None], model: AutomotiveBayes | None = None) -> dict:
    """Compute both independent models using one shared evidence dictionary."""
    model = model or AutomotiveBayes()
    bayes_allowed = {s for s, d in model.domain_of_symptom.items() if d == domain}
    rules_allowed = rule_based.allowed_observations(domain)
    # Non-Bayesian flowchart question (terminals_corroded) must not be passed to posterior.
    bayes_evidence = {k: v for k, v in evidence.items() if k in bayes_allowed and type(v) is bool}
    rules_evidence = {k: v for k, v in evidence.items() if k in rules_allowed}
    probabilities = model.posterior(domain, bayes_evidence)
    ranking = rule_based.score_faults(domain, rules_evidence)
    trace, action, next_test = rule_based.follow_flowchart(domain, evidence)
    return {"bayesian": probabilities, "rules": ranking, "trace": trace,
            "action": action, "next_test": next_test}


def print_report(domain: str, result: dict) -> None:
    print(f"\n{'='*64}\n{domain.upper()} — COMPARATIVE DIAGNOSIS\n{'='*64}")
    by_rule = {r.fault: r for r in result["rules"]}
    print(f"{'FAULT':<28}{'BAYESIAN':>14}{'RULE SCORE':>14}")
    for fault, probability in sorted(result["bayesian"].items(), key=lambda p: -p[1]):
        score = by_rule[fault].score
        print(f"{fault.replace('_', ' '):<28}{probability:>13.1%}{score:>+14d}")
    print("\nRULE EXPLANATIONS")
    for r in result["rules"]:
        if r.reasons:
            print(f"  {r.fault} ({r.score:+d}): " + "; ".join(r.reasons))
    print("\nFLOWCHART TRACE")
    print("  " + (" -> ".join(result["trace"]) if result["trace"] else "No completed tests"))
    if result["action"] is not None:
        print("  Suggested action:", result["action"])
    elif result["next_test"] is not None:
        key = result["next_test"]
        print("  Next suggested check:", rule_based.QUESTIONS.get(key, key))
    print("\nBayesian percentages are assumption-based, not measured failure rates.")
    print("Rule scores are heuristic points, not probabilities.")
    print("Educational prototype; confirm diagnoses before any repair.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=tuple(rule_based.DOMAINS))
    args = parser.parse_args()
    domain = args.domain or choose_domain()
    evidence = collect_evidence(domain)
    print_report(domain, diagnose(domain, evidence))


if __name__ == "__main__":
    main()
