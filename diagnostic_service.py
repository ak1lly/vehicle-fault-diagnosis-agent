"""Framework-independent adapter between the Streamlit UI and existing models."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from src.bayesian_network import AutomotiveBayes
from src import rule_based

CHOICES = {"Unknown": None, "Yes": True, "No": False}


def domain_symptoms(domain: str, model: AutomotiveBayes | None = None) -> list[str]:
    model = model or AutomotiveBayes()
    if domain not in model.graph:
        raise ValueError(f"Unknown domain: {domain}")
    return sorted(s for s, d in model.domain_of_symptom.items() if d == domain)


def questionnaire_groups(domain: str, model: AutomotiveBayes | None = None):
    """Split symptom and diagnostic test questions without duplicating questions."""
    symptoms = domain_symptoms(domain, model)
    flow_keys = set(rule_based.FLOWS[domain][1])
    diagnostic_keys = set(rule_based.TESTS) | set(rule_based.QUESTIONS) | flow_keys
    ordinary = [s for s in symptoms if s not in diagnostic_keys]
    tests = sorted((set(symptoms) | flow_keys) - set(ordinary))
    return ordinary, tests


def diagnose(domain: str, raw_evidence: Mapping[str, bool | None],
             model: AutomotiveBayes | None = None) -> dict:
    """Do not let unrelated/unknown keys enter Bayesian inference."""
    model = model or AutomotiveBayes()
    if domain not in model.graph:
        raise ValueError(f"Unknown domain: {domain}")
    allowed_bn = set(domain_symptoms(domain, model))
    allowed_rule = rule_based.allowed_observations(domain)
    flow_keys = set(rule_based.FLOWS[domain][1])
    allowed = allowed_bn | allowed_rule | flow_keys
    invalid = set(raw_evidence) - allowed
    if invalid:
        raise ValueError(f"Unrecognized evidence: {sorted(invalid)}")
    if any(v is not None and type(v) is not bool for v in raw_evidence.values()):
        raise ValueError("Evidence must contain True, False, or None")

    bn_evidence = {k: v for k, v in raw_evidence.items()
                   if k in allowed_bn and type(v) is bool}
    rule_evidence = {k: v for k, v in raw_evidence.items()
                     if k in allowed_rule}
    probs = model.posterior(domain, bn_evidence)
    ranking = rule_based.score_faults(domain, rule_evidence)
    trace, action, next_test = rule_based.follow_flowchart(domain, raw_evidence)
    return {"bayesian": probs, "rules": ranking, "trace": trace,
            "action": action, "next_test": next_test,
            "known_count": len(bn_evidence)}


def _normalize_case(case: dict, domain: str, features: list[str], faults: list[str]):
    if not isinstance(case, dict) or case.get("domain") != domain:
        return None
    observations = case.get("symptoms")
    labels = case.get("faults")
    if not isinstance(observations, dict) or not isinstance(labels, dict):
        return None
    # Only accept fully labelled binary examples. Optional symptoms can be missing.
    if any(type(labels.get(f)) is not bool for f in faults):
        return None
    if any(v is not None and type(v) is not bool for v in observations.values()):
        return None
    return ([1.0 if observations.get(s) else 0.0 if observations.get(s) is False else -1.0
             for s in features],
            [int(labels[f]) for f in faults])


def train_random_forest(cases: list[dict], domain: str, seed: int = 42):
    """Train an OPTIONAL supervised multi-label RF on vehicle-level cases.

    This is never trained on narrative fault catalogue entries.
    """
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np

    model = AutomotiveBayes()
    features = domain_symptoms(domain, model)
    faults = list(model.graph[domain])
    parsed = [_normalize_case(c, domain, features, faults) for c in cases]
    valid = [p for p in parsed if p is not None]
    if len(valid) < 20:
        raise ValueError(f"Need at least 20 valid labelled {domain} cases; found {len(valid)}.")
    X = np.array([r[0] for r in valid], dtype=float)
    Y = np.array([r[1] for r in valid], dtype=int)
    classifier = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                        random_state=seed, n_jobs=-1)
    classifier.fit(X, Y)
    return {"model": classifier, "features": features, "faults": faults,
            "n_cases": len(valid), "domain": domain}


def predict_random_forest(trained: dict, evidence: Mapping[str, bool | None]) -> dict[str, float]:
    import numpy as np
    X = np.array([[1.0 if evidence.get(s) is True else
                   0.0 if evidence.get(s) is False else -1.0
                   for s in trained["features"]]])
    classifier = trained["model"]
    # Multi-output RF: predict_proba returns one array per fault; some labels
    # may have only one class in the training data.
    outputs = classifier.predict_proba(X)
    return {fault: float(p[0, list(classes).index(1)]) if 1 in classes else 0.0
            for fault, p, classes in zip(trained["faults"], outputs, classifier.classes_)}


def parse_synthetic_json(uploaded_bytes: bytes) -> list[dict]:
    payload = json.loads(uploaded_bytes.decode("utf-8"))
    if isinstance(payload, list):
        cases = payload
    elif isinstance(payload, dict) and isinstance(payload.get("synthetic_cases"), list):
        cases = payload["synthetic_cases"]
    else:
        raise ValueError("Expected a list of vehicle cases or an object containing 'synthetic_cases'.")
    return cases


def read_catalogue(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError("Catalogue must be a list")
    return records
