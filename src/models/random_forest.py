"""Random Forest: one multi-label model per vehicle system.

A saved model is used if present. Otherwise one is trained on cases simulated
from the Bayesian network.
"""

from random import Random

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src import paths
from src.models.bayesian_network import NETWORK
from src.question_bank import get_system, observation_ids
from src.schema import DiagnosisRequest, FaultPrediction, ModelResult

SIMULATED_CASES = 2000
SIMULATED_UNKNOWN_RATE = 0.25  # share of answers hidden so the forest also learns "unknown"
SEED = 42


def _encode(observations: dict, features: list) -> list[float]:
    """Turn answers into numbers: yes 1, no 0, unknown -1."""
    values = {True: 1.0, False: 0.0, None: -1.0}

    return [values[observations.get(name)] for name in features]


def simulate_cases(system: str, count: int = SIMULATED_CASES) -> list[dict]:
    """
    Purpose: Generate labelled training cases from the Bayesian network.
    Args:    system: system name. count: number of cases.
    Returns: Records with "domain", "faults" and "symptoms".
    """
    rng = Random(SEED)
    cases = []

    for _ in range(count):
        faults, symptoms = NETWORK.sample_case(system, rng)
        for name in symptoms:
            if rng.random() < SIMULATED_UNKNOWN_RATE:
                symptoms[name] = None
        cases.append({"domain": system, "faults": faults, "symptoms": symptoms})

    return cases


def train(cases: list, system: str) -> dict:
    """
    Purpose: Fit a Random Forest and save it.
    Args:    cases: records with "symptoms" and "faults". system: system name.
    Returns: The saved model bundle.
    """
    features = sorted(observation_ids(system))
    faults = list(get_system(system)["faults"])
    inputs = np.array([_encode(case["symptoms"], features) for case in cases])
    labels = np.array([[int(case["faults"][fault]) for fault in faults] for case in cases])

    classifier = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, random_state=SEED, n_jobs=-1
    )
    classifier.fit(inputs, labels)

    bundle = {
        "model": classifier,
        "features": features,
        "faults": faults,
        "n_cases": len(cases),
    }
    paths.RANDOM_FOREST_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, paths.RANDOM_FOREST_DIR / f"{system}.joblib")

    return bundle


def load_model(system: str) -> dict:
    """
    Purpose: Get a usable model: the saved one, or a new one from simulated cases.
    Args:    system: system name.
    Returns: A model bundle.
    """
    path = paths.RANDOM_FOREST_DIR / f"{system}.joblib"

    if path.exists():
        bundle = joblib.load(path)
        # Retrain if the question bank changed since the model was saved.
        if (
            "model" in bundle
            and bundle.get("features") == sorted(observation_ids(system))
            and bundle.get("faults") == list(get_system(system)["faults"])
        ):
            return bundle

    return train(simulate_cases(system), system)


def predict_probabilities(bundle: dict, observations: dict) -> dict[str, float]:
    """
    Purpose: Probability of each fault being present.
    Args:    bundle: model bundle. observations: id to True or False; missing is unknown.
    Returns: Fault name to probability.
    """
    classifier = bundle["model"]
    outputs = classifier.predict_proba(np.array([_encode(observations, bundle["features"])]))
    probabilities = {}

    for fault, output, classes in zip(bundle["faults"], outputs, classifier.classes_):
        # A fault never present in training has no column for class 1.
        classes = list(classes)
        probabilities[fault] = float(output[0, classes.index(1)]) if 1 in classes else 0.0

    return probabilities


def describe(bundle: dict) -> str:
    """One line saying what a model was trained on."""
    return f"Trained on {bundle['n_cases']} simulated cases"


def predict(request: DiagnosisRequest) -> ModelResult:
    """
    Purpose: Rank faults by Random Forest probability.
    Args:    request: the answers.
    Returns: ModelResult, most probable first, with a note on the training data.
    """
    bundle = load_model(request.system)
    probabilities = predict_probabilities(bundle, request.observations())

    ranking = tuple(
        FaultPrediction(fault, probability, "model_probability")
        for fault, probability in sorted(probabilities.items(), key=lambda item: -item[1])
    )

    return ModelResult("random_forest", ranking, note=describe(bundle))
