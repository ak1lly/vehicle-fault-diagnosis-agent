"""Reads question_bank.json: the one source of systems, questions, rules and flowcharts."""

import json

from src.paths import QUESTION_BANK_PATH

with QUESTION_BANK_PATH.open(encoding="utf-8") as file:
    SYSTEMS: dict = json.load(file)["systems"]


def system_names() -> list[str]:
    """List the vehicle systems."""
    return list(SYSTEMS)


def get_system(name: str) -> dict:
    """
    Purpose: Look up one system's questions, faults and flowchart.
    Args:    name: system name, for example "electrical".
    Returns: The system's dictionary. Raises ValueError if unknown.
    """
    if name not in SYSTEMS:
        raise ValueError(f"Unknown vehicle system: {name}")

    return SYSTEMS[name]


def get_questions(system: str) -> dict[str, dict]:
    """Map question id to question for one system."""
    return {question["id"]: question for question in get_system(system)["questions"]}


def questions_of_kind(system: str, kind: str) -> list[dict]:
    """
    Purpose: Select one section of the questionnaire.
    Args:    system: system name. kind: "symptom" or "inspection".
    Returns: Matching questions sorted by id.
    """
    matches = [q for q in get_system(system)["questions"] if q["kind"] == kind]

    return sorted(matches, key=lambda question: question["id"])


def observation_ids(system: str) -> set[str]:
    """Questions linked to a fault (the model inputs). Others only steer the flowchart."""
    return {item for items in get_system(system)["faults"].values() for item in items}


def label(question: dict) -> str:
    """Question text without its question mark."""
    return question["text"].rstrip("?")
