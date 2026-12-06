"""The yes / no / unknown checklist, built from the central question bank."""

from __future__ import annotations

import streamlit as st

from src.question_bank import get_questions, label, observation_ids, questions_of_kind
from src.schema import ANSWERS, DiagnosisRequest, build_request

COLUMN_WIDTHS = [5, 1, 1, 1]


def _key(system: str, question_id: str, choice: str) -> str:
    """Name the widget state of one checkbox."""
    return f"answer_{system}_{question_id}_{choice}"


def _keep_exclusive(system: str, question_id: str, selected: str) -> None:
    """
    Purpose: Make the three checkboxes of a question behave as a single choice, falling back to
             "unknown" when everything is unticked.
    Args:    system: Vehicle system name. question_id: Question id. selected: The checkbox that was
             just clicked.
    Returns: None.
    """
    if st.session_state[_key(system, question_id, selected)]:
        for choice in ANSWERS:
            if choice != selected:
                st.session_state[_key(system, question_id, choice)] = False

    elif not any(st.session_state.get(_key(system, question_id, c), False) for c in ANSWERS):
        st.session_state[_key(system, question_id, "unknown")] = True


def _render_group(system: str, heading: str, questions: list[dict]) -> None:
    """
    Purpose: Draw one titled group of questions.
    Args:    system: Vehicle system name. heading: Group title. questions: Questions to show.
    Returns: None.
    """
    if not questions:
        return

    st.markdown(f"**{heading}**")
    model_inputs = observation_ids(system)

    for question in questions:
        question_id, text = question["id"], label(question)

        # Every question starts as unknown, which is not the same as "no".
        for choice in ANSWERS:
            st.session_state.setdefault(_key(system, question_id, choice), choice == "unknown")

        label_column, *choice_columns = st.columns(COLUMN_WIDTHS, vertical_alignment="center")
        note = None if question_id in model_inputs else "Used only by the diagnostic flowchart."
        label_column.markdown(text, help=note)

        for choice, column in zip(ANSWERS, choice_columns):
            column.checkbox(
                f"{choice.title()}: {text}",
                key=_key(system, question_id, choice),
                label_visibility="collapsed",
                on_change=_keep_exclusive,
                args=(system, question_id, choice),
            )


def render(system: str) -> None:
    """
    Purpose: Draw the whole checklist of a vehicle system.
    Args:    system: Vehicle system name.
    Returns: None.
    """
    header = st.columns(COLUMN_WIDTHS)
    for column, title in zip(header, ("Criteria", "Yes", "No", "Unknown")):
        column.markdown(f"**{title}**")

    st.divider()
    _render_group(system, "Symptoms", questions_of_kind(system, "symptom"))
    st.divider()
    _render_group(system, "Inspection findings", questions_of_kind(system, "inspection"))


def read_request(system: str) -> DiagnosisRequest:
    """
    Purpose: Turn the ticked boxes into the shared input schema.
    Args:    system: Vehicle system name.
    Returns: A validated DiagnosisRequest.
    """
    answers = {
        question_id: next(
            (c for c in ANSWERS if st.session_state.get(_key(system, question_id, c))),
            "unknown",
        )
        for question_id in get_questions(system)
    }

    return build_request(system, answers)


def clear(system: str) -> None:
    """
    Purpose: Reset every answer to unknown and drop the stored result.
    Args:    system: Vehicle system name.
    Returns: None.
    """
    for question_id in get_questions(system):
        for choice in ANSWERS:
            st.session_state[_key(system, question_id, choice)] = choice == "unknown"

    st.session_state.pop(f"result_{system}", None)
