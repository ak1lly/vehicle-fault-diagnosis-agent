"""The Diagnose tab: checklist, buttons and results."""

from __future__ import annotations

import streamlit as st

from src import service
from ui import checklist, icons, results


def render(system: str) -> None:
    """
    Purpose: Collect answers, request a diagnosis and show it.
    Args:    system: Vehicle system name.
    Returns: None.
    """
    st.subheader(f"{system.title()} diagnosis")
    st.caption(
        "Choose exactly one answer for each criterion. Unknown is the default and is not "
        "treated as No. All models receive the same answers."
    )
    checklist.render(system)

    left, right = st.columns([3, 1])
    submitted = left.button(
        icons.label("play", "Run diagnosis", color=icons.WHITE),
        type="primary", width="stretch", key=f"run_{system}",
    )
    right.button(
        icons.label("reset", "Clear"),
        width="stretch", key=f"clear_{system}", on_click=checklist.clear, args=(system,),
    )

    if submitted:
        request = checklist.read_request(system)
        with st.spinner("Running models..."):
            st.session_state[f"result_{system}"] = (request, service.diagnose(request))

    if f"result_{system}" in st.session_state:
        results.render(*st.session_state[f"result_{system}"])
