"""The fault catalogue browser tab."""

from __future__ import annotations

import json

import streamlit as st

from src.catalogue import read_catalogue
from src.paths import EXPANDED_CATALOGUE_PATH, ORIGINAL_CATALOGUE_PATH

SOURCES = {
    "Original catalogue": ORIGINAL_CATALOGUE_PATH,
    "Expanded catalogue": EXPANDED_CATALOGUE_PATH,
}

PAGE_SIZE = 50


def _render_entry(record: dict) -> None:
    """
    Purpose: Show one catalogue entry inside an expander.
    Args:    record: Catalogue entry.
    Returns: None.
    """
    title = f"{record.get('subcategory', 'Unknown')} ({record.get('category', 'Unknown')})"

    with st.expander(title):
        st.write("**Symptoms:** " + ", ".join(record.get("symptoms", [])))

        for step in record.get("diagnosis_steps", []):
            st.write("**Check:** " + str(step.get("step", "")))
            st.caption("Possible outcomes: " + ", ".join(map(str, step.get("result", []))))


def render() -> None:
    """
    Purpose: Browse and search the fault catalogue.
    Args:    None.
    Returns: None.
    """
    st.subheader("Fault knowledge catalogue")
    source = st.radio("Source", list(SOURCES), horizontal=True)
    records = read_catalogue(SOURCES[source])
    st.metric("Diagnostic descriptions", len(records))

    categories = sorted({str(r.get("category", "Unknown")) for r in records})
    category = st.selectbox("Filter category", ["All", *categories])
    search = st.text_input("Search symptoms, subcategories, and diagnostic steps")

    matches = [
        r for r in records
        if (category == "All" or r.get("category") == category)
        and search.casefold() in json.dumps(r, ensure_ascii=False).casefold()
    ]

    st.caption(f"Showing {len(matches)} entries")
    for record in matches[:PAGE_SIZE]:
        _render_entry(record)

    if len(matches) > PAGE_SIZE:
        st.caption(f"Showing the first {PAGE_SIZE} matches; refine the search to see more.")
    st.caption("Catalogue entries are not automatically loaded as Bayesian edges or rule definitions.")
