"""Streamlit entry point of the Vehicle Fault Diagnosis Agent.

    streamlit run app.py
"""

import streamlit as st

from src.question_bank import system_names
from ui import about_tab, catalogue_tab, diagnose_tab, icons

TITLE = "Vehicle Fault Diagnosis Agent"

SYSTEM_ICONS = {
    "electrical": "zap",
    "brakes": "disc",
    "cooling": "thermometer",
    "transmission": "sliders",
}

st.set_page_config(
    page_title=TITLE,
    page_icon=icons.svg("car"),
    layout="centered",
    initial_sidebar_state="collapsed",
)

with st.container(horizontal=True, vertical_alignment="center"):
    st.image(icons.svg("car", size=72), width=72, alt="")
    st.title(TITLE, width="content")

st.caption("COMP 3106: rule-based, Bayesian network and Random Forest diagnosis (research prototype)")

systems = system_names()
system = st.segmented_control(
    "Select a vehicle system",
    options=systems,
    format_func=lambda name: icons.label(SYSTEM_ICONS.get(name, "car"), name.title()),
    default=systems[0],
    key="domain",
) or systems[0]

tab_diagnose, tab_catalogue, tab_about = st.tabs([
    icons.label("activity", "Diagnose"),
    icons.label("book", "Fault catalogue"),
    icons.label("info", "About"),
])

with tab_diagnose:
    diagnose_tab.render(system)

with tab_catalogue:
    catalogue_tab.render()

with tab_about:
    about_tab.render()
