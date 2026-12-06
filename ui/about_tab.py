"""The About tab."""

import streamlit as st

ABOUT = """
**Shared input:** All three models receive the same yes / no / unknown answers from one
question bank and return results in the same format.

**Bayesian Network:** Enumerates binary fault configurations and applies assumed prior,
link, and leak probabilities to calculate posterior fault probabilities using noisy-OR CPTs.

**Rule-Based Expert System:** Applies weighted IF-THEN associations, produces a transparent
score per fault, and walks the curated diagnostic flowchart. A high score is **not** a probability.

**Random Forest:** Learns patterns from labelled *vehicle-level cases*. It is trained on
cases simulated from the Bayesian network assumptions. It does not
train from the narrative JSON fault catalogue.

**Unknown evidence:** Not included in Bayesian likelihoods. It adds no score to the rule
engine and can prevent completion of the flowchart. For Random Forest, missing inputs are
represented by a special `-1` value; this is a convenience, not verified missing-data robustness.

**Data provenance:** The 300 additional catalogue examples are synthetic variations of fault
knowledge, not 300 independent real-world vehicle diagnoses. Simulated vehicle cases come from
the Bayesian model, so they may favor Bayesian inference in evaluation, and a Random Forest
trained on them is not independent evidence.

This is an educational demonstration, not an automotive safety or repair tool.
"""


def render() -> None:
    """Explain how the models work and what the data is."""
    st.subheader("How the models work")
    st.markdown(ABOUT)
