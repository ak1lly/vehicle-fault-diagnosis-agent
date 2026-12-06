"""Display of a DiagnosisResponse. All models share one output shape."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.question_bank import get_questions, label
from src.schema import DiagnosisRequest, DiagnosisResponse
from ui import icons

COLUMN_NAMES = {
    "bayesian": "Bayesian probability",
    "random_forest": "Random Forest probability",
    "rule_based": "Rule score",
}

PROBABILITY_COLUMNS = [COLUMN_NAMES["bayesian"], COLUMN_NAMES["random_forest"]]

CHART_TITLES = {
    COLUMN_NAMES["bayesian"]: "Bayesian network: probability of each {system} fault",
    COLUMN_NAMES["random_forest"]: "Random Forest: probability of each {system} fault",
}


def _humanize(identifier: str) -> str:
    """Turn "brake_fluid_leak" into "Brake fluid leak"."""
    return identifier.replace("_", " ").capitalize()


def _comparison_table(response: DiagnosisResponse) -> pd.DataFrame:
    """
    Purpose: Put the scores of all models side by side.
    Args:    response: Results of all models.
    Returns: One row per fault, ordered by Bayesian probability.
    """
    scores = {name: result.scores() for name, result in response.results.items()}
    rows = [
        {"Fault": _humanize(fault)}
        | {column: scores[model][fault] for model, column in COLUMN_NAMES.items()}
        for fault in scores["bayesian"]
    ]

    return pd.DataFrame(rows)


def _render_summary(request: DiagnosisRequest, response: DiagnosisResponse) -> None:
    """
    Purpose: Show the comparison table, the chart and the recommendation.
    Args:    request: The answers that were diagnosed. response: Results of all models.
    Returns: None.
    """
    observed = request.observations()
    if not observed:
        st.info("No findings selected: probabilities describe a vehicle with nothing reported.")

    st.caption(f"{len(observed)} reported finding(s)")
    table = _comparison_table(response)
    st.dataframe(
        table.style.format(
            {column: "{:.1%}" for column in PROBABILITY_COLUMNS}
            | {COLUMN_NAMES["rule_based"]: "{:+.0f}"}
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown(
        f"**Probability of each {response.system} fault: Bayesian network vs Random Forest**"
    )
    st.bar_chart(
        table, x="Fault", y=PROBABILITY_COLUMNS, horizontal=True, stack=False,
        x_label="", y_label="Probability",
    )
    st.caption(
        f"Random Forest: {response.results['random_forest'].note}. "
        "Bayesian values use assumed probabilities; rule scores are points, not probabilities."
    )

    flow = response.flowchart
    if flow.action:
        st.success("Flowchart recommendation: " + flow.action)
    elif flow.next_check:
        question = get_questions(response.system)[flow.next_check]
        st.info("Next inspection check: " + label(question))


def _render_details(response: DiagnosisResponse) -> None:
    """
    Purpose: Show each model's own chart, the rule explanations and the trace.
    Args:    response: Results of all models.
    Returns: None.
    """
    table = _comparison_table(response)

    with st.expander("See reasoning and model details"):
        for column in PROBABILITY_COLUMNS:
            st.markdown(f"**{CHART_TITLES[column].format(system=response.system)}**")
            st.bar_chart(table, x="Fault", y=column, horizontal=True, x_label="", y_label="Probability")

        st.markdown("**Rule explanations**")
        for prediction in response.results["rule_based"].ranking:
            st.markdown(f"**{_humanize(prediction.fault)}: {prediction.score:+.0f} points**")

            if prediction.explanation:
                st.markdown("\n".join(
                    f"- {reason.replace('_', ' ')}" for reason in prediction.explanation
                ))
            else:
                st.caption("No matching reported observations")

        st.markdown("**Flowchart trace**")
        if response.flowchart.trace:
            st.markdown("\n".join(
                f"1. {step.replace('_', ' ')}" for step in response.flowchart.trace
            ))
        else:
            st.caption("No flowchart checks completed.")


def render(request: DiagnosisRequest, response: DiagnosisResponse) -> None:
    """
    Purpose: Display a complete diagnosis with a JSON download.
    Args:    request: The answers that were diagnosed. response: Results of all models.
    Returns: None.
    """
    st.divider()
    st.subheader("Diagnosis results")

    _render_summary(request, response)
    _render_details(response)

    report = {"observations": request.observations()} | response.to_dict()
    st.download_button(
        icons.label("download", "Download results (JSON)"),
        data=json.dumps(report, indent=2),
        file_name=f"diagnosis_{response.system}.json",
        mime="application/json",
    )
    st.caption("Educational prototype only; verify fault diagnoses and repairs independently.")
